"""Tests for feynkit.lauricella: F_C against classical functions, and the banana integral two ways."""

from __future__ import annotations

import itertools
from fractions import Fraction
from pathlib import Path

import mpmath as mp
import pytest

from feynkit.core.exceptions import ComputationError, ValidationError
from feynkit.lauricella import (
    banana_bessel,
    banana_series,
    banana_terms,
    lauricella_fc,
)

# The parameters of the checks: generic, non-integral nu_k - s.
NUS = ["0.7", "0.93", "1.13", "0.81", "1.27", "0.66"]
MASSES = ["1", "1.3", "0.8", "1.1", "0.9", "1.2"]
S = "0.41"
PREC = 22  # digits of the slow-tier banana checks; the integral costs about 30 s each
PREC_FAST = 12  # digits of the default-tier checks, a few seconds each


def _check_generic(nu: list[str], s: str) -> None:
    """Exactly: no nu_k - s, nu_R - |R| s or nu_R - (|R| - 1) s is an integer, so no term vanishes."""
    sf = Fraction(s)
    for k, v in enumerate(nu):
        assert (Fraction(v) - sf).denominator != 1, k
    for size in range(1, len(nu) + 1):
        for subset in itertools.combinations(range(len(nu)), size):
            nu_r = sum(Fraction(nu[k]) for k in subset)
            assert (nu_r - size * sf).denominator != 1, subset
            if size > 1:  # for one propagator a = nu_k, positive, and not a pole or a zero
                assert (nu_r - (size - 1) * sf).denominator != 1, subset


def test_the_test_parameters_are_generic() -> None:
    _check_generic(NUS, S)
    _check_generic(["1", "1", "2"], "0.37")


def _banana_point(n: int) -> tuple[list[str], list[str], mp.mpf]:
    with mp.workdps(40):
        p = 5 * mp.fsum(mp.mpf(m) for m in MASSES[:n])
    return NUS[:n], MASSES[:n], p


def _rel(x: mp.mpf, y: mp.mpf) -> mp.mpf:
    return abs(x - y) / abs(y)


# --------------------------------------------------------------------------- F_C


def test_fc_one_variable_is_gauss() -> None:
    r = lauricella_fc("0.3", "1.7", ["2.4"], ["-0.6"], precision=30)
    with mp.workdps(40):
        ref = mp.hyp2f1("0.3", "1.7", "2.4", "-0.6")
    assert _rel(r.value, ref) < mp.mpf(10) ** -28
    assert r.error < mp.mpf(10) ** -27
    assert r.degree >= 16


def test_fc_two_variables_is_appell_f4() -> None:
    x, y = mp.mpf("0.09"), mp.mpf("-0.16")  # sqrt: 0.3 + 0.4 < 1
    r = lauricella_fc("0.4", "1.3", ["1.9", "0.7"], [x, y], precision=30)
    with mp.workdps(40):
        ref = mp.appellf4("0.4", "1.3", "1.9", "0.7", x, y)
    assert _rel(r.value, ref) < mp.mpf(10) ** -28


def test_fc_symmetric_under_permuting_variables() -> None:
    c = ["1.3", "2.2", "0.45"]
    x = ["0.02", "-0.05", "0.07"]
    base = lauricella_fc("0.6", "1.1", c, x, precision=25)
    for perm in itertools.permutations(range(3)):
        r = lauricella_fc("0.6", "1.1", [c[i] for i in perm], [x[i] for i in perm], precision=25)
        assert _rel(r.value, base.value) < mp.mpf(10) ** -23


def test_fc_complex_argument_and_terminating_series() -> None:
    z = mp.mpc("0.125", "0.25")  # exact in binary
    r = lauricella_fc("0.5", "0.8", ["1.5"], [z], precision=25)
    with mp.workdps(40):
        ref = mp.hyp2f1("0.5", "0.8", "1.5", z)
    assert abs(r.value - ref) < mp.mpf(10) ** -23
    # a = -2 terminates: a polynomial of degree 2 in the total degree
    q = lauricella_fc(-2, "0.8", ["1.5", "2"], ["0.1", "0.1"], precision=25)
    with mp.workdps(40):
        ref_q = mp.appellf4(-2, "0.8", "1.5", "2", "0.1", "0.1")
    assert _rel(q.value, ref_q) < mp.mpf(10) ** -23


def test_fc_raises_the_working_precision_against_cancellation() -> None:
    # a = 5, b = 6, c = 1/2, x = -0.81: the terms are of size 1e4 times the sum, so the
    # working precision of precision + 12 digits would give about 1e-18 where 1e-20 is asked
    r = lauricella_fc(5, 6, ["0.5"], ["-0.81"], precision=20)
    with mp.workdps(60):
        ref = mp.hyp2f1(5, 6, mp.mpf("0.5"), mp.mpf("-0.81"))
        assert abs(r.value - ref) < mp.mpf(10) ** -20 * abs(ref)
    assert r.error < mp.mpf(10) ** -20 * abs(r.value)


def test_fc_errors() -> None:
    with pytest.raises(ValidationError, match="region"):
        lauricella_fc(1, 1, [2], ["1.0"])  # sqrt(1) = 1: on the boundary
    with pytest.raises(ValidationError, match="region"):
        lauricella_fc(1, 1, [2, 2], ["0.3", "0.3"])  # 2 sqrt(0.3) > 1
    with pytest.raises(ValidationError, match="non-positive integer"):
        lauricella_fc(1, 1, [2, -3], ["0.01", "0.01"])
    with pytest.raises(ValidationError, match="non-positive integer"):
        lauricella_fc(1, 1, [0], ["0.01"])
    with pytest.raises(ValidationError, match="same positive number"):
        lauricella_fc(1, 1, [2, 3], ["0.01"])
    with pytest.raises(ValidationError, match="same positive number"):
        lauricella_fc(1, 1, [], [])
    with pytest.raises(ValidationError, match="precision"):
        lauricella_fc(1, 1, [2], ["0.01"], precision=0)
    with pytest.raises(ValidationError, match="number"):
        lauricella_fc("a", 1, [2], ["0.01"])


def test_fc_near_boundary_needs_degree_and_can_give_up() -> None:
    r = lauricella_fc("0.3", "0.4", ["1.2"], ["0.64"], precision=12)  # sqrt = 0.8
    with mp.workdps(30):
        ref = mp.hyp2f1("0.3", "0.4", "1.2", "0.64")
    assert _rel(r.value, ref) < mp.mpf(10) ** -10
    assert r.degree > 32
    with pytest.raises(ComputationError, match="max_degree"):
        lauricella_fc("0.3", "0.4", ["1.2"], ["0.64"], precision=12, max_degree=20)


# --------------------------------------------------------------------------- banana


def test_banana_one_propagator_is_closed_form() -> None:
    nu, m, p = ["0.7"], ["1.3"], mp.mpf(5)
    with mp.workdps(40):
        ref = (p**2 + mp.mpf("1.3") ** 2) ** (-mp.mpf("0.7"))
    for fn in (banana_series, banana_bessel):
        r = fn(nu, m, p, S, precision=PREC_FAST)
        assert _rel(r.value, ref) < mp.mpf(10) ** -(PREC_FAST - 2), fn.__name__


def test_banana_two_propagators_series_against_bessel() -> None:
    nu, m, p = _banana_point(2)
    a = banana_series(nu, m, p, S, precision=PREC_FAST)
    b = banana_bessel(nu, m, p, S, precision=PREC_FAST)
    assert a.method == "series" and b.method == "bessel"
    assert _rel(a.value, b.value) < mp.mpf(10) ** -(PREC_FAST - 2)
    assert a.error < mp.mpf(10) ** -(PREC_FAST - 2) * abs(a.value)


@pytest.mark.slow
@pytest.mark.parametrize("n", [3, 4, 5, 6])
def test_banana_series_against_bessel_slow(n: int) -> None:
    nu, m, p = _banana_point(n)
    a = banana_series(nu, m, p, S, precision=PREC)
    b = banana_bessel(nu, m, p, S, precision=PREC)
    assert _rel(a.value, b.value) < mp.mpf(10) ** -20
    assert a.error < mp.mpf(10) ** -20 * abs(a.value)


@pytest.mark.slow
def test_banana_equal_masses_and_integer_powers() -> None:
    # three equal masses, powers 1, 1, 2, a non-integral s: the coefficients stay finite
    nu, m, p, s = ["1", "1", "2"], ["1", "1", "1"], "7", "0.37"
    a = banana_series(nu, m, p, s, precision=PREC)
    b = banana_bessel(nu, m, p, s, precision=PREC)
    assert _rel(a.value, b.value) < mp.mpf(10) ** -20


def test_banana_terms_are_inspectable() -> None:
    nu, m, p = _banana_point(3)
    _check_generic(nu, S)
    terms = banana_terms(nu, m, p, S)
    assert len(terms) == 2**3 - 1
    assert terms[0].subset == ()
    assert [len(t.subset) for t in terms] == sorted(len(t.subset) for t in terms)
    with mp.workdps(30):
        s = mp.mpf(S)
        for t in terms:
            nu_r = mp.fsum(mp.mpf(nu[k]) for k in range(3) if k not in t.subset)
            r = 3 - len(t.subset)
            assert abs(t.a - (nu_r - (r - 1) * s)) < mp.mpf(10) ** -25
            assert abs(t.b - (1 + nu_r - r * s)) < mp.mpf(10) ** -25
            assert abs(t.p_exponent - (2 * s - mp.fsum(mp.mpf(v) for v in nu))) < mp.mpf(10) ** -25
            for k in range(3):
                assert (t.exponents[k] != 0) == (k in t.subset)
        total = mp.fsum(t.value for t in terms)
        assert _rel(total, banana_series(nu, m, p, S).value) < mp.mpf(10) ** -25
    # one propagator: the only term has J empty and a = nu
    (t0,) = banana_terms(["0.7"], ["1.3"], 5, S)
    assert t0.subset == ()
    with mp.workdps(30):
        assert abs(t0.a - mp.mpf("0.7")) < mp.mpf(10) ** -25


def test_banana_conditions() -> None:
    nu, m, p = ["0.7", "0.93"], ["1", "1.3"], 5
    with pytest.raises(ValidationError, match="m_1"):
        banana_series(nu, m, 2, S)  # 2.3 > 2
    with pytest.raises(ValidationError, match="integer"):
        banana_series(["1.41", "0.93"], m, p, S)  # nu_0 - s = 1
    with pytest.raises(ValidationError, match="non-positive integer"):
        # N = 3, R = {0, 1}: a = 0.4 + 0.4 - 0.8 = 0
        banana_series(["0.4", "0.4", "0.7"], ["1", "1", "1"], 9, "0.8")
    with pytest.raises(ValidationError, match="positive"):
        banana_series(["-1", "0.93"], m, p, S)
    with pytest.raises(ValidationError, match="positive"):
        banana_series(nu, ["0", "1"], p, S)
    with pytest.raises(ValidationError, match="same positive number"):
        banana_series(nu, ["1"], p, S)
    with pytest.raises(ValidationError, match="real"):
        banana_bessel(nu, m, mp.mpc(1, 1), S)
    with pytest.raises(ValidationError, match="s = "):
        banana_bessel(nu, m, p, "-0.5")
    with pytest.raises(ValidationError, match="diverges at x = 0"):
        # s = 3, nu = (0.5, 0.5): s - 2 * 2.5 < 0
        banana_bessel(["0.5", "0.5"], ["1", "1"], 5, "3.2")


def test_banana_bessel_valid_outside_the_series_region() -> None:
    # p below the sum of the masses: the series is refused, the integral is evaluated
    nu, m = ["1", "1"], ["1", "1"]
    with pytest.raises(ValidationError):
        banana_series(nu, m, "1.5", "0.6")
    r = banana_bessel(nu, m, "1.5", "0.6", precision=10)
    assert r.value > 0


def test_design_note_names_its_sources() -> None:
    note = Path(__file__).resolve().parents[1] / "docs" / "design" / "2026-11-30-lauricella-fc.md"
    text = note.read_text(encoding="utf-8")
    for key in ("1612.06637", "2108.05310", "DLMF"):
        assert key in text


def test_guide_example_prints_what_the_guide_says(capsys: pytest.CaptureFixture[str]) -> None:
    guide = Path(__file__).resolve().parents[1] / "docs" / "guide.md"
    section = guide.read_text(encoding="utf-8").split(
        "\n## Lauricella $F_C$ and the banana integral\n", 1
    )[1]
    section = section.split("\n## ", 1)[0]
    code = section.split("```python\n", 1)[1].split("```", 1)[0]
    expected = section.split("prints\n\n```\n", 1)[1].split("```", 1)[0]
    exec(compile(code, "docs/guide.md", "exec"), {})
    assert capsys.readouterr().out == expected


@pytest.mark.parametrize("delta", [(0, 0, 0), (1, 0, 2)])
def test_banana_terms_match_the_printed_form_of_bdfkn(delta: tuple[int, int, int]) -> None:
    """Eq. (5.18) of arXiv:2108.05310 in Euclidean kinematics, term by term, up to its normalisation."""
    with mp.workdps(40):
        eps = mp.mpf("0.23")
        s = 1 - eps
        nu = [1 + d for d in delta]
        masses = [mp.mpf(1), mp.mpf("1.3"), mp.mpf("0.8")]
        p = 5 * mp.fsum(masses)
        y = [(m / p) ** 2 for m in masses]
        n_prop, loops, dl = 3, 2, sum(delta)
        ours = {
            t.subset: t.value
            for t in banana_terms([str(v) for v in nu], masses, p, s, precision=30)
        }
        scale = mp.fprod(mp.gamma(v) for v in nu) / mp.gamma(1 + loops * eps + dl)
        seen = 0
        for j in itertools.product([0, 1], repeat=n_prop):
            jj, dj = sum(j), sum(d * x for d, x in zip(delta, j, strict=True))
            if jj == 0:
                continue  # 1/Gamma(-j eps) = 0
            coeff = mp.mpf(-1) ** (loops + 1) / mp.gamma(1 + loops * eps + dl)
            coeff *= (1 / p**2) ** (1 + loops * eps + dl) * mp.mpf(-1) ** (jj + dl + dj)
            coeff *= mp.gamma(-eps) ** n_prop * mp.gamma(1 + eps) ** n_prop
            coeff *= mp.gamma(1 + jj * eps + dj) * mp.gamma(1 + (jj - 1) * eps + dj)
            coeff /= mp.gamma(-jj * eps) * mp.gamma(1 + jj * eps)
            c = [1 + (-1) ** (j[i] + 1) * (delta[i] + eps) for i in range(n_prop)]
            for ci in c:
                coeff /= mp.gamma(ci)
            for i in range(n_prop):
                coeff *= y[i] ** ((j[i] - 1) * (delta[i] + eps))
            fc = lauricella_fc(
                1 + jj * eps + dj, 1 + (jj - 1) * eps + dj, c, [-v for v in y], precision=30
            )
            subset = tuple(i for i in range(n_prop) if j[i] == 0)
            assert _rel(coeff * fc.value, ours[subset] * scale) < mp.mpf(10) ** -25, j
            seen += 1
        assert seen == len(ours) == 2**n_prop - 1
