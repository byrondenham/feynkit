"""
Tests for escaping_critical_points: the critical points of sum_e nu_e log u_e - (D/2) log G that
leave the torus minus {G = 0} as a parameter approaches a special value, and their valuations.

The expected valuations are derived by hand below each case and were checked by an exact Puiseux
expansion of the branches in tau = s - s_0 (a shape basis of the critical ideal over Q(tau), a
root of its univariate polynomial expanded term by term, and the other quantities substituted).
"""

from __future__ import annotations

import re
import subprocess
from fractions import Fraction
from pathlib import Path

import pytest
import sympy as sp

from feynkit import escaping_points as ep
from feynkit.core.exceptions import ComputationError, ValidationError
from feynkit.escaping_points import EscapingBranches, escaping_critical_points
from feynkit.point_count import _msolve_binary

requires_msolve = pytest.mark.skipif(_msolve_binary() is None, reason="msolve not installed")
requires_flint = pytest.mark.skipif(not ep._flint_available(), reason="python-flint not installed")

U1, U2 = U = sp.symbols("u_1 u_2")
S = sp.Symbol("s")
M1, M2 = sp.symbols("m_1 m_2", nonnegative=True)


def bubble(m1: sp.Expr = M1, m2: sp.Expr = M2) -> sp.Expr:
    """The Lee-Pomeransky polynomial G = U + F of the one-loop bubble at mu = 1."""
    return U1 + U2 + (m1**2 * U1 + m2**2 * U2) * (U1 + U2) - S * U1 * U2


F = Fraction


@requires_msolve
@requires_flint
class TestSmallCases:
    def test_two_mass_bubble_at_threshold(self) -> None:
        # m_1^2 = 1, m_2^2 = 4, s = 9 + tau: at the threshold s = (m_1 + m_2)^2 the quadratic part
        # of G is the square (u_1 - 2 u_2)^2, the conic touches the line at infinity and one
        # critical point leaves through it: u_1, u_2 and G grow like 1/tau (the Newton polygon of
        # the eliminant in u_2 has one edge of slope 1 and length 1, so the branch is unramified).
        # The Hessian of Phi in log coordinates is -(D/2) M / G + nu nu^T / (D/2), M = (theta_i
        # theta_j G); M / G is of order 1/tau with a leading part of rank 1, so det H ~ 1/tau.
        result = escaping_critical_points(bubble(), U, {M1**2: 1, M2**2: 4}, S, at=9)
        assert (result.generic_count, result.special_count, result.escaping) == (3, 2, 1)
        (group,) = result.groups
        assert group.branches == 1
        assert group.valuations == (F(-1), F(-1))
        assert group.polynomial_valuation == F(-1)
        assert group.hessian_valuation == F(-1)
        assert group.ramification == 1
        assert result.hessian == "logarithmic"
        # The leading coefficient of u_1 is twice that of u_2 (the direction u_1 = 2 u_2).
        (coefficients,) = group.coefficients
        assert abs(coefficients[0] / coefficients[1] - 2) < 1e-6

    def test_equal_mass_bubble_at_zero(self) -> None:
        # m_1^2 = m_2^2 = 1, s = tau: G = S + S^2 - tau u_1 u_2 with S = u_1 + u_2. The equations
        # theta_i G = (nu_i / (D/2)) G force 1 + 2 S -> 0 and u_1 ~ -u_2 ~ w tau^(-1/2), with
        # tau w^2 tending to a non-zero limit, so G tends to a non-zero constant: a ramified pair
        # (w and -w) with valuations (-1/2, -1/2) and v(G) = 0. In det(theta theta G) the terms of
        # order 1/tau^2 cancel and (1 + 2 S)(1 + 4 S) is small, leaving 8 tau u_1 u_2 times
        # u_1 u_2: det H ~ 1/tau.
        result = escaping_critical_points(bubble(), U, {M1**2: 1, M2**2: 1}, S, at=0)
        assert (result.generic_count, result.special_count, result.escaping) == (3, 1, 2)
        (group,) = result.groups
        assert group.branches == 2
        assert group.valuations == (F(-1, 2), F(-1, 2))
        assert group.polynomial_valuation == F(0)
        assert group.hessian_valuation == F(-1)
        assert group.ramification == 2
        # The two branches differ by the sign of tau^(1/2).
        first, second = group.coefficients
        assert abs(first[0] + second[0]) < 1e-6 * abs(first[0])

    def test_no_special_point(self) -> None:
        # s = 5 + tau: the Kallen function is -16 and s != 0, so nothing escapes.
        result = escaping_critical_points(bubble(), U, {M1**2: 1, M2**2: 4}, S, at=5)
        assert (result.generic_count, result.special_count, result.escaping) == (3, 3, 0)
        assert result.groups == ()

    def test_valuations_do_not_depend_on_the_seed(self) -> None:
        point = {M1**2: 1, M2**2: 1}
        first = escaping_critical_points(bubble(), U, point, S, at=0, seed=0)
        second = escaping_critical_points(bubble(), U, point, S, at=0, seed=7, check_seed=11)
        assert first.exponents != second.exponents
        assert [_key(g) for g in first.groups] == [_key(g) for g in second.groups]

    def test_affine_hessian_shifts_by_twice_the_sum_of_the_valuations(self) -> None:
        # det H_affine = det H_log / (u_1 ... u_N)^2 at a critical point, so the valuations of
        # u and G do not change and that of the determinant moves by -2 sum_e v(u_e).
        point = {M1**2: 1, M2**2: 4}
        log = escaping_critical_points(bubble(), U, point, S, at=9)
        affine = escaping_critical_points(bubble(), U, point, S, at=9, hessian="affine")
        assert affine.hessian == "affine"
        for a, b in zip(log.groups, affine.groups, strict=True):
            assert a.valuations == b.valuations
            assert a.polynomial_valuation == b.polynomial_valuation
            assert b.hessian_valuation == a.hessian_valuation - 2 * sum(a.valuations)
        assert affine.groups[0].hessian_valuation == F(3)

    def test_the_line_may_run_in_a_mass(self) -> None:
        # m_2^2 = 4 + tau at s = 9, m_1^2 = 1: the same threshold reached along the mass. The
        # escaping branch has the same valuations, since s - (m_1 + m_2)^2 vanishes to first
        # order in tau along both lines.
        result = escaping_critical_points(bubble(), U, {M1**2: 1, S: 9}, M2**2, at=4)
        assert (result.generic_count, result.special_count, result.escaping) == (3, 2, 1)
        (group,) = result.groups
        assert group.valuations == (F(-1), F(-1))
        assert group.polynomial_valuation == F(-1)

    def test_ramified_valuations_are_refused_rather_than_rounded(self) -> None:
        # With only integers allowed the slopes -1/2 are no valuation, and the function raises
        # instead of guessing.
        with pytest.raises(ComputationError, match="valuation"):
            escaping_critical_points(bubble(), U, {M1**2: 1, M2**2: 1}, S, at=0, max_denominator=1)

    def test_result_records_the_line(self) -> None:
        result = escaping_critical_points(bubble(), U, {M1**2: 1, M2**2: 4}, S, at=9)
        assert result.parameter == S
        assert result.at == F(9)
        assert dict(result.point) == {M1**2: F(1), M2**2: F(4)}
        assert result.seeds == (0, 1)
        assert len(result.exponents) == 3
        assert all(t > 0 for t in result.taus)
        assert list(result.taus) == sorted(result.taus, reverse=True)
        assert 0 <= result.deviation < 1e-3
        assert result.backend == "msolve"


def _key(group: EscapingBranches) -> tuple[object, ...]:
    return (
        group.branches,
        group.valuations,
        group.polynomial_valuation,
        group.hessian_valuation,
        group.ramification,
    )


class TestValidation:
    G, POINT = bubble(), {M1**2: 1, M2**2: 4}

    @pytest.mark.parametrize(
        ("kwargs", "message"),
        [
            ({"variables": []}, "distinct"),
            ({"variables": [U1, U1]}, "distinct"),
            ({"parameter": U1}, "parameter"),
            ({"parameter": sp.Symbol("t")}, "parameter"),
            ({"parameter": S**2}, "parameter"),
            ({"parameter": S + 1}, "parameter"),
            ({"point": {M1**2: 1, M2**2: 4, S: 9}}, "parameter"),
            ({"point": {M1**2: 1}}, "no value for m_2"),
            ({"point": {M1**2: 1, M2**2: 4, sp.Symbol("t"): 1}}, "the key t"),
            ({"point": {M1**2: -1, M2**2: 4}}, "negative"),
            ({"at": sp.sqrt(2)}, "at"),
            ({"at": "nine"}, "at"),
            ({"seed": 1.5}, "seed"),
            ({"check_seed": 0}, "check_seed"),
            ({"check_seed": "1"}, "check_seed"),
            ({"steps": (15, 20)}, "steps"),
            ({"steps": (20, 15, 25)}, "steps"),
            ({"steps": (0, 5, 10)}, "steps"),
            ({"steps": (15, 20, 25.0)}, "steps"),
            ({"precision": 10}, "precision"),
            ({"precision": 2.5}, "precision"),
            ({"max_denominator": 0}, "max_denominator"),
            ({"timeout": 0}, "timeout"),
            ({"timeout": None}, "timeout"),
            ({"backend": "numpy"}, "backend"),
            ({"hessian": "projective"}, "hessian"),
        ],
    )
    def test_invalid_arguments_raise(self, kwargs: dict[str, object], message: str) -> None:
        arguments: dict[str, object] = {
            "polynomial": self.G,
            "variables": U,
            "point": self.POINT,
            "parameter": S,
            "at": 9,
        }
        arguments.update(kwargs)
        with pytest.raises(ValidationError, match=message):
            escaping_critical_points(**arguments)  # type: ignore[arg-type]

    def test_polynomial_must_be_rational(self) -> None:
        with pytest.raises(ValidationError, match="rational coefficients"):
            escaping_critical_points(sp.sqrt(2) * U1 + S * U2, U, {}, S)

    def test_polynomial_must_have_the_energy_scale_set(self) -> None:
        mu = sp.Symbol("mu")
        with pytest.raises(ValidationError, match="energy scale"):
            escaping_critical_points(U1 + U2 - S * U1 * U2 / mu**2, U, {mu: 1}, S)

    def test_polynomial_vanishing_on_the_line_raises(self) -> None:
        x = sp.Symbol("x")
        with pytest.raises(ValidationError, match="vanishes identically"):
            escaping_critical_points(x * U1 + x * S * U2, U, {x: 0}, S)

    def test_parameter_must_occur_in_the_polynomial(self) -> None:
        with pytest.raises(ValidationError, match="parameter"):
            escaping_critical_points(bubble().subs(S, 3), U, self.POINT, S)

    def test_needs_python_flint(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(ep, "_flint_available", lambda: False)
        with pytest.raises(RuntimeError, match="python-flint"):
            escaping_critical_points(self.G, U, self.POINT, S, at=9)

    def test_needs_msolve(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(ep, "_flint_available", lambda: True)
        monkeypatch.setattr(ep, "_msolve_binary", lambda: None)
        with pytest.raises(RuntimeError, match="msolve"):
            escaping_critical_points(self.G, U, self.POINT, S, at=9)


class TestParametrisation:
    # msolve 0.10.1 writes a rational parametrisation over Q as [0, [0, nvars, degree, names,
    # linear form, [1, [eliminant, its derivative, [[numerator, denominator], ...]]]], real roots]:
    OUTPUT = (
        "[0, [0, \n3, \n2, \n['v0', 'v1', 'v2'],\n[0, 0, 1],\n[1,\n"
        "[[2, [-2, 0, 1]],\n[1, [0, 2]],\n[\n[[1, [0, -6]],\n2],\n[[1, [0, 4]],\n-1]\n]]]],"
        "[1,\n[[[-1 / 2^1, 3 / 2^1]]]\n]]:\n"
    )

    def test_parses_the_parametrisation(self) -> None:
        # T = v2 with w(T) = T^2 - 2 and w'(T) = 2 T; v0 = -(-6 T) / (2 * 2 T) = 3 / 2 and
        # v1 = -(4 T) / (-1 * 2 T) = 2.
        parametrisation = ep._parse_parametrisation(self.OUTPUT, 3)
        assert parametrisation.linear_form == (0, 0, 1)
        assert parametrisation.eliminant == (-2, 0, 1)
        assert parametrisation.numerators == ((0, -6), (0, 4))
        assert parametrisation.denominators == (2, -1)

    def test_no_solution_and_infinitely_many(self) -> None:
        assert ep._parse_parametrisation("[-1]:\n", 3) is None
        with pytest.raises(ComputationError, match="finite"):
            ep._parse_parametrisation("[1, 3, -1, []]:\n", 3)

    @pytest.mark.parametrize("text", ["", "[0, [0, 3]]:", "garbage", "[0, [7, 3, 2]]:"])
    def test_malformed_output_raises(self, text: str) -> None:
        with pytest.raises(RuntimeError, match="msolve"):
            ep._parse_parametrisation(text, 3)

    def test_timeout_raises(self, monkeypatch: pytest.MonkeyPatch) -> None:
        def run(args: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
            raise subprocess.TimeoutExpired(args, 3)

        monkeypatch.setattr(ep.subprocess, "run", run)
        x = sp.Symbol("x")
        with pytest.raises(ComputationError, match="timeout"):
            ep._msolve_parametrisation(
                "msolve", [sp.Poly(x**2 - 2, x, domain="ZZ")], 1, deadline=_far()
            )

    def test_input_is_written_over_the_rationals(self, monkeypatch: pytest.MonkeyPatch) -> None:
        seen: dict[str, str] = {}

        def run(args: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
            seen["input"] = Path(args[args.index("-f") + 1]).read_text()
            Path(args[args.index("-o") + 1]).write_text(self.OUTPUT)
            seen["args"] = " ".join(args)
            return subprocess.CompletedProcess(args, 0, stdout="", stderr="")

        monkeypatch.setattr(ep.subprocess, "run", run)
        x, y, z = sp.symbols("x y z")
        polys = [sp.Poly(3 * x - 12345678901234567891 * y + z**2, x, y, z, domain="ZZ")]
        ep._msolve_parametrisation("msolve", polys, 3, deadline=_far())
        lines = seen["input"].splitlines()
        assert lines[:2] == ["v0,v1,v2", "0"]
        assert "12345678901234567891" in lines[2]
        assert "-P 1" in seen["args"]


def _far() -> float:
    import time

    return time.monotonic() + 60


@requires_msolve
@requires_flint
def test_one_more_value_of_tau_when_a_slope_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    # The first reading of the slopes is refused once; the function then solves at
    # tau = 10^(-(2 * 25 - 20)) = 10^-30 and reads the last three values.
    calls: list[int] = []
    original = ep._branches

    def refuse_once(*args: object, **kwargs: object) -> object:
        calls.append(1)
        if len(calls) == 1:
            return None
        return original(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(ep, "_branches", refuse_once)
    result = escaping_critical_points(bubble(), U, {M1**2: 1, M2**2: 4}, S, at=9)
    assert result.taus[-1] == F(1, 10**30)
    assert len(result.taus) == 4
    assert result.groups[0].valuations == (F(-1), F(-1))


SUNRISE = "111e|e|:nnn"


@pytest.mark.slow
@requires_msolve
@requires_flint
class TestSunrise:
    """The two-loop sunrise with three different masses, m_e^2 = 1, 4 and 16."""

    @staticmethod
    def family() -> tuple[sp.Expr, list[sp.Symbol], dict[str, sp.Symbol]]:
        from feynkit import FeynmanIntegral

        fi = FeynmanIntegral.from_cnickel(SUNRISE)
        g = sp.expand(fi.symanzik.g.subs(fi.graph.energy_scale, 1))
        return g, list(fi.symanzik.lp_parameters), {x.name: x for x in g.free_symbols}

    def point(self, names: dict[str, sp.Symbol]) -> dict[sp.Expr, int]:
        return {names[f"m_{e}"] ** 2: m for e, m in enumerate((1, 4, 16), start=1)}

    @pytest.mark.parametrize(
        ("at", "drop"),
        [(49, 1), (25, 1), (9, 1), (1, 1), (0, 3)],
        ids=[
            "threshold",
            "pseudo-threshold-25",
            "pseudo-threshold-9",
            "pseudo-threshold-1",
            "zero",
        ],
    )
    def test_escaping_branches_number_the_drop(self, at: int, drop: int) -> None:
        # The threshold s = (1 + 2 + 4)^2 and the pseudo-thresholds (1 + 2 - 4)^2, (1 - 2 + 4)^2
        # and (-1 + 2 + 4)^2: the count drops from 7 to 6. At s = 0 it drops to 4.
        g, variables, names = self.family()
        result = escaping_critical_points(g, variables, self.point(names), names["s"], at=at)
        assert result.generic_count == 7
        assert result.generic_count - result.special_count == drop
        assert result.escaping == drop == sum(group.branches for group in result.groups)

    def test_threshold_and_zero(self) -> None:
        # At the threshold one branch leaves through infinity, every u_e growing like 1/tau and G
        # like 1/tau^2 (G has degree 3 = L + 1, U degree 2). At s = 0 three branches stay in the
        # torus and reach {G = 0}, G vanishing to first order.
        g, variables, names = self.family()
        threshold = escaping_critical_points(g, variables, self.point(names), names["s"], at=49)
        (group,) = threshold.groups
        assert group.valuations == (F(-1),) * 3
        assert group.polynomial_valuation == F(-2)
        zero = escaping_critical_points(g, variables, self.point(names), names["s"], at=0)
        (group,) = zero.groups
        assert (group.branches, group.valuations, group.polynomial_valuation) == (
            3,
            (F(0),) * 3,
            F(1),
        )

    def test_valuations_do_not_depend_on_the_seed(self) -> None:
        g, variables, names = self.family()
        results = [
            escaping_critical_points(
                g, variables, self.point(names), names["s"], at=49, seed=seed, check_seed=seed + 5
            )
            for seed in (0, 3)
        ]
        assert [_key(x) for x in results[0].groups] == [_key(x) for x in results[1].groups]


GUIDE = Path(__file__).resolve().parents[1] / "docs" / "guide.md"


@requires_msolve
@requires_flint
def test_guide_example_prints_its_comments(capsys: pytest.CaptureFixture[str]) -> None:
    guide = GUIDE.read_text(encoding="utf-8")
    section = guide.split("\n## Escaping critical points\n", 1)[1].split("\n## ", 1)[0]
    (code,) = re.findall(r"```python\n(.*?)```", section, re.DOTALL)
    expected = [line.rsplit("# ", 1)[1] for line in code.splitlines() if line.startswith("print(")]
    assert len(expected) == 4
    exec(compile(code, "docs/guide.md", "exec"), {})
    assert capsys.readouterr().out.splitlines() == expected


Z = sp.Symbol("z")
X, Y = sp.symbols("x y")


@requires_msolve
@requires_flint
class TestBranchesReachingG:
    """Branches that stay at a finite point of the torus and run into {G = 0}."""

    def test_double_point(self) -> None:
        # G = (x - 1)^2 + z, Phi = nu log x - (D/2) log G. The critical equation
        # nu G = (D/2) x G' = (D/2) 2 x (x - 1) is quadratic in x: 2 points. At z = 0, x = 1 lies
        # on G = 0 and is excluded, leaving nu (x - 1) = D x: 1 point. With x = 1 + e the
        # escaping branch has nu z ~ D e, so e ~ z, v(x) = 0 and G = e^2 + z ~ z, v(G) = 1. In
        # log coordinates H = -(D/2)(theta^2 G / G - (theta G / G)^2), theta G = 2 x e ~ z and
        # theta^2 G = x (4 x - 2) -> 2, so H ~ -D / z and v(det H) = -1.
        result = escaping_critical_points((X - 1) ** 2 + Z, [X], {}, Z, at=0)
        assert (result.generic_count, result.special_count, result.escaping) == (2, 1, 1)
        (group,) = result.groups
        assert group.valuations == (F(0),)
        assert (group.polynomial_valuation, group.hessian_valuation) == (F(1), F(-1))
        assert group.ramification == 1

    def test_cusp_with_a_fractional_hessian_valuation(self) -> None:
        # G = (x - 1)^3 + z: nu G = (D/2) 3 x (x - 1)^2 is cubic, 3 points; at z = 0 only
        # nu (x - 1) = (3 D / 2) x remains, 1 point. With x = 1 + e: nu z ~ (3 D / 2) e^2, so
        # e ~ +-z^(1/2), a ramified pair with v(x) = 0 and G = e^3 + z ~ z, v(G) = 1. Here
        # theta G = 3 x e^2 ~ z and theta^2 G = x (3 e^2 + 6 x e) ~ 6 e ~ z^(1/2), so
        # theta^2 G / G ~ z^(-1/2) dominates and v(det H) = -1/2: the coordinate and G
        # valuations are integers, the Hessian alone carries the ramification.
        result = escaping_critical_points((X - 1) ** 3 + Z, [X], {}, Z, at=0)
        assert (result.generic_count, result.special_count, result.escaping) == (3, 1, 2)
        (group,) = result.groups
        assert group.branches == 2
        assert group.valuations == (F(0),)
        assert (group.polynomial_valuation, group.hessian_valuation) == (F(1), F(-1, 2))
        assert group.ramification == 2

    def test_node_in_two_variables(self) -> None:
        # G = (x - 1)(y - 1) + z, a = x - 1, b = y - 1: nu_1 G = (D/2) x b and nu_2 G = (D/2) y a.
        # Near (1, 1), G ~ z forces b ~ nu_1 z / (D/2) and a ~ nu_2 z / (D/2): v(x, y) = (0, 0),
        # G = a b + z ~ z, v(G) = 1. theta_1 theta_2 G = x y -> 1 while theta_1^2 G = x b and
        # theta_2^2 G = y a are of order z, so theta theta G / G has off-diagonal entries ~ 1/z
        # and diagonal ones of order 1: det H ~ -(D/2)^2 / z^2, v(det H) = -2.
        # At z = 0, G = a b and y != 1 leaves nu_1 a = (D/2) x, x != 1 leaves nu_2 b = (D/2) y:
        # 1 point. For z != 0, eliminating b with nu_2 (1 + a) b = nu_1 (1 + b) a leaves a
        # quadratic in a: 2 points, so the drop is the one branch above.
        result = escaping_critical_points((X - 1) * (Y - 1) + Z, [X, Y], {}, Z, at=0)
        assert (result.generic_count, result.special_count, result.escaping) == (2, 1, 1)
        (group,) = result.groups
        assert group.valuations == (F(0), F(0))
        assert group.branches == 1
        assert (group.polynomial_valuation, group.hessian_valuation) == (F(1), F(-2))
        assert group.ramification == 1
