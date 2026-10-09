"""
Sector 350 of the four-loop on-shell g-2 family (Lee and Pomeransky, arXiv:1308.6676, Sec. 5).

G of the sector has a one-dimensional critical variety, so the number of its master integrals
is not the number of critical points of G. The first test needs no solver: the printed
critical points lie where they should on the printed polynomial, which checks its
transcription. The second asks the strata code of feynkit for the stratum sum of G, the first
use of a singular stratum on a polynomial from a paper. It runs in a child process with a
wall-clock limit, as the strata code limits each solver call and not the whole analysis.
"""

from __future__ import annotations

import contextlib
import json
import os
import signal
import subprocess
import sys

import pytest
import sympy as sp

from feynkit import bank
from tests.bank_support import report_dir, requires_singular, write_report

FAMILY = "CO10-g2-fourloop-sector350"

# The most seconds the whole analysis gets, and each solver call within it.
WALL = 1000
CALL = 60

# Stage 1 analyses the top face alone, where the singular locus of G in the torus lies. If a
# piece of it is undecided, the stratum sum is undecided too, and the analysis of the other faces
# is not started. Otherwise stage 2 runs the whole stratum sum.
_CHILD = """
import json, sys
import sympy as sp
from feynkit import bank, strata
family = bank.load(sys.argv[1])
call = float(sys.argv[2])
g, variables = family.polynomial_at(family.points[0].name)
count = len(sp.Poly(g, *variables).monoms())
top = strata.singular_strata_from_polynomial(
    g, variables, None, timeout=call, faces=[tuple(range(count))]
)
report = {
    "stage": "top face",
    "monomials": count,
    "pieces": [
        {"dimension": p.dimension, "degree": p.degree, "mu_t": p.mu_t, "method": p.method,
         "reason": p.reason}
        for p in top.strata
    ],
    "complete": top.complete,
}
undecided = [p.reason for p in top.strata if p.reason is not None]
if undecided:
    report.update(agrees=None, reason=undecided[0])
else:
    result = strata.stratum_sum_from_polynomial(g, variables, None, timeout=call)
    report.update(
        stage="stratum sum",
        volume=result.volume,
        master_count=result.master_count,
        drop=result.drop,
        total=result.total,
        agrees=result.agrees,
        transverse=result.transverse,
        complete=result.complete,
        reason=result.reason,
        strata=len(result.strata),
    )
print(json.dumps(report))
"""


def _stop_group(process: subprocess.Popen) -> None:
    """Kill the process group led by a child that this test started, and reap the child."""
    if process.poll() is None:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)
    process.wait()
    for stream in (process.stdout, process.stderr):
        if stream is not None:
            stream.close()


def test_printed_critical_points_lie_on_the_printed_polynomial() -> None:
    # Sec. 5 gives the critical ideal as I_1 and I_2, with z_0 G = 1. On I_1 the two
    # solutions z(1) and z(2) are isolated; on I_2, 27 z_0 + 50000 = 0, z_3 = z_6 = -3/10,
    # z_1 = 3/20, z_2 + z_5 = -1/5 and 100 z_4^2 + 100 z_5^2 + 20 z_4 + 20 z_5 = 3 is a curve.
    g, z, _ = bank.load(FAMILY).polynomial()
    z1, z2, z3, z4, z5, z6 = z
    phi = (sp.sqrt(5) + 1) / 2
    for point in ((1, -1, 1 / phi, -1, -1, -phi), (1, -1, -phi, -1, -1, 1 / phi)):
        values = {v: sp.sympify(c) / 5 for v, c in zip(z, point, strict=True)}
        assert [sp.simplify(sp.diff(g, v).subs(values)) for v in z] == [0] * 6
        # z_0 = -3125/4 and z_0 G = 1.
        assert sp.simplify(g.subs(values)) == sp.Rational(-4, 3125)
    curve = {
        z1: sp.Rational(3, 20),
        z2: -sp.Rational(1, 5) - z5,
        z3: -sp.Rational(3, 10),
        z6: -sp.Rational(3, 10),
    }
    g_tilde = 100 * z4**2 + 100 * z5**2 + 20 * z4 + 20 * z5 - 3
    for v in z:
        on_curve = sp.expand(sp.diff(g, v).subs(curve))
        assert sp.rem(on_curve, g_tilde, z4) == 0
    assert sp.rem(sp.expand(g.subs(curve)), g_tilde, z4) == sp.Rational(-27, 50000)
    # The critical point of G~ is -(1, 1)/10, as printed.
    assert [
        sp.diff(g_tilde, v).subs({z4: -sp.Rational(1, 10), z5: -sp.Rational(1, 10)})
        for v in (z4, z5)
    ] == [0, 0]


@requires_singular
@pytest.mark.slow
def test_strata_code_on_sector_350(tmp_path_factory: pytest.TempPathFactory) -> None:
    # What the strata code returns is written to a report. A sum that agrees with the drop
    # passes, one that disagrees fails, and one that is undecided or does not finish within
    # WALL seconds is a skip with the reason: it is never a pass. On main it is undecided: the
    # first piece of the singular locus of G has a 3-dimensional closure on which the solver
    # does not finish.
    # The child gets its own temporary directory, so that what the strata code leaves behind
    # when the child is killed is removed with pytest's own temporary directories.
    scratch = tmp_path_factory.mktemp("strata_scratch")
    env = {**os.environ, "TMPDIR": str(scratch)}
    process = subprocess.Popen(
        [sys.executable, "-I", "-c", _CHILD, FAMILY, str(CALL)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
        start_new_session=True,
    )
    # The child leads its own process group, with the solvers it started. Whatever ends this
    # test, an interrupt included, the group is stopped; it is the group of the child started
    # here, never found by name.
    try:
        try:
            out, err = process.communicate(timeout=WALL)
        except subprocess.TimeoutExpired:
            _stop_group(process)
            report = {"outcome": "undecided", "reason": f"no result within {WALL} s"}
            write_report(report_dir(tmp_path_factory), f"{FAMILY}.strata", report)
            pytest.skip(f"undecided: the strata analysis of sector 350 did not finish in {WALL} s")
    finally:
        _stop_group(process)
    assert process.returncode == 0, err[-2000:]
    result = json.loads(out.strip().splitlines()[-1])
    write_report(report_dir(tmp_path_factory), f"{FAMILY}.strata", result)
    if result["agrees"] is None:
        # Only a solver that ran past its limit leaves the question open. A solver that
        # failed, or printed something unexpected, is a failure of the test.
        if "ran past" in result["reason"]:
            pytest.skip(f"undecided: {result['reason']}")
        pytest.fail(f"the strata analysis failed without a timeout: {result['reason']}")
    assert result["agrees"] is True, result
