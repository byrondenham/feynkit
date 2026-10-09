"""Helpers shared by the benchmark-bank tests: counts, the convention adapter and reports."""

from __future__ import annotations

import itertools
import json
import os
import subprocess
from collections.abc import Sequence
from pathlib import Path

import pytest
import sympy as sp

from feynkit import bank
from feynkit.bank import BankFamily, Datum
from feynkit.core.exceptions import ComputationError
from feynkit.landau import _singular_binary
from feynkit.point_count import critical_point_count
from feynkit.polytope import polytope_data

requires_singular = pytest.mark.skipif(_singular_binary() is None, reason="Singular not installed")

# Singular gets at most this many seconds for each call.
TIMEOUT = 120

SUNRISE = "111e|e|:nnn"


def critical_count(g: sp.Expr, variables: Sequence[sp.Symbol], where: str) -> int:
    """|chi| of the complement of {g = 0} in the torus of the variables, by counting critical points.

    This is the number of master integrals with subsectors included and symmetries unused
    (Bitoun, Bogner, Klausen and Panzer, arXiv:1712.09215, Cor. 37). A solver that runs past
    its limit makes the test skip: an undecided count is never a pass. Any other failure of
    the solver, a malformed result, and counts that disagree between the two primes all fail.
    """
    try:
        return critical_point_count(g, list(variables), {}, timeout=TIMEOUT)
    except ComputationError as error:
        if isinstance(error.__cause__, subprocess.TimeoutExpired):
            pytest.skip(f"undecided: Singular did not finish within {TIMEOUT} s at {where}")
        raise


def count_at(family: BankFamily, point: str) -> int:
    """|chi| of the complement of {G = 0} in the torus of a family at a point."""
    g, variables = family.polynomial_at(point)
    return critical_count(g, variables, f"{family.id} at {point}")


def sector_masters(
    g: sp.Expr, variables: Sequence[sp.Symbol], where: str, whole: int | None = None
) -> int:
    """The masters of the top sector of a polynomial G, subsectors excluded, symmetries unused.

    A subsector is the polynomial with the parameters of the contracted lines set to 0. Its
    |chi| counts the masters of that subsector and of all below it, so the masters of the sector
    itself follow by inclusion and exclusion over the subsets S of the variables:
    sum over S of (-1)^(n - |S|) |chi|(G_S). A subsector whose polynomial is 0, or does not
    involve all the variables of S, is zero (scaleless), and has |chi| = 0 as a torus factor.
    ``whole`` is |chi| of G itself, when it is already known.
    """
    n = len(variables)
    total = 0
    for size in range(1, n + 1):
        for subset in itertools.combinations(range(n), size):
            if size == n and whole is not None:
                count = whole
            else:
                kept = [variables[i] for i in subset]
                sub = sp.expand(g.subs({v: 0 for v in variables if v not in kept}))
                count = (
                    0
                    if sub == 0 or not set(kept) <= sub.free_symbols
                    else critical_count(sub, kept, f"{where}, subsector {subset}")
                )
            total += (-1) ** (n - size) * count
    return total


def newton_volume(family: BankFamily, point: str) -> int:
    """The volume of the Newton polytope of G at a point, normalised to the lattice Z^N.

    The lattice spanned by the differences of the exponents can have an index above 1 in Z^N,
    as for the soft box, whose G has the monomials x1^2, x2^2 and x1 x2; the volume is then
    that of the polytope in its own lattice times the index.
    """
    g, variables = family.polynomial_at(point)
    monomials = sp.Poly(g, *variables).monoms()
    data = polytope_data(monomials)
    return data.normalized_volume * data.sublattice_index


def tadpole_products(family: BankFamily, point: str) -> int:
    """The masters in the proper subsectors of the two-loop sunrise at a point.

    Contracting one line of the sunrise leaves the tadpoles of the other two lines. Their
    product has one master when both lines are massive and none when one is massless, where
    it is scaleless. A count of the Euler characteristic includes these; the sources count the
    top sector only. Other families have no entry, as their sources count the whole family.
    """
    if family.cnickel != SUNRISE:
        return 0
    masses = [family.point(point).values[f"m_{i}^2"] for i in (1, 2, 3)]
    return sum(all(m != 0 for j, m in enumerate(masses) if j != i) for i in range(3))


def adapt(family: BankFamily, datum: Datum, computed: int) -> tuple[int, str]:
    """The computed count in the convention of a datum, and how it must compare: == or >=.

    Three conventions have a rule. Scope `family` is the computed count itself. Scope
    `top-sector` of the two-loop sunrise drops the masters of the subsectors. Scope `sector` of a
    polynomial family whose polynomial is that sector's G drops the subsectors by inclusion and
    exclusion (:func:`sector_masters`). Any other scope or family has no rule yet, and the test
    fails rather than compare unlike things.

    A count made with symmetries between lines can only be smaller than feynkit's, which uses
    none, so it is a lower bound unless the datum says that no symmetry is used or that it
    does not apply. A lower bound cannot show that the computed count is right, so the
    callers pin the computed count against a baseline as well.
    """
    if datum.scope == "top-sector" and family.cnickel == SUNRISE:
        value = computed - tadpole_products(family, datum.point)
    elif datum.scope == "sector" and family.kind == "polynomial" and family.sector == datum.sector:
        g, variables = family.polynomial_at(datum.point)
        value = sector_masters(g, variables, f"{family.id} at {datum.point}", whole=computed)
    elif datum.scope == "family":
        value = computed
    else:
        pytest.fail(
            f"{family.id}/{datum.id}: no rule converts a count of scope {datum.scope!r} "
            f"(sector {datum.sector!r}) of this family"
        )
    return value, "==" if datum.symmetries in ("n/a", "not-used") else ">="


def report_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Where the reports go: FEYNKIT_BANK_REPORT_DIR if set, else a temporary directory."""
    root = os.environ.get("FEYNKIT_BANK_REPORT_DIR")
    if root:
        path = Path(root).expanduser()
        path.mkdir(parents=True, exist_ok=True)
        return path
    return tmp_path_factory.mktemp("bank-reports")


def write_report(directory: Path, name: str, content: dict) -> Path:
    path = directory / f"{name}.json"
    path.write_text(json.dumps(content, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


def graph_data(types: tuple[str, ...], statuses: tuple[str, ...]) -> list[tuple[str, str]]:
    """(family id, datum id) of the data of graph families with these types and statuses."""
    return [
        (family_id, datum.id)
        for family_id in bank.list_families()
        if bank.load(family_id).kind == "graph"
        for datum in bank.load(family_id).data
        if datum.type in types and datum.status in statuses
    ]
