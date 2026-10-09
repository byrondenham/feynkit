"""
Construction of the second slice of the benchmark bank, without a solver.

The line assignment of the Bhabha double box is read from Fig. 1(2a) of Henn and Smirnov
(arXiv:1307.4083), the pentabox from Fig. 2 of Gehrmann, Henn and Lo Presti
(arXiv:1807.09812), and the soft box from Eq. (4.35) of Parra-Martinez, Ruf and Zeng
(arXiv:2005.04236). Each is checked as a graph or a polynomial, against what the source prints.
"""

from __future__ import annotations

import sympy as sp

from feynkit import bank
from tests.bank_support import soft_box_family


def edge_table(family_id: str):  # noqa: ANN201
    graph = bank.load(family_id).integral().graph
    legs = {e.v1 for e in graph.get_external_edges()}
    return graph, legs


def test_bhabha_double_box_has_the_massive_rows_of_fig_1() -> None:
    # Fig. 1(2a): the four horizontal lines 1, 2, 3, 4 carry the mass, and the three vertical
    # lines 5, 6, 7 are massless. The middle rung joins the two vertices without a leg; the
    # two outer rungs each join two vertices with a leg; every massive line has an end at a
    # vertex of the middle rung's row, so two massive lines meet at each of those vertices.
    graph, legs = edge_table("CO2-bhabha-planar-dbox")
    internal = graph.get_internal_edges()
    massless = [e for e in internal if e.get_mass() == 0]
    massive = [e for e in internal if e.get_mass() != 0]
    assert (len(massive), len(massless)) == (4, 3)
    middle = [e for e in massless if not ({e.v1, e.v2} & legs)]
    outer = [e for e in massless if e.v1 in legs and e.v2 in legs]
    assert (len(middle), len(outer)) == (1, 2)
    (rung,) = middle
    for end in (rung.v1, rung.v2):
        meeting = [e for e in massive if end in (e.v1, e.v2)]
        assert len(meeting) == 2
    # Each massive line joins a vertex of the middle rung to a vertex with a leg.
    for e in massive:
        assert len({e.v1, e.v2} & {rung.v1, rung.v2}) == 1
        assert len({e.v1, e.v2} & legs) == 1
    assert len({e.get_mass() for e in massive}) == 1


def test_pentabox_has_a_pentagon_and_a_box_on_a_shared_rung() -> None:
    # Fig. 2: eight massless lines, five legs, the pentagon of lines 1 to 4 with three legs and
    # the box of lines 5 to 7 with two, and the line 8 between them.
    graph, legs = edge_table("CO3-pentabox-planar")
    internal = graph.get_internal_edges()
    assert len(internal) == 8 and len(graph.get_external_edges()) == 5
    assert all(e.get_mass() == 0 for e in internal)
    (rung,) = [e for e in internal if not ({e.v1, e.v2} & legs)]
    # Without the rung, the two ends of the rung are joined by two disjoint paths: the pentagon
    # side has 4 lines and 3 legs, the box side 3 lines and 2 legs (the rung closes each loop).
    rest = [e for e in internal if e is not rung]
    sides = []
    for first in [e for e in rest if rung.v1 in (e.v1, e.v2)]:
        vertex, edge, length, on_path = rung.v1, first, 0, 0
        while vertex != rung.v2:
            vertex = edge.v2 if edge.v1 == vertex else edge.v1
            length += 1
            on_path += vertex in legs
            if vertex != rung.v2:
                edge = next(e for e in rest if vertex in (e.v1, e.v2) and e is not edge)
        sides.append((length, on_path))
    assert sorted(sides) == [(3, 2), (4, 3)]


def test_soft_box_polynomial_is_the_family_g() -> None:
    # The polynomial of the data file is Lee's G = U + F of the four soft propagators with
    # the constraints u_i.q = 0 as zero entries of the products. The linear propagators have
    # no quadratic part, which family.py accepts.
    family = bank.load("GW1-soft-box-2pm")
    for point in family.points:
        q, y = (sp.Rational(point.values[k].numerator, point.values[k].denominator) for k in "Qy")
        built = soft_box_family(-q, y)
        assert built.complete
        polynomials = built.polynomials()
        g, variables = family.polynomial_at(point.name)
        renamed = polynomials.g.subs(dict(zip(polynomials.variables, variables, strict=True))).subs(
            built.integral.graph.energy_scale, 1
        )
        assert sp.expand(renamed - g) == 0
        assert polynomials.u == polynomials.variables[2] + polynomials.variables[3]
