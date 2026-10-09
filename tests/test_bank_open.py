"""
Open and disputed data of the benchmark bank (T7).

Such data is run and reported; a mismatch with the published numbers never fails a test, a
crash or a malformed result does. The report goes to FEYNKIT_BANK_REPORT_DIR when that is
set, else to a temporary directory.
"""

from __future__ import annotations

import pytest

from feynkit import bank
from tests.bank_support import (
    adapt,
    count_at,
    graph_data,
    newton_volume,
    report_dir,
    requires_singular,
    tadpole_products,
    write_report,
)

pytestmark = requires_singular


@pytest.fixture(scope="module")
def reports(tmp_path_factory: pytest.TempPathFactory):  # noqa: ANN201
    return report_dir(tmp_path_factory)


@pytest.mark.bank_open
@pytest.mark.parametrize(
    ("family_id", "datum_id"),
    graph_data(("master_count",), ("open", "disputed")),
    ids=lambda x: x,
)
def test_open_and_disputed_counts_are_reported(
    family_id: str, datum_id: str, reports  # noqa: ANN001
) -> None:
    # Whatever the numbers are, they are written down; only a crash fails.
    family = bank.load(family_id)
    datum = family.datum(datum_id)
    rows = []
    for point in family.points:
        computed = count_at(family, point.name)
        tadpoles = tadpole_products(family, point.name)
        rows.append(
            {
                "point": point.name,
                "euler_characteristic": computed,
                "tadpole_products": tadpoles,
                "top_sector": computed - tadpoles,
                "newton_volume": newton_volume(family, point.name),
            }
        )
    path = write_report(
        reports,
        f"{family_id}.{datum_id}",
        {"published": list(datum.numbers), "status": datum.status, "rows": rows},
    )
    assert path.is_file()
    assert all(isinstance(v, (int, str)) for row in rows for v in row.values())
    for row in rows:
        assert row["top_sector"] >= 0, row
        assert row["euler_characteristic"] <= row["newton_volume"], row
    assert any(row["point"] == datum.point for row in rows)


@pytest.mark.slow
@pytest.mark.bank_open
def test_sector_350_counts_are_reported(reports) -> None:  # noqa: ANN001
    # Sector 350 of the four-loop g-2 family has a non-isolated critical locus of G. Feynkit's
    # count of the complement, converted to the top sector by inclusion and exclusion over the
    # subsectors, is written beside the published numbers. Nothing is asserted about how
    # the two compare, only that the computation finishes and gives a sane result.
    family = bank.load("CO10-g2-fourloop-sector350")
    computed = count_at(family, "sector-350")
    volume = newton_volume(family, "sector-350")
    rows = {}
    for datum in family.data_of("master_count"):
        value, relation = adapt(family, datum, computed)
        (published,) = datum.numbers
        rows[datum.id] = {
            "top_sector": value,
            "relation": relation,
            "published": published,
            "source": datum.source,
            "location": datum.location,
        }
    path = write_report(
        reports,
        "CO10-g2-fourloop-sector350.counts",
        {"euler_characteristic": computed, "newton_volume": volume, "data": rows},
    )
    assert path.is_file()
    assert rows
    assert all(
        isinstance(row["top_sector"], int) and row["top_sector"] >= 0 for row in rows.values()
    )
    assert 0 <= computed <= volume


@pytest.mark.bank_open
def test_soft_box_counts_are_reported(reports) -> None:  # noqa: ANN001
    # Exploratory: |chi| of the soft box polynomial against the published 3 of the soft family
    # and the published 10 of the full box. Nothing is asserted about the numbers, only that
    # the count is a sane one. Which convention each published number uses is not settled.
    family = bank.load("GW1-soft-box-2pm")
    rows = []
    for point in family.points:
        rows.append(
            {
                "point": point.name,
                "euler_characteristic": count_at(family, point.name),
                "newton_volume": newton_volume(family, point.name),
            }
        )
    published = {d.id: list(d.numbers) for d in family.data_of("master_count")}
    path = write_report(reports, "GW1-soft-box-2pm", {"published": published, "rows": rows})
    assert path.is_file()
    for row in rows:
        assert 0 <= row["euler_characteristic"] <= row["newton_volume"], row
