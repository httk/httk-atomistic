"""Tests for the all-float NumericUnitcellStructureRecord family and its store round trip."""

import math
from dataclasses import replace
from fractions import Fraction
from typing import Any

import pytest

numpy = pytest.importorskip("numpy")

from httk.core.storage import content_id

from httk.atomistic import (
    NumericSiteMoments,
    NumericUnitcellStructure,
    NumericUnitcellStructureRecord,
    NumericUnitcellStructureView,
    Species,
    StructureEntryProvider,
    UnitcellStructure,
    UnitcellStructureView,
)
from httk.atomistic.storage.records import (
    NumericCellRecord,
    NumericCompositionAmountRecord,
    NumericSitesRecord,
    NumericSpeciesConstituentRecord,
    numeric_structure_from_record,
)


def _nacl() -> NumericUnitcellStructure:
    return NumericUnitcellStructure(
        [[0.0, 2.8, 2.8], [2.8, 0.0, 2.8], [2.8, 2.8, 0.0]],
        [[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]],
        species_at_sites=[Species("Na", ("Na",), (1,), mass=(22.99,)), Species("Cl", ("Cl",), (1,))],
        charge=-1.5,
        chemical_formula_hill="ClNa",
        optimization_type="local",
    )


def _disordered() -> NumericUnitcellStructure:
    exact = UnitcellStructure(
        [[4, 0, 0], [0, 4, 0], [0, 0, 4]],
        [[0, 0, 0], [Fraction(1, 2), Fraction(1, 2), Fraction(1, 2)]],
        species=[
            Species(
                "A",
                ("Fe", "Ni"),
                (Fraction(1, 3), Fraction(2, 3)),
                charges=(Fraction(1, 3), None),
                spins=(Fraction(1, 2), None),
                labels=("x", None),
                concentration_precision=(Fraction(1, 100), None),
            ),
            Species("O", ("O",), (1,)),
        ],
        species_at_sites=["A", "O"],
        charge=Fraction(1, 3),
    )
    return NumericUnitcellStructure(exact)


def _magnetic(moments: Any, precision: float | None = None) -> NumericUnitcellStructure:
    return NumericUnitcellStructure(
        [[2.87, 0.0, 0.0], [0.0, 2.87, 0.0], [0.0, 0.0, 2.87]],
        [[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]],
        species_at_sites=["Fe", "Fe"],
        site_moments=NumericSiteMoments(moments, precision=precision),
    )


def _cartesian() -> NumericUnitcellStructure:
    return _magnetic([[0.0, 0.0, 2.2], [0.1, -0.0, -2.2]], precision=0.05)


def _collinear() -> NumericUnitcellStructure:
    return _magnetic([2.2, -2.2])


@pytest.mark.parametrize("make", (_nacl, _disordered, _cartesian, _collinear))
def test_record_round_trips_value_and_content_id(make: Any) -> None:
    value = make()
    record = NumericUnitcellStructureRecord.from_structure(value)
    assert numeric_structure_from_record(record) == value
    assert content_id(record) == content_id(value) == value.id
    NumericUnitcellStructureRecord.__httk_validate__(record)
    viewed = UnitcellStructureView(record)
    assert viewed.unwrap() is record
    assert viewed.species == value.species
    assert NumericUnitcellStructure(viewed) == value


def test_record_stores_moments_in_the_field_of_their_kind() -> None:
    cartesian = NumericUnitcellStructureRecord.from_structure(_cartesian())
    assert cartesian.cartesian_site_moments == ((0.0, 0.0, 2.2), (0.1, 0.0, -2.2))
    assert cartesian.collinear_site_moments is None
    assert cartesian.site_moments_precision == 0.05
    collinear = NumericUnitcellStructureRecord.from_structure(_collinear())
    assert collinear.collinear_site_moments == (2.2, -2.2)
    assert collinear.cartesian_site_moments is None
    assert collinear.site_moments_precision is None
    plain = NumericUnitcellStructureRecord.from_structure(_magnetic([0.0, 0.0]))
    assert len({content_id(record) for record in (cartesian, collinear, plain)}) == 3
    unstated = replace(plain, collinear_site_moments=None)
    assert content_id(unstated) != content_id(plain)
    assert numeric_structure_from_record(unstated).site_moments is None


def test_record_moment_validation() -> None:
    record = NumericUnitcellStructureRecord.from_structure(_collinear())
    folded = replace(record, collinear_site_moments=numpy.array([-0.0, 1.0]))
    assert folded.collinear_site_moments == (0.0, 1.0)
    assert math.copysign(1.0, folded.collinear_site_moments[0]) == 1.0
    with pytest.raises(ValueError, match="at most one"):
        replace(record, cartesian_site_moments=((0, 0, 1), (0, 0, -1)))
    with pytest.raises(ValueError, match="one entry per site"):
        replace(record, collinear_site_moments=(1.0,))
    with pytest.raises(ValueError, match="one entry per site"):
        replace(record, collinear_site_moments=None, cartesian_site_moments=((0, 0, 1),))
    with pytest.raises(ValueError, match="requires site moments"):
        replace(record, collinear_site_moments=None, site_moments_precision=0.1)
    with pytest.raises(ValueError, match="3"):
        replace(record, collinear_site_moments=None, cartesian_site_moments=((0, 1), (0, 1)))
    with pytest.raises(ValueError, match="strictly positive"):
        replace(record, site_moments_precision=0.0)
    empty = NumericUnitcellStructureRecord.from_structure(
        NumericUnitcellStructure([[1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0]], [], species_at_sites=[])
    )
    for field_name in ("collinear_site_moments", "cartesian_site_moments"):
        with pytest.raises(ValueError, match="without sites must be None"):
            replace(empty, **{field_name: ()})
    for bad in (math.nan, math.inf):
        with pytest.raises(ValueError):
            replace(record, collinear_site_moments=(bad, 1.0))
        with pytest.raises(ValueError):
            replace(record, collinear_site_moments=None, cartesian_site_moments=((0, 0, bad), (0, 0, 1)))


def test_numeric_and_exact_copies_are_different_content() -> None:
    value = _nacl()
    assert value.id != UnitcellStructureView(value).unview().id


def test_post_init_normalises_numpy_and_negative_zero_and_rejects_non_finite() -> None:
    cell = NumericCellRecord(numpy.array([[4.0, -0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]]), None, (1, 1, 1))
    assert cell.basis == ((4.0, 0.0, 0.0), (0.0, 4.0, 0.0), (0.0, 0.0, 4.0))
    assert math.copysign(1.0, cell.basis[0][1]) == 1.0
    assert all(type(x) is float for row in cell.basis for x in row)
    assert cell.periodicity == (True, True, True)
    sites = NumericSitesRecord(numpy.zeros((2, 3)) * -1.0, numpy.float64(1e-3))
    assert sites.reduced_coords == ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
    assert type(sites.precision) is float
    assert str(NumericSpeciesConstituentRecord("Fe", 1.0, charge=-0.0).charge) == "0.0"
    assert NumericSitesRecord((), None).reduced_coords == ()
    for bad in (math.nan, math.inf):
        with pytest.raises(ValueError):
            NumericCellRecord([[bad, 0, 0], [0, 1, 0], [0, 0, 1]], None, None)
        with pytest.raises(ValueError):
            NumericSpeciesConstituentRecord("Fe", bad)
        with pytest.raises(ValueError):
            NumericCompositionAmountRecord("Fe", 1.0, bad)
        with pytest.raises(ValueError):
            replace(NumericUnitcellStructureRecord.from_structure(_nacl()), charge=bad)


def test_validation_rejects_contradicting_composition() -> None:
    record = NumericUnitcellStructureRecord.from_structure(_nacl())
    wrong = replace(
        record,
        normalized_composition=NumericUnitcellStructureRecord.from_structure(_disordered()).normalized_composition,
    )
    with pytest.raises(ValueError, match="contradicts"):
        NumericUnitcellStructureRecord.__httk_validate__(wrong)


def test_provider_serves_numeric_values_and_records() -> None:
    value = _disordered()
    provider = StructureEntryProvider({"v": value, "r": NumericUnitcellStructureRecord.from_structure(value)})
    served = {entry["__id"]: entry for entry in provider.records("structures")}
    for entry in served.values():
        assert entry["nsites"] == 2
        assert entry["elements"] == ["Fe", "Ni", "O"]
    assert served["v"]["lattice_vectors"] == served["r"]["lattice_vectors"]


def test_numeric_view_is_not_storable() -> None:
    with pytest.raises(TypeError, match="NumericUnitcellStructureView is not storable"):
        content_id(NumericUnitcellStructureView(_nacl()))


def _exact_columns(database: Any) -> list[str]:
    import sqlalchemy

    inspector = sqlalchemy.inspect(database.engine)
    return [
        f"{table}.{column['name']}"
        for table in inspector.get_table_names()
        for column in inspector.get_columns(table)
        if column["name"].endswith("_exact")
    ]


def _rocksalt() -> UnitcellStructure:
    half = Fraction(1, 2)
    na = [[0, 0, 0], [0, half, half], [half, 0, half], [half, half, 0]]
    cl = [[half, half, half], [half, 0, 0], [0, half, 0], [0, 0, half]]
    return UnitcellStructure([[5.6, 0, 0], [0, 5.6, 0], [0, 0, 5.6]], na + cl, species_at_sites=["Na"] * 4 + ["Cl"] * 4)
