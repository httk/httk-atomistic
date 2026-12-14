"""Storage of bond networks: unit-cell network records, bond sources, identity and store upgrades.

A unit-cell network is a referenced ``UnitcellBondNetworkRecord`` child; a fundamental domain keeps
its flat ``bonds``/``shapes`` fields. The sources are ``IdentitySkip`` references on the structure
record, so they never enter a content id and equal networks share one child row.
"""

import logging
from dataclasses import replace
from fractions import Fraction as F
from typing import Any

import pytest
from conftest import TESTS_DIR
from httk.core import FracVector
from httk.core.storage import content_id

from httk.atomistic import (
    ASUStructure,
    BondNetwork,
    BondSource,
    FundamentalDomainStructure,
    Species,
    UnitcellStructure,
    UnitcellStructureView,
    WyckoffSite,
    distance_bonds,
)
from httk.atomistic.entries.structures import StructureEntry
from httk.atomistic.models.structure.record import RecordStructure
from httk.atomistic.storage.records import (
    ASUStructureRecord,
    BondSourceRecord,
    FundamentalDomainStructureRecord,
    UnitcellBondNetworkRecord,
    UnitcellStructureRecord,
    _domain_structure_record_from_value,
    _structure_from_record,
    _unitcell_record_from_structure,
    validate_structure_record,
)

FIXTURES = TESTS_DIR / "fixtures"
NA, CL = Species("Na", ("Na",), (1,)), Species("Cl", ("Cl",), (1,))
SOURCE = BondSource("hand-assigned", "test", "1")
SHAPES_SOURCE = BondSource(software="shapes")
RECORDS = {StructureEntry: (UnitcellStructureRecord, FundamentalDomainStructureRecord, ASUStructureRecord)}


def _rocksalt(a: object = F(564, 100)) -> ASUStructure:
    plain = ASUStructure(
        [[a, 0, 0], [0, a, 0], [0, 0, a]], 225, [WyckoffSite("a", (), "Na"), WyckoffSite("b", (), "Cl")], [NA, CL]
    )
    return distance_bonds(plain)


def _with(structure: Any, shapes: Any = None, source: Any = None, shapes_source: Any = None) -> Any:
    assert structure.bonds is not None
    return structure._with_bonds(BondNetwork(structure.bonds.pairs, shapes, source, shapes_source))


def _domain(kind: type[Any], network: bool = True) -> Any:
    asu = _rocksalt()
    return kind(asu.cell, asu.spacegroup, asu.wyckoff_sites, asu.species, bonds=asu.bonds if network else None)


def _cell(network: bool = True) -> UnitcellStructure:
    cell = UnitcellStructureView(_rocksalt()).unview()
    return cell if network else cell._with_bonds(None)


def _sources(network: BondNetwork | None) -> tuple[object, object]:
    return (None, None) if network is None else (network.source, network.shapes_source)


def _variants(structure: Any) -> list[Any]:
    """No network, an empty one (unit cell), and the network with each shape state and sources."""
    nsites = len(structure.wyckoff_sites) if isinstance(structure, FundamentalDomainStructure) else structure.nsites
    partial = ("OC6",) + (None,) * (nsites - 1)
    values = [
        structure._with_bonds(None),
        _with(structure),
        _with(structure, partial, SOURCE),
        _with(structure, ("OC6",) * nsites, SOURCE, SHAPES_SOURCE),
    ]
    if not isinstance(structure, FundamentalDomainStructure):
        values.append(structure._with_bonds(BondNetwork((), source=SOURCE)))
    return values


ALL = {
    "unit cell": lambda: _cell(),
    "fundamental domain": lambda: _domain(FundamentalDomainStructure),
    "asymmetric unit": lambda: _domain(ASUStructure),
}


def _record(structure: Any) -> Any:
    if isinstance(structure, FundamentalDomainStructure):
        return _domain_structure_record_from_value(structure)
    return _unitcell_record_from_structure(structure)


# ---------------------------------------------------------------------------------------------
# records
# ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize("name", ALL)
def test_records_round_trip_networks_shapes_and_sources(name: str) -> None:
    for value in _variants(ALL[name]()):
        record = _record(value)
        type(record).__httk_validate__(record)
        back = _structure_from_record(record)
        assert back == value and _sources(back.bonds) == _sources(value.bonds)
        assert content_id(record) == content_id(value)
        assert RecordStructure(record).bonds == UnitcellStructureView(value).bonds


def test_a_unit_cell_record_stores_its_network_compactly() -> None:
    cell = _with(_cell(), None, SOURCE)
    record = _unitcell_record_from_structure(cell)
    assert isinstance(record.bonds, UnitcellBondNetworkRecord)
    assert record.bonds.pairs.to_fractions() == [
        [bond.site, bond.partner, *bond.operation.vector.to_fractions()] for bond in cell.bonds.pairs
    ]
    assert record.bonds_source == BondSourceRecord("hand-assigned", "test", "1") and record.shapes_source is None
    empty = _unitcell_record_from_structure(cell._with_bonds(BondNetwork(())))
    assert empty.bonds == UnitcellBondNetworkRecord(FracVector(())) and empty.bonds_source is None


def test_a_unit_cell_record_with_an_invalid_stored_shape_serves_null(caplog: pytest.LogCaptureFixture) -> None:
    from httk.atomistic.storage.stored_properties import _response_value

    nsites = _cell().nsites
    record = replace(_unitcell_record_from_structure(_with(_cell(), ("OC6",) * nsites, SOURCE)), id="x")
    assert _response_value(record, "_httk_bonds", "unitcell")["shapes"] == {
        "sites": list(range(nsites)),
        "symbols": ["OC6"] * nsites,
    }
    # a symbol outside the vocabulary, or one for the wrong bond count
    for shape, message in (("I6", "'I6' is no longer a shape symbol; write 'I'"), ("T4", "is for 4 bonds")):
        stale = replace(record, bonds=replace(record.bonds, shapes=(shape,) + ("OC6",) * (nsites - 1)))
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger="httk.atomistic.storage.stored_properties"):
            assert _response_value(stale, "_httk_bonds", "unitcell") is None
        assert "the bond network of entry x is served as null: shapes[0]: " in caplog.text and message in caplog.text


@pytest.mark.parametrize("kind", [FundamentalDomainStructure, ASUStructure])
def test_a_domain_record_with_an_invalid_stored_shape_serves_null(
    kind: type[Any], caplog: pytest.LogCaptureFixture
) -> None:
    from httk.atomistic.storage.stored_properties import _response_value

    record = replace(_domain_structure_record_from_value(_with(_domain(kind), ("OC6", "OC6"), SOURCE)), id="x")
    assert _response_value(record, "_httk_bonds", "domain")["shapes"] == {"sites": [0, 1], "symbols": ["OC6"] * 2}
    stale = replace(record, shapes=("I6", "OC6"))
    with caplog.at_level(logging.WARNING, logger="httk.atomistic.storage.stored_properties"):
        assert _response_value(stale, "_httk_bonds", "domain") is None
    assert (
        "the bond network of entry x is served as null: " in caplog.text
        and "'I6' is no longer a shape symbol" in caplog.text
    )


def test_shape_states_are_stored_as_in_the_domain_fields() -> None:
    cell = _cell()
    nsites = cell.nsites
    stored = [
        _unitcell_record_from_structure(_with(cell, shapes)).bonds.shapes
        for shapes in (None, ("OC6",) + (None,) * (nsites - 1), ("OC6",) * nsites)
    ]
    assert stored == [None, ("OC6",) + ("",) * (nsites - 1), ("OC6",) * nsites]


def test_content_identity_ignores_sources_and_follows_pairs_and_shapes() -> None:
    for make in ALL.values():
        plain = make()._with_bonds(None)
        values = _variants(make())
        assert content_id(values[0]) == content_id(plain)
        assert content_id(_with(values[1], None, SOURCE)) == content_id(values[1]) != content_id(plain)
        assert content_id(_with(values[2], values[2].bonds.shapes, BondSource(software="other"))) == content_id(
            values[2]
        )
        assert len({content_id(value) for value in values}) == len(values)
    # without a network a unit cell keeps the id it had before networks were stored (httk-atomistic a2db444)
    cod = UnitcellStructureView(distance_bonds(_load_cod("1000008"))).unview()._with_bonds(None)
    assert content_id(cod) == "010ca29aa0f7a136a4b784be449518accb5a1d1f61d444d73bc6a2bc0deea5e4"


def test_a_shapes_source_equal_to_the_source_is_one_spelling() -> None:
    cell = _cell()
    shapes = ("OC6",) * cell.nsites
    network = BondNetwork(cell.bonds.pairs, shapes, SOURCE, BondSource("hand-assigned", "test", "1"))
    assert network.shapes_source is None and network == BondNetwork(cell.bonds.pairs, shapes, SOURCE)
    for value in (_with(cell, shapes, SOURCE, SOURCE), _with(_domain(ASUStructure), ("OC6", "OC6"), SOURCE, SOURCE)):
        assert value.bonds.shapes_source is None
        record = _record(value)
        assert record.shapes_source is None
        type(record).__httk_validate__(record)
        with pytest.raises(ValueError, match="shapes_source is not in its normal form"):
            type(record).__httk_validate__(replace(record, shapes_source=record.bonds_source))


def _load_cod(name: str) -> Any:
    import httk.core

    return httk.core.load(str(FIXTURES / "cod" / f"{name}.cif"))


def test_bad_records_are_rejected() -> None:
    cell = _with(_cell(), ("OC6",) * _cell().nsites, SOURCE, SHAPES_SOURCE)
    record = _unitcell_record_from_structure(cell)
    rows = record.bonds.pairs.to_fractions()
    i, j, *n = rows[0]
    reversed_first = [[j, i, *(-x for x in n)], *rows[1:]]
    with pytest.raises(ValueError, match="not the normalized bond network"):
        validate_structure_record(replace(record, bonds=replace(record.bonds, pairs=FracVector(reversed_first))))
    with pytest.raises(ValueError, match="not the normalized bond network"):
        validate_structure_record(replace(record, bonds=replace(record.bonds, pairs=FracVector(rows[::-1]))))
    with pytest.raises(ValueError, match="shapes are not in their normal form"):
        validate_structure_record(
            replace(record, shapes_source=None, bonds=replace(record.bonds, shapes=("",) * cell.nsites))
        )
    with pytest.raises(ValueError, match="integers"):
        UnitcellBondNetworkRecord(FracVector([[0, 1, F(1, 2), 0, 0]]))
    with pytest.raises(ValueError, match="non-negative"):
        UnitcellBondNetworkRecord(FracVector([[0, -1, 0, 0, 0]]))
    with pytest.raises(ValueError, match="five columns"):
        UnitcellBondNetworkRecord(FracVector([[0, 1, 0, 0]]))
    with pytest.raises(ValueError, match="shapes_source needs shapes"):
        replace(record, bonds=replace(record.bonds, shapes=None))
    with pytest.raises(ValueError, match="bonds_source needs bonds"):
        replace(record, bonds=None, shapes_source=None)
    with pytest.raises(ValueError, match="at least one field"):
        BondSourceRecord()
    with pytest.raises(ValueError, match="blank"):
        BondSourceRecord(software=" ")
    with pytest.raises(TypeError, match="BondSourceRecord"):
        replace(record, bonds_source="test")
    domain = _domain_structure_record_from_value(_with(_domain(ASUStructure), ("OC6", "OC6"), SOURCE, SHAPES_SOURCE))
    ASUStructureRecord.__httk_validate__(domain)
    with pytest.raises(ValueError, match="shapes_source needs shapes"):
        replace(domain, shapes=None)
    with pytest.raises(ValueError, match="bonds_source needs bonds"):
        replace(domain, bonds=None, shapes=None, shapes_source=None)
    with pytest.raises(ValueError, match="shapes are not in their normal form"):
        ASUStructureRecord.__httk_validate__(replace(domain, shapes=("", ""), shapes_source=None))


def _record_type(value: Any) -> type[Any]:
    if isinstance(value, ASUStructure):
        return ASUStructureRecord
    return (
        FundamentalDomainStructureRecord if isinstance(value, FundamentalDomainStructure) else UnitcellStructureRecord
    )
