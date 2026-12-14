"""Tests for the structure import records: validation, identity, registration, stores and bulk ingest."""

from dataclasses import replace
from fractions import Fraction as F
from typing import Any, cast

import pytest
from httk.core import FileRecord, ImportEntry, ImportRecord, ImportReport
from httk.core.register import entry_record_info, known_entry_records, resolve_entry_record
from httk.core.storage import content_id, project_storage_record

from httk.atomistic import (
    ASUStructure,
    ASUStructureImportRecord,
    ASUStructureRecord,
    CIFStructure,
    CIFStructureImportRecord,
    CIFStructureRecord,
    FundamentalDomainStructure,
    FundamentalDomainStructureRecord,
    Species,
    StructureEntry,
    UnitcellStructure,
    UnitcellStructureImportRecord,
    UnitcellStructureRecord,
    WyckoffSite,
)
from httk.atomistic.io.cif.cif_items import CIFDataItem

NA, CL = Species("Na", ("Na",), (1,)), Species("Cl", ("Cl",), (1,))
REPORTS = (
    ImportReport("warning", "Dropped an auxiliary loop.", "cif", "httk.atomistic.io.cif"),
    ImportReport("info", "Inferred symbols from labels."),
)
FILE = FileRecord("https://example.org/1000000.cif", "1000000.cif", sha256="0" * 64)
RECORDS: dict[type, tuple[type, ...]] = {
    StructureEntry: (ASUStructureRecord, FundamentalDomainStructureRecord, UnitcellStructureRecord, CIFStructureRecord),
    ImportEntry: (ImportRecord, ASUStructureImportRecord, UnitcellStructureImportRecord, CIFStructureImportRecord),
}


def _asu_structure(a: object = F(564, 100), kind: type[Any] = ASUStructure) -> Any:
    return kind(
        [[a, 0, 0], [0, a, 0], [0, 0, a]], 225, [WyckoffSite("a", (), "Na"), WyckoffSite("b", (), "Cl")], [NA, CL]
    )


def _asu(a: object = F(564, 100)) -> ASUStructureRecord:
    return ASUStructureRecord.from_structure(_asu_structure(a))


def _unitcell() -> UnitcellStructureRecord:
    return UnitcellStructureRecord.from_structure(
        UnitcellStructure([[4, 0, 0], [0, 4, 0], [0, 0, 4]], [[0, 0, 0]], (NA,), ("Na",))
    )


def _cif() -> CIFStructureRecord:
    block = CIFStructure("a", (CIFDataItem("_a", "x"),))
    return CIFStructureRecord(**project_storage_record(CIFStructureRecord, block))  # type: ignore[arg-type]


def _imported(source_uri: str = "cif/1/00/00/1000000.cif", **changes: Any) -> ASUStructureImportRecord:
    record = ASUStructureImportRecord(
        source_uri,
        "build-cod 1.0",
        "imported",
        source_item="1000000",
        source_file=FILE,
        reports=REPORTS,
        repaired=True,
        structure=_asu(),
    )
    return replace(record, **changes)


def _failed() -> ASUStructureImportRecord:
    return ASUStructureImportRecord("cif/1/00/00/1000001.cif", "build-cod 1.0", "failed", error="ValueError: no cell")


# ---------------------------------------------------------------------------------------------
# validation and identity
# ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("cls", "structure"),
    [
        (ASUStructureImportRecord, _asu),
        (UnitcellStructureImportRecord, _unitcell),
        (CIFStructureImportRecord, _cif),
    ],
)
def test_structure_is_required_exactly_when_imported(cls: type[Any], structure: Any) -> None:
    record = cls("x", "i", "imported", structure=structure())
    assert (record.type, record.status) == ("imports", "imported")
    assert cls("x", "i", "excluded", error="duplicate").structure is None
    with pytest.raises(ValueError, match="'structure' must be set exactly when status is 'imported'"):
        cls("x", "i", "imported")
    with pytest.raises(ValueError, match="'structure' must be set exactly when status is 'imported'"):
        cls("x", "i", "failed", error="boom", structure=structure())
    with pytest.raises(TypeError, match="'structure' must be a"):
        cls("x", "i", "imported", structure=object())


def test_wrong_structure_types_and_base_validation() -> None:
    with pytest.raises(TypeError, match="must be a ASUStructureRecord or None, got UnitcellStructureRecord"):
        ASUStructureImportRecord("x", "i", "imported", structure=cast(Any, _unitcell()))
    with pytest.raises(TypeError, match="must be a UnitcellStructureRecord or None, got ASUStructure"):
        UnitcellStructureImportRecord(
            "x", "i", "imported", structure=cast(Any, ASUStructure([[1, 0, 0], [0, 1, 0], [0, 0, 1]], 1, [], []))
        )
    with pytest.raises(TypeError, match="'error' must be a str"):
        ASUStructureImportRecord("x", "i", "failed")
    with pytest.raises(ValueError, match="'error' must be None"):
        ASUStructureImportRecord("x", "i", "imported", error="boom", structure=_asu())
    with pytest.raises(ValueError, match="status"):
        ASUStructureImportRecord("x", "i", "done", structure=_asu())
    with pytest.raises(ValueError, match="repaired"):
        ASUStructureImportRecord("x", "i", "failed", error="boom", repaired=True)


def test_golden_content_ids() -> None:
    assert content_id(_imported()) == "b0ae4a5c721a242e3fe5e8f7810cf361bcd7ef5d5ce96f354a614db162a0ad03"
    assert content_id(_failed()) == "4604afaed70ae30ebb355c368a1f2de59f99ebebab8f7f1dea1e1df368d9d8d3"
    base = ImportRecord("cif/1/00/00/1000001.cif", "build-cod 1.0", "failed", error="ValueError: no cell")
    assert content_id(base) != content_id(_failed())
    assert content_id(_imported(structure=_asu(F(565, 100)))) != content_id(_imported())
    assert content_id(_imported(reports=REPORTS[:1])) != content_id(_imported())


def test_from_structure_follows_the_storage_opt_in() -> None:
    assert type(FundamentalDomainStructureRecord.from_structure(_asu_structure())) is ASUStructureRecord
    with pytest.raises(TypeError, match="ASUStructureRecord does not record a FundamentalDomainStructure"):
        ASUStructureRecord.from_structure(_asu_structure(kind=FundamentalDomainStructure))
    unitcell = UnitcellStructure([[4, 0, 0], [0, 4, 0], [0, 0, 4]], [[0, 0, 0]], (NA,), ("Na",))
    with pytest.raises(TypeError, match="ASUStructureRecord does not record a UnitcellStructure"):
        ASUStructureRecord.from_structure(cast(Any, unitcell))
    with pytest.raises(TypeError, match="FundamentalDomainStructureRecord does not record a str"):
        FundamentalDomainStructureRecord.from_structure(cast(Any, "Na"))
    with pytest.raises(TypeError, match="does not record a ASUStructureRecord"):
        ASUStructureRecord.from_structure(cast(Any, _asu()))


# ---------------------------------------------------------------------------------------------
# registration
# ---------------------------------------------------------------------------------------------
def test_registration() -> None:
    expected = {
        "atomistic-asu-structure-import": ASUStructureImportRecord,
        "atomistic-unitcell-structure-import": UnitcellStructureImportRecord,
        "atomistic-cif-structure-import": CIFStructureImportRecord,
    }
    assert set(expected) | {"core-import"} <= set(known_entry_records(family="imports"))
    for name, cls in expected.items():
        assert resolve_entry_record(name) is cls
        assert entry_record_info(name)[1] == "imports"
