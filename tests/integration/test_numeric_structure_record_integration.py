"""Tests from ``test_numeric_structure_record.py`` that need *httk-store*."""

from pathlib import Path
from typing import Any

import httk.store  # noqa: F401  (a missing sibling fails collection)
import pytest
from httk.core.storage import content_id
from test_numeric_structure_record import _cartesian, _collinear, _disordered, _exact_columns, _nacl, _rocksalt

from httk.atomistic import (
    CartesianSiteMoments,
    NumericUnitcellStructure,
    NumericUnitcellStructureRecord,
    StructureEntry,
    UnitcellStructure,
    UnitcellStructureRecord,
    UnitcellStructureView,
)
from httk.atomistic.storage.records import (
    numeric_structure_from_record,
)


def _store(database: Any, records: Any) -> Any:
    from httk.store import EntryIdScheme, SqlStore

    return SqlStore(database, entry_ids=EntryIdScheme("httk.test", "1"), entry_records={StructureEntry: records})


def _backend(dialect: str, path: Path | None = None) -> Any:
    pytest.importorskip("sqlalchemy")
    if dialect == "duckdb":
        pytest.importorskip("duckdb_engine")
    from httk.store import Backend

    return Backend.duckdb(path) if dialect == "duckdb" else Backend.sqlite(path)


@pytest.mark.parametrize("dialect", ("sqlite", "duckdb"))
def test_store_round_trip_has_no_exact_columns(dialect: str) -> None:
    with _backend(dialect) as database:
        store = _store(database, NumericUnitcellStructureRecord)
        for value in (_nacl(), _disordered(), _cartesian(), _collinear()):
            sid = store.save(value)
            assert store.save(value) == sid
            fetched = store.fetch(NumericUnitcellStructureRecord, sid)
            assert numeric_structure_from_record(fetched) == value
            assert content_id(fetched) == content_id(value)
            assert NumericUnitcellStructure(UnitcellStructureView(fetched)) == value
            assert UnitcellStructureView(fetched).species == value.species
        assert _exact_columns(database) == []


def test_duckdb_file_store_keeps_content_id_across_reopen(tmp_path: Path) -> None:
    path = tmp_path / "numeric.duckdb"
    values = (_disordered(), _cartesian())
    database = _backend("duckdb", path)
    sids = [_store(database, NumericUnitcellStructureRecord).save(value) for value in values]
    database.dispose()
    with _backend("duckdb", path) as reopened:
        for sid, value in zip(sids, values, strict=True):
            fetched = _store(reopened, NumericUnitcellStructureRecord).fetch(NumericUnitcellStructureRecord, sid)
            assert content_id(fetched) == content_id(value)
            assert numeric_structure_from_record(fetched) == value
            assert numeric_structure_from_record(fetched).site_moments == value.site_moments


@pytest.mark.parametrize("dialect", ("sqlite", "duckdb"))
def test_magnetism_feature_selects_exactly_the_numeric_rows_with_moments(dialect: str) -> None:
    from httk.store.backend.sql import stored_property_sql_plan

    exact = UnitcellStructure(
        [[4, 0, 0], [0, 4, 0], [0, 0, 4]],
        [[0, 0, 0]],
        species_at_sites=["Fe"],
        site_moments=CartesianSiteMoments([[0, 0, 1]]),
    )
    with _backend(dialect) as database:
        store = _store(database, (UnitcellStructureRecord, NumericUnitcellStructureRecord))
        for value in (exact, _nacl(), _disordered(), _cartesian(), _collinear()):
            store.save(value)
        plan = stored_property_sql_plan(store, StructureEntry)

        def counts(filter_string: str) -> list[int]:
            return [searcher.count() for searcher in plan.filter_searchers(filter_string)]

        assert counts('structure_features HAS "_httk_magnetism"') == [1, 2]
        assert counts('NOT structure_features HAS "_httk_magnetism"') == [0, 2]
        assert counts('structure_features HAS ONLY "_httk_magnetism"') == [1, 2]
        assert counts("structure_features LENGTH 0") == [0, 1]
        assert counts('structure_features HAS "assemblies"') == [0, 0]
        served = {row["nsites"]: row for row in plan.records() if row["_httk_site_moments"] is not None}
        assert served[2]["_httk_site_moments"] == [[0.0, 0.0, 2.2], [0.1, 0.0, -2.2]]
        moments_by_features = sorted(
            (row["structure_features"], row["_httk_site_moments"] is None) for row in plan.records()
        )
        assert moments_by_features == [
            ([], True),
            (["_httk_magnetism"], False),
            (["_httk_magnetism"], False),
            (["_httk_magnetism"], True),
            (["disorder"], True),
        ]


def test_mixed_store_dispatches_to_the_right_record() -> None:
    exact = UnitcellStructure([[4, 0, 0], [0, 4, 0], [0, 0, 4]], [[0, 0, 0]], species_at_sites=["Fe"])
    numeric = NumericUnitcellStructure(exact)
    with _backend("sqlite") as database:
        store = _store(database, (UnitcellStructureRecord, NumericUnitcellStructureRecord))
        store.save(exact)
        store.save(numeric)
        assert isinstance(store.fetch_entry(StructureEntry, content_id(exact)), UnitcellStructureRecord)
        assert isinstance(store.fetch_entry(StructureEntry, numeric.id), NumericUnitcellStructureRecord)


@pytest.fixture(params=("sqlite", "duckdb"))
def mixed_plan(request: pytest.FixtureRequest) -> Any:
    from httk.store.backend.sql import stored_property_sql_plan

    with _backend(request.param) as database:
        store = _store(database, (UnitcellStructureRecord, NumericUnitcellStructureRecord))
        store.save(_rocksalt())
        store.save(NumericUnitcellStructure(_rocksalt()))
        store.save(_disordered())
        yield stored_property_sql_plan(store, StructureEntry)


@pytest.mark.parametrize(
    ("filter_string", "expected"),
    (
        ('elements HAS "Na"', [1, 1]),
        ('elements HAS "Fe"', [0, 1]),
        ("nelements=2", [1, 1]),
        ("nelements=3", [0, 1]),
        ('chemical_formula_reduced="ClNa"', [1, 1]),
        ('chemical_formula_anonymous="AB"', [1, 1]),
        ("nsites=8", [1, 1]),
        ("nsites=2", [0, 1]),
        ("elements_ratios HAS 0.5", [1, 2]),
        ("elements_ratios HAS 0.3333333333333333", [0, 1]),
        ('elements:elements_ratios HAS "O":0.5', [0, 1]),
        ('structure_features HAS "disorder"', [0, 1]),
        ("structure_features LENGTH 0", [1, 1]),
        ("species.concentration HAS 0.3333333333333333", [0, 1]),
        ('species.chemical_symbols:species.concentration HAS "Ni":0.6666666666666666', [0, 1]),
        ("_httk_charge=0.3333333333333333", [0, 1]),
        ("_httk_charge IS UNKNOWN", [1, 1]),
        ("space_group_it_number IS UNKNOWN", [1, 2]),
        ("space_group_it_number=225", [0, 0]),
        ("NOT space_group_it_number=225", [0, 0]),
        ("nperiodic_dimensions=3", [1, 2]),
        ('site_coordinate_span="unit_cell"', [1, 2]),
    ),
)
def test_mixed_store_filters_select_both_kinds(mixed_plan: Any, filter_string: str, expected: list[int]) -> None:
    assert [searcher.count() for searcher in mixed_plan.filter_searchers(filter_string)] == expected


def test_mixed_store_serves_numeric_rows(mixed_plan: Any) -> None:
    rows = sorted(mixed_plan.records(), key=lambda row: (row["nsites"], row["structure_features"]))
    assert [(row["nsites"], row["_httk_natoms"], row["_httk_nformula_units"]) for row in rows] == [
        (2, None, None),
        (8, 8, 4),
        (8, 8, 4),
    ]
    disordered, *nacl = rows
    assert disordered["chemical_formula_reduced"] != "FeNi2O3"  # the documented float-amount ceiling
    assert disordered["elements_ratios"] == [1 / 6, 1 / 3, 0.5]
    assert disordered["space_group_it_number"] is None and disordered["assemblies"] is None
    assert nacl[0]["cartesian_site_positions"] == nacl[1]["cartesian_site_positions"]
    assert (
        nacl[0]["lattice_vectors"] == nacl[1]["lattice_vectors"] == [[5.6, 0.0, 0.0], [0.0, 5.6, 0.0], [0.0, 0.0, 5.6]]
    )
