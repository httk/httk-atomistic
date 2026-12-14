"""Tests from ``test_structure_record.py`` that need *httk-store*."""

from dataclasses import replace
from fractions import Fraction

import httk.store  # noqa: F401  (a missing sibling fails collection)
import pytest
from httk.core.storage import content_id, project_storage_record
from test_structure_record import (
    _common,
    _domain,
    _implicit_attached_asu,
    _mixed_precision_unitcell,
    _source_file,
    _unitcell,
    _unitcell_record,
)

from httk.atomistic import (
    ASUStructure,
    ASUStructureRecord,
    ASUStructureView,
    FundamentalDomainStructure,
    FundamentalDomainStructureRecord,
    SettingTransform,
    Species,
    StructureEntry,
    UnitcellStructure,
    UnitcellStructureRecord,
    UnitcellStructureView,
)
from httk.atomistic.models.moments import CartesianSiteMoments
from httk.atomistic.storage.records import (
    NormalizedCompositionAmountRecord,
    NormalizedCompositionRecord,
    SitesRecord,
    _domain_structure_from_record,
    _structure_from_record,
    validate_structure_record,
)


def test_sql_store_unitcell_rename_preserves_content_id() -> None:
    pytest.importorskip("sqlalchemy")
    from httk.store import Backend, EntryIdScheme, SqlStore

    source = _unitcell()
    with Backend.sqlite() as database:
        store = SqlStore(
            database, entry_ids=EntryIdScheme("httk.test", "1"), entry_records={StructureEntry: UnitcellStructureRecord}
        )
        store.save(source)

    assert content_id(source) == "036604c0ddde27f40d377ec3de902e10209e5e11cfc3f7b5db133fc1ae568a37"


def test_sql_store_round_trips_site_moments() -> None:
    pytest.importorskip("sqlalchemy")
    from httk.store import Backend, EntryIdScheme, SqlStore

    source = _unitcell(site_moments=CartesianSiteMoments([[1, 2, 3], [-1, 0, 1]], precision=Fraction(1, 100)))
    with Backend.sqlite() as database:
        store = SqlStore(
            database, entry_ids=EntryIdScheme("httk.test", "1"), entry_records={StructureEntry: UnitcellStructureRecord}
        )
        # Asserted after the in-memory database is disposed, so materialize now.
        fetched = store.fetch(UnitcellStructureRecord, store.save(source), eager=True)

    assert _structure_from_record(fetched).site_moments == source.site_moments
    assert fetched.site_moments_precision == Fraction(1, 100)


def test_sql_store_round_trips_source_file() -> None:
    pytest.importorskip("sqlalchemy")
    from httk.store import Backend, EntryIdScheme, SqlStore

    source = replace(_unitcell_record(_unitcell()), source_file=_source_file())
    with Backend.sqlite() as database:
        store = SqlStore(
            database, entry_ids=EntryIdScheme("httk.test", "1"), entry_records={StructureEntry: UnitcellStructureRecord}
        )
        fetched = store.fetch(UnitcellStructureRecord, store.save(source), eager=True)

    assert fetched.source_file == _source_file()
    assert content_id(fetched) == content_id(source)
    assert _structure_from_record(fetched) == _structure_from_record(source)


def test_sql_store_round_trips_implicit_atoms_and_site_attachments() -> None:
    pytest.importorskip("sqlalchemy")
    from httk.store import Backend, EntryIdScheme, SqlStore

    source = _implicit_attached_asu()
    with Backend.sqlite() as database:
        store = SqlStore(
            database, entry_ids=EntryIdScheme("httk.test", "1"), entry_records={StructureEntry: ASUStructureRecord}
        )
        fetched = store.fetch(ASUStructureRecord, store.save(source), eager=True)

    stored_species = {species.name: species for species in fetched.species}
    restored = _domain_structure_from_record(fetched)

    assert stored_species["C1"].attached == ("H",)
    assert stored_species["C1"].nattached == (3,)
    assert restored.species == source.species
    assert restored.implicit_atoms == ("H1",)
    assert restored.structure_features == ("implicit_atoms", "site_attachments")


def test_lazy_fetch_replace_save_recomposes_with_proxy_children() -> None:
    pytest.importorskip("sqlalchemy")
    from httk.store import Backend, EntryIdScheme, SqlStore
    from httk.store.backend.sql.rows import is_lazy_row

    with Backend.sqlite() as database:
        store = SqlStore(
            database, entry_ids=EntryIdScheme("httk.test", "1"), entry_records={StructureEntry: UnitcellStructureRecord}
        )
        sid = store.save(_unitcell_record(_unitcell(optimization_type="local")))
        fetched = store.fetch(UnitcellStructureRecord, sid)
        assert is_lazy_row(fetched)
        assert fetched.species and all(is_lazy_row(value) for value in fetched.species)

        # The recomposition workflow itself: the top-level __post_init__ uses
        # isinstance (proxy-tolerant) and save skips __httk_validate__ for a row
        # subclass (type(source) is record_type gates it), so this flow alone
        # does NOT touch a relaxed exact-type check. optimization_type is part of
        # content identity, so the recomposed record stores as a new row.
        recomposed = replace(fetched, optimization_type="global", id=None, immutable_id=None)
        new_sid = store.save(recomposed)
        assert new_sid != sid
        assert store.fetch(UnitcellStructureRecord, new_sid, eager=True).optimization_type == "global"

        # These two DO exercise the exact-type relaxation over proxy children:
        # replace() on a SpeciesRecord proxy re-runs its __post_init__, whose
        # constituents check would reject the SpeciesConstituentRecord proxies
        # under the old strict `type(value) is ...`.
        renamed_species = replace(fetched.species[0], original_name="renamed")
        assert renamed_species.original_name == "renamed"
        # validate_structure_record over the lazy root proxy: the old strict
        # `type(record) not in (...)` would reject the row subclass.
        validate_structure_record(fetched)


@pytest.mark.parametrize("bulk", (False, True))
def test_strict_store_scopes_same_affine_transform_hall_metadata(bulk: bool) -> None:
    pytest.importorskip("sqlalchemy")
    from httk.store import Backend, EntryIdScheme, SqlStore

    sources = (
        ASUStructure([[4, 0, 0], [0, 4, 0], [0, 0, 4]], 1, (), (), SettingTransform.from_hall_entry("p_1")),
        ASUStructure([[4, 0, 0], [0, 4, 0], [0, 0, 4]], 2, (), (), SettingTransform.from_hall_entry("-p_1")),
    )
    assert sources[0].transform == sources[1].transform
    layout = {StructureEntry: (UnitcellStructureRecord, FundamentalDomainStructureRecord, ASUStructureRecord)}
    with Backend.sqlite() as database:
        store = SqlStore(database, entry_ids=EntryIdScheme("httk.test", "1"), entry_records=layout)
        if bulk:
            with store.bulk_ingest(finalize="deferred") as ingest:
                provisional = tuple(ingest.save(source) for source in sources)
            sids = tuple(ingest.resolved_sid(ASUStructureRecord, sid) for sid in provisional)
        else:
            sids = tuple(store.save(source) for source in sources)
        # Asserted after the in-memory database is disposed, so materialize now.
        records = tuple(store.fetch(ASUStructureRecord, sid, eager=True) for sid in sids)

    assert tuple(record.setting_transform.hall_entry for record in records) == ("p_1", "-p_1")


def test_mixed_species_precision_survives_record_and_sql_views() -> None:
    source = _mixed_precision_unitcell()
    expected = (None, Fraction(1, 1000))
    record = _unitcell_record(source)

    assert UnitcellStructureView(record).species[0].concentration_precision == expected

    pytest.importorskip("sqlalchemy")
    from httk.store import Backend, EntryIdScheme, SqlStore

    with Backend.sqlite() as database:
        store = SqlStore(
            database, entry_ids=EntryIdScheme("httk.test", "1"), entry_records={StructureEntry: UnitcellStructureRecord}
        )
        sid = store.save(source)
        fetched = store.fetch(UnitcellStructureRecord, sid)
        assert UnitcellStructureView(fetched).species[0].concentration_precision == expected


@pytest.mark.parametrize("dialect", ("sqlite", "duckdb"))
def test_decorated_repeated_species_and_structure_charge_round_trip(dialect: str) -> None:
    decorated = Species(
        "FeFe",
        ("Fe", "Fe"),
        (Fraction(1, 2), Fraction(1, 2)),
        concentration_precision=(None, Fraction(1, 1000)),
        mass=(55.845, 55.846),
        charges=(None, Fraction(0)),
        spins=(None, Fraction(1, 2)),
        labels=("left", None),
        attached=("H",),
        nattached=(1,),
    )
    source = UnitcellStructure(
        [[4, 0, 0], [0, 4, 0], [0, 0, 4]],
        [[0, 0, 0]],
        (decorated,),
        ("FeFe",),
        charge=Fraction(-3, 2),
    )
    record = _unitcell_record(source)
    assert record.charge == Fraction(-3, 2)
    assert record.species[0].constituents[0].charge is None
    assert record.species[0].constituents[1].charge == Fraction(0)
    assert _structure_from_record(record).species == (decorated,)

    pytest.importorskip("sqlalchemy")
    if dialect == "duckdb":
        pytest.importorskip("duckdb_engine")
    from httk.store import Backend, EntryIdScheme, SqlStore

    database = Backend.duckdb() if dialect == "duckdb" else Backend.sqlite()
    with database:
        store = SqlStore(
            database, entry_ids=EntryIdScheme("httk.test", "1"), entry_records={StructureEntry: UnitcellStructureRecord}
        )
        fetched = store.fetch(UnitcellStructureRecord, store.save(source))
        viewed = UnitcellStructureView(fetched)
        assert viewed.charge == source.charge
        assert viewed.species == source.species


def test_record_construction_defers_normalized_composition_validation() -> None:
    source = _unitcell()
    values = _common(source)
    values["normalized_composition"] = NormalizedCompositionRecord(
        (
            NormalizedCompositionAmountRecord("Cl", Fraction(1, 3), Fraction(1), None),
            NormalizedCompositionAmountRecord("Na", Fraction(2, 3), Fraction(2), None),
        ),
        True,
    )
    record = UnitcellStructureRecord(
        **values,
        sites=SitesRecord(**project_storage_record(SitesRecord, source.sites)),
        species_at_sites=source.species_at_sites,
        symmetry=None,
    )
    with pytest.raises(ValueError, match="normalized_composition contradicts"):
        validate_structure_record(record)

    pytest.importorskip("sqlalchemy")
    from httk.store import Backend, EntryIdScheme, SqlStore

    with Backend.sqlite() as database:
        store = SqlStore(database, entry_ids=EntryIdScheme("httk.test", "1"), entry_records={})
        with pytest.raises(ValueError, match="normalized_composition contradicts"):
            store.save(record, validate=True)
        assert store.save(record) > 0  # a default store trusts what it is given


def test_sql_fetch_of_a_root_record_does_not_reconstruct_structure(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("sqlalchemy")
    from httk.store import Backend, EntryIdScheme, SqlStore

    import httk.atomistic.storage.records as structure_record_module

    source = _unitcell()
    with Backend.sqlite() as database:
        store = SqlStore(database, entry_ids=EntryIdScheme("httk.test", "1"), entry_records={})
        sid = store.save(source)

        def forbidden_reconstruction(*args: object, **kwargs: object) -> object:
            raise AssertionError("fetch must not reconstruct a root structure")

        monkeypatch.setattr(structure_record_module, "_structure_from_record", forbidden_reconstruction)
        fetched = store.fetch(UnitcellStructureRecord, sid)
        assert fetched.id is None
        assert content_id(fetched) == content_id(source)


@pytest.mark.parametrize(
    ("source", "record_type", "view_type"),
    (
        (_unitcell(immutable_id="unitcell"), UnitcellStructureRecord, UnitcellStructureView),
        (
            _domain(FundamentalDomainStructure, immutable_id="domain"),
            FundamentalDomainStructureRecord,
            UnitcellStructureView,
        ),
        (_domain(ASUStructure, immutable_id="asu"), ASUStructureRecord, ASUStructureView),
    ),
)
def test_sql_fetched_root_records_keep_identity_and_metadata(
    source: UnitcellStructure | FundamentalDomainStructure,
    record_type: type[UnitcellStructureRecord | FundamentalDomainStructureRecord | ASUStructureRecord],
    view_type: type[UnitcellStructureView] | type[ASUStructureView],
) -> None:
    pytest.importorskip("sqlalchemy")
    from httk.store import Backend, EntryIdScheme, SqlStore

    with Backend.sqlite() as database:
        store = SqlStore(
            database,
            entry_ids=EntryIdScheme("httk.test", "1"),
            entry_records={
                StructureEntry: (
                    UnitcellStructureRecord,
                    FundamentalDomainStructureRecord,
                    ASUStructureRecord,
                )
            },
        )
        sid = store.save(source)
        fetched = store.fetch(record_type, sid)

        assert fetched.id is not None
        assert fetched.id.startswith("httk.test-1-")
        assert content_id(fetched) == content_id(source)
        assert fetched.immutable_id == f"{fetched.id}~1"
        view = view_type(fetched)
        assert view.unwrap() is fetched
        assert view.immutable_id == f"{fetched.id}~1"


def test_unitcell_record_view_keeps_unread_cursor_fields_lazy() -> None:
    pytest.importorskip("sqlalchemy")
    from httk.store import Backend, EntryIdScheme, SqlStore
    from httk.store.backend.sql import ExpiredCursorRowError

    with Backend.sqlite() as database:
        store = SqlStore(
            database, entry_ids=EntryIdScheme("httk.test", "1"), entry_records={StructureEntry: UnitcellStructureRecord}
        )
        store.save(_unitcell(optimization_type="local"))
        store.save(_unitcell(optimization_type="global"))
        searcher = store.searcher()
        record = searcher.variable(UnitcellStructureRecord)
        cursor = searcher.results(record=record).cursor()
        view = UnitcellStructureView(next(cursor).record)

        assert view.cell.basis == _unitcell().cell.basis
        next(cursor)
        with pytest.raises(ExpiredCursorRowError):
            _ = view.sites
