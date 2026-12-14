"""Tests from ``test_structure_import_records.py`` that need *httk-store*."""

import os
import uuid
from collections.abc import Iterator
from typing import Any

import httk.store  # noqa: F401  (a missing sibling fails collection)
import pytest
from httk.core import ImportRecord
from httk.core.storage import content_id
from test_structure_import_records import RECORDS, _asu, _asu_structure, _cif, _failed, _imported, _unitcell

from httk.atomistic import (
    ASUStructure,
    ASUStructureImportRecord,
    ASUStructureRecord,
    CIFStructureImportRecord,
    FundamentalDomainStructure,
    FundamentalDomainStructureRecord,
    StructureEntry,
    UnitcellStructureImportRecord,
    distance_bonds,
)


# ---------------------------------------------------------------------------------------------
# record factories
# ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("record_type", "kind"),
    [(ASUStructureRecord, ASUStructure), (FundamentalDomainStructureRecord, FundamentalDomainStructure)],
)
def test_from_structure_builds_the_record_the_store_builds(store: Any, record_type: type[Any], kind: type[Any]) -> None:
    structure = distance_bonds(_asu_structure(kind=kind))
    record = record_type.from_structure(structure)
    assert type(record) is record_type
    assert content_id(record) == content_id(structure)
    assert store.fetch(record_type, store.save(structure), eager=True) == record


# ---------------------------------------------------------------------------------------------
# stores
# ---------------------------------------------------------------------------------------------
@pytest.fixture(params=["sqlite", "duckdb", "mongo"])
def store(request: pytest.FixtureRequest) -> Iterator[Any]:
    from httk.store import EntryIdScheme

    ids = EntryIdScheme("httk.test", "1")
    if request.param in ("sqlite", "duckdb"):
        pytest.importorskip("sqlalchemy")
        if request.param == "duckdb":
            pytest.importorskip("duckdb_engine")
        from httk.store import Backend, SqlStore

        with getattr(Backend, request.param)() as database:
            yield SqlStore(database, entry_ids=ids, entry_records=RECORDS)
        return
    uri = os.environ.get("HTTK_TEST_MONGODB_URI")
    if not uri:
        pytest.skip("HTTK_TEST_MONGODB_URI is not set")
    pymongo = pytest.importorskip("pymongo")
    from httk.store.backend.mongo import MongoDatabase, MongoStore

    client = pymongo.MongoClient(uri, serverSelectionTimeoutMS=1000)
    name = f"httk_test_{uuid.uuid4().hex}"
    try:
        client.admin.command("ping")
    except Exception as error:
        client.close()
        pytest.skip(f"MongoDB test server is unreachable: {error}")
    try:
        yield MongoStore(MongoDatabase(client, name), entry_ids=ids, entry_records=RECORDS)
    finally:
        client.drop_database(name)
        client.close()


def test_a_store_round_trips_import_records(store: Any) -> None:
    records = (
        _imported(),
        _failed(),
        UnitcellStructureImportRecord("u", "i", "imported", structure=_unitcell()),
        CIFStructureImportRecord("c", "i", "imported", structure=_cif()),
        ImportRecord("g", "i", "failed", error="unknown kind"),
    )
    for record in records:
        sid = store.save(record)
        fetched = store.fetch(type(record), sid, eager=True)
        assert fetched == record and content_id(fetched) == content_id(record)
        structure = getattr(record, "structure", None)
        if structure is not None:
            assert fetched.structure.id is not None
            assert store.fetch(type(structure), store.sid_of(fetched.structure), eager=True) == structure


@pytest.fixture(params=[("sqlite", "parity"), ("sqlite", "deferred"), ("duckdb", "parity"), ("duckdb", "deferred")])
def bulk_store(request: pytest.FixtureRequest) -> Iterator[tuple[Any, str]]:
    pytest.importorskip("sqlalchemy")
    backend, finalize = request.param
    if backend == "duckdb":
        pytest.importorskip("duckdb_engine")
    from httk.store import Backend, EntryIdScheme, SqlStore

    with getattr(Backend, backend)() as database:
        yield SqlStore(database, entry_ids=EntryIdScheme("httk.test", "1"), entry_records=RECORDS), finalize


def test_bulk_ingest_promotes_the_structure(bulk_store: tuple[Any, str]) -> None:
    store, finalize = bulk_store
    first, second = _imported(), _imported("cif/9/00/00/9000000.cif")
    with store.bulk_ingest(finalize=finalize) as bulk:
        for record in (first, second, _failed()):
            bulk.save(record, promote=ASUStructureRecord)

    searcher = store.searcher()
    structure = searcher.variable(ASUStructureRecord)
    (stored,) = [row.values[0] for row in searcher.results(structure=structure)]
    assert stored == _asu() and stored.id is not None
    searcher = store.searcher()
    imported = searcher.variable(ASUStructureImportRecord)
    searcher.add(imported.status == "failed")
    assert [row.values[0] for row in searcher.results(imported=imported)] == [_failed()]

    searcher = store.searcher()
    imported = searcher.variable(ASUStructureImportRecord)
    searcher.add(imported.structure.spacegroup_it_number == 225)
    assert sorted(row.values[0].source_uri for row in searcher.results(imported=imported)) == sorted(
        (first.source_uri, second.source_uri)
    )

    searcher = store.searcher()
    imported = searcher.variable(ASUStructureImportRecord)
    structure = searcher.variable(ASUStructureRecord)
    searcher.add(imported.structure == structure)
    searcher.add(imported.source_uri == second.source_uri)
    assert [row.values[0] for row in searcher.results(structure=structure)] == [_asu()]

    referring = store.referring(ASUStructureImportRecord, field="structure", to=stored, eager=True)
    assert sorted(record.source_uri for record in referring) == sorted((first.source_uri, second.source_uri))


@pytest.mark.parametrize("mode", ["save", "bulk", "bulk-promote"])
def test_the_embedded_structure_is_a_main_entry_only_when_promoted(bulk_store: tuple[Any, str], mode: str) -> None:
    import sqlalchemy
    from httk.store.backend.schema import resolve_schema

    store, finalize = bulk_store
    if mode == "save":
        store.save(_imported())
    else:
        with store.bulk_ingest(finalize=finalize) as bulk:
            bulk.save(_imported(), promote=ASUStructureRecord if mode == "bulk-promote" else None)
    # Every mode stores the structure once, with an entry id, fetchable and searchable on its own ...
    structure = store.fetch_entry(StructureEntry, content_id(_asu()), eager=True)
    assert structure == _asu() and structure.id is not None
    searcher = store.searcher()
    searcher.variable(ASUStructureRecord)
    assert searcher.count() == 1
    # ... but only a promoted one is a main row (role 1) rather than a dependency of the import record.
    table = store._table(resolve_schema(ASUStructureRecord).table_name)
    with store._read_connection() as connection:
        roles = connection.execute(sqlalchemy.select(table.c["_httk_role"])).scalars().all()
    assert roles == [1 if mode == "bulk-promote" else 0]
