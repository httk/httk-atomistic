"""Tests from ``test_cif_structure.py`` that need *httk-store*."""

import dataclasses
import datetime
import io
import os
import uuid
from collections.abc import Iterator
from fractions import Fraction
from pathlib import Path
from typing import Any

import httk.core
import httk.store
import pytest
from httk.core.storage import content_id
from test_cif_structure import BONDED, FIXTURES, IDS, INVALID, MAGNETIC, MULTIBLOCK, _record

from httk.atomistic import (
    ASUStructureView,
    CIFStructure,
    CIFStructureRecord,
    Species,
    StructureEntryProvider,
    UnitcellStructure,
    UnitcellStructureRecord,
    read_cif_structures,
)
from httk.atomistic.entries.structures import StructureEntry
from httk.atomistic.storage.cif_record import _cif_structure_from_record


@pytest.fixture(params=["sqlite", "mongo"])
def store(request: pytest.FixtureRequest) -> Iterator[Any]:
    from httk.store import EntryIdScheme

    records = {StructureEntry: (CIFStructureRecord, UnitcellStructureRecord)}
    if request.param == "sqlite":
        pytest.importorskip("sqlalchemy")
        from httk.store import Backend, SqlStore

        with Backend.sqlite() as database:
            yield SqlStore(database, entry_ids=EntryIdScheme(*IDS), entry_records=records)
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
        yield MongoStore(MongoDatabase(client, name), entry_ids=EntryIdScheme(*IDS), entry_records=records)
    finally:
        client.drop_database(name)
        client.close()


def test_a_store_round_trips_single_and_multi_block_files(store: Any, tmp_path: Path) -> None:
    for path in (BONDED, MAGNETIC, MULTIBLOCK, FIXTURES / "cif_lossless" / "comments.cif"):
        blocks = read_cif_structures(path)
        ids = [store.save(block) for block in blocks]  # one entry per block, in file order
        fetched = [store.fetch(CIFStructureRecord, entry_id, eager=True) for entry_id in ids]
        assert [_cif_structure_from_record(record) for record in fetched] == blocks
        assert all(content_id(record) == content_id(block) for record, block in zip(fetched, blocks, strict=True))
        written = tmp_path / f"back{path.suffix}"
        httk.core.save(fetched, written)  # records save as their blocks
        assert read_cif_structures(written) == read_cif_structures(path)
        assert [store.save(block) for block in blocks] == ids  # identical blocks deduplicate
    fetched_bonded = store.fetch(CIFStructureRecord, store.save(CIFStructure.from_cif(BONDED)), eager=True)
    assert ASUStructureView(fetched_bonded).resolve() == httk.core.load(BONDED)  # a record converts too


def test_stored_and_in_memory_rows_are_the_same_null_row(store: Any) -> None:
    from httk.store.backend.mongo import stored_property_mongo_plan
    from httk.store.backend.sql import SqlStore, stored_property_sql_plan

    timestamp = datetime.datetime(2026, 8, 2, 10, 30, tzinfo=datetime.UTC)
    no_cell = CIFStructure.from_cif(io.StringIO(INVALID["no cell"][0]))  # serving never converts
    cif_id = store.save(dataclasses.replace(_record(no_cell), last_modified=timestamp))
    unitcell = UnitcellStructure(
        [[4, 0, 0], [0, 4, 0], [0, 0, 4]],
        [[0, 0, 0]],
        (Species("Na", ("Na",), (Fraction(1, 2),)),),
        ("Na",),
    )
    store.save(unitcell)
    plan = (stored_property_sql_plan if isinstance(store, SqlStore) else stored_property_mongo_plan)(
        store, StructureEntry
    )
    rows = {row["id"]: row for row in plan.records()}
    fetched = store.fetch(CIFStructureRecord, cif_id, eager=True)
    (served,) = [row for row in rows.values() if row["immutable_id"] == fetched.immutable_id]
    expected = dict(next(iter(StructureEntryProvider({served["id"]: fetched}).records("structures"))))
    expected["id"] = expected.pop("__id")
    assert served == expected
    assert served["structure_features"] == [] and served["last_modified"] == timestamp.isoformat()
    assert all(served[name] is None for name in ("nsites", "elements", "lattice_vectors", "species"))

    def count(filter_string: str) -> int:
        return sum(searcher.count() for searcher in plan.filter_searchers(filter_string))

    assert count('structure_features HAS "disorder"') == 1  # the unit cell only
    assert count("structure_features LENGTH 0") == 1  # the CIF block only
    assert count("structure_features IS KNOWN") == 2
    assert count('last_modified = "2026-08-02T10:30:00Z"') == 1
    assert count("nsites = 1") == 1 and count("nsites IS UNKNOWN") == 1
