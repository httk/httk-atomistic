"""Tests from ``test_structure_shapes.py`` that need *httk-store*."""

import os
import uuid
from collections.abc import Iterator
from typing import Any

import httk.core
import httk.store  # noqa: F401  (a missing sibling fails collection)
import pytest
from httk.core.storage import content_id
from test_structure_bonds import (
    _p21n,
)
from test_structure_shapes import _with

from httk.atomistic import (
    ASUStructureRecord,
)
from httk.atomistic.entries.structures import StructureEntry
from httk.atomistic.storage.records import _domain_structure_from_record


@pytest.fixture(params=["sqlite", "mongo"])
def store(request: pytest.FixtureRequest) -> Iterator[Any]:
    from httk.store import EntryIdScheme

    records = {StructureEntry: ASUStructureRecord}
    ids = ("httk.test", "1")
    if request.param == "sqlite":
        pytest.importorskip("sqlalchemy")
        from httk.store import Backend, SqlStore

        with Backend.sqlite() as database:
            yield SqlStore(database, entry_ids=EntryIdScheme(*ids), entry_records=records)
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
        yield MongoStore(MongoDatabase(client, name), entry_ids=EntryIdScheme(*ids), entry_records=records)
    finally:
        client.drop_database(name)
        client.close()


def test_a_store_round_trips_supplied_shapes(store: Any) -> None:
    plain = _p21n()
    values = (plain, _with(plain, ("TPY3", None)), _with(plain, ("TPY3", "A2")))
    fetched = [store.fetch(ASUStructureRecord, store.save(value), eager=True) for value in values]
    assert [record.shapes for record in fetched] == [None, ("TPY3", ""), ("TPY3", "A2")]
    for value, record in zip(values, fetched, strict=True):
        assert content_id(record) == content_id(value)
        assert _domain_structure_from_record(record) == value
