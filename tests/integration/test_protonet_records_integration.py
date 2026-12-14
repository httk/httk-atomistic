"""Tests from ``test_protonet_records.py`` that need *httk-store*."""

import contextlib
import os
import uuid
from collections.abc import Iterator
from typing import Any

import httk.store  # noqa: F401  (a missing sibling fails collection)
import pytest
from test_protonet_records import ROWS, SHAPED, _anon, _assigned, _check_reopened, _tied

from httk.atomistic import (
    ProtonetstructureRecord,
    ProtonettypeRecord,
)
from httk.atomistic.entries.prototypes import ProtonetstructureEntry, ProtonettypeEntry


@contextlib.contextmanager
def _store(engine: str, tmp_path: Any, name: str, *, drop: bool = False) -> Iterator[Any]:
    """A store over one database that ``name`` names again after a reopen; Mongo needs HTTK_TEST_MONGODB_URI.

    ``drop`` removes the Mongo database when the store closes.
    """
    from httk.store import EntryIdScheme

    ids = EntryIdScheme("httk.test", "1")
    declarations = {ProtonettypeEntry: ProtonettypeRecord, ProtonetstructureEntry: ProtonetstructureRecord}
    if engine != "mongo":
        pytest.importorskip("sqlalchemy")
        if engine == "duckdb":
            pytest.importorskip("duckdb_engine")
        from httk.store import Backend, SqlStore

        with getattr(Backend, engine)(tmp_path / f"{name}.{engine}") as database:
            yield SqlStore(database, entry_ids=ids, entry_records=declarations)
        return
    uri = os.environ.get("HTTK_TEST_MONGODB_URI")
    if not uri:
        pytest.skip("HTTK_TEST_MONGODB_URI is not set")
    pymongo = pytest.importorskip("pymongo")
    from httk.store.backend.mongo import MongoDatabase, MongoStore

    client = pymongo.MongoClient(uri, serverSelectionTimeoutMS=1000)
    try:
        client.admin.command("ping")
    except Exception as error:
        client.close()
        pytest.skip(f"MongoDB test server is unreachable: {error}")
    try:
        yield MongoStore(MongoDatabase(client, name), entry_ids=ids, entry_records=declarations)
    finally:
        if drop:
            client.drop_database(name)
        client.close()


@pytest.mark.parametrize("engine", ["sqlite", "duckdb", "mongo"])
def test_store_round_trip_after_reopen(tmp_path, engine) -> None:
    values = (_anon(), _anon(ROWS[:-1]), _anon(shapes=SHAPED), _assigned(), _tied(), _tied("S", "Zn"))
    name = f"httk_test_{uuid.uuid4().hex}"
    with _store(engine, tmp_path, name) as store:
        saved = [(value, store.save(value)) for value in values]
    with _store(engine, tmp_path, name, drop=True) as store:
        _check_reopened(store, saved)
