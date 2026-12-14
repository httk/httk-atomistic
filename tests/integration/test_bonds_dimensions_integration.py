"""Tests from ``test_bonds_dimensions.py`` that need *httk-store*."""

import contextlib
import os
import uuid
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import httk.core
import httk.store  # noqa: F401  (a missing sibling fails collection)
import pytest
from test_bonds_dimensions import BACKENDS, MIXED, RECORDS, STORED, _saved

from httk.atomistic import (
    NumericUnitcellStructure,
)
from httk.atomistic.entries.bonds import bond_properties
from httk.atomistic.entries.structures import StructureEntry
from httk.atomistic.storage.records import (
    NumericUnitcellStructureRecord,
    UnitcellStructureRecord,
)


@contextlib.contextmanager
def _store(backend: str, directory: Path) -> Iterator[tuple[Any, Callable[[], None]]]:
    """Open an empty store of ``backend`` and a function that nulls the stored dimensions of every row."""
    from httk.store import EntryIdScheme

    ids = EntryIdScheme("httk.test", "1")
    tables = ("atomistic_unitcell_structure", "atomistic_asu_structure")
    if backend in ("sqlite", "duckdb"):
        sqlalchemy = pytest.importorskip("sqlalchemy")
        if backend == "duckdb":
            pytest.importorskip("duckdb_engine")
        from httk.store import Backend, SqlStore

        with getattr(Backend, backend)(directory / f"store.{backend}") as database:

            def forget() -> None:
                with database.engine.begin() as connection:
                    for table in tables:
                        connection.execute(sqlalchemy.text(f"UPDATE {table} SET bonds_dimensions_mask = NULL"))

            yield SqlStore(database, entry_ids=ids, entry_records=RECORDS), forget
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

    def forget() -> None:
        for table in tables:
            client[name][table].update_many({}, {"$unset": {"f.bonds_dimensions_mask": ""}})

    try:
        yield MongoStore(MongoDatabase(client, name), entry_ids=ids, entry_records=RECORDS), forget
    finally:
        client.drop_database(name)
        client.close()


def _plan(store: Any) -> Any:
    from httk.store.backend.mongo import stored_property_mongo_plan
    from httk.store.backend.sql import SqlStore, stored_property_sql_plan

    return (stored_property_sql_plan if isinstance(store, SqlStore) else stored_property_mongo_plan)(
        store, StructureEntry
    )


@pytest.fixture(params=BACKENDS, scope="module")
def stored(
    request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory
) -> Iterator[tuple[Any, dict[str, str]]]:
    """A store holding every structure of ``STORED`` and the map from entry id to name."""
    with _store(request.param, tmp_path_factory.mktemp("dimensions")) as (store, _forget):
        yield store, _saved(store)


@pytest.mark.parametrize(
    ("filter_string", "expected"),
    (
        ("_httk_bonds.dimensions HAS 2", {"layer"}),
        ("_httk_bonds.dimensions HAS 3", {"rocksalt domain", "mixed"}),
        ("_httk_bonds.dimensions HAS 0 AND NOT _httk_bonds.dimensions HAS 3", {"molecule"}),
        ("NOT _httk_bonds.dimensions HAS 3", {"layer", "chain", "molecule", "empty"}),
        ("_httk_bonds.dimensions HAS ONLY 0", {"molecule", "empty"}),
        ("_httk_bonds.dimensions HAS ONLY 0, 5", {"molecule", "empty"}),
        ("_httk_bonds.dimensions HAS 5", set()),
        ("NOT _httk_bonds.dimensions HAS 5", set(STORED) - {"plain"}),
        ("_httk_bonds.dimensions HAS ALL 0, 3", {"mixed"}),
        ("_httk_bonds.dimensions HAS ANY 1, 2", {"layer", "chain"}),
        ("_httk_bonds.dimensions LENGTH 0", {"empty"}),
        ("_httk_bonds.dimensions LENGTH >= 2", {"mixed"}),
        ("_httk_bonds.dimensions LENGTH != 1", {"empty", "mixed"}),
        ("_httk_bonds.dimensions IS UNKNOWN", {"plain"}),
        ("_httk_bonds.dimensions IS KNOWN", set(STORED) - {"plain"}),
    ),
)
def test_stored_dimensions_filter(stored: tuple[Any, dict[str, str]], filter_string: str, expected: set[str]) -> None:
    store, names = stored
    plan = _plan(store)
    found = {names[row[0].id] for searcher in plan.filter_searchers(filter_string) for row in searcher.results()}
    assert found == expected


def test_stored_rows_serve_the_in_memory_dimensions(stored: tuple[Any, dict[str, str]]) -> None:
    store, names = stored
    plan = _plan(store)
    served = {names[row["id"]]: row["_httk_bonds"] for row in plan.records()}
    assert served == {name: bond_properties(make())["_httk_bonds"] for name, make in STORED.items()}


@pytest.mark.parametrize("backend", BACKENDS)
def test_rows_without_stored_dimensions_serve_null_and_are_unknown(backend: str, tmp_path: Path) -> None:
    """As in a store upgraded to the dimensions column: the served value is the one the filters read."""
    with _store(backend, tmp_path) as (store, forget):
        names = _saved(store)
        forget()
        plan = _plan(store)
        rows = {names[row["id"]]: row["_httk_bonds"] for row in plan.records()}
        for name in ("mixed", "rocksalt domain"):  # a unit-cell and a domain row
            assert rows[name]["pairs"] and rows[name]["dimensions"] is None

        def found(filter_string: str) -> set[str]:
            return {names[row[0].id] for searcher in plan.filter_searchers(filter_string) for row in searcher.results()}

        assert found("_httk_bonds.dimensions IS UNKNOWN") == set(STORED)
        assert found("_httk_bonds.dimensions HAS 3") == found("NOT _httk_bonds.dimensions HAS 3") == set()


def test_a_numeric_structure_answers_unknown() -> None:
    pytest.importorskip("sqlalchemy")
    from httk.store import Backend, EntryIdScheme, SqlStore
    from httk.store.backend.sql import stored_property_sql_plan

    records = {StructureEntry: (UnitcellStructureRecord, NumericUnitcellStructureRecord)}
    with Backend.sqlite() as database:
        store = SqlStore(database, entry_ids=EntryIdScheme("httk.test", "1"), entry_records=records)
        store.save(MIXED)
        store.save(NumericUnitcellStructure(MIXED))
        plan = stored_property_sql_plan(store, StructureEntry)
        for filter_string, counts in (
            ("_httk_bonds.dimensions HAS 3", [1, 0]),
            ("NOT _httk_bonds.dimensions HAS 3", [0, 0]),
            ("_httk_bonds.dimensions IS UNKNOWN", [0, 1]),
        ):
            assert [searcher.count() for searcher in plan.filter_searchers(filter_string)] == counts
