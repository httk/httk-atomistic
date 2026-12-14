"""Tests from ``test_cif_record.py`` that need *httk-store*."""

import io
import os
import uuid
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import httk.store  # noqa: F401  (a missing sibling fails collection)
import pytest
from httk.core.storage import content_id
from test_cif_record import (
    _COD,
    BACKENDS,
    CIF_FIXTURES,
    COD_SAMPLE,
    EVERY_KIND,
    IDS,
    LIMIT,
    RECORDS,
    _check,
    _fetched,
    _item,
    _loop,
)

from httk.atomistic import CIFStructure, CIFStructureRecord, read_cif_structures


@contextmanager
def _postgres() -> Iterator[Any]:
    uri = os.environ.get("HTTK_TEST_POSTGRES_URI")
    if not uri:
        pytest.skip("HTTK_TEST_POSTGRES_URI is not set")
    import sqlalchemy
    from httk.store import Backend

    admin_url = sqlalchemy.engine.make_url(uri)
    admin = sqlalchemy.create_engine(admin_url, isolation_level="AUTOCOMMIT")
    name = f"httk_test_{uuid.uuid4().hex}"
    with admin.connect() as connection:
        connection.execute(sqlalchemy.text(f'CREATE DATABASE "{name}"'))
    database = Backend.postgresql(admin_url.set(database=name))
    try:
        yield database
    finally:
        database.dispose()
        with admin.connect() as connection:
            connection.execute(sqlalchemy.text(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)'))
        admin.dispose()


@contextmanager
def _clickhouse() -> Iterator[Any]:
    uri = os.environ.get("HTTK_TEST_CLICKHOUSE_URI")
    if not uri:
        pytest.skip("HTTK_TEST_CLICKHOUSE_URI is not set")
    import sqlalchemy
    from httk.store import Backend

    source = sqlalchemy.engine.make_url(uri)
    name = f"httk_test_cif_{uuid.uuid4().hex}"
    admin = sqlalchemy.create_engine(source.set(database="default"))
    database = None
    try:
        with admin.begin() as connection:
            present = connection.execute(
                sqlalchemy.text(
                    "SELECT count() FROM system.tables WHERE database = 'default' AND name = '_httk_bootstrap'"
                )
            ).scalar_one()
            if not present:
                pytest.skip("ClickHouse deployment table _httk_bootstrap is absent")
            connection.execute(sqlalchemy.text(f"CREATE DATABASE {name}"))
        bootstrap = sqlalchemy.create_engine(source.set(database=name))
        try:
            with bootstrap.begin() as connection:
                connection.execute(
                    sqlalchemy.text(
                        "CREATE TABLE _httk_bootstrap (key String, value String) "
                        "ENGINE=KeeperMap('/_httk_bootstrap') PRIMARY KEY key"
                    )
                )
        finally:
            bootstrap.dispose()
        database = Backend.clickhouse(source, database=name)
        yield database
    finally:
        if database is not None:
            database.dispose()
        with admin.begin() as connection:
            connection.execute(sqlalchemy.text(f"DROP DATABASE IF EXISTS {name}"))
        admin.dispose()


@contextmanager
def _mongo() -> Iterator[Any]:
    uri = os.environ.get("HTTK_TEST_MONGODB_URI")
    if not uri:
        pytest.skip("HTTK_TEST_MONGODB_URI is not set")
    pymongo = pytest.importorskip("pymongo")
    from httk.store import EntryIdScheme
    from httk.store.backend.mongo import MongoDatabase, MongoStore

    client = pymongo.MongoClient(uri, serverSelectionTimeoutMS=1000)
    name = f"httk_test_{uuid.uuid4().hex}"
    try:
        client.admin.command("ping")
    except Exception as error:
        client.close()
        pytest.skip(f"MongoDB test server is unreachable: {error}")
    try:
        yield MongoStore(MongoDatabase(client, name), entry_ids=EntryIdScheme(*IDS), entry_records=RECORDS)
    finally:
        client.drop_database(name)
        client.close()


@contextmanager
def _saved(backend: str, blocks: Iterable[CIFStructure]) -> Iterator[Any]:
    """Yield a fresh ``backend`` store holding ``blocks``."""
    if backend == "mongo":
        with _mongo() as store:
            for block in blocks:
                store.save(block)
            yield store
        return
    pytest.importorskip("sqlalchemy")
    from httk.store import Backend, EntryIdScheme, SqlStore

    if backend == "duckdb":
        pytest.importorskip("duckdb_engine")
    opened: Callable[[], Any] = {
        "sqlite": Backend.sqlite,
        "duckdb": Backend.duckdb,
        "postgresql": _postgres,
        "clickhouse": _clickhouse,
    }[backend]
    with opened() as database:
        store = SqlStore(database, entry_ids=EntryIdScheme(*IDS), entry_records=RECORDS)
        if backend == "clickhouse":  # ClickHouse stores are written by bulk ingestion
            with store.bulk_ingest(finalize="deferred") as bulk:
                for block in blocks:
                    bulk.save(block)
        else:
            for block in blocks:
                store.save(block)
        yield store


def _round_trip(backend: str, blocks: list[CIFStructure]) -> None:
    expected = {content_id(block): block for block in blocks}
    with _saved(backend, blocks) as store:
        assert _fetched(store) == expected  # equal blocks and unchanged identities


@pytest.mark.parametrize("backend", BACKENDS)
def test_every_fixture_round_trips_through_a_store(backend: str) -> None:
    blocks = [block for path in CIF_FIXTURES for block in read_cif_structures(path)]
    assert len(blocks) > 300
    _round_trip(backend, [*blocks, EVERY_KIND, _item(LIMIT + 1), _loop([16] * 4_097)])


@pytest.mark.parametrize("backend", ["sqlite", "duckdb"])
def test_one_item_variable_correlates_name_and_value(backend: str) -> None:
    blocks = [
        CIFStructure.from_cif(io.StringIO(text))
        for text in (
            "data_a\n_journal_year 2001\n_other 1999\n",
            "data_b\n_journal_year 1999\n_other 2001\n",
            "data_c\nloop_\n_journal_year\n2001\n",  # a loop column is not an item value
        )
    ]
    with _saved(backend, blocks) as store:

        def names(build: Callable[[Any], Any]) -> list[str]:
            search = store.searcher()
            v = search.variable(CIFStructureRecord)
            search.add(build(v))
            return sorted(row.v.block_name for row in search.results(v=v))

        def same_item(v: Any) -> Any:
            it = v.items
            return (it.name == "_journal_year") & (it.value == "2001")

        assert names(same_item) == ["a"]
        assert names(lambda v: (v.items.name == "_journal_year") & (v.items.value == "2001")) == ["a", "b"]
        assert names(lambda v: v.items.value_kind == "number") == ["a", "b"]


@pytest.mark.skipif(not COD_SAMPLE, reason="HTTK_TEST_COD_PATH is unset or not a COD checkout")
@pytest.mark.parametrize("backend", ["sqlite", "duckdb"])
@pytest.mark.parametrize("source", COD_SAMPLE or ["none"])
def test_a_cod_file_round_trips_through_a_store(source: str, backend: str) -> None:
    data = Path(str(_COD), source).read_bytes()
    try:
        blocks = read_cif_structures(io.BytesIO(data), dialect="cif")
    except ValueError:
        blocks = read_cif_structures(io.BytesIO(data), dialect="cif", repair=True)  # Latin-1 files
    for block in blocks:
        _check(block)
    _round_trip(backend, blocks)
