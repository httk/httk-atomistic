"""The hybrid ``CIFStructureRecord``: store round trips, the diversion rule and item search.

SQLite and DuckDB always run. PostgreSQL, ClickHouse and MongoDB run when
``HTTK_TEST_POSTGRES_URI``, ``HTTK_TEST_CLICKHOUSE_URI`` and ``HTTK_TEST_MONGODB_URI`` are set; a
real COD sample runs when ``HTTK_TEST_COD_PATH`` names a COD checkout (unlicensed, never vendored).
"""

import io
import json
import os
import uuid
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest
from httk.core import DecimalGap, DecimalScalar
from httk.core.storage import content_id, project_storage_record

from httk.atomistic import CIFStructure, CIFStructureRecord, UnitcellStructureRecord, read_cif_structures
from httk.atomistic.entries.structures import StructureEntry
from httk.atomistic.io.cif import CIFComment, CIFDataItem, CIFLoop, CIFSaveFrame, CIFTable, CIFTextField
from httk.atomistic.io.cif.cif_writer import write_cif
from httk.atomistic.storage.cif_record import _cif_structure_from_record, _dumps, _item_json

FIXTURES = Path(__file__).parent / "fixtures"
MALFORMED = FIXTURES / "malformed_auxiliary_loop.cif"  # lossless reading rejects it
CIF_FIXTURES = sorted(p for p in FIXTURES.rglob("*") if p.suffix in (".cif", ".mcif") and p != MALFORMED)
LIMIT = 32_768


def _record(cs: CIFStructure) -> CIFStructureRecord:
    return CIFStructureRecord(**project_storage_record(CIFStructureRecord, cs))  # type: ignore[arg-type]


def _string_of_json_length(overhead: str, length: int) -> str:
    """Return ``"a" * n`` such that ``overhead`` with ``{}`` replaced by it dumps to ``length``."""
    return "a" * (length - len(overhead.replace("{}", "")))


def _item(length: int) -> CIFStructure:
    """A block whose single item value object has canonical JSON of exactly ``length``."""
    return CIFStructure("b", (CIFDataItem("_a", _string_of_json_length('{"string":"{}"}', length)),))


def _loop(rows: Iterable[int]) -> CIFStructure:
    """A block with one one-column loop whose rows' JSON have exactly the given lengths."""
    values = tuple((_string_of_json_length('[{"string":"{}"}]', length),) for length in rows)
    return CIFStructure("b", (CIFLoop(("_a",), values),))


#: Every row kind, comments placed and standalone (an inline one for ClickHouse's bool), and a
#: diverted value, frame and loop beside small ones, so every backend round-trips the payload.
EVERY_KIND = CIFStructure(
    "every",
    (
        CIFComment("first", inline=True),
        CIFDataItem("_s", "a b", ((0, CIFComment("before")), (1, CIFComment("after", inline=True)))),
        CIFDataItem("_t", CIFTextField("\nline one\n  line two")),
        CIFDataItem("_n", DecimalScalar("1.50(3)")),
        CIFDataItem("_g", DecimalGap.INAPPLICABLE),
        CIFDataItem("_l", ("x", (DecimalScalar("007"), DecimalGap.UNKNOWN))),
        CIFDataItem("_m", CIFTable((("k", "v"), ("j", ("1",))))),
        CIFLoop(("_p", "_q"), (("1", DecimalScalar("2")), ("3", "x")), ((1, CIFComment("name", inline=True)),)),
        CIFDataItem("_big", CIFTextField("x" * 40_000)),
        CIFLoop(("_r",), tuple((DecimalScalar(str(i)),) for i in range(5_000))),
        CIFSaveFrame("f", (CIFSaveFrame("g", (CIFDataItem("_e", "?"),)),)),
        CIFSaveFrame("h", (CIFDataItem("_e", "y" * 40_000),)),
        CIFComment("last"),
        CIFLoop(("_empty",), ()),
    ),
    (CIFComment("\\#CIF_2.0"), CIFComment(" more")),
    (CIFComment("lead"),),
)


def _check(cs: CIFStructure) -> CIFStructureRecord:
    """Check the in-memory record of ``cs`` and return it."""
    record = _record(cs)
    CIFStructureRecord.__httk_validate__(record)
    assert _cif_structure_from_record(record) == cs
    return record


# ---------------------------------------------------------------------------------------------
# the diversion rule
# ---------------------------------------------------------------------------------------------
def test_an_item_value_is_diverted_above_32_kib_of_json() -> None:
    for length, diverted in ((LIMIT, False), (LIMIT + 1, True)):
        cs = _item(length)
        assert len(_dumps({"string": cs.items[0].value})) == length  # type: ignore[union-attr]
        record = _check(cs)
        assert record.items[0].diverted is diverted
        assert (record.items[0].value is None) is diverted and (record.payload is not None) is diverted
    assert _check(_item(LIMIT + 1)).payload == _dumps({"0": {"string": "a" * (LIMIT + 1 - 13)}})


def test_a_save_frame_is_diverted_above_32_kib_of_json() -> None:
    overhead = '{"items":[{"comments":[],"name":"_a","value":{"string":"{}"}}],"save":"f"}'
    for length, diverted in ((LIMIT, False), (LIMIT + 1, True)):
        cs = CIFStructure("b", (CIFSaveFrame("f", (CIFDataItem("_a", _string_of_json_length(overhead, length)),)),))
        assert len(_dumps(_item_json(cs.items[0]))) == length
        record = _check(cs)
        assert record.items[0].kind == "save" and record.items[0].name == "f"
        assert record.items[0].diverted is diverted and (record.items[0].value is None) is diverted
        if not diverted:
            assert len(record.items[0].value or "") == LIMIT


def test_a_loop_is_diverted_by_rows_row_length_and_total_length() -> None:
    cases = (
        ([16] * 4_096, False),
        ([16] * 4_097, True),
        ([LIMIT], False),
        ([LIMIT + 1], True),
        ([16_384] * 64, False),  # exactly 1,048,576 in total
        ([16_384] * 63 + [16_385], True),
    )
    for lengths, diverted in cases:
        record = _check(_loop(lengths))
        (row,) = record.items
        assert row.kind == "loop" and row.value == '["_a"]' and row.diverted is diverted
        assert [len(r.values) for r in record.loop_rows] == ([] if diverted else lengths)
        if diverted:
            assert [len(_dumps(r)) for r in json.loads(record.payload or "")["0"]] == lengths
        assert all(r.item == 0 for r in record.loop_rows)
        assert (record.payload is not None) is diverted


def test_equal_blocks_give_equal_records_and_no_comments_are_none() -> None:
    record = _check(EVERY_KIND)
    assert record == _record(CIFStructure.from_cif(io.StringIO(_text(EVERY_KIND))))
    kinds = [(row.kind, row.diverted) for row in record.items]
    payload = json.loads(record.payload or "")
    assert list(payload) == ["11", "8", "9"] and record.payload == _dumps(payload)  # lexicographic keys
    assert kinds[8:12] == [("item", True), ("loop", True), ("save", False), ("save", True)]
    assert [row.comments is None for row in record.items] == [True, False, *[True] * 5, False, *[True] * 6]
    assert record.items[0].inline is True and record.items[-2].inline is False
    assert record.items[5].value == '[{"string":"x"},{"list":[{"number":"007"},{"gap":"?"}]}]'
    assert record.header == '[{"comment":"\\\\#CIF_2.0","inline":false},{"comment":" more","inline":false}]'


# ---------------------------------------------------------------------------------------------
# store round trips
# ---------------------------------------------------------------------------------------------
IDS = ("httk.test", "1")
RECORDS = {StructureEntry: (CIFStructureRecord, UnitcellStructureRecord)}
BACKENDS = [
    "sqlite",
    "duckdb",
    pytest.param("postgresql", marks=pytest.mark.xdist_group("postgres")),
    pytest.param("clickhouse", marks=pytest.mark.xdist_group("clickhouse")),
    "mongo",
]


def _text(cs: CIFStructure) -> str:
    out = io.StringIO()
    write_cif(out, [cs])
    return out.getvalue()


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
    pytest.importorskip("httk.store")  # an optional sibling: the store tests skip without it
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


def _fetched(store: Any) -> dict[str, CIFStructure]:
    search = store.searcher()
    v = search.variable(CIFStructureRecord)
    return {content_id(row.v): _cif_structure_from_record(row.v) for row in search.results(v=v)}


def _round_trip(backend: str, blocks: list[CIFStructure]) -> None:
    expected = {content_id(block): block for block in blocks}
    with _saved(backend, blocks) as store:
        assert _fetched(store) == expected  # equal blocks and unchanged identities


@pytest.mark.parametrize("backend", BACKENDS)
def test_every_fixture_round_trips_through_a_store(backend: str) -> None:
    blocks = [block for path in CIF_FIXTURES for block in read_cif_structures(path)]
    assert len(blocks) > 300
    _round_trip(backend, [*blocks, EVERY_KIND, _item(LIMIT + 1), _loop([16] * 4_097)])


def test_every_fixture_record_validates_and_re_reads_equal() -> None:
    for path in CIF_FIXTURES:
        for block in read_cif_structures(path):
            written = _text(_cif_structure_from_record(_check(block)))
            assert read_cif_structures(io.StringIO(written), dialect=block.dialect) == [block]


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


# ---------------------------------------------------------------------------------------------
# a real COD sample (opt-in)
# ---------------------------------------------------------------------------------------------
_COD = os.environ.get("HTTK_TEST_COD_PATH")
_LARGE = ("cif/1/56/42/1564275.cif", "cif/1/57/58/1575816.cif", "cif/4/13/52/4135288.cif")


def _cod_sample() -> list[str]:
    """Return the first CIF of every 27th leaf directory in path order (~200; some are empty), plus the large ones."""
    if not _COD or not Path(_COD, "cif").is_dir():
        return []
    root = Path(_COD)
    leaves = sorted(root.glob("cif/[1-9]/*/*"))[::27]
    first = [min(leaf.glob("*.cif")).relative_to(root).as_posix() for leaf in leaves if any(leaf.glob("*.cif"))]
    return sorted({*first, *_LARGE})


COD_SAMPLE = _cod_sample()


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
