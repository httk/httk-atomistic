"""Tests from ``test_protostructure_records.py`` that need *httk-store*."""

import httk.store  # noqa: F401  (a missing sibling fails collection)
import pytest
from httk.core.storage import content_id
from test_protostructure_records import _rocksalt, _rocksalt_asu, _rocksalt_prototype, _rocksalt_template

from httk.atomistic import (
    BareProtostructureRecord,
    BarePrototypeRecord,
    Protostructure,
    ProtostructureRecord,
    Prototype,
    PrototypeRecord,
)
from httk.atomistic.entries.prototypes import (
    BareProtostructureEntry,
    BarePrototypeEntry,
    ProtostructureEntry,
    PrototypeEntry,
)
from httk.atomistic.storage.records import (
    _bare_protostructure_record_from_value,
    _bare_prototype_record_from_value,
    _protostructure_from_record,
    _protostructure_record_from_value,
    _prototype_from_record,
    _prototype_record_from_value,
)


def test_sql_store_round_trips_all_optional_identity_forms() -> None:
    pytest.importorskip("sqlalchemy")
    from httk.store import Backend, EntryIdScheme, SqlStore

    protostructures = (
        Protostructure(representative=_rocksalt_asu()),
        Protostructure(225, [("a", "Na"), ("b", "Cl")], discriminator="001"),
        Protostructure(representative=_rocksalt_asu(), discriminator="001"),
    )
    representative = _rocksalt_template()
    prototypes = (
        Prototype(representative=representative),
        Prototype(prototype=_rocksalt_prototype(), discriminator="001"),
        Prototype(representative=representative, discriminator="001"),
    )

    with Backend.sqlite() as database:
        store = SqlStore(
            database,
            entry_ids=EntryIdScheme("httk.test", "1"),
            entry_records={
                ProtostructureEntry: ProtostructureRecord,
                PrototypeEntry: PrototypeRecord,
            },
        )
        for value in protostructures:
            record = _protostructure_record_from_value(value)
            sid = store.save(record)
            fetched = store.fetch(ProtostructureRecord, sid, eager=True)
            assert fetched.id is None
            assert content_id(fetched) == content_id(record)
            assert _protostructure_from_record(fetched) == value
        for value in prototypes:
            record = _prototype_record_from_value(value)
            sid = store.save(record)
            fetched = store.fetch(PrototypeRecord, sid, eager=True)
            assert fetched.id is None
            assert content_id(fetched) == content_id(record)
            assert _prototype_from_record(fetched) == value


@pytest.mark.parametrize("engine", ["sqlite", "duckdb"])
@pytest.mark.parametrize("bulk", [False, True])
def test_bare_and_refined_records_remain_separate_after_reopen(tmp_path, engine, bulk) -> None:
    pytest.importorskip("sqlalchemy")
    if engine == "duckdb":
        pytest.importorskip("duckdb_engine")
    from httk.store import Backend, EntryIdScheme, SqlStore

    records = (
        _bare_protostructure_record_from_value(_rocksalt()),
        _bare_prototype_record_from_value(_rocksalt_prototype()),
        _protostructure_record_from_value(Protostructure(representative=_rocksalt_asu())),
        _prototype_record_from_value(Prototype(representative=_rocksalt_template())),
        _protostructure_record_from_value(Protostructure(225, [("a", "Na"), ("b", "Cl")], discriminator="other")),
        _prototype_record_from_value(Prototype(prototype=_rocksalt_prototype(), discriminator="other")),
    )
    declarations = {
        BareProtostructureEntry: BareProtostructureRecord,
        BarePrototypeEntry: BarePrototypeRecord,
        ProtostructureEntry: ProtostructureRecord,
        PrototypeEntry: PrototypeRecord,
    }
    path = tmp_path / f"classes.{engine}"
    factory = getattr(Backend, engine)
    with factory(path) as database:
        store = SqlStore(database, entry_ids=EntryIdScheme("httk.test", "1"), entry_records=declarations)
        if bulk:
            with store.bulk_ingest(finalize="deferred") as ingest:
                provisional = [ingest.save(record) for record in records]
            saved = [
                (type(record), ingest.resolved_sid(type(record), key), content_id(record))
                for record, key in zip(records, provisional, strict=True)
            ]
        else:
            saved = [(type(record), store.save(record), content_id(record)) for record in records]
        assert len({identity for _, _, identity in saved}) == 6
    with factory(path) as database:
        store = SqlStore(database, entry_ids=EntryIdScheme("httk.test", "1"), entry_records=declarations)
        for record_type, key, identity in saved:
            assert content_id(store.fetch(record_type, key, eager=True)) == identity
        for record_type, count in (
            (BarePrototypeRecord, 1),
            (BareProtostructureRecord, 1),
            (PrototypeRecord, 2),
            (ProtostructureRecord, 2),
        ):
            searcher = store.searcher()
            searcher.variable(record_type)
            assert searcher.count() == count
