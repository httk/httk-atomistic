"""Tests from ``test_torsion_records.py`` that need *httk-store*."""

import json
from typing import Any

import httk.store  # noqa: F401  (a missing sibling fails collection)
import pytest
from httk.core.storage import content_id
from test_bond_network_records import RECORDS, _record_type
from test_bond_network_records_integration import store  # noqa: F401  (the fixture)
from test_torsion_records import _torsions, _variants

from httk.atomistic.storage.records import (
    _structure_from_record,
)


# ---------------------------------------------------------------------------------------------
# stores
# ---------------------------------------------------------------------------------------------
def test_a_store_round_trips_torsions_of_every_record_kind(store: Any) -> None:  # noqa: F811
    for value in _variants().values():
        sid = store.save(value)
        for fetched in (store.fetch(_record_type(value), sid, eager=True), store.fetch(_record_type(value), sid)):
            back = _structure_from_record(fetched)
            assert back == value and _torsions(back) == _torsions(value)
            assert content_id(fetched) == content_id(value)


@pytest.mark.parametrize("backend", ["sqlite", "duckdb"])
def test_a_deferred_bulk_ingest_stores_torsions(backend: str) -> None:
    pytest.importorskip("sqlalchemy")
    if backend == "duckdb":
        pytest.importorskip("duckdb_engine")
    from httk.store import Backend, EntryIdScheme, SqlStore

    values = list(_variants().values())
    with getattr(Backend, backend)() as database:
        target = SqlStore(database, entry_ids=EntryIdScheme("httk.test", "1"), entry_records=RECORDS)
        with target.bulk_ingest(finalize="deferred") as ingest:
            provisional = [ingest.save(value) for value in values]
        for value, sid in zip(values, provisional, strict=True):
            record_type = _record_type(value)
            back = _structure_from_record(target.fetch(record_type, ingest.resolved_sid(record_type, sid), eager=True))
            assert back == value and _torsions(back) == _torsions(value)


def test_the_torsion_fields_are_an_additive_upgrade() -> None:
    """A layout without the torsion fields and table (stage 1) upgrades to this one additively."""
    from httk.store.storage_layout import (
        AdditiveUpgradePlan,
        classify_schema_upgrade,
        normalize_entry_records,
        schema_fingerprint_json,
    )

    current = schema_fingerprint_json(normalize_entry_records(RECORDS))
    before = json.loads(current)
    del before["tables"]["atomistic_bond_torsions"]
    for table in before["tables"].values():
        for name in ("torsions", "torsions_source"):
            table["fields"].pop(name, None)
    plan = classify_schema_upgrade(json.dumps(before), current)
    assert isinstance(plan, AdditiveUpgradePlan), plan
    assert {table: [column.name for column in columns] for table, columns in plan.added_columns.items()} == {
        "atomistic_asu_structure": ["torsions_sid", "torsions_source_sid"],
        "atomistic_fundamental_domain_structure": ["torsions_sid", "torsions_source_sid"],
        "atomistic_unitcell_bond_network": ["torsions_sid"],
        "atomistic_unitcell_structure": ["torsions_source_sid"],
    }
