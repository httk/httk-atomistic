"""Tests from ``test_structure_bonds.py`` that need *httk-store*."""

import httk.core
import httk.store  # noqa: F401  (a missing sibling fails collection)
import pytest
from httk.core.storage import content_id
from test_structure_bonds import C, _diamond

from httk.atomistic import (
    ASUStructure,
    ASUStructureRecord,
)
from httk.atomistic.entries.structures import StructureEntry
from httk.atomistic.storage.records import (
    _domain_structure_from_record,
)


def test_a_store_keeps_no_network_an_empty_network_and_a_network_apart() -> None:
    pytest.importorskip("sqlalchemy")
    from httk.store import Backend, EntryIdScheme, SqlStore

    diamond = _diamond("227:2")
    args = (diamond.cell, diamond.spacegroup, diamond.wyckoff_sites, [C])
    values = (ASUStructure(*args), ASUStructure(*args, bonds=[]), diamond)
    with Backend.sqlite() as database:
        store = SqlStore(
            database, entry_ids=EntryIdScheme("httk.test", "1"), entry_records={StructureEntry: ASUStructureRecord}
        )
        fetched = [store.fetch(ASUStructureRecord, store.save(value), eager=True) for value in values]
    assert [record.bonds is None for record in fetched] == [True, False, False]
    for value, record in zip(values, fetched, strict=True):
        assert content_id(record) == content_id(value)
        assert _domain_structure_from_record(record) == value
