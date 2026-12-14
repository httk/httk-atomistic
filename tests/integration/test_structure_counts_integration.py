"""Tests from ``test_structure_counts.py`` that need *httk-store*."""

from collections import Counter
from typing import Any

import httk.store  # noqa: F401  (a missing sibling fails collection)
import pytest
from test_structure_counts import _SOURCES, _bi_asu, _counts

from httk.atomistic import (
    ChemicalComposition,
    Spacegroup,
    StructureEntry,
    StructureEntryProvider,
)


def _live_and_stored(source: Any) -> tuple[tuple[object, object], tuple[object, object]]:
    from httk.store import Backend, EntryIdScheme, SqlStore
    from httk.store.backend.sql import stored_property_sql_plan

    from httk.atomistic import ASUStructureRecord

    (live,) = _counts(StructureEntryProvider({"x": source}).records("structures"), "__id").values()
    with Backend.sqlite() as database:
        store = SqlStore(
            database, entry_ids=EntryIdScheme("httk.test", "1"), entry_records={StructureEntry: ASUStructureRecord}
        )
        store.save(source)
        ((stored, _),) = Counter(
            (row["_httk_natoms"], row["_httk_nformula_units"])
            for row in stored_property_sql_plan(store, StructureEntry).records()
        ).items()
    return live, stored


def test_stored_backings_serve_the_same_counts_without_expansion() -> None:
    from httk.store import Backend, EntryIdScheme, SqlStore
    from httk.store.backend.sql import stored_property_sql_plan
    from httk.store.query.optimade_filters import FilterTranslationError

    from httk.atomistic import ASUStructureRecord, FundamentalDomainStructureRecord, UnitcellStructureRecord

    database = Backend.sqlite()
    with database:
        store = SqlStore(
            database,
            entry_ids=EntryIdScheme("httk.test", "1"),
            entry_records={
                StructureEntry: (UnitcellStructureRecord, FundamentalDomainStructureRecord, ASUStructureRecord)
            },
        )
        for source in _SOURCES.values():
            if source is not None:
                store.save(source)
        plan = stored_property_sql_plan(store, StructureEntry)
        served = Counter(
            (row["site_coordinate_span"], row["_httk_natoms"], row["_httk_nformula_units"]) for row in plan.records()
        )
        assert served == Counter({("asymmetric_unit", 8, 4): 1, ("unit_cell", 8, 4): 1, ("unit_cell", None, None): 2})
        # The definitions declare query-support none: filtering is not implemented.
        with pytest.raises(FilterTranslationError):
            plan.filter_searchers("_httk_natoms = 8")


def test_volume_changing_setting_transform_counts_the_own_cell() -> None:
    # 166 hexagonal axes: Wyckoff 3a; the rhombohedral own cell holds one of those three atoms.
    assert _live_and_stored(_bi_asu()) == ((3, 3), (3, 3))
    rhombohedral = _bi_asu(transform=Spacegroup.from_setting("166:R").transform_from_standard)
    assert _live_and_stored(rhombohedral) == ((1, 1), (1, 1))


def test_stored_domain_with_declared_composition_serves_null_counts() -> None:
    # Accepted ceiling: the stored domain path sums the normalized composition, which a
    # declared composition replaces, so it serves null rather than expanding at serve time.
    source = _bi_asu(chemical_composition=ChemicalComposition({"Bi": 3}, mode="full"))
    assert _live_and_stored(source) == ((3, 3), (None, None))
