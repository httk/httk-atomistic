"""Tests from ``test_moment_entries.py`` that need *httk-store*."""

import httk.store  # noqa: F401  (a missing sibling fails collection)
from test_moment_entries import _structure

from httk.atomistic import (
    CartesianSiteMoments,
    StructureEntryProvider,
)


def test_moment_record_validates_when_httk_store_is_available() -> None:
    from httk.store.validation import validate_record

    provider = StructureEntryProvider({"x": _structure(CartesianSiteMoments([[1, 2, 3], [-1, 0, 1]]))})
    keys = provider.property_keys("structures")
    row = next(iter(provider.records("structures")))
    validate_record(provider.entry_types()["structures"], {name: row[key] for name, key in keys.items()})
