"""Tests from ``test_trajectory_entries.py`` that need *httk-store*."""

import httk.store  # noqa: F401  (a missing sibling fails collection)
from test_trajectory_entries import _served, _trajectory

from httk.atomistic import (
    TrajectoryEntryProvider,
)


def test_trajectory_provider_rows_validate_against_extended_definition() -> None:
    from httk.store.validation import validate_record

    provider = TrajectoryEntryProvider({"md": _trajectory()}, properties={"md": {"_httk_time_step": 1.0}})
    validate_record(provider.entry_types()["trajectories"], _served(provider))
