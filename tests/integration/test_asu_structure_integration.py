"""Tests from ``test_asu_structure.py`` that need *httk-store*."""

import httk.store  # noqa: F401  (a missing sibling fails collection)
import pytest
from test_asu_structure import CUBIC, NO_PARAMETERS, F, _species

from httk.atomistic import (
    Assembly,
    ASUStructure,
    StructureEntryProvider,
    UnitcellStructureView,
    WyckoffSite,
)


def test_native_assemblies_are_servable_without_expansion() -> None:
    correlated = ASUStructure(
        CUBIC,
        225,
        [WyckoffSite("a", NO_PARAMETERS, "Na")],
        _species("Na"),
        assemblies=(Assembly(((0,),), (1,)),),
    )

    assert correlated.assemblies == (Assembly(((0,),), (1,)),)
    assert correlated.composition.amounts == (("Na", F(4)),)
    (entry,) = list(StructureEntryProvider({"correlated": correlated}).records("structures"))
    assert entry["assemblies"] == [{"sites_in_groups": [[0]], "group_probabilities": [1.0]}]

    pytest.importorskip("sqlalchemy")
    from httk.store import Backend, EntryIdScheme, SqlStore

    with Backend.sqlite() as database:
        SqlStore(database, entry_ids=EntryIdScheme("httk.test", "1"), entry_records={}).save(correlated)

    with pytest.raises(ValueError, match="assembly correlations"):
        _ = UnitcellStructureView(correlated).assemblies
