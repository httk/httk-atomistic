"""Tests from ``test_bond_network_optimade.py`` that need *httk-serve* and *httk-store*."""

from fractions import Fraction as F
from typing import Any

import httk.core
import httk.serve.optimade
import httk.store  # noqa: F401  (a missing sibling fails collection)
import pytest
from httk.core.storage import stored_property_projections
from test_bond_network_optimade import (
    BONDS_ID,
    ILLUSTRATION,
    SERVED,
    STATED,
    _is_cell,
    _operations,
    _record,
    _resource,
    _row,
    _validate,
)
from test_bond_network_records import RECORDS, SHAPES_SOURCE, SOURCE, _rocksalt

from httk.atomistic import (
    ASUStructure,
    BondNetwork,
    FundamentalDomainStructure,
    OptimadeStructure,
    StructureEntryProvider,
    UnitcellStructureView,
)
from httk.atomistic.entries.bonds import (
    _check_bonds_value,
    bond_definitions,
    bond_properties,
)
from httk.atomistic.entries.structures import StructureEntry
from httk.atomistic.storage.records import (
    FundamentalDomainStructureRecord,
    UnitcellStructureRecord,
)


def _stored(record: Any) -> Any:
    """Save a record to an SQLite store and serve ``_httk_bonds`` from the fetched record."""
    pytest.importorskip("sqlalchemy")
    from httk.store import Backend, EntryIdScheme, SqlStore

    with Backend.sqlite() as database:
        store = SqlStore(database, entry_ids=EntryIdScheme("httk.test", "1"), entry_records=RECORDS)
        fetched = store.fetch(type(record), store.save(record))
        return stored_property_projections(type(record))["_httk_bonds"].response(fetched)


@pytest.mark.parametrize("name", SERVED)
def test_the_served_value_validates_through_the_provider_and_the_store(name: str) -> None:
    structure = SERVED[name]()
    assert structure.bonds is not None
    row = _row(structure)
    value = row["_httk_bonds"]
    _validate(value)
    _check_bonds_value(value, row["nsites"], _operations(row), cell=_is_cell(row))
    assert value == bond_properties(structure)["_httk_bonds"]
    assert value["source"] == bond_properties(structure)["_httk_bonds"]["source"]
    if structure.bonds.torsions is None:  # a network without torsions serves the two new keys as null
        assert value["torsions"] is None and value["torsions_source"] is None
    else:
        assert value["torsions"]["angles"] == [row.angle for row in structure.bonds.torsions]
        source = structure.bonds.torsions_source or structure.bonds.source
        assert source is not None and value["torsions_source"] == {
            "description": source.description,
            "software": source.software,
            "version": source.version,
            "uri": source.uri,
        }
    stored = _stored(_record(structure))
    _validate(stored)
    assert stored == value
    if isinstance(structure, ASUStructure):  # the fundamental-domain record serves the same value
        domain = FundamentalDomainStructure(
            structure.cell,
            structure.spacegroup,
            structure.wyckoff_sites,
            structure.species,
            structure.transform,
            structure.coordinate_precision,
            bonds=structure.bonds,
        )
        assert isinstance(_record(domain), FundamentalDomainStructureRecord)
        from_domain = _stored(_record(domain))
        _validate(from_domain)
        assert from_domain == value
    from httk.store.validation import validate_record

    provider = StructureEntryProvider({"x": structure})
    keys = provider.property_keys("structures")
    validate_record(provider.entry_types()["structures"], {name: row[key] for name, key in keys.items()})


def test_the_definition_accepts_the_illustration_and_rejects_unknown_symbols() -> None:
    from httk.store.validation import PropertyValidationError, validate_property

    definition = bond_definitions()["_httk_bonds"]
    validate_property(definition, ILLUSTRATION)
    validate_property(definition, {**ILLUSTRATION, "shapes": {**ILLUSTRATION["shapes"], "pair_rows": [None]}})
    validate_property(definition, {**ILLUSTRATION, "shapes": {"sites": [1], "symbols": ["SAPR8"]}})
    validate_property(definition, {**ILLUSTRATION, "shapes": {"sites": [1], "symbols": ["I"]}})
    stated = {**ILLUSTRATION, "torsions": STATED, "torsions_source": {"software": "x"}}
    validate_property(definition, stated)
    validate_property(definition, {**stated, "torsions": {**STATED, "symbols": None, "angle_uncertainties": None}})
    for wrong in (
        {**STATED, "symbols": ["G", None]},
        {**STATED, "angles": [200.0, None]},
        {**STATED, "angle_uncertainties": [0.0, None]},
        {key: value for key, value in STATED.items() if key != "symbols"},
    ):
        with pytest.raises(PropertyValidationError):
            validate_property(definition, {**stated, "torsions": wrong})
    for wrong in (
        {**ILLUSTRATION, "shapes": {"sites": [1], "symbols": ["I2"]}},
        {**ILLUSTRATION, "shapes": {"sites": [1], "symbols": ["I5"]}},  # not in the enum: irregular is plain I
        {**ILLUSTRATION, "shapes": {"sites": [1], "symbols": [None]}},
        {**ILLUSTRATION, "shapes": {"symbols": ["OC6"]}},
        {**ILLUSTRATION, "pairs": [[1, 2, 0, 0, 0, "0"]]},
        {**ILLUSTRATION, "pairs": [{"site": 1, "partner": 2, "operation_xyz": "x,y,z"}]},
        {**ILLUSTRATION, "source": "text"},
        {**ILLUSTRATION, "shapes_source": 7},
    ):
        with pytest.raises(PropertyValidationError):
            validate_property(definition, wrong)


# ---------------------------------------------------------------------------------------------
# serving through httk-serve, and reading back
# ---------------------------------------------------------------------------------------------
@pytest.fixture
def client() -> Any:
    pytest.importorskip("starlette")
    from httk.serve.optimade import adapter_from_stores, create_asgi_app
    from httk.store import Backend, EntryIdScheme, SqlStore
    from httk.store.backend.sql import StoredEntrySource
    from starlette.testclient import TestClient

    with Backend.sqlite() as database:
        store = SqlStore(database, entry_ids=EntryIdScheme("httk.test", "1"), entry_records=RECORDS)
        store.save(SERVED["a unit cell"]())
        store.save(_rocksalt())
        store.save(UnitcellStructureView(_rocksalt(F(560, 100))).unview()._with_bonds(None))
        adapter = adapter_from_stores([StoredEntrySource(store, StructureEntry, "bonds")])
        assert "_httk_bonds" not in adapter.schema.default_response_fields["structures"]
        with TestClient(create_asgi_app(adapter, baseurl="http://testserver"), base_url="http://testserver") as http:
            listed = http.get("/v1/structures", params={"response_fields": "site_coordinate_span,_httk_bonds"}).json()
            names = {
                "domain"
                if item["attributes"]["site_coordinate_span"] == "asymmetric_unit"
                else "plain"
                if item["attributes"]["_httk_bonds"] is None
                else "cell": item["id"]
                for item in listed["data"]
            }
            assert len(names) == 3
            yield http, names


def test_the_default_response_omits_bonds_and_response_fields_returns_them(client: Any) -> None:
    http, names = client
    default = http.get("/v1/structures").json()
    assert default["data"] and all("_httk_bonds" not in item["attributes"] for item in default["data"])
    asked = http.get("/v1/structures", params={"response_fields": "_httk_bonds"}).json()
    served = {item["id"]: item["attributes"]["_httk_bonds"] for item in asked["data"]}
    assert served[names["plain"]] is None
    for key in ("cell", "domain"):
        _validate(served[names[key]])
        assert served[names[key]]["pairs"]
    info = http.get("/v1/info/structures").json()
    assert info["data"]["properties"]["_httk_bonds"]["$id"] == BONDS_ID


def test_the_dimensions_filter_through_the_served_api(client: Any) -> None:
    http, names = client

    def found(filter_string: str) -> set[str]:
        response = http.get("/v1/structures", params={"filter": filter_string})
        assert response.status_code == 200, response.text
        return {item["id"] for item in response.json()["data"]}

    assert found("_httk_bonds.dimensions HAS 3") == {names["cell"], names["domain"]}
    assert found("_httk_bonds.dimensions HAS 2 AND NOT _httk_bonds.dimensions HAS 3") == set()
    assert found("_httk_bonds.dimensions HAS ONLY 0") == set()
    assert found("_httk_bonds.dimensions IS UNKNOWN") == {names["plain"]}
    asked = http.get("/v1/structures", params={"response_fields": "_httk_bonds"}).json()
    assert {item["id"]: (item["attributes"]["_httk_bonds"] or {}).get("dimensions") for item in asked["data"]} == {
        names["cell"]: [3],
        names["domain"]: [3],
        names["plain"]: None,
    }


def test_a_served_unit_cell_reads_back_with_its_network_and_sources(client: Any) -> None:
    http, names = client
    expected = SERVED["a unit cell"]().bonds
    read = OptimadeStructure(_resource(http, names["cell"]))
    assert read.bonds == expected
    assert (read.bonds.source, read.bonds.shapes_source) == (SOURCE, SHAPES_SOURCE)
    assert UnitcellStructureView(read).bonds == expected
    assert OptimadeStructure(_resource(http, names["domain"])).bonds is None  # read-back of a domain span is deferred
    assert OptimadeStructure(_resource(http, names["plain"])).bonds is None


# ---------------------------------------------------------------------------------------------
# torsion statements: reading back
# ---------------------------------------------------------------------------------------------
def test_human_torsions_on_a_unit_cell_survive_serving_reading_and_storing() -> None:
    """Statements of every kind: served, read back, stored and fetched, equal with their source at every step."""
    pytest.importorskip("starlette")
    from httk.serve.optimade import adapter_from_stores, create_asgi_app
    from httk.store import Backend, EntryIdScheme, SqlStore
    from httk.store.backend.sql import StoredEntrySource
    from starlette.testclient import TestClient
    from test_torsion_records import TORSIONS_SOURCE, _cell_rows, _stated

    from httk.atomistic.storage.records import _structure_from_record

    cell = _stated(UnitcellStructureView(_rocksalt()).unview(), _cell_rows())
    expected = cell.bonds
    assert {row.symbol for row in expected.torsions} == {"g", None, "-sc", "none"}
    ids = EntryIdScheme("httk.test", "1")

    def steps(network: BondNetwork | None) -> tuple[object, ...]:
        assert network is not None
        return network, network.torsions, network.torsions_source

    with Backend.sqlite() as database:
        served = SqlStore(database, entry_ids=ids, entry_records=RECORDS)
        served.save(cell)
        adapter = adapter_from_stores([StoredEntrySource(served, StructureEntry, "bonds")])
        with TestClient(create_asgi_app(adapter, baseurl="http://testserver"), base_url="http://testserver") as http:
            (item,) = http.get("/v1/structures").json()["data"]
            read = OptimadeStructure(_resource(http, item["id"]))
            assert steps(read.bonds) == steps(expected)
    view = UnitcellStructureView(read).unview()
    assert steps(view.bonds) == steps(expected) and view.bonds.torsions_source == TORSIONS_SOURCE
    with Backend.sqlite() as database:
        again = SqlStore(database, entry_ids=ids, entry_records=RECORDS)
        back = _structure_from_record(again.fetch(UnitcellStructureRecord, again.save(view), eager=True))
    assert steps(back.bonds) == steps(expected)
