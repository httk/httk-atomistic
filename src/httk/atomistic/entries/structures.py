"""Project atomistic structures onto the neutral OPTIMADE entry-provider contract."""

import io
import os
import urllib.request
from collections.abc import Iterable, Mapping
from typing import Any, Self

import httk.core
from httk.core import (
    EntryProvider,
    EntryTypeDefinition,
    PropertyDefinition,
    load_entry_type_definition,
)
from httk.core.datastream import BytestreamBackend, BytestreamView, TextstreamBackend, TextstreamView
from httk.core.optimade import IncompleteOptimadeResourceError

from httk.atomistic.entries._payloads import assemblies_payload, species_payload
from httk.atomistic.entries.bonds import BOND_PROPERTY_KEYS, bond_definitions, bond_properties
from httk.atomistic.entries.charge import CHARGE_PROPERTY_KEYS, charge_definitions, charge_properties
from httk.atomistic.entries.counts import COUNT_PROPERTY_KEYS, count_definitions, count_properties
from httk.atomistic.entries.moments import MOMENT_PROPERTY_KEYS, moment_definitions, moment_properties
from httk.atomistic.entries.precision import PRECISION_PROPERTY_KEYS, precision_definitions, precision_properties
from httk.atomistic.entries.symmetry import (
    SETTING_PROPERTY_KEYS,
    SYMMETRY_PROPERTY_KEYS,
    setting_definitions,
    symmetry_properties,
)
from httk.atomistic.models.structure.asu import FundamentalDomainStructure
from httk.atomistic.models.structure.like import StructureLike
from httk.atomistic.models.structure.unitcell import UnitcellStructure

__all__ = ["StructureEntry", "StructureEntryProvider"]


def _structures_definition() -> EntryTypeDefinition:
    """Return the vendored OPTIMADE v1.3 ``structures`` definition."""
    return load_entry_type_definition("https://schemas.optimade.org/defs/v1.3/entrytypes/optimade/structures")


# All four common entry properties and all 26 structure-specific properties in
# OPTIMADE v1.3 section 8.2. Keeping this explicit makes omissions at the provider
# boundary visible in review and tests.
_STANDARD_PROPERTY_NAMES: tuple[str, ...] = (
    "id",
    "type",
    "immutable_id",
    "last_modified",
    "elements",
    "nelements",
    "elements_ratios",
    "chemical_formula_descriptive",
    "chemical_formula_reduced",
    "chemical_formula_hill",
    "chemical_formula_anonymous",
    "dimension_types",
    "nperiodic_dimensions",
    "lattice_vectors",
    "space_group_symmetry_operations_xyz",
    "space_group_symbol_hall",
    "space_group_symbol_hermann_mauguin",
    "space_group_symbol_hermann_mauguin_extended",
    "space_group_it_number",
    "cartesian_site_positions",
    "fractional_site_positions",
    "site_coordinate_span",
    "site_coordinate_span_description",
    "nsites",
    "species_at_sites",
    "species",
    "assemblies",
    "wyckoff_positions",
    "structure_features",
    "optimization_type",
)
_STANDARD_PROPERTY_SET = frozenset(_STANDARD_PROPERTY_NAMES)
_STANDARD_STRUCTURE_NAMES = _STANDARD_PROPERTY_NAMES[4:]


class StructureEntry:
    """Define the non-instantiable OPTIMADE structure entry family."""

    type = "structures"
    definition_id = "https://schemas.optimade.org/defs/v1.3/entrytypes/optimade/structures"

    def __new__(cls, *args: Any, **kwargs: Any) -> Self:
        raise TypeError("StructureEntry is a logical entry family; store a structure representation directly")

    @classmethod
    def entry_type_definition(cls) -> EntryTypeDefinition:
        """Load the standard structure definition with atomistic extensions.

        :return: The extended OPTIMADE ``structures`` definition.
        """
        return (
            _structures_definition()
            .extended(setting_definitions())
            .extended(precision_definitions())
            .extended(charge_definitions())
            .extended(count_definitions())
            .extended(moment_definitions())
            .extended(bond_definitions())
        )


def _as_structure(obj: StructureLike) -> Any:
    """Normalize accepted convenience inputs to the common structure property layer."""
    from httk.atomistic.models.structure.backend import StructureBackend
    from httk.atomistic.models.structure.numeric import NumericUnitcellStructure
    from httk.atomistic.models.structure.unitcell_view import UnitcellStructureView
    from httk.atomistic.storage.records import (
        ASUStructureRecord,
        FundamentalDomainStructureRecord,
        NumericUnitcellStructureRecord,
        UnitcellStructureRecord,
        _domain_structure_from_record,
    )

    datastreamish = isinstance(
        obj,
        (
            httk.core.DatastreamURL,
            str,
            os.PathLike,
            urllib.request.Request,
            bytes,
            bytearray,
            io.IOBase,
            TextstreamBackend,
            TextstreamView,
            BytestreamBackend,
            BytestreamView,
        ),
    ) or callable(getattr(obj, "resolve", None))
    if datastreamish:
        backend = obj if isinstance(obj, StructureBackend) else StructureBackend._select_backend(obj)
        resolver = getattr(backend, "resolve", None)
        return resolver() if callable(resolver) else backend

    if isinstance(obj, (UnitcellStructureRecord, NumericUnitcellStructure, NumericUnitcellStructureRecord)):
        return UnitcellStructureView(obj)
    if isinstance(obj, (FundamentalDomainStructureRecord, ASUStructureRecord)):
        obj = _domain_structure_from_record(obj)
    if isinstance(obj, FundamentalDomainStructure):
        # Representation is semantic: do not expand a fundamental domain merely because
        # it is being served. Its composition already accounts for orbit multiplicities.
        return obj
    if isinstance(obj, (tuple, list)):
        components: tuple[Any, ...] = tuple(obj)
        return UnitcellStructure(*components)
    return obj


def _structure_projection(structure: Any) -> dict[str, Any]:
    """Return every standard structure property as a JSON-compatible value."""

    def numeric_matrix(value: Any) -> Any:
        if value is None:
            return None
        return [None if row is None else [float(item) for item in row] for row in value]

    composition = structure.composition
    # Provider-backed fields are authoritative at this boundary; ``composition`` only
    # decides whether the composition block is complete enough to serve.
    composition_values = (
        {
            "elements": list(structure.elements) if structure.elements is not None else None,
            "nelements": structure.nelements,
            # Preserve a source backend's accepted central values at the response
            # boundary.  ``composition.elements_ratios`` is normalized for formula
            # derivation and exact query comparison, but normalizing an imprecise
            # remote OPTIMADE value here would silently rewrite its measurement.
            "elements_ratios": [float(value) for value in structure.elements_ratios],
            "chemical_formula_reduced": structure.chemical_formula_reduced,
            "chemical_formula_anonymous": structure.chemical_formula_anonymous,
        }
        if composition.complete
        else {
            "elements": None,
            "nelements": None,
            "elements_ratios": None,
            "chemical_formula_reduced": None,
            "chemical_formula_anonymous": None,
        }
    )

    values: dict[str, Any] = {
        **composition_values,
        "chemical_formula_descriptive": structure.chemical_formula_descriptive,
        "chemical_formula_hill": structure.chemical_formula_hill,
        "dimension_types": None if structure.dimension_types is None else list(structure.dimension_types),
        "nperiodic_dimensions": structure.nperiodic_dimensions,
        "lattice_vectors": numeric_matrix(structure.lattice_vectors),
        "cartesian_site_positions": numeric_matrix(structure.cartesian_site_positions),
        "site_coordinate_span": structure.site_coordinate_span,
        "site_coordinate_span_description": structure.site_coordinate_span_description,
        "nsites": len(structure.domain_sites)
        if isinstance(structure, FundamentalDomainStructure)
        else structure.nsites,
        "species_at_sites": (
            list(structure.domain_species_at_sites)
            if isinstance(structure, FundamentalDomainStructure)
            else list(structure.species_at_sites)
        ),
        "species": [species_payload(value) for value in structure.species],
        "assemblies": assemblies_payload(structure.assemblies),
        "structure_features": list(structure.structure_features),
        "optimization_type": structure.optimization_type,
    }

    # Standard symmetry is part of the common property layer. In particular, direct
    # projection preserves fundamental-domain/ASU site counts, coordinates and Wyckoff
    # positions instead of silently expanding them to a unit cell.
    for name in SYMMETRY_PROPERTY_KEYS:
        value = getattr(structure, name)
        if name == "fractional_site_positions":
            value = numeric_matrix(value)
        values[name] = list(value) if isinstance(value, tuple) else value

    # ``fractional_site_positions`` is included by the symmetry projection above. Assert
    # completeness here so adding a standard property cannot silently create a sparse row.
    missing: set[str] = set(_STANDARD_STRUCTURE_NAMES)
    missing.difference_update(values)
    if missing:  # pragma: no cover - a maintenance assertion
        raise AssertionError(f"incomplete OPTIMADE structure projection: {sorted(missing)!r}")
    return values


class StructureEntryProvider(EntryProvider):
    """Serve complete OPTIMADE v1.3 structure records from atomistic structures.

    A mapping keeps the convenient ``{"example": structure}`` form and its explicit
    served ids. An iterable of natural structures uses each representation's structural
    content id. Entry metadata lives on the structures themselves.

    Custom properties may extend the schema, but standard OPTIMADE fields are a pure
    projection of the entry and structure and cannot be replaced by custom values.

    :param entries: Entries keyed by explicit ids, or entries whose ids are derived from their
        representations; explicit entries may be ``None``.
    :param extra_definitions: Additional property definitions to expose.
    :param properties: Per-entry custom property values validated against the definition.
    """

    def __init__(
        self,
        entries: Mapping[str, StructureLike | None] | Iterable[StructureLike],
        *,
        extra_definitions: Mapping[str, PropertyDefinition] | None = None,
        properties: Mapping[str, Mapping[str, Any]] | None = None,
    ) -> None:
        normalized: dict[str, StructureLike | None] = {}
        if isinstance(entries, Mapping):
            for raw_id, value in entries.items():
                entry_id = str(raw_id)
                if not entry_id:
                    raise ValueError("StructureEntryProvider ids must be non-empty strings")
                normalized[entry_id] = value
        else:
            for structure in entries:
                candidate_id = getattr(structure, "id", None)
                if not isinstance(candidate_id, str) or not candidate_id:
                    raise TypeError("iterable StructureEntryProvider input must contain structures with an id")
                entry_id = candidate_id
                if entry_id in normalized:
                    raise ValueError(f"duplicate structure id: {entry_id!r}")
                normalized[entry_id] = structure
        self._entries = normalized

        self._extra_definitions = dict(extra_definitions or {})
        definition_clashes = sorted(_STANDARD_PROPERTY_SET.intersection(self._extra_definitions))
        if definition_clashes:
            raise ValueError(
                "custom definitions may not override standard OPTIMADE structure properties: "
                + ", ".join(definition_clashes)
            )

        self._properties = {str(entry_id): dict(values) for entry_id, values in (properties or {}).items()}
        used_names = sorted({name for values in self._properties.values() for name in values})
        value_clashes = sorted(_STANDARD_PROPERTY_SET.intersection(used_names))
        if value_clashes:
            raise ValueError(
                "custom values may not override standard OPTIMADE structure properties: " + ", ".join(value_clashes)
            )
        described = self._definition().properties
        offenders = [name for name in used_names if name not in described]
        if offenders:
            raise ValueError(
                "StructureEntryProvider was given properties not described by its (extended) definition: "
                + ", ".join(offenders)
                + ". Add them via extra_definitions (custom names need a registered prefix)."
            )
        self._property_names = used_names

    def _definition(self) -> EntryTypeDefinition:
        definition = StructureEntry.entry_type_definition()
        if self._extra_definitions:
            definition = definition.extended(self._extra_definitions)
        return definition

    def entry_types(self) -> Mapping[str, EntryTypeDefinition]:
        """Return the structure entry type served by this provider.

        :return: The ``structures`` entry-type definition.
        """
        return {"structures": self._definition()}

    def property_keys(self, entry_type: str) -> Mapping[str, str]:
        """Map served structure properties to storage keys.

        :param entry_type: The entry type to inspect.
        :return: Served-property to storage-key mappings.
        :raises KeyError: If ``entry_type`` is not ``structures``.
        """
        if entry_type != "structures":
            raise KeyError("StructureEntryProvider serves only the 'structures' entry type.")
        property_keys = {name: ("__id" if name == "id" else name) for name in _STANDARD_PROPERTY_NAMES}
        property_keys.update({name: name for name in SETTING_PROPERTY_KEYS})
        property_keys.update({name: name for name in PRECISION_PROPERTY_KEYS})
        property_keys.update({name: name for name in CHARGE_PROPERTY_KEYS})
        property_keys.update({name: name for name in COUNT_PROPERTY_KEYS})
        property_keys.update({name: name for name in MOMENT_PROPERTY_KEYS})
        property_keys.update({name: name for name in BOND_PROPERTY_KEYS})
        property_keys.update({name: name for name in self._property_names})
        return property_keys

    def records(self, entry_type: str) -> Iterable[Mapping[str, Any]]:
        """Project the provider's structures into OPTIMADE records.

        ``None`` entries produce rows with null structure properties, and so do CIF blocks and
        structures and their records, which are not converted while serving (with ``structure_features``
        ``[]``).

        :param entry_type: The entry type to project.
        :return: The projected records.
        :raises KeyError: If ``entry_type`` is not ``structures``.
        """
        from httk.atomistic.io.cif.cif_items import CIFBlock
        from httk.atomistic.storage.cif_record import CIFStructureRecord

        if entry_type != "structures":
            raise KeyError("StructureEntryProvider serves only the 'structures' entry type.")
        records: list[dict[str, Any]] = []
        for entry_id, value in self._entries.items():
            # A CIF block is served as stored, never converted: a null row without features.
            cif = isinstance(value, (CIFBlock, CIFStructureRecord))
            structure = None if value is None or cif else _as_structure(value)
            # A bare CIFStructure has no entry metadata; its record does.
            metadata: Any = value if isinstance(value, CIFStructureRecord) else None if cif else structure
            record: dict[str, Any] = {
                "__id": entry_id,
                "type": StructureEntry.type,
                "immutable_id": None if metadata is None else metadata.immutable_id,
                "last_modified": (
                    None if metadata is None or metadata.last_modified is None else metadata.last_modified.isoformat()
                ),
            }
            if structure is None:
                record.update({name: None for name in _STANDARD_STRUCTURE_NAMES})
                record.update(symmetry_properties(None))
                record.update(precision_properties(None))
                record.update(charge_properties(None))
                record.update(count_properties(None))
                record.update(moment_properties(None))
                record.update(bond_properties(None))
                if cif:
                    record["structure_features"] = []
            else:
                record.update(_structure_projection(structure))
                # Provider-specific setting/precision fields remain extensions to the
                # standard projection and preserve their existing null behavior.
                record.update({name: value for name, value in symmetry_properties(structure).items() if name[0] == "_"})
                try:
                    record.update(precision_properties(structure))
                except IncompleteOptimadeResourceError:
                    if structure.site_coordinate_span in {"unit_cell", "molecular_unit_cell"}:
                        raise
                    record.update({name: None for name in PRECISION_PROPERTY_KEYS})
                try:
                    record.update(charge_properties(structure))
                except IncompleteOptimadeResourceError:
                    record.update({name: None for name in CHARGE_PROPERTY_KEYS})
                try:
                    record.update(count_properties(structure))
                except IncompleteOptimadeResourceError:
                    record.update({name: None for name in COUNT_PROPERTY_KEYS})
                try:
                    record.update(moment_properties(structure))
                except IncompleteOptimadeResourceError:
                    if structure.site_coordinate_span in {"unit_cell", "molecular_unit_cell"}:
                        raise
                    record.update({name: None for name in MOMENT_PROPERTY_KEYS})
                record.update(bond_properties(structure, entry=entry_id))
            entry_properties = self._properties.get(entry_id, {})
            for name in self._property_names:
                record[name] = entry_properties.get(name)
            records.append(record)
        return records
