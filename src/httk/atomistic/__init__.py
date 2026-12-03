"""Provide crystal structure representations for httk v2.

Provides the UnitcellStructure domain and its component families (Cell, Sites, Species),
each following the httk-core view/backend pattern. A UnitcellStructure holds a ``cell``, a
``sites``, a tuple of ``species``, and a ``species_at_sites``; each component has a
class representation and a primitive representation convertible through views.

Crystal symmetry is modelled exactly over the rationals: :class:`Spacegroup` carries a
space-group *setting* with its symmetry operations and Wyckoff table, and
:class:`SettingTransform` relates any setting to the International Tables standard one,
so a structure in an arbitrary non-standard setting can be represented without loss.
The underlying tables ship in :mod:`httk.atomistic.data`.

Structures are classified exactly at several material-information levels (Formulatype, the
bare, bonding-net and refined prototype/protostructure families, Structuretype), and may carry
a covalent :class:`BondNetwork`. The atomistic file readers and writers (CIF/mCIF, VASP, Quantum
ESPRESSO, ABINIT, CP2K, LAMMPS, ``.httkstruct``) register with :func:`httk.core.load` and
:func:`httk.core.save` through ``httk.registry.io.atomistic``.
"""

# ruff: noqa: I001

from typing import Any

from httk.core.views import register_coercer, view_class_coercer

from httk.atomistic.models.cell.backend import CellBackend
from httk.atomistic.models.cell.cell import Cell
from httk.atomistic.models.cell.like import CellLike
from httk.atomistic.models.cell.params import CellParams
from httk.atomistic.models.cell.params_view import CellParamsView
from httk.atomistic.models.cell.plain import PlainCell
from httk.atomistic.models.cell.view import CellView
from httk.atomistic.models.sites.backend import SitesBackend
from httk.atomistic.models.sites.cartesian import CartesianSites
from httk.atomistic.models.sites.like import SitesLike
from httk.atomistic.models.sites.plain import PlainSites
from httk.atomistic.models.sites.sites import Sites
from httk.atomistic.models.sites.view import SitesView
from httk.atomistic.models.moments.backend import SiteMomentsBackend
from httk.atomistic.models.moments.cartesian import CartesianSiteMoments
from httk.atomistic.models.moments.cartesian_view import CartesianSiteMomentsView
from httk.atomistic.models.moments.collinear import CollinearSiteMoments
from httk.atomistic.models.moments.crystalaxis import CrystalAxisSiteMoments
from httk.atomistic.models.moments.crystalaxis_view import CrystalAxisSiteMomentsView
from httk.atomistic.models.moments.like import SiteMomentsLike
from httk.atomistic.models.species.backend import SpeciesBackend
from httk.atomistic.models.species.like import SpeciesLike
from httk.atomistic.models.species.plain import PlainSpecies
from httk.atomistic.models.species.plain_view import PlainSpeciesView
from httk.atomistic.models.species.species import Species
from httk.atomistic.models.species.view import SpeciesView
from httk.atomistic.integrations import (
    ASEAtoms,
    ASEAtomsProtocol,
    PymatgenStructure,
    PymatgenStructureProtocol,
    VASPStructure,
    VASPTrajectory,
)
from httk.atomistic.models.structure.asu import ASUStructure, FundamentalDomainStructure, WyckoffSite
from httk.atomistic.models.structure.asu_view import ASUStructureView
from httk.atomistic.models.structure.backend import StructureBackend
from httk.atomistic.models.structure.cif import CIFStructure, _coerce_cif_structure, read_cif_structures
from httk.atomistic.io.cif.cif_references import cif_references
from httk.atomistic.models.structure.comparison import same_crystal
from httk.atomistic.models.structure.datastream import DatastreamStructure
from httk.atomistic.models.structure.like import StructureLike
from httk.atomistic.models.structure.modulated import ModulatedStructure
from httk.atomistic.models.structure.network import BondNetwork, BondSource, SiteBond, SiteTorsion
from httk.atomistic.models.cell.numeric import NumericCell
from httk.atomistic.models.sites.numeric import NumericSites
from httk.atomistic.models.moments.numeric import NumericSiteMoments
from httk.atomistic.models.structure.numeric import NumericUnitcellStructure, _NumericStructureBackend
from httk.atomistic.models.structure.numeric_view import NumericUnitcellStructureView
from httk.atomistic.models.structure.optimade import OptimadeStructure
from httk.atomistic.models.structure.plain import PlainStructure
from httk.atomistic.models.structure.plain_view import PlainStructureView
from httk.atomistic.models.structure.semantics import StructureSymmetry
from httk.atomistic.models.structure.symops import SymopsStructure
from httk.atomistic.models.structure.unitcell import UnitcellStructure
from httk.atomistic.models.structure.unitcell_view import UnitcellStructureView
from httk.atomistic.models.trajectory import (
    JsonlTrajectory,
    PlainTrajectory,
    RecordTrajectory,
    Trajectory,
    TrajectoryLike,
    TrajectoryView,
)
from httk.atomistic.wavefunction import PlaneWaveFunctions, save_vesta, wavefunction_overlap
from httk.atomistic.entries.structures import StructureEntry, StructureEntryProvider
from httk.atomistic.entries.trajectories import TrajectoryEntry, TrajectoryEntryProvider
from httk.atomistic.storage.cif_record import CIFStructureRecord
from httk.atomistic.storage.import_records import (
    ASUStructureImportRecord,
    CIFStructureImportRecord,
    UnitcellStructureImportRecord,
)
from httk.atomistic.storage.records import (
    ASUStructureRecord,
    BarePrototypeRecord,
    BareProtostructureRecord,
    FundamentalDomainTemplateRecord,
    FundamentalDomainStructureRecord,
    NumericUnitcellStructureRecord,
    ProtonetBondRecord,
    ProtonetstructureRecord,
    ProtonettypeRecord,
    ProtostructureRecord,
    PrototypeRecord,
    UnitcellStructureRecord,
    validate_structure_record,
    ObservableSummaryRecord,
    TrajectoryRecord,
    WyckoffOccupationRecord,
)
from httk.atomistic.models.cell.record import RecordCell
from httk.atomistic.models.sites.record import RecordSites
from httk.atomistic.models.species.record import RecordSpecies
from httk.atomistic.models.structure.record import RecordStructure

# Formula imports must follow the structure imports: formula record/like modules pull in
# the storage stack, whose integration bridges depend on a fully initialized structure family.
from httk.atomistic.models.formula.anonymous_formula import AnonymousFormula
from httk.atomistic.models.formula.anonymous_formula_view import AnonymousFormulaView
from httk.atomistic.models.formula.formulatype import Formulatype
from httk.atomistic.models.formula.formulatype_string import FormulatypeString
from httk.atomistic.models.formula.formulatype_view import FormulatypeView
from httk.atomistic.models.formula.backend import ChemicalFormulaBackend
from httk.atomistic.models.formula.composition import Composition
from httk.atomistic.models.formula.composition_view import CompositionView
from httk.atomistic.models.formula.formula import ChemicalFormula
from httk.atomistic.models.formula.formula_string import FormulaString
from httk.atomistic.models.formula.formula_view import ChemicalFormulaView
from httk.atomistic.models.formula.like import ChemicalFormulaLike
from httk.atomistic.models.formula.plain import PlainComposition
from httk.atomistic.models.formula.record import RecordComposition
from httk.atomistic.models.formula.structure import StructureComposition

# Structuretype imports follow both structure and formula imports: the structuretype-to-formula
# bridge and adapter deliberately depend on the completed lower-level family registrations.
from httk.atomistic.models.structuretype.structuretype import Structuretype
from httk.atomistic.models.structuretype.view import StructuretypeView
from httk.atomistic.models.structuretype.anonymized import AnonymizedStructure
from httk.atomistic.models.structuretype.backend import StructuretypeBackend
from httk.atomistic.models.structuretype.like import StructuretypeLike
from httk.atomistic.models.structuretype.fundamental import ASUTemplate, FundamentalDomainTemplate
from httk.atomistic.models.structuretype.fundamental_view import FundamentalDomainTemplateView
from httk.atomistic.models.formula.wyckoff import WyckoffComposition

# Alias for discoverability; canonical name is Structuretype (see docs/prototypes.md).
AnonymousStructure = Structuretype
AnonymousStructureView = StructuretypeView
AnonymousStructureLike = StructuretypeLike

# Protostructure imports follow the structuretype block: the assigned-species
# classification family bridges through the completed formula and structure registrations.
from httk.atomistic.models.bareprotostructure.backend import BareProtostructureBackend
from httk.atomistic.models.bareprotostructure.bareprotostructure import BareProtostructure
from httk.atomistic.models.bareprotostructure.like import BareProtostructureLike
from httk.atomistic.models.bareprotostructure.view import BareProtostructureView
from httk.atomistic.models.bareprotostructure.label import BareProtostructureLabel
from httk.atomistic.models.bareprotostructure.label_string import BareProtostructureLabelString
from httk.atomistic.models.bareprotostructure.recognized import RecognizedBareProtostructure
from httk.atomistic.models.bareprotostructure.projected import ProjectedBareProtostructure
from httk.atomistic.models.protostructure.backend import ProtostructureBackend
from httk.atomistic.models.protostructure.label import ProtostructureLabel
from httk.atomistic.models.protostructure.like import ProtostructureLike
from httk.atomistic.models.protostructure.occupation import WyckoffOccupation
from httk.atomistic.models.protostructure.protostructure import Protostructure
from httk.atomistic.models.protostructure.view import ProtostructureView

# Prototype imports follow the protostructure block: the anonymous family composes the
# completed structuretype (its representative) and protostructure (its erasure).
from httk.atomistic.models.bareprototype.backend import BarePrototypeBackend
from httk.atomistic.models.bareprototype.bareprototype import BarePrototype
from httk.atomistic.models.bareprototype.like import BarePrototypeLike
from httk.atomistic.models.bareprototype.view import BarePrototypeView
from httk.atomistic.models.bareprototype.label import BarePrototypeLabel
from httk.atomistic.models.bareprototype.label_string import BarePrototypeLabelString
from httk.atomistic.models.bareprototype.recognized import RecognizedBarePrototype
from httk.atomistic.models.bareprototype.projected import ProjectedBarePrototype
from httk.atomistic.models.prototype.backend import PrototypeBackend
from httk.atomistic.models.bareprototype.derived import DerivedBarePrototype
from httk.atomistic.models.prototype.derived import DerivedPrototype
from httk.atomistic.models.prototype.label import PrototypeLabel
from httk.atomistic.models.prototype.like import PrototypeLike
from httk.atomistic.models.prototype.occupation import PrototypeOccupation
from httk.atomistic.models.prototype.prototype import Prototype
from httk.atomistic.models.prototype.view import PrototypeView

# Protonet imports follow the prototype block: the bonding-net levels extend the bare
# families, whose adapters and formula bridge accept them.
from httk.atomistic.models.protonetstructure.api import ProtonetstructureAPI
from httk.atomistic.models.protonetstructure.backend import ProtonetstructureBackend
from httk.atomistic.models.protonetstructure.bonded import BondedProtonetstructure
from httk.atomistic.models.protonetstructure.label import ProtonetstructureLabel
from httk.atomistic.models.protonetstructure.label_string import ProtonetstructureLabelString
from httk.atomistic.models.protonetstructure.like import ProtonetstructureLike
from httk.atomistic.models.protonetstructure.protonetstructure import Protonetstructure, protonet_class_structure
from httk.atomistic.models.protonetstructure.view import ProtonetstructureView
from httk.atomistic.models.protonetstructure.view_base import ProtonetstructureViewBase
from httk.atomistic.models.protonettype.api import ProtonettypeAPI
from httk.atomistic.models.protonettype.backend import ProtonettypeBackend
from httk.atomistic.models.protonettype.derived import DerivedProtonettype
from httk.atomistic.models.protonettype.label import ProtonettypeLabel
from httk.atomistic.models.protonettype.label_string import ProtonettypeLabelString
from httk.atomistic.models.protonettype.like import ProtonettypeLike
from httk.atomistic.models.protonettype.protonettype import Protonettype
from httk.atomistic.models.protonettype.view import ProtonettypeView
from httk.atomistic.models.protonettype.view_base import ProtonettypeViewBase

from httk.atomistic.symmetry.affine_operation import AffineOperation
from httk.atomistic.symmetry.magnetic import find_magnetic_symmetry
from httk.atomistic.symmetry.recognition import DEFAULT_TOLERANCE, recognize_asu, structure_tolerance
from httk.atomistic.symmetry.setting_transform import SettingTransform
from httk.atomistic.symmetry.spacegroup import Spacegroup, wyckoff_letter_map
from httk.atomistic.symmetry.primitive import PrimitiveCellResult, primitive_cell
from httk.atomistic.symmetry.band_paths import BandPathResult, band_path
from httk.atomistic.symmetry.standardization import ConventionalCellResult, conventional_cell
from httk.atomistic.symmetry.subgroups import (
    maximal_subgroups,
    minimal_supergroups,
    SubgroupRepresentationResult,
    subgroup_closure,
    subgroup_representation,
    supergroup_closure,
)
from httk.atomistic.symmetry.canonical import canonical_asu, canonical_asu_legacy, canonicalize
from httk.atomistic.symmetry.limits import CanonicalizationLimitError
from httk.atomistic.symmetry.canonical_classification import (
    canonical_bare_prototype,
    canonical_bare_protostructure,
    canonical_protonetstructure,
    canonical_protonettype,
    canonical_prototype,
    canonical_protostructure,
)
from httk.atomistic.symmetry.canonical_protostructure import (
    canonical_asu_protostructure,
    canonical_asu_protostructure_assignments,
)
from httk.atomistic.symmetry.lift import (
    LiftResult,
    SupergroupSearchResult,
    search_supergroups,
    backward_lift,
    canonicalize_legacy,
    highest_symmetry,
    lift_candidates,
    normalize_chirality,
    rerepresent,
)
from httk.atomistic.symmetry.paths import (
    StructurePath,
    canonicalize_full,
    interpolate_structures,
    list_representations,
    represent_like,
    structure_delta,
)
from httk.atomistic.symmetry.wyckoff import WyckoffPosition, wyckoff_positions

from .bonding import assign_baseline_shapes, assign_baseline_torsions, distance_bonds, site_bonds_dimensions
from .cif_structures import asu_structure_from_cif, asu_structures_from_cif, cif_setting
from .composition import Assembly, ChemicalComposition
from .elements import atomic_number, symbol_of
from .supercell import (
    SupercellResult,
    build_supercell,
    cubic_supercell,
    orthogonal_supercell,
)
from .reduction import (
    NiggliReducedStructureResult,
    NiggliReductionResult,
    is_niggli_reduced,
    niggli_reduce,
    niggli_reduced,
)

# Record backends first: they match their exact record classes by isinstance and
# reject everything else instantly, so record inputs never fall through the
# parse-and-raise probes of the raw-input backends (and raw inputs lose nothing).
ChemicalFormulaBackend.backend_classes = [
    RecordComposition,
    StructureComposition,
    WyckoffComposition,
    PlainComposition,
    FormulaString,
    FormulatypeString,
]
StructuretypeBackend.backend_classes = [AnonymizedStructure]
# The label-string probe is first: it is a cheap exact parse that either matches a
# canonical label or declines, mirroring the record-first rationale, so recognition
# sources never fall through it.
BareProtostructureBackend.backend_classes = [
    ProjectedBareProtostructure,
    BareProtostructureLabelString,
    RecognizedBareProtostructure,
]
BarePrototypeBackend.backend_classes = [
    ProjectedBarePrototype,
    DerivedBarePrototype,
    BarePrototypeLabelString,
    RecognizedBarePrototype,
]
ProtostructureBackend.backend_classes = []
ProtonettypeBackend.backend_classes = [DerivedProtonettype, ProtonettypeLabelString]
ProtonetstructureBackend.backend_classes = [ProtonetstructureLabelString, BondedProtonetstructure]
PrototypeBackend.backend_classes = [DerivedPrototype]
register_coercer(view_class_coercer([ChemicalFormulaView, FormulatypeView, AnonymousFormulaView, CompositionView]), Any)
register_coercer(_coerce_cif_structure, CIFStructure)
StructureBackend.backend_classes = [
    RecordStructure,
    OptimadeStructure,
    PlainStructure,
    _NumericStructureBackend,
    ASEAtoms,
    PymatgenStructure,
    CIFStructure,
    DatastreamStructure,
]
CellBackend.backend_classes = [RecordCell, PlainCell, CellParams]
SitesBackend.backend_classes = [RecordSites, CartesianSites, PlainSites]
SiteMomentsBackend.backend_classes = []
SpeciesBackend.backend_classes = [RecordSpecies, PlainSpecies]
from httk.atomistic.models.trajectory.backend import TrajectoryBackend

TrajectoryBackend.backend_classes = [RecordTrajectory, PlainTrajectory]

# Storage opt-in is exact-source-class scoped: core intentionally resolves this
# attribute through vars(type(source)), never by inheritance.
UnitcellStructure.__httk_storage_record__ = UnitcellStructureRecord
UnitcellStructureView.__httk_storage_record__ = UnitcellStructureRecord
# The numeric view stays unstorable: storing it would silently pick the lossy float form.
NumericUnitcellStructure.__httk_storage_record__ = NumericUnitcellStructureRecord
FundamentalDomainStructure.__httk_storage_record__ = FundamentalDomainStructureRecord
ASUStructure.__httk_storage_record__ = ASUStructureRecord
ASUStructureView.__httk_storage_record__ = ASUStructureRecord
CIFStructure.__httk_storage_record__ = CIFStructureRecord
Trajectory.__httk_storage_record__ = TrajectoryRecord
TrajectoryView.__httk_storage_record__ = TrajectoryRecord
BarePrototype.__httk_storage_record__ = BarePrototypeRecord
BarePrototypeView.__httk_storage_record__ = BarePrototypeRecord
BareProtostructure.__httk_storage_record__ = BareProtostructureRecord
BareProtostructureView.__httk_storage_record__ = BareProtostructureRecord
Protonettype.__httk_storage_record__ = ProtonettypeRecord
ProtonettypeView.__httk_storage_record__ = ProtonettypeRecord
Protonetstructure.__httk_storage_record__ = ProtonetstructureRecord
ProtonetstructureView.__httk_storage_record__ = ProtonetstructureRecord
Protostructure.__httk_storage_record__ = ProtostructureRecord
ProtostructureView.__httk_storage_record__ = ProtostructureRecord
# ASUTemplate is deliberately not storable (matches the phase-2 decision for ASUStructure).
FundamentalDomainTemplate.__httk_storage_record__ = FundamentalDomainTemplateRecord
FundamentalDomainTemplateView.__httk_storage_record__ = FundamentalDomainTemplateRecord
Prototype.__httk_storage_record__ = PrototypeRecord
PrototypeView.__httk_storage_record__ = PrototypeRecord

__all__ = [
    "DEFAULT_TOLERANCE",
    "ASEAtoms",
    "ASEAtomsProtocol",
    "ASUStructure",
    "ASUStructureImportRecord",
    "ASUStructureRecord",
    "ASUStructureView",
    "ASUTemplate",
    "AffineOperation",
    "AnonymousFormula",
    "AnonymousFormulaView",
    "AnonymousStructure",
    "AnonymousStructureLike",
    "AnonymousStructureView",
    "Assembly",
    "BandPathResult",
    "BareProtostructure",
    "BareProtostructureLabel",
    "BareProtostructureLike",
    "BareProtostructureRecord",
    "BareProtostructureView",
    "BarePrototype",
    "BarePrototypeLabel",
    "BarePrototypeLike",
    "BarePrototypeRecord",
    "BarePrototypeView",
    "BondNetwork",
    "BondSource",
    "BondedProtonetstructure",
    "CIFStructure",
    "CIFStructureImportRecord",
    "CIFStructureRecord",
    "CanonicalizationLimitError",
    "CartesianSiteMoments",
    "CartesianSiteMomentsView",
    "CartesianSites",
    "Cell",
    "CellLike",
    "CellParams",
    "CellParamsView",
    "CellView",
    "ChemicalComposition",
    "ChemicalFormula",
    "ChemicalFormulaLike",
    "ChemicalFormulaView",
    "CollinearSiteMoments",
    "Composition",
    "CompositionView",
    "ConventionalCellResult",
    "CrystalAxisSiteMoments",
    "CrystalAxisSiteMomentsView",
    "DatastreamStructure",
    "DerivedProtonettype",
    "Formulatype",
    "FormulatypeView",
    "FundamentalDomainStructure",
    "FundamentalDomainStructureRecord",
    "FundamentalDomainTemplate",
    "FundamentalDomainTemplateRecord",
    "FundamentalDomainTemplateView",
    "JsonlTrajectory",
    "LiftResult",
    "ModulatedStructure",
    "NiggliReducedStructureResult",
    "NiggliReductionResult",
    "NumericCell",
    "NumericSiteMoments",
    "NumericSites",
    "NumericUnitcellStructure",
    "NumericUnitcellStructureRecord",
    "NumericUnitcellStructureView",
    "ObservableSummaryRecord",
    "OptimadeStructure",
    "PlainSpeciesView",
    "PlainStructureView",
    "PlainTrajectory",
    "PlaneWaveFunctions",
    "PrimitiveCellResult",
    "ProtonetBondRecord",
    "Protonetstructure",
    "ProtonetstructureAPI",
    "ProtonetstructureBackend",
    "ProtonetstructureLabel",
    "ProtonetstructureLabelString",
    "ProtonetstructureLike",
    "ProtonetstructureRecord",
    "ProtonetstructureView",
    "ProtonetstructureViewBase",
    "Protonettype",
    "ProtonettypeAPI",
    "ProtonettypeBackend",
    "ProtonettypeLabel",
    "ProtonettypeLabelString",
    "ProtonettypeLike",
    "ProtonettypeRecord",
    "ProtonettypeView",
    "ProtonettypeViewBase",
    "Protostructure",
    "ProtostructureLabel",
    "ProtostructureLike",
    "ProtostructureRecord",
    "ProtostructureView",
    "Prototype",
    "PrototypeLabel",
    "PrototypeLike",
    "PrototypeOccupation",
    "PrototypeRecord",
    "PrototypeView",
    "PymatgenStructure",
    "PymatgenStructureProtocol",
    "RecordTrajectory",
    "SettingTransform",
    "SiteBond",
    "SiteMomentsLike",
    "SiteTorsion",
    "Sites",
    "SitesLike",
    "SitesView",
    "Spacegroup",
    "Species",
    "SpeciesLike",
    "SpeciesView",
    "StructureEntry",
    "StructureEntryProvider",
    "StructureLike",
    "StructurePath",
    "StructureSymmetry",
    "Structuretype",
    "StructuretypeLike",
    "StructuretypeView",
    "SubgroupRepresentationResult",
    "SupercellResult",
    "SupergroupSearchResult",
    "SymopsStructure",
    "Trajectory",
    "TrajectoryEntry",
    "TrajectoryEntryProvider",
    "TrajectoryLike",
    "TrajectoryRecord",
    "TrajectoryView",
    "UnitcellStructure",
    "UnitcellStructureImportRecord",
    "UnitcellStructureRecord",
    "UnitcellStructureView",
    "VASPStructure",
    "VASPTrajectory",
    "WyckoffOccupation",
    "WyckoffOccupationRecord",
    "WyckoffPosition",
    "WyckoffSite",
    "assign_baseline_shapes",
    "assign_baseline_torsions",
    "asu_structure_from_cif",
    "asu_structures_from_cif",
    "atomic_number",
    "backward_lift",
    "band_path",
    "build_supercell",
    "canonical_asu",
    "canonical_asu_legacy",
    "canonical_asu_protostructure",
    "canonical_asu_protostructure_assignments",
    "canonical_bare_protostructure",
    "canonical_bare_prototype",
    "canonical_protonetstructure",
    "canonical_protonettype",
    "canonical_protostructure",
    "canonical_prototype",
    "canonicalize",
    "canonicalize_full",
    "canonicalize_legacy",
    "cif_references",
    "cif_setting",
    "conventional_cell",
    "cubic_supercell",
    "distance_bonds",
    "find_magnetic_symmetry",
    "highest_symmetry",
    "interpolate_structures",
    "is_niggli_reduced",
    "lift_candidates",
    "list_representations",
    "maximal_subgroups",
    "minimal_supergroups",
    "niggli_reduce",
    "niggli_reduced",
    "normalize_chirality",
    "orthogonal_supercell",
    "primitive_cell",
    "protonet_class_structure",
    "read_cif_structures",
    "recognize_asu",
    "represent_like",
    "rerepresent",
    "same_crystal",
    "save_vesta",
    "search_supergroups",
    "site_bonds_dimensions",
    "structure_delta",
    "structure_tolerance",
    "subgroup_closure",
    "subgroup_representation",
    "supergroup_closure",
    "symbol_of",
    "validate_structure_record",
    "wavefunction_overlap",
    "wyckoff_letter_map",
    "wyckoff_positions",
]

# ASE is optional. The view module subclasses ase.Atoms at class-definition time, so it
# cannot be imported without ASE; guard it exactly like the optional numpy vector view.
try:
    from httk.atomistic.integrations import ASEAtomsView  # noqa: F401
except ImportError:
    pass
else:
    __all__.append("ASEAtomsView")

try:
    from httk.atomistic.integrations import PymatgenStructureView  # noqa: F401
except ImportError:
    pass
else:
    __all__.append("PymatgenStructureView")
