# Structures in detail

This page documents practical usage of the structure classes in `httk.atomistic`.
It follows the same view/backend pattern as the datastream classes in `httk.core`.

The implementation is organized by role: component and structure models live under
`models/`, symmetry operations under `symmetry/`, persisted records and projections
under `storage/`, and entry definitions and providers under `entries/`.

## Overview

A crystal structure is available through one family of backends and views:

- backends: `UnitcellStructure` (the unit-cell representation), `FundamentalDomainStructure`, `PlainStructure` (an spglib-like triple), the record backends, and an adapter that presents a float-owning `NumericUnitcellStructure` through the exact interface
- views: `UnitcellStructureView` (presents any backend as a `UnitcellStructure`), `PlainStructureView` (presents any backend as a `(lattice, positions, numbers)` tuple)
- accepted union: `StructureLike`

Every backend produces the same canonical Unitcell quartet declared by `StructureAPI`:
`cell` (a `Cell` of 3x3 cell vectors), `sites` (a `Sites` of Nx3 reduced coordinates),
`species` (a tuple of `Species`), and `species_at_sites` (the species name at each site).
Views build their presentation from that quartet; there is no pairwise conversion between
representations.

In normal user code, you usually accept `StructureLike` and normalize immediately to one view.
Record objects are backends too: use class conversion, such as
`UnitcellStructureView(record)`, instead of a pair of conversion methods.

## DatastreamStructure

`DatastreamStructure` accepts a local path, a named open stream, a
`httk.core.DatastreamURL`, or a `urllib.request.Request`. It checks the source
configuration eagerly (including the path and loader name, and network consent),
then parses lazily on first access to the file's native representation. Its
`unwrap()` returns the original source object.

```python
from httk.atomistic import ASUStructureView, DatastreamStructure, UnitcellStructureView
from httk.core import DatastreamURL

unitcell = UnitcellStructureView("example.cif")
asu = ASUStructureView("example.cif")
remote = DatastreamStructure(DatastreamURL("https://example.com/example.cif"))
```

`ASUStructureView(path)` adopts declared CIF symmetry exactly; it does not run
tolerant symmetry recognition for a native asymmetric-unit result.

## Common Calling Patterns

```python
from httk.atomistic import UnitcellStructure, UnitcellStructureView, PlainStructureView

# A UnitcellStructure (the Unitcell representation)
structure = UnitcellStructure(
    cell=[[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
    sites=[[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]],
    species=[
        {"name": "Na", "chemical_symbols": ["Na"], "concentration": [1.0]},
        {"name": "Cl", "chemical_symbols": ["Cl"], "concentration": [1.0]},
    ],
    species_at_sites=["Na", "Cl"],
)

# UnitcellStructure in -> primitive triple out
lattice, positions, numbers = PlainStructureView(structure)

# spglib-like triple in -> UnitcellStructure out
triple = (
    [[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
    [[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]],
    [11, 17],
)
as_structure = UnitcellStructureView(triple)
```

## Component families

The `cell`, `sites`, and `species` components each get the same view/backend treatment as
`UnitcellStructure` itself:

- `Cell`: the class itself is the class backend; other backends are `PlainCell` / `CellParams`,
  and views are `CellView` /
  `PlainCellView` / `CellParamsView`, union `CellLike`. `Cell` exposes `basis` plus the
  derived `lengths`, `angles` (the crystallographic `alpha`/`beta`/`gamma` in degrees), and
  `volume`. The params representation is a flat `(a, b, c, alpha, beta, gamma)` 6-tuple
  (angles in degrees): a cell can be constructed from parameters anywhere a `CellLike` is
  accepted (the basis is built with the standard orientation convention — first vector
  along x, second in the xy-plane — except for an approximated rhombohedral-axes cell, see
  below), and `CellParamsView` presents any cell as its
  parameters, with the elements also available as the named properties `a`/`b`/`c`/
  `alpha`/`beta`/`gamma`. Note that parameters carry no orientation, so cell → params →
  cell reproduces lengths, angles, and volume but not the original orientation.
- `Sites`: the class itself is the class backend; the other backend is `PlainSites`, and views are `SitesView` /
  `PlainSitesView`, union `SitesLike`. `Sites` exposes `reduced_coords` and is iterable,
  indexable, and sized over its rows.
- `Species` (one species; the OPTIMADE `species` object): the class itself is the class backend;
  the other backend is `PlainSpecies`, and views are `SpeciesView` / `PlainSpeciesView`,
  union `SpeciesLike`.
  The class representation is the frozen `Species`; the primitive representation is an
  OPTIMADE species dict.

```python
from httk.atomistic import Cell, CellParamsView, CellView, PlainSpeciesView, UnitcellStructure

cell = CellView(structure.cell)  # class conversion; this is a Cell
cell.lengths                     # a triple of exact SurdScalar norms
cell.angles                      # (alpha, beta, gamma) as exact Fraction degrees
cell.volume                      # an exact SurdScalar
raw_basis = CellView(cell).basis.to_floats()         # render the exact basis as plain floats
params = CellParamsView(cell)                        # (a, b, c, alpha, beta, gamma) as floats
params.a, params.gamma
optimade = dict(PlainSpeciesView(structure.species[0]))  # a species as an OPTIMADE dict

# Construct from parameters (standard orientation convention):
structure_from_params = UnitcellStructure(
    cell=(4.0, 4.0, 4.0, 90.0, 90.0, 90.0),
    sites=[[0.0, 0.0, 0.0]],
    species=[{"name": "Fe", "chemical_symbols": ["Fe"], "concentration": [1.0]}],
    species_at_sites=["Fe"],
)
```

The kinds dispatch by type and shape: a `Cell`/`Sites`/`Species` is already its class backend,
a raw basis matrix / dict uses its `*Plain` backend, and a flat 6-sequence uses the
`CellParams` backend. Pass `kind="plain"` or `kind="params"` to force an
interpretation; class instances are selected by their type.

## Notes

- A `UnitcellStructure` is already the unit-cell backend and a length-3 triple uses
  `PlainStructure`. A malformed triple is accepted by no backend, so the view raises `TypeError`.
  Pass `kind="unitcell"` or `kind="plain"` to force an interpretation.
- `UnitcellStructureView` and the `*View` views are lazy per component: each backend
  accessor is normalized on first access. `PlainStructureView`, `PlainCellView`,
  `PlainSitesView`, `PlainSpeciesView`, and `CellParamsView` remain eager because they
  build tuple/dict payloads;
  `SpeciesView` remains eager so `Species` validation happens at construction. The
  plain views are genuine immutable-subclass views of their
  class (a `Cell`, a tuple, ...); `PlainSpeciesView` is a genuine — but detached and
  mutable — OPTIMADE `dict`. Of the component presentations, only `PlainStructureView`,
  `PlainSpeciesView`, `CellParamsView`, and `NumericUnitcellStructureView` are re-exported
  from `httk.atomistic`; the per-component `PlainCellView` / `PlainSitesView` (and the
  numeric-view equivalents above) live in their `httk.atomistic.models.*` submodules or are
  reached by class conversion, so `from httk.atomistic import PlainCellView` does not resolve.
- `PlainStructureView` requires every site's species to be a single, unattached
  chemical element; alloy, vacancy, and attached species cannot be represented as a
  bare atomic number and raise `TypeError`. Such species survive in the Unitcell
  representation.
- Rewrapping a view returns the same object, and views built from the same backend
  share it. `unwrap(view)` returns the native raw object (a `UnitcellStructure` or a triple, a
  `Cell` or a raw basis matrix, a `Species` or a dict).
- The numeric model is **exact**. A `Cell` stores its lattice vectors as a `httk.core.SurdVector`
  (the squarefree-radical field) factored as a positive `SurdScalar` `scale` times an
  `unscaled_basis`, and its `lengths`/`volume` are exact `SurdScalar`s and `angles` exact
  `Fraction` degrees. A `Sites` stores its reduced coordinates as an exact rational
  `httk.core.FracVector`. The rule for leaving the exact model is uniform: **exact accessors
  return vector objects; render them** — `.to_floats()` on any of them gives nested plain-float
  lists (numpy-free, JSON-ready), `float(...)` works on every exact scalar, the plain views
  give immutable float tuples, and the numpy-backed numeric layer (`.numeric()`, see below) gives
  true numpy arrays. An `ASUStructure` holds a structure as its asymmetric unit — a space
  group plus one site per orbit — and expands to a `UnitcellStructure` on demand; see {doc}`asu`.
  A `Cell` and a `Sites` each also carry an optional `precision` recording how precisely
  their numbers were stated by the source they came from; see {doc}`precision`.
- "No symmetry stated" has exactly one value: `symmetry is None`. An all-empty
  `StructureSymmetry()` states nothing, so structures (including a remote
  `OptimadeStructure` that supplies no space-group field) collapse it to `None`, and it never
  reaches a storage record: a structure read over OPTIMADE therefore has the same content ID as
  its POSCAR twin. Partial metadata (only a Hall symbol, say) is a real claim and is kept, and a
  stated P1 (`space_group_symmetry_operations_xyz=("x,y,z",)`) stays distinct from nothing
  stated. `space_group_symmetry_operations_xyz` is only ever the declared operations: a
  space-group number or symbol alone yields `None` (operations are relative to the cell, which a
  number does not fix), and httk never invents the identity list. Declared operations must be
  compatible with a stated number or symbol: an exact tabulated setting, or any other basis or
  origin of the same group (the 48 operations of a primitive face-centred cell for No. 225),
  checked by a basis-independent group invariant that does not separate enantiomorphic pairs.
  Operations written in a supercell describe only the subgroup integral in that cell and are
  rejected for the parent type. On a fully periodic structure every declared rotation must also
  preserve the cell metric within a small relative tolerance (so float-written hexagonal cells
  pass). *Identity note, November 2026:* structures that stated only a space-group number or
  symbol no longer carry filled-in conventional operations, so their content IDs changed once. *Identity note,
  September 27 2026:* records built from an OPTIMADE source that stated no symmetry used to
  carry an all-empty symmetry record and now carry none, so their content IDs changed once;
  POSCAR- and CIF-derived content IDs are unchanged. A legacy stored row carrying an all-empty
  symmetry record keeps its stored ID, but its live view and any re-projection give the plain
  ID, so re-saving such a structure does not deduplicate against the old row: rebuild stores
  holding OPTIMADE-ingested structures.

## Exact geometry: scale, surd matrices, and Cartesian positions

The numeric layer is exact and split by purpose. The **fractional** frame (reduced coordinates,
symmetry) is rational and lives in `Sites` as a `httk.core.FracVector`; the **Cartesian** frame —
where radicals such as the hexagonal $\sqrt3$ appear — is exact in the squarefree-radical field
(`httk.core.SurdVector`). Magnitudes (bond-length comparisons) stay rational-exact via the metric.

```python
import fractions

from httk.core import FracVector, SurdVector
from httk.atomistic import Cell, UnitcellStructure

F = fractions.Fraction

# Cell parameters -> an EXACT basis: hexagonal a=b=3, c=5, gamma=120 carries a real sqrt(3).
cell = Cell([3, 3, 5, 90, 90, 120])
assert 3 in cell.basis.radicands                       # the sqrt(3) is exact, not a float

# Angles come back exactly through the reverse-Niven table; volume is (45/2)*sqrt(3):
assert cell.angles == (F(90), F(90), F(120))
assert cell.volume == SurdVector.from_radicand_map({3: F(45, 2)})

# The scale carries an overall length factor: unscaled rows scaled by 4 == the absolute basis,
# and the volume scales as scale**3. Angles are scale-independent.
scaled = Cell([[1, 0, 0], [0, 1, 0], [0, 0, 1]], scale=4)
assert scaled.basis == Cell([[4, 0, 0], [0, 4, 0], [0, 0, 4]]).basis
assert scaled.volume == SurdVector(64)

# Exact Cartesian positions: reduced (rational) coordinates times the surd cell basis.
structure = UnitcellStructure(
    cell=cell,
    sites=[[F(0), F(0), F(0)], [F(1, 3), F(1, 3), F(0)]],
    species=[{"name": "Mg", "chemical_symbols": ["Mg"], "concentration": [1.0]}],
    species_at_sites=["Mg", "Mg"],
)
cartesian = structure.cartesian_sites()                 # an exact (N, 3) SurdVector
assert 3 in cartesian.radicands                         # the sqrt(3) survives into Cartesian space

# A bond squared-length is rational-exact; the exact-Cartesian and rational-metric routes agree.
diff = FracVector([F(1, 3), F(1, 3), F(0)])
bond_sqr_cartesian = (SurdVector(diff) * cell.basis).lengthsqr()
bond_sqr_metric = (SurdVector(diff) * cell.metric()).dot(SurdVector(diff))
assert bond_sqr_cartesian == bond_sqr_metric
assert bond_sqr_cartesian.is_rational

# Rendering is compositional: every exact vector object renders itself (numpy-free)...
assert cell.basis.to_floats()[0] == [3.0, 0.0, 0.0]
assert structure.cartesian_sites().to_floats()[0] == [0.0, 0.0, 0.0]
assert structure.sites.reduced_coords.to_floats()[1] == [1.0 / 3.0, 1.0 / 3.0, 0.0]
assert float(cell.volume) == cell.volume.to_float()    # scalars support float(...)
```

A cell built from parameters is exact when every angle has an exact cosine (a multiple of 15° or
36°) and the resulting `cz²` is rational (it is not for, e.g., `(3, 4, 5, 75, 75, 75)` or
`(3, 4, 5, 72, 72, 72)`). Otherwise the whole basis is a deterministic rational approximation,
never a mix of surds and approximations; in it a cosine or sine whose value is 0, ±1/2 or ±1
(`cos 90°`, `sin 90°`, `cos 120°`, `sin 30°`) is still exact, and only the irrational ones are
approximated. A monoclinic cell with a 104.5° angle therefore keeps its right angles exactly, and
its metric is exactly invariant under the group's operations.

A rhombohedral-axes cell (`a = b = c`, `α = β = γ`) that would be approximated is the one
exception to the standard orientation: in it the sines and `cz` would be approximated separately,
so its three edges would not be exactly equally long. It is built in the symmetric orientation
instead, with the threefold axis along z and the first vector in the xz-plane:
`vₖ = a (r cos φₖ, r sin φₖ, h)` for `φₖ = 0°, 120°, 240°`, where `(h, r)` is a rational point
on the unit circle (`h = (1 − t²)/(1 + t²)`, `r = 2t/(1 + t²)`, `t` rational). The edges are
then exactly `a` long and meet at one exactly common angle, whose cosine `h² − r²/2` is within
`1e-10` of `cos α`; the entries lie in Q(√3), and the metric keeps the threefold axis exactly.
This is ABINIT's orientation for equal `angdeg`. Readers of Cartesian data stated in the
standard frame (CP2K `&COORD` rows, mCIF Cartesian moments) convert it into this orientation.

Cartesian data you supply yourself together with such a cell is read in the symmetric frame:
`CartesianSiteMoments` on a structure whose cell is `Cell([a, a, a, α, α, α])` or a
`CellParams`, and `CartesianSites(coords, CellParams((a, a, a, α, α, α)).basis)`. Before this
orientation was introduced they were read in the standard frame. To state Cartesian data in the
standard frame (or any other), give the cell as an explicit 3×3 basis in that frame.

## The numeric layer: plain floats and numpy

There are three ways to leave the exact model for plain floats, and they serve different needs:

- The **compositional rendering** — `cell.basis.to_floats()`, `structure.cartesian_sites().to_floats()`,
  `sites.reduced_coords.to_floats()`, `float(cell.volume)` — every exact vector object renders
  itself as nested plain-`float` lists (a family-level guarantee: `to_floats()`/`to_float()` are part
  of the vector contract). It needs **no numpy**, works everywhere, and (with the plain views
  and the OPTIMADE records) is the numpy-free JSON/presentation boundary.
- The **numeric presentations** — `Cell.numeric()`, `Sites.numeric()`, `UnitcellStructure.numeric()` —
  return a `CellNumericView`, `SitesNumericView` or `NumericUnitcellStructureView` that mirrors the
  exact interface but returns true numpy: a read-only `float64` `numpy.ndarray` for every vector
  and a plain `float` for every scalar. They are lossless views: the exact object is always one
  hop back via `.exact`. Reach for them when you want numpy arrays for plotting, a numerical
  routine or quick inspection.
- The **numeric values** — `NumericCell`, `NumericSites` and `NumericUnitcellStructure` — own their
  numbers as floats. Constructing one from an exact object (`NumericCell(cell)`,
  `NumericUnitcellStructure(structure)`) is the explicit lossy step; constructing one from
  arrays (`NumericCell([[4.0, 0, 0], ...])`) needs no exact object at all. They are immutable,
  compare and hash by value, and their `repr` evaluates back to an equal value. Construction
  normalises `-0.0` to `0.0` and rejects NaN and infinities, so equal values have equal content.

The numeric layer is numpy-backed, so it **requires the `httk-atomistic[numpy]` extra** and raises
`ImportError` eagerly at construction when numpy is not installed. (The `.to_floats()` renderings,
the plain views and the OPTIMADE records stay numpy-free, so numpy is optional for everything
except the numeric layer.)

```python
import numpy
import fractions

from httk.atomistic import Cell, UnitcellStructure

F = fractions.Fraction

cell = Cell([3, 3, 5, 90, 90, 120])   # hexagonal: a real sqrt(3)
structure = UnitcellStructure(
    cell=cell,
    sites=[[F(0), F(0), F(0)], [F(1, 3), F(1, 3), F(0)]],
    species=[{"name": "Mg", "chemical_symbols": ["Mg"], "concentration": [1.0]}],
    species_at_sites=["Mg", "Mg"],
)

numeric = structure.numeric()

# Vectors are read-only float64 ndarrays; the sqrt(3)/2 entry appears as a float:
basis = numeric.cell.basis
assert isinstance(basis, numpy.ndarray) and basis.dtype == numpy.float64
assert not basis.flags.writeable
assert basis[1].tolist() == [-1.5, 3.0 * numpy.sqrt(3.0) / 2.0, 0.0]

# Angles are a (3,) float64 ndarray in degrees; scalars are plain floats:
assert numeric.cell.angles.tolist() == [90.0, 90.0, 120.0]
assert isinstance(numeric.cell.volume, float)

# Cartesian positions as a plain (N, 3) ndarray:
cartesian = numeric.cartesian_sites()
assert isinstance(cartesian, numpy.ndarray) and cartesian.shape == (2, 3)

# .exact is the escape hatch back to the exact object:
assert numeric.exact == structure
```

The presentations follow the `*View` pattern (rewrap-idempotent, `unwrap` returns the raw
original) and work over any backend. `CellNumericView` and `SitesNumericView` (in
`httk.atomistic.models.cell.numeric_view` / `httk.atomistic.models.sites.numeric_view`) are genuine
`NumericCell`/`NumericSites` instances, compare equal to the corresponding value, and `unview()`
returns that value. `NumericUnitcellStructureView` is interface-only: its `unview()` raises, and
the float-owning structure is the explicit conversion `NumericUnitcellStructure(view)`.

A `NumericUnitcellStructure` holds a `NumericCell`, a `NumericSites`, the species and
`species_at_sites` (with the same inference rules as `UnitcellStructure`), a float `charge`, and
the stated formulas and provenance. Its species are rounded through float at construction: each
concentration, concentration precision, charge and spin becomes the shortest decimal of its
float, so `1/3` becomes `0.3333333333333333` and a float round trip of the value is the identity.
Optional `site_moments` are a `NumericSiteMoments`: collinear scalars (a 1-D input) or Cartesian
vectors (an N x 3 input), in Bohr magnetons. Converting a structure keeps collinear moments
collinear and turns Cartesian and crystal-axis moments into Cartesian floats; the exact interface
presents them as `CollinearSiteMoments` or `CartesianSiteMoments`. A numeric structure carries no
assemblies, symmetry metadata or `chemical_composition`; converting a structure that has any of
them raises `ValueError`, so keep such structures as `UnitcellStructure`.

```python
from httk.atomistic import NumericUnitcellStructure, Species, UnitcellStructureView

alloy = UnitcellStructure(
    [[4, 0, 0], [0, 4, 0], [0, 0, 4]],
    [[0, 0, 0]],
    species=[Species("A", ("Fe", "Ni"), (F(1, 3), F(2, 3)))],
    species_at_sites=["A"],
)
value = NumericUnitcellStructure(alloy)          # the explicit lossy step
assert value.species[0].concentration[0] == F(3333333333333333, 10**16)
assert NumericUnitcellStructure(value) == value  # already float: converting again changes nothing

# The exact interface over a numeric value embeds each float exactly as written (0.5 is 1/2):
exact = UnitcellStructureView(value)
assert exact.sites.reduced_coords.to_fractions() == [[0, 0, 0]]
assert exact.cell == Cell([[4, 0, 0], [0, 4, 0], [0, 0, 4]])
```

Composition properties (`elements`, `chemical_formula_reduced`, ...) of a numeric structure come
from that exact interface. For a disordered structure the rounded concentrations carry into
them, so its reduced and anonymous formulas may have very large coefficients and do not match
those of the exact structure it was converted from.

### Storing numeric structures

A `NumericUnitcellStructure` is a storable `structures` entry. Its record,
`NumericUnitcellStructureRecord` (registered as `atomistic-numeric-unitcell-structure`), stores
every number as a plain float column (basis, coordinates, concentrations, charges, composition
ratios and amounts) with no exact companion text. Site moments go in `collinear_site_moments` or
`cartesian_site_moments` (at most one is set), with `site_moments_precision`; an existing store
declaring this record must be rebuilt or reopened with `upgrade=True` to gain these columns. `NumericUnitcellStructureView` is not
storable; store the exact structure, or convert it explicitly with `NumericUnitcellStructure(view)`.

```python
from httk.core.storage import content_id
from httk.store import Backend, EntryIdScheme, SqlStore

from httk.atomistic import NumericUnitcellStructureRecord, StructureEntry, UnitcellStructureRecord
from httk.atomistic.storage.records import numeric_structure_from_record

with Backend.sqlite() as database:
    store = SqlStore(
        database,
        entry_ids=EntryIdScheme("example", "1"),
        entry_records={StructureEntry: (UnitcellStructureRecord, NumericUnitcellStructureRecord)},
    )
    stored = store.fetch(NumericUnitcellStructureRecord, store.save(value))
    assert numeric_structure_from_record(stored) == value    # fetches back to an equal value
    assert UnitcellStructureView(stored).nsites == 1          # and presents the exact interface
    store.save(alloy)                                         # the exact original is separate content
    assert content_id(alloy) != value.id
```

A numeric copy and an exact copy of the same structure are different content with different
ids, and a store declaring both records holds them side by side. Such a store serves both kinds
through OPTIMADE `structures`, with standard filters matching numeric entries against
`float(literal)` and symmetry fields unknown. The composition ratios and formulas of a
disordered numeric entry follow the rounded concentrations described above, so they never match
the exact entry's formula, and a served formula can differ in its last digits from the one a
live provider computes from the exact interface.

### Structure records and their source file

`UnitcellStructureRecord.from_structure(structure)` (and `ASUStructureRecord.from_structure`
for an asymmetric unit) builds the complete nested storage record of a structure value;
`store.save(structure)` does the same internally. A unit-cell record (exact or numeric) can
also name the verbatim file the structure was read from in its record-only `source_file` field, an
`httk.core.FileRecord`: set it with `dataclasses.replace(record, source_file=...)` on the
result of `from_structure`. It is not part of the structure value, so it is dropped when the
record is presented as a structure again, and a record without it keeps its content id.

### Import records of structures

`ASUStructureImportRecord`, `UnitcellStructureImportRecord` and `CIFStructureImportRecord` are
`httk.core.ImportRecord` subclasses (`imports` family) that embed the imported structure's record
in a `structure` field, set exactly when `status` is `"imported"`; build it with
`ASUStructureRecord.from_structure`, `UnitcellStructureRecord.from_structure` or, for a CIF block,
`CIFStructureRecord(**project_storage_record(CIFStructureRecord, block))`, which keeps the block's
items as searchable rows and its bulky reflection data as one compressed value
([storing CIF blocks](cif.md#storing-and-serving-cif-blocks)). The structure is part of
the import's content identity. Saving the import stores the structure once, shared by imports of
equal structures from different sources, with its own entry id, fetchable, searchable and served in
OPTIMADE `structures` listings as a `structures` record. `bulk.save(..., promote=<the structure's
record class>)`, or saving the structure itself, only marks it a main entry rather than a dependency
of the import record: in a SQL store a main row is a garbage-collection root of `store.fsck` and has
a row in a multi-record family's entry dispatch. Searching, fetching and serving do not depend on it.
`store.referring(...)` or a searcher join on `structure` finds the imports of a stored structure.

```python
from httk.core import ImportEntry, ImportRecord, ImportReport

from httk.atomistic import UnitcellStructureImportRecord

with Backend.sqlite() as database:
    store = SqlStore(
        database,
        entry_ids=EntryIdScheme("example", "1"),
        entry_records={
            StructureEntry: (UnitcellStructureRecord,),
            ImportEntry: (ImportRecord, UnitcellStructureImportRecord),
        },
    )
    with store.bulk_ingest() as bulk:
        bulk.save(
            UnitcellStructureImportRecord(
                "poscars/nacl.vasp",
                "my-importer 1.0",
                "imported",
                reports=(ImportReport("warning", "Guessed the species."),),
                structure=UnitcellStructureRecord.from_structure(alloy),
            ),
            promote=UnitcellStructureRecord,
        )
```

## Loading a POSCAR

`httk.core.load` returns a `UnitcellStructure` for POSCAR and CONTCAR files. It
uses the neutral, string-preserving reader payload internally and builds the cell
rows and coordinates as exact rationals, never floats; compressed `.bz2` and `.gz`
files work too.

```python
from httk.core import load

structure = load("POSCAR")
assert [species.name for species in structure.species] == ["Na", "Cl"]
assert structure.cell.basis.to_floats() == [[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]]
assert structure.species_at_sites == ("Na", "Cl")
```

A negative scale line encodes a target cell **volume**; the resulting overall
scale is the cube root of `V / |det(basis)|`, which leaves the exact surd field,
so it is a deterministic rational approximation (the basis rows themselves are
not affected by it).
Every written number is read exactly as written: `3.567` is `3567/1000`; see
{doc}`precision`.
The POSCAR reader ships in-tree and is registered when `httk.core` is imported;
see {doc}`/poscar` for the neutral, string-preserving reader mapping. For VASP
plane-wave coefficients, see {doc}`/wavefunctions`.

### Cartesian sites

`httk.atomistic.CartesianSites(cartesian_coords, basis, cartesian_precision=None)` is a
sites backend that holds Cartesian coordinates (Å) exactly as given, together with the exact
basis that defines their frame and an optional precision stated as a length. Its reduced
coordinates are derived exactly as `cartesian_coords * basis^-1` (a `ValueError` if that is
irrational), and its fractional `precision` bounds the Cartesian one in that basis. A
`UnitcellStructure` requires its cell basis to equal the backend's basis exactly; it presents
the sites as an ordinary `Sites` view, `httk.core.unwrap(structure.sites)` reaches the
`CartesianSites`, and `cartesian_sites()` returns the stored coordinates unchanged.
`cartesian_precision()` reports the stated `cartesian_precision` length directly (folded with
the cell's precision as usual), so `load(path, precision=5e-4)` reports `5e-4`.

A `Cartesian` POSCAR loads this way and is written back as `Cartesian` with its numbers
reproduced. Stored records keep reduced coordinates, so a stored structure reads back with
plain `Sites` holding identical exact values; structures with the same exact values and the
same precision metadata have the same content id whichever form they were built from. A record
keeps only the fractional precision, so a structure read back from a store reports the
Cartesian precision converted from it, not the stated length. For a
volume-line (negative scale) POSCAR the scale is a rational cube-root approximation, which is
what gets written back in place of the volume.

```python
from httk.core import unwrap
from httk.atomistic import CartesianSites, Cell, Sites, UnitcellStructure

basis = [["5.64", 0, 0], [0, "5.64", 0], [0, 0, "5.64"]]
sites = CartesianSites([[0, 0, 0], ["2.82", "2.82", "2.82"]], basis, "0.001")
structure = UnitcellStructure(Cell(basis), sites, None, ["Na", "Cl"])
assert unwrap(structure.sites) is sites
assert structure.cartesian_sites() is sites.cartesian_coords
assert structure.sites == Sites([[0, 0, 0], ["0.5", "0.5", "0.5"]])
```

## Building supercells

`UnitcellStructure.supercell(A)` applies an exact integer transformation to the cell
rows. If `A` has determinant $d$, the result contains exactly $|d|$ periodic
copies and has basis `A * structure.cell.basis`. Coordinates and translation
cosets stay rational-exact; no geometric tolerance is used.

```python
result = structure.supercell([[2, 0, 0], [0, 2, 0], [0, 0, 1]])
supercell = result.structure

assert result.multiplier == 4
assert len(supercell.sites) == 4 * len(structure.sites)
```

When the transformation is not known, `orthogonal_supercell(multiplier=N)` and
`cubic_supercell(multiplier=N)` search a deterministic bounded set of integer
matrices with determinant `N`. The multiplier is explicit, so atom count and
memory use are predictable before materialization. Their exact,
dimensionless `orthogonality_score` and `cubicity_score` are zero precisely
when the target shape is achieved.

The default `max_sites=100_000` guard fails before allocation; pass a larger
value, or `None`, deliberately when constructing a larger result. See the
complete {doc}`/examples/build_a_supercell` example for the skewed cell from the
httk v1 Step 2 tutorial and the reason its old `tolerance` search knob became
an exact multiplier in v2.

## Reading remote OPTIMADE structures

`OptimadeStructure` wraps an `OptimadeResource` (typically from
`httk.core.optimade.optimade_resource_from_url`) and `UnitcellStructureView`
presents it as an ordinary structure. A property is recognized by its
definition IRI, never by its transport spelling, so a service must map each
name to a definition. Almost no large real provider publishes a
property-definition `$id` in `/info/structures`, so httk applies the OPTIMADE
standard-name rule: on a standard endpoint an unprefixed property name is the
standard property of that name as of the specification version the service
declares in the info document's `meta.api_version`. A declared `$id` always wins
over the inferred identity; provider-prefixed names (`_exmpl_…`) stay unknown; a
name introduced only in a later specification version than the one declared also
stays unknown; and a service that declares no usable major-1 version gets no
inference. See the *httk-core*
[property definitions guide](https://docs.httk.org/httk-core/dev/main/details/property_definitions.html)
for the mechanism.

A backend built directly over an `OptimadeResource` always applies this rule.
Restricting recognition to declared `$id` definitions (strict auditing) is a
client-discovery concern, governed by *httk-store*'s
`OptimadeStore(infer_standard_definitions=False)`, not a property of the schema
snapshot.

## Serving structures as OPTIMADE

`StructureEntryProvider` maps `{id: UnitcellStructure}` onto the neutral
`httk.core.EntryProvider` contract for a serving module such as *httk-serve*.
Besides the core structural fields it auto-derives the standard composition
fields for a fully ordered structure (every species a single, unattached
element): `nperiodic_dimensions`, `dimension_types`, `elements_ratios`, and the
`chemical_formula_reduced` / `_anonymous` / `_descriptive` strings. The
`structure.formula` convenience is an eager reduced-formula `str` view and
raises for incomplete compositions; use `chemical_formula_reduced` when the
documented `str | None` result is required. A species concentration that is exactly
an integer and carries no measured precision (the `1` of a species given as `"Si"` or
read from a POSCAR) is served as the JSON integer `1`, so a structure read back from the
response has the same content id. It also
accepts `None` for a known entry that has no structure (structural properties then
serve null), and can serve custom database-specific properties via an extended
definition:

```python
from httk.atomistic import UnitcellStructure, StructureEntryProvider
from httk.atomistic import Species
from httk.core import PropertyDefinition

cell = [[5.6, 0.0, 0.0], [0.0, 7.6, 0.0], [0.0, 0.0, 5.3]]
sites = [[0.01 * i, 0.0, 0.0] for i in range(20)]
species = [
    Species(name="Fe", chemical_symbols=("Fe",), concentration=(1.0,)),
    Species(name="O", chemical_symbols=("O",), concentration=(1.0,)),
    Species(name="Sm", chemical_symbols=("Sm",), concentration=(1.0,)),
]
smfeo3 = UnitcellStructure(cell, sites, species, ["Fe"] * 4 + ["O"] * 12 + ["Sm"] * 4)

energy = PropertyDefinition.from_simple("_httk_total_energy", description="Total energy.", fulltype="float")
provider = StructureEntryProvider(
    {"smfeo3": smfeo3, "known-but-empty": None},
    extra_definitions={"_httk_total_energy": energy},
    properties={"smfeo3": {"_httk_total_energy": -12.5}},
)

records = {record["__id"]: record for record in provider.records("structures")}
# gcd(4, 12, 4) = 4 -> Fe O3 Sm (alphabetical); anonymous orders amounts descending.
assert records["smfeo3"]["chemical_formula_reduced"] == "FeO3Sm"
assert records["smfeo3"]["chemical_formula_anonymous"] == "A3BC"
assert records["smfeo3"]["_httk_total_energy"] == -12.5
# The structure-less entry serves null for structural and derived fields:
assert records["known-but-empty"]["lattice_vectors"] is None
assert records["known-but-empty"]["chemical_formula_reduced"] is None
```

Every served structure, stored or not, also carries two reference counts that
`x-httk-normalization` declarations can name (neither is filterable):

- `_httk_natoms`: the number of atoms in the full cell spanned by
  `lattice_vectors`, also for an asymmetric-unit or fundamental-domain backing;
  null unless the structure is ordered (every site fully occupied by exactly one
  chemical species: no disorder, vacancies, implicit or attached atoms, or
  assemblies). A stored asymmetric-unit or fundamental-domain backing reads the
  count from its stored composition instead of expanding, so one with a
  declared `chemical_composition` or an unknown (`X`) species serves null.
- `_httk_nformula_units`: `_httk_natoms` divided by the atom count of one formula
  unit of `chemical_formula_reduced` (8 atoms of NaCl give 4); this is not the
  crystallographic Z, and it is null whenever `_httk_natoms` is.

Structures served from a store also filter on the OPTIMADE nested names of
`species`, each member flattened over every species as the specification
defines: `species.name`, `species.original_name`, `species.chemical_symbols`,
`species.concentration` (exact rational equality, like `elements_ratios`),
`species.mass` (only constituents that state a mass), `species.attached` and
`species.nattached` accept `HAS`, `HAS ALL`, `HAS ANY`, `HAS ONLY`, `LENGTH`
and `IS KNOWN`/`IS UNKNOWN` (always known), for example
`species.chemical_symbols HAS ALL "Fe","Ni" AND species.concentration HAS 0.25`.
`species` itself accepts `LENGTH` and `IS KNOWN`/`IS UNKNOWN`.
`assemblies` members are not filterable on stored structures. On ClickHouse the
constituent and attachment members are rejected, like `elements`, because they
nest correlated subqueries more than one level deep.

Stored structures also accept two correlated (zip) filters, in either order:
`elements:elements_ratios` (for example `elements:elements_ratios HAS "Si":0.375`)
and `species.chemical_symbols:species.concentration` (for example
`species.chemical_symbols:species.concentration HAS "Ge":0.625`). A value pair
matches one composition row, or one species constituent; `HAS ALL` needs every
pair matched by some row, `HAS ANY` some pair, and `HAS ONLY` every row matched
by some pair. Ratios and concentrations compare as exact rationals with `=` and
`!=` only (exact values have no orderable stored form); element symbols accept
every comparison operator. An incomplete composition keeps the
`elements:elements_ratios` filter unknown. Other combinations, including
`species.mass` (not every constituent states a mass), answer not implemented.
On ClickHouse both are rejected like `elements`.

## Shared Behavior, `unwrap`, and `unview`

`unwrap(obj)` returns the most raw representation available:

- for `UnitcellStructure` / `UnitcellStructureView` this is the `UnitcellStructure` backend
- for `PlainStructure` / `PlainStructureView` this is the `(lattice, positions, numbers)` triple
- for non-view/backend objects it returns the object unchanged

`unview(obj)` (from `httk.core`) sheds the httk view wrapper sideways instead, returning a plain
instance of the *presented* type: a `CellView` becomes a `Cell` (reusing the backend object when
it already is exactly the presented value), the `Plain*View`s become plain tuples/dicts,
`UnitcellStructureView`/`ASUStructureView` become plain structures (view-level
`immutable_id`/`last_modified` metadata is carried onto the materialized structure), and
`ASEAtomsView` a base-class `ase.Atoms`. `NumericUnitcellStructureView` is interface-only and
raises `TypeError` — use `.exact` or `UnitcellStructureView(...)` for the exact structure, or
`NumericUnitcellStructure(...)` for a float-owning value. `CellNumericView`/`SitesNumericView`
become plain `NumericCell`/`NumericSites` values. Non-view inputs pass
through unchanged. See the four-verb table in the *httk-core* backend/view guide.
