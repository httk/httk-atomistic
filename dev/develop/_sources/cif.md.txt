# Reading and writing CIF files

The full description of exact numeric handling, repair policy, atom-type symbols,
disorder, magnetic expansion, and spatial mCIF projection is in
{doc}`details/cif`.

*httk-atomistic* ships the CIF/mCIF parser, reader and writer stack under
`httk.atomistic.io.cif`, and registers its readers with *httk-core* through
`httk.registry.io.atomistic`. Importing `httk.core` therefore discovers the
`.cif` loader, so `httk.core.load` can dispatch a CIF file. `.cif`, `.mcif` and
their compressed forms (`.cif.gz`, `.cif.bz2`) all dispatch here.

Plain `load(path)` returns the native `ASUStructure` — a structure held as its
asymmetric unit, expanding to a full cell on demand (see {doc}`structures` and
{doc}`asu`). Pass `raw=True` to get the neutral parsed CIF payload instead, when
you want the file's contents without interpreting them as a structure:

```python
import httk.core  # discovery registers the ".cif" loader

payload = httk.core.load("structure.cif", raw=True)
block = payload["blocks"][0]           # one neutral asymmetric-unit mapping per structural block
print(payload["header"])               # the file's leading comment lines
print(block["symbols"])                # e.g. ["Na", "Cl"]
print(block["cell_parameters_exact"])  # ("a", "b", "c", "alpha", "beta", "gamma") as verbatim tokens
```

## The neutral CIF payload

The neutral payload is a mapping with `format` `"cif"` (`"mcif"` for magnetic
CIFs), a `blocks` list holding one asymmetric-unit mapping per structural block,
`unparsed` reasons for blocks that have atom sites but cannot be interpreted, and
the verbatim `header`. Numeric values are kept as strings; where the file carries
`_httk_*_exact` companion tags those exact tokens are preferred, so no precision
is lost at the I/O layer.

Two conveniences smooth over real-world files:

- **Inferred element symbols.** `_atom_site_type_symbol` is optional in the CIF
  core dictionary. When it is absent, each site's element is inferred from the
  leading element run of its `_atom_site_label` (`"MgM1"` → `Mg`), with a warning
  on the report channel, because inferring chemistry from a label is a guess. A
  label whose prefix names no element is not guessed at in strict mode: its block
  cannot be interpreted, so `load` omits it from `blocks` and records the reason in
  `unparsed` (the underlying parser raises a `ValueError` that the loader catches
  per block). With `repair=True` such a label is instead mapped to the non-chemical
  `"X"` with a warning.
- **Repair.** Passing `repair=True` enables a bounded set of warning-emitting
  repairs and stamps `repair=True` on neutral payloads. The low-level reader drops
  malformed *auxiliary* loops whose column counts do not line up and retries legacy
  non-UTF-8 path inputs as Latin-1. During `load`, the structure adapter additionally
  ignores invalid declared Wyckoff metadata in favor of the coordinates and clamps
  an individual refined occupancy no more than `0.1` outside `[0, 1]` to the nearest
  boundary. Larger violations remain errors. Strict loading rejects each of those cases.

### Partial occupancy and disorder

Site occupancy is represented without discarding chemistry. When several atom-site rows
generate exactly the same symmetry orbit, the reader combines their elements, occupancies,
charges, and source labels into one mixed `Species`. When a site's total occupancy is below
one, the remaining fraction is represented by an explicit `"vacancy"` constituent. A
co-located total above one that lies outside its stated-precision interval is normalized
without repair when the excess is no larger than `1/1000` and every constituent has a stated
precision, with a DEBUG diagnostic (a total within its stated precision is kept unchanged, as
before). An excess no larger
than `1/10` is rescaled with a warning under `repair=True`, or rejected with a `repair=True`
remedy hint otherwise; larger excesses are rejected. For the moment-free spatial report of an
mCIF, the same `1/10` cap applies under repair, and a partial mass channel may also be omitted.
These projections emit warnings where repair changes or omits source data and leave the native
magnetic structure unchanged.

Orbits that only partly overlap remain invalid, because they do not describe one shared
crystallographic site and cannot be combined as a species composition.

The CIF writer emits one atom-site row per non-vacancy constituent, preserving occupancies,
source labels, integral charge spellings, isotope/pseudo-site labels, and declared masses.
Read→write→read is covered over the disorder fixture corpus. State without an exact CIF
channel—fractional charges, spins, non-hydrogen attachments, assemblies, a net structure
charge, or an independently declared composition—is rejected rather than projected away.

### Atom-type symbols and isotopes

The CIF core dictionary's standard `_atom_type_symbol` values are interpreted as their
elements and optional oxidation states. Both magnitude-before-sign (`Fe3+`) and the common
sign-before-magnitude spelling (`Fe+3`) are accepted when the remaining token is an element.
The widespread isotope symbols `D` and `T` become
hydrogen constituents with species labels `D` and `T`. No default mass is invented for them:
the label already records the isotope, so a mass is set only when an `_atom_type_mass` or
`_atom_type.atomic_mass` table states one, and a write does not emit that loop when the source
had none. `X` maps to OPTIMADE's non-chemical `"X"`; `Vac`, `Va`, and `vacancy` map to
`"vacancy"` with zero mass.

Any other CIF-valid type symbol remains readable in strict mode. The reader emits one
warning per distinct unrecognized symbol, represents its chemistry as `"X"`, and preserves
the symbol without a charge suffix in the aligned species label. This covers conventional
pseudo-sites such as `M`, `R`, `LP`, and `Lp`, as well as arbitrary values such as `dummy`
or `FeNi`, without pretending that they name chemical elements.

### Declared Wyckoff data

The modern CIF atom-site declarations `_atom_site_site_symmetry_multiplicity`
(International Tables multiplicity) and `_atom_site_site_symmetry_order` (the
site-symmetry order) are honored when identifying Wyckoff positions. The deprecated
`_atom_site_symmetry_multiplicity` tag is never parsed: if it is the only
multiplicity-like tag in a block, httk ignores it and emits one debug-level note for
that block because legacy values are ambiguous between the two conventions. If a
modern declaration is present as well, the deprecated tag is ignored silently.

### Bond loops

A `_geom_bond_` loop becomes the loaded structure's bond network, checked
against the stated distances. Saving a structure that has a network
(`httk.core.save(structure, "x.cif")`) writes the loop, and its bond shapes and
sources as `_httk_` items of the httk CIF dictionary, which `load()` reads back. A
`_geom_torsion_` loop likewise becomes the network's torsion statements, each angle checked
against the geometry, and is written when the network has them. All are described in
{doc}`details/cif`, sections "Bond loops", "Torsion loops" and "Bond networks, shapes and
sources in CIF".

## Lossless CIF blocks

`load()` keeps only what the structure model has a channel for. To keep everything a data
block says (every item and loop, comments, numbers with their spelling and uncertainty), read
it as a {py:class}`~httk.atomistic.CIFStructure`: `CIFStructure.from_cif(path)` for a file with
one block, `read_cif_structures(path)` for one per block. A block converts like any structure
source and saves back losslessly:

```python
import httk.core
from httk.atomistic import ASUStructureView, CIFStructure, read_cif_structures

block = CIFStructure.from_cif("example.cif")       # exactly one data block, as written
print(block.value("_cell_length_a"))               # DecimalScalar('5.6402(3)')
structure = ASUStructureView(block).resolve()      # what httk.core.load("example.cif") gives
httk.core.save(read_cif_structures("several.cif"), "copy.cif")  # every block, equivalently
```

`store.save(block)` stores it as a {py:class}`~httk.atomistic.CIFStructureRecord`, whose
items are searchable rows. The content rule, conversion, storage and serving are in
{doc}`details/cif`, section "Lossless reading and `CIFStructure`".

## Bibliographic references

`cif_references(block)` returns the references a CIF data block states as
{py:class}`httk.core.ReferenceRecord` objects: first the publication the block describes
(`_publ_section_title`, `_publ_author_name` and the `_journal_*` items), then one reference per
row of the `_citation_*` category, with its authors and editors (single `_citation_*` items
complete the only, or the `primary`, looped row, as in ICSD files). It takes a lossless block such
as a `CIFStructure`. Text is kept as written, except that CIF 1.1 special-character codes
(`\'e` → é, `\a` → α, `\/o` → ø, …) are decoded and layout whitespace is collapsed. A reference
that would be empty is not returned; an INFO note on the report channel lists its data instead:

```python
from httk.atomistic import CIFStructure, cif_references
from httk.core.report import collect_reports

with collect_reports("info") as reports:
    references = cif_references(CIFStructure.from_cif("example.cif"))
for reference in references:
    print(reference.title, reference.journal, reference.year, reference.doi)
    print([person.lastname or person.name for person in reference.authors or ()])
for record in reports.records:  # references that could not be represented, with their data
    print(record.getMessage())
```

The field mapping and the exact text rules are in {doc}`details/cif`, section "Bibliographic
references".

## Lower-level API

The runnable {doc}`/examples/parse_cif` walks the lower-level `read_cif`,
`parse_cif_float` / `parse_cif_int` and `write_cif` API in full. `read_cif`
parses a CIF into a `(data_blocks, header)` tuple of raw named blocks without
interpreting any tag's meaning; `read_cif_asus` interprets the blocks into
asymmetric-unit mappings; and `write_cif` reconstructs a CIF, including its
`loop_` sections, from that neutral form. `read_cif` and `read_cif_asus` are
importable from `httk.atomistic.io.cif`; `write_cif` lives in
`httk.atomistic.io.cif.cif_writer` and the parse helpers in
`httk.atomistic.io.cif.cif_parser`.
