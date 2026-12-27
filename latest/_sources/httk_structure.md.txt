# Exact structure files (`.httkstruct`)

The `httk-structure` format stores one structure losslessly: for every
`UnitcellStructure` `s`, `httk.core.load(path)` of a saved file gives a structure
equal to `s` with the same content id. It keeps everything that makes up the
structure — the exact cell (its `scale` and `unscaled_basis` factoring, irrational
`sqrt` entries included), reduced coordinates, the stated precisions, species
with occupancies, masses, charges, spins and labels, site moments, assemblies,
symmetry and composition declarations, the source metadata, and the bond network
(`structure.bonds`, see {doc}`details/asu`) with its shapes, torsion statements and
the sources that assigned them. Use it to keep a structure exactly, for example as
the recorded input of a calculation; use {doc}`cif` or {doc}`poscar` to exchange
structures with other software. The format is specific to *httk₂*.

```python
from httk.core import load, save

save(structure, "input.httkstruct")      # any httk structure; ASUs are expanded to the unit cell
same = load("input.httkstruct")          # -> UnitcellStructure, == structure
save(structure, "input.httk.json", format="httk-structure")  # any other filename
same = load("input.httk.json", format="httk-structure")
```

The loader dispatches on the `.httkstruct` extension (also compressed, as in
`.httkstruct.gz`); *httk-core* dispatches on the final suffix only, so a
`.httk.json` name would claim every `.json` file and is instead reached through
`format="httk-structure"`. Values that are not exact *httk₂* structures (spglib-like
tuples, ASE or pymatgen objects, and the float-owning `NumericUnitcellStructure`) are
refused rather than converted silently: pass `UnitcellStructureView(value)` to make
that conversion explicit. Only the structure
is kept: a live `VASPStructure`'s POSCAR-specific state (its comment line, selective
dynamics flags and Cartesian form) is not part of the structure and is not stored.

A file is one deterministic JSON object (sorted keys, ASCII), so the same structure
state gives identical bytes. Exact numbers are strings with one canonical spelling:
rationals as `"-3"` or `"173/97"` in lowest terms, and irrational values as sums of
at most four `R*sqrt(K)` terms with squarefree radicands `K <= 1000`, e.g.
`"1/2*sqrt(3)"` or `"1-3/2*sqrt(3)"` (crystallographic cells need only `sqrt(2)`,
`sqrt(3)` and `sqrt(6)`). Floats appear only for species masses and torsion angles and
their uncertainties, which are floats in the structure model too.

Reading never evaluates or imports anything: the reader
rejects unknown members, unknown versions, wrong shapes, non-canonical or
oversized numbers, and malformed JSON with a `ValueError`. Its size limits keep any
accepted file cheap to load: at most 1024 characters per number (256 in the cell) or
other string, at most 192 symmetry operations of at most 64 characters each, at most
100000 bonds and 25000 torsion statements, and no cell whose scale or determinant
nearly cancels to zero. Saving refuses the same.

The `bonds` member is `null` when no network is known. Otherwise it holds the
network in the normal form `structure.bonds` has. Each bond names two 0-based site
indices and the lattice translation that moves the partner's atom, spelled as an
`x,y,z` operation of at most 64 characters in the one form `AffineOperation.to_xyz()`
gives (`"x,y,z"`, `"x-1,y,z+1"`); an empty `pairs` array states that the structure
has no bonds. `shapes` gives one symbol or `null` per site, a torsion statement
names four sites and four translations, and the three sources record who assigned
the bonds, shapes and torsions:

```json
{
  "bonds": {
    "pairs": [{"operation": "x,y,z", "partner": 1, "site": 0},
              {"operation": "x-1,y,z+1", "partner": 2, "site": 0},
              {"operation": "x,y-1,z", "partner": 2, "site": 1}],
    "shapes": ["L2", null, "A2"],
    "torsions": [{"angle": 61.25, "operations": ["x,y,z", "x,y,z", "x,y,z", "x,y,z+1"],
                  "sites": [1, 0, 2, 1], "symbol": "g", "uncertainty": 0.5}],
    "source": {"description": "bonds by hand", "software": "test", "uri": null, "version": "1"},
    "shapes_source": null,
    "torsions_source": {"description": null, "software": null, "uri": "https://example.org/torsions",
                        "version": null}
  }
}
```

The reader checks that every site index is below the number of sites; the
structure constructor then refuses what is semantically invalid (a bond of an atom
to itself, a translation along a non-periodic axis, a shape that does not fit its
site's bond count). The normative schema is
the `httk.atomistic.io.httk_structure` module docstring.
