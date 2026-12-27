# Data precision in detail

A data file states its numbers to a definite number of digits, and that is a claim.
`0.3333` says a coordinate is known to about `1e-4` of a cell edge; `0.33` says only
`1e-2`. httk records that claim and uses it, so a matching tolerance or an spglib
`symprec` follows the data instead of being a constant somebody guessed.

```python
from httk.atomistic import structure_tolerance
from httk.core import load

asu = load("measured.cif")
asu.coordinate_precision      # Fraction(1, 10000) — from the file's own digits
asu.cell.precision            # Fraction(3, 10000) — widened by a stated esd
structure_tolerance(asu)      # a matching tolerance derived from both
```

## What is recorded

Two values, on the objects that own the numbers they describe.

| | Where | Units |
| --- | --- | --- |
| coordinate precision | {py:class}`~httk.atomistic.Sites` | fractional (dimensionless) |
| basis precision | {py:class}`~httk.atomistic.Cell` | the cell's length units |

Both are exact rationals — `1e-4` is `Fraction(1, 10000)` — so nothing picks up binary
noise on the way to becoming a tolerance. `None` means **unknown**, which is a real answer
and not the same as claiming exactness. A non-positive value is rejected: zero would assert
an exactness no measurement has.

`UnitcellStructure` reads both through, and adds the value a tolerance actually wants:

```python
structure.coordinate_precision     # fractional
structure.basis_precision          # a length
structure.cartesian_precision()    # the coordinate precision as a length
```

`cartesian_precision()` multiplies by the **longest** cell edge — the largest displacement
a fractional uncertainty can produce — and takes the cell's own precision as a floor, since
a cell known only to `1e-3` cannot place an atom better than that however many digits the
coordinates carry. The same `1e-4` coordinates therefore mean `5e-4` in a 5 Å cell and
`3e-3` in a 30 Å one, which is the entire reason a fractional precision has to be converted
before it is used as a distance.

```{admonition} Precision is not part of identity
:class: note

It takes no part in `==`, on `Cell`, `Sites`, `UnitcellStructure`, or in
{py:func}`~httk.atomistic.same_crystal`. The same atoms read from a more carefully written
file are still the same structure. (`Cell.__eq__` already ignored the `scale`/`unscaled`
factoring for the same reason.)
```

## Where it comes from

Any source that writes its numbers to a definite number of digits infers a precision from
them.

**CIF** states both a number of digits and, often, an explicit standard uncertainty. Where
both are present the **coarser** wins, that being the weaker and therefore safer claim — so
`5.6402(3)` is precise to `3e-4`, not to the `1e-4` its four decimals alone would suggest.

**POSCAR** has no uncertainty concept, so the digits are all there is. Direct coordinates
written exactly as the conventional special fractions `0.0`, `0.5`, or `1.0` make no
precision claim; signed forms follow the same rule. Extra written digits remain significant,
so `0.500` claims a step of `1e-3`. Two conversions happen when the structure is built,
because they need the assembled cell:

- Cartesian coordinates are lengths. Their componentwise precision is transformed through
  the exact inverse cell basis, and the largest resulting component bound becomes the scalar
  fractional-coordinate precision. This remains conservative for skewed cells.
- The cell vectors are multiplied by the scaling factor, so their precision scales with
  them. The scaling factor's **own** digits are deliberately not charged as uncertainty: it
  defines units rather than being measured apart from the rows it scales, and charging it
  would declare a 5.64 Å cell precise to only half an ångström because the file wrote
  `1.0`.

Across a set of values the **coarsest claimed precision** wins: a structure is only as
precisely stated as its least precisely stated non-special number. Thus `0.50` in a table of
six-decimal coordinates limits the table to `1e-2`, while a conventional Direct-coordinate
`0.5` does not override the other coordinates' claim.

A value written as an exact rational — `1/3` — states a value rather than a measurement and
contributes nothing at all, rather than dragging the table down to the width of its last
digit.

The underlying primitive is in httk-core and is usable directly:

```python
from httk.core import combined_precision, decimal_precision

decimal_precision("0.3333")      # Fraction(1, 10000)
decimal_precision("1.2e-3")      # Fraction(1, 10000)
decimal_precision("1/3")         # None — exact, not measured
combined_precision(["0.123456", "0.5"])   # Fraction(1, 10) — the coarsest
```

### Supplying a precision when loading

`httk.core.load(path, precision=...)` is accepted by every structure reader (CIF, mCIF, POSCAR/CONTCAR), so
format-agnostic code can pass the same keyword whatever the file is. It is a Cartesian
precision in Å and must be a finite number greater than zero; an invalid value raises
`ValueError` for every format.

- **POSCAR/CONTCAR**: the value replaces the digit-derived precision of the cell and
  coordinates; it does not change the values. Relaxed CONTCAR files are written to full
  double precision, whose digits claim ~machine epsilon, so pass a realistic value such as
  `5e-4`; without one, building the structure emits a recommendation warning (reading
  the raw payload with `raw=True` does not). A negative scale line (a
  target volume) still needs a cube root, which stays a deterministic rational
  approximation.
- **CIF and mCIF**: accepted and validated, but without effect. Every number is read as the
  exact decimal it writes, with its precision taken from its own digits and standard
  uncertainty; nothing is converted from floats, so there is nothing for a caller-supplied
  precision to govern, and the loaded structure is identical to one loaded without it.

### Numbers are read exactly as written

Every structure and trajectory reader builds its values from the numbers exactly as the
file writes them: `3.567` is `3567/1000`, and a full-precision CONTCAR token keeps all its
digits. The precision is still derived from the written digits (or set with `precision=`);
it never changes the values. JSON numbers in trajectory JSONL are floats, and each embeds
as its shortest decimal (`0.1` is `1/10`). An exact value is bounded: a written number
whose digit count plus exponent magnitude exceeds 4300 (Python's integer-string limit) is
refused promptly rather than expanded: a reader or a symmetry-operation string raises
`ValueError`, and an `elements_ratios` or `species.concentration` literal in a stored-structure
filter is an invalid-value filter error.

Recovering an exact rational the file only approximates, such as `1/3` from
`0.3333333333333333`, is an explicit step (`UnitcellStructure.rationalized()`), never part
of reading. The one exception is CIF: a coordinate written as `0.3333` or `0.3333(2)` at a
Wyckoff special position is mapped onto that position's exact `1/3` within the
precision-derived tolerance. To keep every written coordinate (`3333/10000`) instead, build
the structures with zero tolerance,
`httk.atomistic.asu_structures_from_cif(httk.core.load(path, raw=True), tolerance=0.0)`;
symmetry images of such a site are then distinct sites, and a declared Wyckoff letter the
written coordinate does not lie on exactly is an error.

### Rationalizing explicitly

`UnitcellStructure.rationalized()` is the explicit, lossy opt-in that snaps each reduced
coordinate within `coordinate_tolerance`, and the cell within `basis_tolerance` (a length),
to the simplest number in that interval: the smallest-denominator rational or the shortest
decimal, whichever has fewer digits (a tie goes to the decimal). So `0.3333` becomes `1/3`,
while a relaxed `0.3549999999999969` becomes `0.355` rather than `60/169` once the structure
states a realistic precision (`load(path, precision=5e-4)`) or explicit tolerances are given;
read with its digit-derived `1e-16` precision, a full-precision CONTCAR keeps its float noise.
An omitted tolerance defaults to half the stated precision (`coordinate_precision` or
`basis_precision`, the coarsest of the source's numbers), capped at `1e-4`; a component
with neither a tolerance nor a stated precision is left unchanged. The result has plain
`Sites` and keeps the recorded precision.

Cells never lose their radicals. A cell built from parameters (as every CIF cell is) snaps
only `a`, `b` and `c` and keeps its exact angles, so a hexagonal `gamma` stays exactly `120`;
a cell with a rational basis snaps each unscaled entry within `basis_tolerance / scale`; any
other cell is left unchanged.

This is how a decimal round trip recovers non-terminating rationals. A POSCAR write renders
`1/3` as `0.3333333333333333`, which reads back exactly as written, with a precision of
`1e-16`; rationalizing within that precision recovers `1/3`:

```python
import tempfile
from fractions import Fraction
from pathlib import Path

from httk.core import load, save
from httk.atomistic import Cell, Sites, UnitcellStructure

exact = UnitcellStructure(
    Cell([[4, 0, 0], [0, 4, 0], [0, 0, 4]]),
    Sites([[Fraction(1, 3), Fraction(2, 3), Fraction(1, 4)]]),
    species_at_sites=["Si"],
)
path = Path(tempfile.mkdtemp()) / "POSCAR"
save(exact, path)
reread = load(str(path), precision=1e-12)  # an explicit precision also silences the CONTCAR advice
reread.sites.reduced_coords == exact.sites.reduced_coords                 # False
reread.rationalized().sites.reduced_coords == exact.sites.reduced_coords  # True
```

## What it is used for

{py:func}`~httk.atomistic.structure_tolerance` turns a recorded precision into a matching
tolerance, and it is the default for every tolerant operation in the package:
{py:func}`~httk.atomistic.recognize_asu`, `ASUStructureView`,
{py:func}`~httk.atomistic.asu_structure_from_cif`, and spglib's `symprec`. Passing an
explicit `tolerance=` still overrides it.

The tolerance is the Cartesian precision times two — two independently rounded values can
differ by twice their precision, so anything tighter would reject data that is in fact
consistent — capped so that it can never reach half the closest approach between two sites,
which is what would let genuinely distinct atoms merge.

As a calibration, coordinates written to four decimals in a 5 Å cell derive exactly `1e-3`,
matching the fallback used when precision is unknown. Recorded precision lets other data
derive an appropriate value.

### Why it matters

Consider a CIF written to three decimals whose site is meant to sit on Wyckoff `4e` of
space group 15 (`0, y, 1/4`), rounded to `0.001 0.333 0.251` — 0.005 Å off in *x* and
0.007 Å off in *z*:

| tolerance | outcome |
| --- | --- |
| fixed `1e-3` | misses the special position, lands on the general position `8f`, generates **8 atoms** |
| derived `0.014 Å` | recognised as `4e`, generates **4 atoms** |

Using the recorded precision avoids silently producing a structure with twice the correct
number of atoms in this case.

```{admonition} Minimum separation is a cap, not a precision
:class: important

The minimum separation bounds a derived tolerance from above. Treating it as part of the
recorded precision would be incorrect: two accidentally close atoms would make a structure
look far more precisely stated than it is.
```

## Serving it

Two provider-specific OPTIMADE properties, described by published definitions from
[schemas.httk.org](https://schemas.httk.org) rather than paraphrased locally:

| Property | Definition | Unit |
| --- | --- | --- |
| `_httk_coordinate_precision` | `core/fractional_coordinate_precision` | dimensionless |
| `_httk_basis_precision` | `core/length_precision` | ångström |

Both serve `null` for a structure that states no precision. OPTIMADE standardises nothing
here — the only `standard_uncertainty` in its structures definition is CODATA metadata
inside a unit definition — so these carry the `_httk_` prefix OPTIMADE requires of a
database-specific property name, while the definitions keep their own `$id`.

Storing precision needs nothing special: `float` and `Fraction` are already first-class
scalar kinds in httk-store.

## See also

- {doc}`asu` — where the derived tolerance is used
- {doc}`/examples/precision` — a runnable walkthrough
