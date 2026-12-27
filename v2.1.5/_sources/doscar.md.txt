# VASP total density of states

`httk.atomistic.integrations.vasp.io.doscar.read_doscar(path, spin_mode=...)`
reads the six-line DOSCAR header and its declared `NEDOS` total-DOS rows. The
caller states whether the total block is `nonmagnetic` or `collinear`; the
reader requires three columns for nonmagnetic data and five for collinear
data. Energy, DOS, integrated DOS and Fermi energy remain exact `Fraction`
values. Energies must increase strictly. Paths are owned and closed by the
reader; caller-owned text streams stay open.

```python
from fractions import Fraction
from io import StringIO

from httk.atomistic.integrations.vasp.io.doscar import read_doscar

text = """    2    2    1    0
  0.1E+02  0.2E-09  0.2E-09  0.2E-09  0.5E-03
  1.0E-004
  CAR
 example
     2.0   -6.0      3      0.5   1.0
  -6.0  0.0  0.0
  -1.0  0.5  1.25
   0.5  0.25 2.0
"""
dos = read_doscar(StringIO(text), spin_mode="nonmagnetic")
(total,) = dos.channels
assert dos.fermi_energy == Fraction(1, 2)
assert total.name == "total"
assert total.density == (0, Fraction(1, 2), Fraction(1, 4))
```

The result has one `total` channel for nonmagnetic data, or named `up` and
`down` channels for collinear data. The reader stops after the total block and
does not parse any atom-projected sections. It does not infer spin mode from
the column count. Raw DOS samples may be negative, for example from higher-order
smearing, and the reader preserves them. Numerical routines that require a
nonnegative DOS can reject such samples. VASP documents the six-line header,
total-DOS columns, spin column layout and units as states/eV and states in the
[DOSCAR reference](https://vasp.at/wiki/DOSCAR).
