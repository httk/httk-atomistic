# httk-atomistic

![Status: Early beta](https://img.shields.io/badge/status-early--beta-orange)

> **⚠️ EARLY BETA**
>
> This is an early beta release of *httk₂*. The organization of the packages
> and their APIs should not yet be regarded as stable, and may change between
> releases.

*httk-atomistic* is a [*httk₂*](https://github.com/httk/httk2) module providing crystal structure representations under the namespace `httk.atomistic`.

It also provides the atomistic file-I/O layer: reading and writing CIF/mCIF (also losslessly, as `CIFStructure` blocks), VASP POSCAR/CONTCAR and WAVECAR, the structure files of Quantum ESPRESSO, ABINIT, CP2K and LAMMPS, the lossless `.httkstruct` exact structure format, and trajectory JSONL; and reading VASP outputs (OUTCAR, XDATCAR, OSZICAR, EIGENVAL, DOSCAR, POTCAR), Quantum ESPRESSO and ABINIT outputs, and LAMMPS dumps. The readers and writers register automatically on `import httk.core`, so `httk.core.load` and `httk.core.save` pick them up.
