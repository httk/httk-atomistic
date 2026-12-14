# Vendored crystallographic symmetry datasets

This directory holds the authoritative, supported copies of the symmetry data that
*httk-atomistic* uses to build and expand asymmetric-unit structure representations
(`httk.atomistic.ASUStructure`). The checked-in files are the source of truth:
httk-atomistic supports exactly these versions.

They are the six canonical per-concern datasets published by upstream
data-generators, stored as byte-for-byte `.json.gz` artifacts of the upstream JSON-LD
publications. `httk.core.DatasetLoader` reads them through the ordinary lazy dataset
accessors; the complete document is parsed on first lookup. Upstream also publishes
`.sqlar` twins for large-dataset/lazy-access use, but the compressed JSON artifacts are
appropriately sized for these six vendored datasets.

The files are loaded through the accessors in `httk.atomistic.data` and included in
the wheel and sdist as package data.

| File | Size | Contents |
| --- | --- | --- |
| `symmetry_basics.json.gz` | 654 KB | 527 space-group **setting** records (230 reference settings) + 32 point groups |
| `spacegroup_setting_transforms.json.gz` | 13 KB | change-of-basis operation from each setting to its IT standard setting, for all 527 |
| `baernighausen_std.json.gz` | 384 KB | per-IT-number Bärnighausen transformations, one per conjugacy class of maximal subgroups, for all 230 |
| `continuous_euclidean_normalizer_std.json.gz` | 3 KB | per-IT-number continuous-normalizer bases, for all 230 |
| `affine_normalizer_cosets.json.gz` | 56 KB | affine-normalizer cosets for all 527 Hall entries |
| `isomorphic_subgroups_std.json.gz` | 535 KB | per-IT-number same-setting isomorphic subgroup transforms (indices up to 9), for all 230 |

For an entry `affine_transformation` with matrix `M`, the basis convention is
`B_child = M.T @ B_parent`. The full entry affine map is child-to-parent,
`f_parent = f_child @ M.T + v`. A split's `affine` takes a point on the parent position's
representative (`first_orbit`) branch, in parent coordinates, to a point on the child
position's representative branch, in child coordinates. It is the inverse of the entry map
composed with an operation of the parent group, so a round trip lands on the parent orbit,
not necessarily on the starting point, as pinned by `tests/module/test_subgroup_representation.py`.

## What is in `symmetry_basics.json.gz`

One record per space-group *setting*, not per space-group *type* — 527 settings, of
which exactly 230 carry `is_reference_setting: true`. Each record is **self-contained
in its own setting**: its `symops`, its `wyckoff` table, and its asymmetric-unit region
`asu`/`asu_str` are expressed in that setting's own coordinates. SG 15 Wyckoff letter `e`
is `0,y,1/4` in the reference setting `15:b1` but `1/4,0,z` in `15:c1`.

All numeric values are exact rational **strings** (`"1/8"`, `"-1"`), never floats, so
everything downstream stays exact.

Two properties this package relies on, both verified in `tests/module/test_symmetry_data.py`:

- `len(wyckoff[i].orbit) == multiplicity` for every entry, with centering translations
  already folded in and the orbit already deduplicated. Expansion is therefore a plain
  affine loop with no coincidence testing and no tolerance.
- `sum(hasfreedom) == rank(orbit[k].matrix)` for every orbit member, with non-free columns
  identically zero. So `hasfreedom` alone selects the free parameters, and the
  `first_orbit` strings never need parsing.

Two field-choice traps, both of which fail **silently**:

- Use `symops` and `orbit`, not `symops_mod_centering` and `orbit_mod_centering`. The
  latter are the centering-factored forms; mixing the two in a set comparison misreports
  every centred group.
- `orbit[0]` follows `first_orbit`, which differs from `first_orbit_ita` in 608 of the
  3440 Wyckoff entries. Both describe the same orbit, but only `first_orbit_ita` matches
  what International Tables prints; `first_orbit` is the branch that meets the asymmetric
  unit on an open set of its parameters.

## Setting transforms and subgroup datasets

`spacegroup_setting_transforms.json.gz` has one record per Hall entry, covering all 527
settings, each holding an exact rational `affine_transformation` with a `matrix` `M`
and `vector` `v`.

**The direction is the opposite of what the upstream field name suggests.** The pair maps
IT-standard coordinates *into* the setting's own coordinates:

```
x_own = M @ x_std + v                 # column-vector form
f_own = f_std @ M.T + v               # httk row-vector form
f_std = (f_own - v) @ inv(M).T        # reverse
B_own = inv(M).T @ B_std              # cell basis rows
```

`baernighausen_std.json.gz` and `continuous_euclidean_normalizer_std.json.gz` are
separate canonical datasets keyed by IT number. `spacegroup_subgroup_record()` composes
their two sections into the compatibility record used by the symmetry code; it does not
copy or normalize their exact values.

## Provenance and license

Source repository: <https://github.com/httk/data-generators>. Each file preserves its
upstream JSON-LD attribution and provenance header; all six are version `0.2.0` and
licensed under the Creative Commons Attribution 4.0 International License (CC BY 4.0).
See the adjacent [`LICENSE`](./LICENSE) for the required attribution. This differs from
the httk source code, which is AGPL — see the repository root.

The old vendored JSON slices are replaced by the canonical upstream per-concern
artifacts; no derived documents are generated here.

## Refreshing

There is no build-time or tooling dependency on data-generators. When a new upstream
release should be adopted, copy the six canonical `.json.gz` files from the upstream
`data/` directory into this directory byte-for-byte, review the diff (including the
version and attribution headers), update the table and version above, and re-run
`tests/module/test_symmetry_data.py`, which asserts the record counts and structural
invariants documented above.

A refresh can change which orbit branch is a position's representative (`first_orbit`).
Stored bond operations, retained domain representatives and protonet codes are counted from
it, so structure records written under the previous tables must be rebuilt rather than read,
and a changed protonet code needs a net form version bump.
