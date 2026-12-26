# Naming of *httk₂* structural classes

## Overview

| Geometrical information | Anonymous occupation | Assigned species |
| ----------------------- | -------------------- | ----------------- |
| None                    | `Formulatype`        |                   |
| Wyckoff only            | `BarePrototype`     | `BareProtostructure` |
| Wyckoff + covalent bonding net | `Protonettype` | `Protonetstructure` |
| Geometrical class       | `Prototype`         | `Protostructure` |
| Exact geometry          | `Structuretype`      | `Structure`       |

The two intermediate levels are separate structural families. `BarePrototype`
stores anonymous `PrototypeOccupation` values; `BareProtostructure` stores assigned
`WyckoffOccupation` values. They specify only a standard-setting space group and
its occupied Wyckoff positions. `Prototype` and `Protostructure` additionally
require an exact fundamental-domain representative, an assigned discriminator,
or both, identifying a particular geometrical class within the bare class.

`Protonettype` and `Protonetstructure` sit between the bare and refined levels.
Each is a bare prototype or bare protostructure plus a canonical descriptor of
its symmetric covalent bonding net. The net records covalent bonds only, written
`~`: bond order is unspecified and dative bonds count as covalent. A missing row
means "no covalent bond", not "no contact". The bond list is the structure's own
bond network: supplied by the caller, read from a CIF bond loop, or built by an
explicit call to the default distance model `distance_bonds`; *httk₂* never adds a
network to a structure on its own. See
{doc}`../prototypes` for the notation and {doc}`../canonicalization` for the
canonical form.

A protonetstructure label orders species by the canonical net, so cutting its
`__net` part does not always give the canonical bare protostructure label;
`BareProtostructureView` of a protonetstructure and its `bare_protostructure`
property re-canonicalize instead. The
anonymous levels do nest as string prefixes. See
[the species-order rule](../prototypes.md#species-order-of-protonetstructure-labels).

## Details

The naming of the structural classes in *httk* starts from:

* A **crystal structure**, `Structure`, has both precise geometry (atomic coordinates and cell parameters) and species information (chemical elements and may have, e.g., isotopes, oxidation states, etc.).

Structures can be given a “geometrical classification” representing less precise geometrical information. This notion is adopted from the related (but not identical) concept of isoconfigurational structures for which the geometrical constraint is: “the crystallographic point configurations (crystallographic orbits) and their geometrical interrelationships are similar” [https://doi.org/10.1107/S0108767307038081]. Specifically, we adopt this idea with the more specific meaning that two structures have the same “geometrical classification” if there exists a representation of them in the same spacegroup and setting (origin, orientation and cell choice; but usually disregarding enantiomorphs) where the same species occupy the same Wyckoff positions with similar values for all Wyckoff degrees of freedom (i.e., “similar point configurations”) in a unit cell where the cell parameters have similar values modulo an overall scaling factor. The exact degree of similarity has to be defined by numerical cutoff parameters. In *httk₂* this cutoff-based geometrical class is represented by `Protostructure` (or its anonymous counterpart `Prototype`) through an exact **representative** — a standard-setting fundamental-domain value that holds one exact realization of the class — and/or an assigned **discriminator** string. Two such values are compared at a chosen tolerance through the `similar` method, which measures the continuous distance between their representatives (see *Similarity*, below).

Removing that cutoff-based refinement leaves the higher-level classification that avoids the numerical cutoff by classifying only by the spacegroup, the occupied Wyckoff positions, and the species that occupy them. We mark this broader level with “Bare”. Hence:

* A **bare protostructure**, `BareProtostructure`, is a structural representation specifying only the spacegroup (also distinguishing enantiomorphs), the occupied Wyckoff positions, and the species that occupy them.

These classifications still *distinguish* the two members of an enantiomorphic
pair through their space groups, as stated above. Structure and classification
canonicalization preserves chirality by default. Pass
`preserve_chirality=False` to `canonical_bare_protostructure`,
`canonical_bare_prototype`, `canonical_protostructure`, or
`canonical_prototype` when the canonical classification should identify the two
partners. The same policy is available through
`canonical_asu(preserve_chirality=False)` or `normalize_chirality`.

We can take the weaker geometrical representation one step further, down to:

* A **formulatype**, `Formulatype`, keeps only how many sites each species class occupies (reduced, largest first, as `A3B`); disorder and partial occupancy do not affect it, and it is the prefix of every prototype and protostructure label. Its assigned cell in the overview is deliberately empty.
* A **chemical formula**, `ChemicalFormula`, sits outside the matrix as the occupation-based composition: it represents the structure only in terms of composition of the elements, each site weighted by its occupancy (`AnonymousFormula` is its anonymous rendering). The “Normalized Formula” gives the composition only in relative terms; any other unit cell representation can be condensed into a formula.

Going in another direction, one can strip the absolute meaning of the chemical species and classify occupation only in terms of equivalent and non-equivalent species (the sites carry placeholder/equivalence assignments — a template into which real species may later be filled in). We mark this anonymous-occupation direction with the suffix “-type”. Hence:

* A **structuretype**, `Structuretype`, has precise geometry but only an abstract representation that indicates which sites are occupied by equivalent species, i.e., an anonymous occupation template (and where the order of assignments is not regarded as relevant). It is the anonymous-occupation counterpart of `Structure`.

Following the same naming to a less precise geometrical classification takes us to:

* A **bare prototype**, `BarePrototype`, is the anonymous-occupation counterpart of `BareProtostructure`: the spacegroup, occupied Wyckoff positions, and occupation template, without geometrical refinement.
* A **prototype**, `Prototype`, is the anonymous-occupation counterpart of `Protostructure`: a geometrical class carrying an exact `FundamentalDomainTemplate` representative and/or a discriminator. The difference within either pair is species assignment, not geometrical information.

Earlier publications have used “protostructure” for what this API calls a
`BarePrototype`; other historical descriptions used it for the assigned Wyckoff
class. Interpret that terminology in the context of each publication. The
`Bare` prefix makes the current API distinction explicit without introducing
aliases with competing meanings.

The word “Template” itself survives only for the exact fundamental-domain anonymous values that serve as class anchors and ASU keys — `FundamentalDomainTemplate` and `ASUTemplate` — not for the exact anonymous family as a whole, which is `Structuretype`.

To cover a couple of other related names and explain how they differ:

* **Isopointal structures**: account for the spacegroup (with or without distinguishing enantiomorphic groups) and the same complete Wyckoff sequence, including repeated independent occupations but excluding the chemical identity of the occupying atoms.
* **Isoconfigurational structures**: isopointal structures further distinguished by geometrical classification (i.e., similarities in atomic coordinates and cell parameters, but sometimes with further requirements), however still described by colorless occupation.
* **AFLOW labels**: very similar to httk bare prototypes, except occupations are ordered by occupying element symbol, making the AFLOW labels different for, e.g., ZrO₂ (A2B_oP12_29_2a_a) and FeS₂ (AB2_oP12_29_a_2a). httk orders classes by site count, then Wyckoff letters, so both share the prefix `A2B_oP12_29_2a_a` and differ only in the suffixes `:O-Zr` and `:S-Fe`.
* **Extended AFLOW labels**: an extension of three digits is added to describe geometrical similarity (-001, -002, …), bringing them closer to discriminator-carrying prototypes.
* **Decorated AFLOW labels**: AFLOW labels are sometimes used with a “decoration” to indicate chemical species, although there does not seem to be one universal endorsed format. These decorations take AFLOW labels closer to httk bare protostructures.

## Similarity

The `similar` methods compare the discrete space group and occupied Wyckoff
positions first. Discriminators conflict when both are present and differ. If
both values carry representatives, their continuous distance is the total
Cartesian atom travel from the public `structure_delta` function. It maps the
structures into a common subgroup and setting, pairs compatible Wyckoff
orbits, and sums shortest periodic travel using each endpoint's own cell. It is
not a label comparison or a content-id comparison. A missing representative
leaves the continuous portion unspecified rather than fabricating a distance.

## Labels

The prototype notation is shared by the bare and refined families. Anonymous labels
render class groups as `A`, `B`, and so on. Assigned labels append the names of
the species classes after `:` (derived from the chemistry, such as `Ti` or
`Bi0.5Na0.5`, never a file's own species names). The discriminator remains separate, so two values can
render the same label while remaining unequal and having different content
identities. See {doc}`../prototypes` for the full grammar, the httk-vs-AFLOW
comparison, and the Pearson-symbol and parser rules.

## Storage

Each intermediate family has its own storage identity and registry family:

| Value | Storage identity | Registry family |
| --- | --- | --- |
| `BarePrototype` | `atomistic_bare_prototype` | `bare_prototypes` |
| `BareProtostructure` | `atomistic_bare_protostructure` | `bare_protostructures` |
| `Protonettype` | `atomistic_protonettype` | `protonettypes` |
| `Protonetstructure` | `atomistic_protonetstructure` | `protonetstructures` |
| `Prototype` | `atomistic_prototype` | `prototypes` |
| `Protostructure` | `atomistic_protostructure` | `protostructures` |

Refined representatives and discriminators participate in content identity.
Bare records contain neither. A database can store a bare parent and several
refined classes sharing its label as distinct entries. Count by content identity,
not by label. Existing development databases must be rebuilt; there is no legacy
layout or upgrade support.
