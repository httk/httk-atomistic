"""Canonical forms for noisy input: tolerant recognition composed with exact normalization.

:func:`canonical_asu` bridges the two layers. Before tolerant recognition, the exact unit-cell geometry
is put in an anonymous P1 frame, giving spglib one deterministic basis, origin, and site order for
every exact re-expression of the same measured structure. The tolerant layer
(:func:`~httk.atomistic.recognize_asu`, backed by spglib) then snaps that stable input onto a space
group within a Cartesian tolerance. The exact layer selects an anonymous protostructure-first
representative. :func:`canonical_asu_legacy` retains the metric-first convention.

This module is deliberately outside ``lift.py``: ``lift`` imports ``recognition`` (for its tolerance
helpers) and stays spglib-free, while this composer imports both.
"""

from collections import Counter
from fractions import Fraction
from typing import Literal, overload

from httk.core import FracVector

from httk.atomistic.models.bareprotostructure.backend import BareProtostructureBackend
from httk.atomistic.models.bareprotostructure.bareprotostructure import BareProtostructure
from httk.atomistic.models.bareprototype.backend import BarePrototypeBackend
from httk.atomistic.models.bareprototype.bareprototype import BarePrototype
from httk.atomistic.models.protostructure.backend import ProtostructureBackend
from httk.atomistic.models.protostructure.protostructure import Protostructure
from httk.atomistic.models.prototype.backend import PrototypeBackend
from httk.atomistic.models.prototype.prototype import Prototype
from httk.atomistic.models.structure.asu import ASUStructure, WyckoffSite
from httk.atomistic.models.structure.like import StructureLike
from httk.atomistic.models.structure.unitcell_view import UnitcellStructureView
from httk.atomistic.symmetry.lift import (
    _canonical_without_bfs,
    _niggli_reduced_entry,
    _SolverLimitError,
    canonicalize_legacy,
)
from httk.atomistic.symmetry.limits import CanonicalizationLimitError, _budget_scope, _checkpoint
from httk.atomistic.symmetry.recognition import recognize_asu, structure_tolerance

__all__ = ["canonical_asu", "canonical_asu_legacy", "canonicalize"]


def _exact_p1(view: UnitcellStructureView) -> ASUStructure:
    """Return the exact unit-cell geometry as a P1 asymmetric unit."""
    sites = [
        WyckoffSite("a", FracVector(coordinate).normalize(), species)
        for coordinate, species in zip(view.sites.reduced_coords.to_fractions(), view.species_at_sites)
    ]
    return ASUStructure(
        view.cell,
        1,
        sites,
        view.species,
        coordinate_precision=view.sites.precision,
        charge=view.charge,
    )


def _preconditioned_p1(view: UnitcellStructureView) -> ASUStructure:
    """Return a deterministic P1 frame for recognition: exact Niggli-reduced cell, sorted wrapped sites.

    spglib's tolerance-boundary result can shift under an equivalent lattice shear or site reordering.
    Recognition needs only *one* deterministic frame per measured structure, not the full exact
    terminal normal form: an exact Niggli-reduced cell removes the basis-choice freedom and a
    deterministic sort (by species, then wrapped fractional coordinate) removes the site-ordering
    freedom, at a fraction of the cost of the metric stabilizer, translation quotient, and surd
    orientation that :func:`_canonical_without_bfs` runs.  This does not fully canonicalize -- an
    origin shift still moves the wrapped coordinates, and a degenerate Niggli cell can settle on
    equivalent-but-distinct bases -- so it is a cheap stabilizer, not a normal form; the P1 invariance
    batteries (``tests/module/test_lift_p1.py``) are the evidence that it suffices for recognition.
    """
    reduced = _niggli_reduced_entry(_exact_p1(view))
    sites = sorted(
        (WyckoffSite("a", site.free_params.normalize(), site.species) for site in reduced.wyckoff_sites),
        key=lambda site: (site.species, site.free_params.to_fractions()),
    )
    return ASUStructure(
        reduced.cell,
        1,
        sites,
        reduced.species,
        coordinate_precision=reduced.coordinate_precision,
        charge=reduced.charge,
    )


def _reversed_p1_frame(structure: ASUStructure) -> ASUStructure:
    """Return a fixed secondary spglib frame with the canonical P1 site order reversed.

    Spglib can be sensitive to which atom is encountered first even when basis, origin, and geometry
    are identical. The primary sorted P1 frame remains the common path; this deterministic reverse is
    tried only when that frame finds no symmetry above P1. Unlike retrying the caller's original
    frame, it is identical for every exact re-expression of the measured structure.
    """
    if structure.spacegroup.it_number != 1:
        raise ValueError("secondary recognition frame requires a P1 structure")
    return ASUStructure(
        structure.cell,
        structure.spacegroup,
        tuple(reversed(structure.wyckoff_sites)),
        structure.species,
        coordinate_precision=structure.coordinate_precision,
        charge=structure.charge,
    )


def _fits_within(view: UnitcellStructureView, recognized: ASUStructure, tolerance: float) -> bool:
    """Whether the recognized model reproduces every input site within ``tolerance`` (Cartesian).

    The recognized ASU lives in the input's own frame, so its expansion shares the input cell.  The
    match is *bijective*: an augmenting-path bipartite matcher pairs every input site with a distinct
    same-species model site within ``tolerance``. A greedy nearest-pair matcher is insufficient here:
    assigning a flexible input to the closest model can strand another input that had only that model
    available, and the outcome then depends on site ordering. Per-species counts must also match, so a
    model that drops, adds, or merges atoms is rejected.

    This is the tolerant layer, so distances are computed in plain floats (a per-component
    minimum-image wrap -- an upper bound on the true minimum-image distance, exact for the
    near-coincident pairs that matter, conservative i.e. over-estimating otherwise).  Near-boundary
    acceptance is therefore float-determined, as the whole recognition stage already is.
    """
    expanded = UnitcellStructureView(recognized)
    input_coords = [[float(value) for value in row] for row in view.sites.reduced_coords.to_fractions()]
    input_species = list(view.species_at_sites)
    model_coords = [[float(value) for value in row] for row in expanded.sites.reduced_coords.to_fractions()]
    model_species = list(expanded.species_at_sites)
    if Counter(input_species) != Counter(model_species):
        return False
    basis = view.cell.basis.to_floats()
    limit = tolerance * tolerance
    candidates: list[list[tuple[float, int]]] = [[] for _ in input_coords]
    for i, (coordinate, species) in enumerate(zip(input_coords, input_species)):
        _checkpoint()
        for m, (other, other_species) in enumerate(zip(model_coords, model_species)):
            _checkpoint()
            if other_species != species:
                continue
            wrapped = [coordinate[k] - other[k] - round(coordinate[k] - other[k]) for k in range(3)]
            cartesian = [sum(wrapped[k] * basis[k][axis] for k in range(3)) for axis in range(3)]
            distance = sum(component * component for component in cartesian)
            if distance <= limit:
                candidates[i].append((distance, m))
    if any(not choices for choices in candidates):
        return False
    for choices in candidates:
        _checkpoint()
        choices.sort()

    # Deterministic Kuhn-style augmenting paths, implemented iteratively so large cells do not risk
    # Python's recursion limit. Start with the most constrained inputs to keep paths short.
    model_for_input: dict[int, int] = {}
    input_for_model: dict[int, int] = {}
    for root in sorted(range(len(input_coords)), key=lambda index: (len(candidates[index]), index)):
        _checkpoint()
        queue = [root]
        seen_inputs = {root}
        seen_models: set[int] = set()
        previous_input: dict[int, int] = {}
        terminal: int | None = None
        while queue and terminal is None:
            _checkpoint()
            current = queue.pop(0)
            for _distance, model in candidates[current]:
                _checkpoint()
                if model in seen_models:
                    continue
                seen_models.add(model)
                previous_input[model] = current
                matched = input_for_model.get(model)
                if matched is None:
                    terminal = model
                    break
                if matched not in seen_inputs:
                    seen_inputs.add(matched)
                    queue.append(matched)
        if terminal is None:
            return False
        model = terminal
        while True:
            _checkpoint()
            current = previous_input[model]
            previous_model = model_for_input.get(current)
            model_for_input[current] = model
            input_for_model[model] = current
            if previous_model is None:
                break
            model = previous_model
    return True


def _recognition_sweep(
    view: UnitcellStructureView,
    base: float,
    factors: tuple[Fraction | float | int, ...],
) -> tuple[ASUStructure | None, list[str]]:
    """Return the loosest fitting recognized model and diagnostics for failed members."""
    failures: list[str] = []
    for factor in sorted(factors, key=lambda value: -float(value)):
        _checkpoint()
        symprec = base * float(factor)
        try:
            # the canonicalizers carry the network themselves, from the frame they recognize
            recognized = recognize_asu(view, tolerance=symprec, _retain_found_transform=True, _carry_bonds=False)
        except ValueError as error:
            failures.append(f"{symprec:g}: {error}")
            continue
        # Some spglib results are only invalidated when their ASU is expanded lazily. This happens,
        # for example, when a loose symprec merges two distinct partially occupied split sites and
        # recognition assigns both to the same special-position orbit. Such a candidate is simply a
        # failed member of the tolerance sweep; a tighter member may preserve both legitimate sites.
        try:
            fits = _fits_within(view, recognized, base)
        except ValueError as error:
            failures.append(f"{symprec:g}: recognized model is structurally invalid: {error}")
            continue
        if not fits:
            failures.append(f"{symprec:g}: recognized model exceeds the base tolerance")
            continue
        return recognized, failures
    return None, failures


def canonical_asu_legacy(
    structure: StructureLike,
    *,
    tolerance: float | None = None,
    factors: tuple[Fraction | float | int, ...] = (Fraction(1, 5), 1, 5),
    lift: bool = False,
    preserve_chirality: bool = True,
) -> ASUStructure:
    """Return the legacy metric-first canonical ASU of a measured structure's symmetry.

    This is the noisy-input counterpart to :func:`~httk.atomistic.canonicalize_legacy`: it first normalizes
    the exact measured geometry in P1, recognizes its symmetry with spglib, and then canonicalizes the
    recognized result exactly. P1 preconditioning prevents spglib's tolerance-boundary result from
    depending on an equivalent input shear, origin shift, or site ordering.

    An :class:`~httk.atomistic.ASUStructure` input is expanded to its unit cell first and the symmetry
    is re-recognized from the actual coordinates -- always from the geometry, never the declared
    label.  Re-recognition can raise a declared symmetry (a hand-written low-symmetry cell whose
    coordinates in fact support more) and can also lower it (a declared symmetry the coordinates do
    not support at the derived tolerance).

    Recognition is swept over the ``base * factor`` symprecs from loosest to tightest.  A member is
    accepted only when its recognized model reproduces every input site within the **base** tolerance
    (never the swept one), by an injective same-species match, and matches the per-species site counts.
    The first accepted member wins -- by the same operation-count monotonicity the loosest fitting
    member is the highest-symmetry one -- so recognition (and the expensive stage) runs once in the
    common case, and a looser member still rescues a tolerance-boundary flip a tighter one fails.

    ``lift`` selects the expensive stage applied to that winner:

    * ``lift=False`` (default): it is mapped to the deterministic canonical representative *within its
      recognized group* -- the exact terminal representation (setting, origin, orbit representatives,
      basis orientation all fixed), returned *without* searching upward.  The result is the canonical
      form of the recognized symmetry; no pseudosymmetry above it is sought.
    * ``lift=True``: it is additionally run through the exact upward search
      (:func:`~httk.atomistic.canonicalize_legacy`) to find higher pseudosymmetry the recognition missed.
      This is exact but can be expensive -- minutes and beyond for low-symmetry, many-atom cells.

    Tolerance bound: the recognition stage is held to the base tolerance -- every returned atom sits
    within ``base`` of the input.  Under ``lift=False`` that is the whole bound (no further hops).
    Under ``lift=True`` each lift hop can move coordinates and snap the metric by up to another
    ``base`` and the residual/path are not re-checked here, so the returned structure's distance from
    the input is bounded roughly by ``base * (1 + hops)``.

    Determinism: the recognition stage is floating-point/spglib-based, so its outcome is reproducible
    on one platform but may differ across floating-point architectures or spglib builds.  The exact
    stage is platform-independent and erases spglib's representational freedom for ordinary rational
    crystallographic Gram matrices, so cross-platform variation is confined to *which* symmetry is
    accepted near a tolerance boundary, never to *how* an accepted symmetry is represented.  An exact
    non-rational Gram whose canonical Cartesian factor requires nested radicals outside the supported
    surd field remains idempotent but can retain its input's global Cartesian rotation. Free-parameter
    values are the exact group average of each orbit's measured members, read back by row-Hermite
    chart projection, so two noisy measurements of the same crystal can reach the same Wyckoff
    choices with slightly different rational parameter values.

    :param structure: The measured structure, ``UnitcellStructure`` or ``ASUStructure``.
    :param tolerance: The base Cartesian tolerance, or ``None`` to derive it from the structure's
        stated precision (:func:`~httk.atomistic.symmetry.recognition.structure_tolerance`).
    :param factors: Multipliers for the recognition symprec sweep; each candidate symprec is
        ``base * factor``.
    :param lift: Whether to search upward for pseudosymmetry above the recognized group (default
        ``False``: return the canonical representative of the recognized symmetry).
    :param preserve_chirality: How enantiomorphic space groups are canonicalized.  By default
        (``True``) the recognized group is kept, so a genuinely chiral crystal retains its handedness.
        When ``False`` a result landing in the higher member of one of the 11 enantiomorphic pairs
        (76/78, 91/95, 92/96, 144/145, 151/153, 152/154, 169/170, 171/172, 178/179, 180/181, 212/213)
        is mapped to the LOWER-numbered member by an exact chirality-flipping transformation
        (fractional coordinates ``f -> (-f) mod 1`` with the cell basis unchanged -- the Cartesian
        inversion ``r -> -r`` -- and the group swapped to its partner), so an enantiomorphic pair shares
        one canonical representative and the canonical labels of the two partners coincide.  The exact
        bridge :func:`~httk.atomistic.normalize_chirality` maps a preserved (``True``) result to the
        normalized (``False``) one directly, without re-canonicalizing.  A structure carrying site
        moments is never flipped (axial vectors are out of scope under improper maps) and is left in
        its own group regardless of this flag.
    :return: The canonical asymmetric unit.
    :raises ImportError: If spglib is unavailable when symmetry must be searched (the error names the
        ``httk-atomistic[default]`` extra).
    :raises ValueError: If recognition fails or is rejected at every swept tolerance.
    """
    source_view = UnitcellStructureView(structure)
    base = structure_tolerance(source_view) if tolerance is None else float(tolerance)

    # spglib is not representation-invariant near a tolerance boundary: equivalent lattice shears,
    # origin shifts, or site orderings can make it return different snapped models. Precondition the
    # exact, unsnapped geometry into one deterministic P1 frame (Niggli-reduced cell + sorted sites)
    # so every such description reaches spglib identically. This deliberately avoids the full exact
    # terminal normal form, which recognition does not need. Magnetic preconditioning is not yet
    # supported, so retain the established direct-recognition behavior there.
    normalized_p1: ASUStructure | None = None
    if source_view.site_moments is None:
        normalized_p1 = _preconditioned_p1(source_view)
        view = UnitcellStructureView(normalized_p1)
    else:
        view = source_view

    # Loosest symprec first: by the spglib op-count monotonicity assumption a looser symprec never
    # recognizes fewer operations, so the FIRST member that both recognizes and fits within the base
    # tolerance is the highest-symmetry one -- take it and stop, running recognition (and the expensive
    # canonicalization stage) once in the common case.
    # ponytail: if monotonicity ever fails, this (like the earlier tier prune) can settle for the rare
    # lower-symmetry loosest member where an all-members scan would have found a higher tighter one.
    winner, failures = _recognition_sweep(view, base, factors)

    # Some spglib paths depend on which atom is encountered first (notably a chiral cubic primitive
    # frame). If the primary canonical order finds only P1, retry the SAME canonical geometry with a
    # fixed reversed order. Retrying the caller's original frame here would reintroduce exactly the
    # shear/origin/order dependence that P1 preconditioning removes.
    if normalized_p1 is not None and (winner is None or winner.spacegroup.it_number == 1):
        alternate_view = UnitcellStructureView(_reversed_p1_frame(normalized_p1))
        alternate_winner, alternate_failures = _recognition_sweep(alternate_view, base, factors)
        failures.extend(f"reversed canonical frame {failure}" for failure in alternate_failures)
        if alternate_winner is not None and (
            winner is None
            or len(alternate_winner.spacegroup.symmetry_operations) > len(winner.spacegroup.symmetry_operations)
        ):
            winner = alternate_winner

    if winner is None:
        raise ValueError(f"no symmetry fit the structure within tolerance {base:g}; tried [{', '.join(failures)}]")

    if lift:
        return canonicalize_legacy(winner, tolerance=base, preserve_chirality=preserve_chirality).asu
    return _canonical_without_bfs(
        winner,
        preserve_chirality=preserve_chirality,
    )


@overload
def canonicalize(
    structure: BarePrototypeBackend,
    *,
    symmetry: Literal["detect", "declared"] = "detect",
    tolerance: float | None = None,
    factors: tuple[Fraction | float | int, ...] = (Fraction(1, 5), 1, 5),
    preserve_chirality: bool = True,
    timeout: float | None = 120.0,
) -> BarePrototype: ...


@overload
def canonicalize(
    structure: BareProtostructureBackend,
    *,
    symmetry: Literal["detect", "declared"] = "detect",
    tolerance: float | None = None,
    factors: tuple[Fraction | float | int, ...] = (Fraction(1, 5), 1, 5),
    preserve_chirality: bool = True,
    timeout: float | None = 120.0,
) -> BareProtostructure: ...


@overload
def canonicalize(
    structure: PrototypeBackend,
    *,
    symmetry: Literal["detect", "declared"] = "detect",
    tolerance: float | None = None,
    factors: tuple[Fraction | float | int, ...] = (Fraction(1, 5), 1, 5),
    preserve_chirality: bool = True,
    timeout: float | None = 120.0,
) -> Prototype: ...


@overload
def canonicalize(
    structure: ProtostructureBackend,
    *,
    symmetry: Literal["detect", "declared"] = "detect",
    tolerance: float | None = None,
    factors: tuple[Fraction | float | int, ...] = (Fraction(1, 5), 1, 5),
    preserve_chirality: bool = True,
    timeout: float | None = 120.0,
) -> Protostructure: ...


@overload
def canonicalize(
    structure: StructureLike,
    *,
    symmetry: Literal["detect", "declared"] = "detect",
    tolerance: float | None = None,
    factors: tuple[Fraction | float | int, ...] = (Fraction(1, 5), 1, 5),
    preserve_chirality: bool = True,
    timeout: float | None = 120.0,
) -> ASUStructure: ...


def canonicalize(
    structure: StructureLike
    | BarePrototypeBackend
    | BareProtostructureBackend
    | PrototypeBackend
    | ProtostructureBackend,
    *,
    symmetry: Literal["detect", "declared"] = "detect",
    tolerance: float | None = None,
    factors: tuple[Fraction | float | int, ...] = (Fraction(1, 5), 1, 5),
    preserve_chirality: bool = True,
    timeout: float | None = 120.0,
) -> ASUStructure | BarePrototype | BareProtostructure | Prototype | Protostructure:
    """Canonicalize a structure or classification without general upward symmetry search.

    Structure inputs use anonymous framing, spglib recognition, and the exact
    protostructure terminal. ``symmetry="declared"`` instead uses an already
    materialized ASU's symmetry without recognition. Classification inputs use
    their available group/occupation information and transform carried examples.
    Their result has the corresponding classification type. No return value is
    selected from a time-truncated candidate set. ``canonical_asu`` is an alias.
    A structure keeps its own species and the symmetry they have; the classification labels
    instead classify the structure of species classes (see
    :func:`~httk.atomistic.symmetry.canonical_protostructure.canonical_asu_protostructure`).

    :param structure: A structure-like source or one of the four classification families.
    :param symmetry: ``"detect"`` for structure recognition, or ``"declared"`` for an exact ASU.
        Classification values always use their carried symmetry model.
    :param tolerance: Cartesian recognition tolerance, or the precision-derived default.
        Only valid for structure recognition.
    :param factors: Multipliers in the recognition tolerance sweep; only default values
        are accepted outside structure recognition.
    :param preserve_chirality: Whether to retain enantiomorphic handedness.
    :param timeout: Cooperative seconds for the operation; ``None`` disables the deadline.
        A native call or individual arithmetic operation cannot be preempted.
    :return: An ASUStructure for structure inputs, or the matching standalone classification.
    :raises CanonicalizationLimitError: If the operation exceeds its limit; no partial result is returned.
    :raises TypeError: If declared mode is given an input without a materialized exact ASU.
    :raises ValueError: If options or the input are unsupported, or recognition fails.
    :raises ImportError: If structure recognition requires unavailable spglib.
    """
    from httk.atomistic.symmetry.canonical_classification import (
        canonical_bare_protostructure,
        canonical_bare_prototype,
        canonical_protostructure,
        canonical_prototype,
    )
    from httk.atomistic.symmetry.canonical_protostructure import (
        _bonded_domain,
        _canonical_protostructure_asu,
        _recognized_canonical_asus,
    )

    if symmetry not in ("detect", "declared"):
        raise ValueError("symmetry must be 'detect' or 'declared'")
    classification = isinstance(
        structure, (BarePrototypeBackend, BareProtostructureBackend, PrototypeBackend, ProtostructureBackend)
    )
    if (classification or symmetry == "declared") and (tolerance is not None or factors != (Fraction(1, 5), 1, 5)):
        raise ValueError("tolerance and factors apply only to structure recognition")
    with _budget_scope(timeout) as budget:
        _checkpoint()
        result: ASUStructure | BarePrototype | BareProtostructure | Prototype | Protostructure
        try:
            # this budget governs the classification canonicalisers, and canonicalize keeps raising on a limit
            if isinstance(structure, PrototypeBackend):
                result = canonical_prototype(
                    structure, preserve_chirality=preserve_chirality, timeout=None, on_limit="raise"
                )
            elif isinstance(structure, ProtostructureBackend):
                result = canonical_protostructure(
                    structure, preserve_chirality=preserve_chirality, timeout=None, on_limit="raise"
                )
            elif isinstance(structure, BarePrototypeBackend):
                result = canonical_bare_prototype(
                    structure, preserve_chirality=preserve_chirality, timeout=None, on_limit="raise"
                )
            elif isinstance(structure, BareProtostructureBackend):
                result = canonical_bare_protostructure(
                    structure, preserve_chirality=preserve_chirality, timeout=None, on_limit="raise"
                )
            elif symmetry == "declared":
                result = _canonical_protostructure_asu(_declared_asu(structure), preserve_chirality=preserve_chirality)
            else:
                # the structure canonicalizer keeps the source species and their own symmetry
                result = _recognized_canonical_asus(
                    structure,
                    tolerance=tolerance,
                    factors=factors,
                    lift=False,
                    preserve_chirality=preserve_chirality,
                    named=True,
                    bonded=_bonded_domain(structure),
                )[0]
        except _SolverLimitError as error:
            raise CanonicalizationLimitError(str(error)) from error
        _checkpoint()
        if budget.reasons:
            raise CanonicalizationLimitError("canonicalization skipped bounded work: " + ", ".join(budget.reasons))
        return result


canonical_asu = canonicalize


def _declared_asu(structure: object) -> ASUStructure:
    from httk.atomistic.models.structure.asu_view import ASUStructureView

    if not isinstance(structure, ASUStructure):
        raise TypeError("declared symmetry requires a materialized ASUStructure")
    if isinstance(structure, ASUStructureView):
        if structure._resolved_asu is None and structure._pending_asu is None:
            raise TypeError("resolve the declared ASU explicitly; this view would require recognition")
        return structure.unview()
    return structure
