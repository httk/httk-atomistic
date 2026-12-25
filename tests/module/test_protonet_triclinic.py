"""Triclinic bonding nets choose their cell from the net (task 4.3): the search, end to end.

The construction and its proofs are in the workspace design note
``docs/plans/PROTONET_TRICLINIC_CELLS_DESIGN.md``; the test items of its section 5 are marked
"§5.n". The enumerations of the cells themselves are in ``test_protonet_cells.py``.
"""

import random
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from fractions import Fraction as F
from itertools import permutations, product
from typing import Any

import httk.core
import pytest
from _protonet_support import default_shapes, random_net, random_shapes, scramble
from conftest import TESTS_DIR
from httk.core import FracVector
from test_protonet_cells import UNIT3, Matrix3, _canonical_rows, _move3, _profile, _triclinic_nets

from httk.atomistic import ASUStructure, Cell, Protonetstructure, Protonettype, Species, WyckoffSite, distance_bonds
from httk.atomistic.models.formula.notation import anonymous_symbol
from httk.atomistic.models.prototype.notation import (
    _protonetstructure_parts,
    _protonettype_parts,
    class_order_key,
    parse_protonetstructure_label,
    parse_protonettype_label,
)
from httk.atomistic.storage.records import (
    _protonetstructure_from_record,
    _protonetstructure_record_from_value,
    _protonettype_from_record,
    _protonettype_record_from_value,
)
from httk.atomistic.symmetry import _protonet_cells as cells
from httk.atomistic.symmetry import protonet
from httk.atomistic.symmetry._wyckoff_actions import compile_wyckoff_action
from httk.atomistic.symmetry.affine_operation import AffineOperation
from httk.atomistic.symmetry.canonical_classification import canonical_protonetstructure, canonical_protonettype
from httk.atomistic.symmetry.protonet import _canonical_net, _moved, _tables
from httk.atomistic.symmetry.spacegroup import Spacegroup

IDENTITY = (0, 0, 0, 0)
T1, T2, T3 = (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1)
# preserve_chirality values: both for P1, one for P-1 (not a Sohncke group, so it changes nothing)
HANDS = {1: (True, False), 2: (True,)}


def _elementary(i: int, j: int, k: int) -> Matrix3:
    """The identity plus ``k`` at row ``i``, column ``j``."""
    return tuple(tuple(int(r == c) + k * int((r, c) == (i, j)) for c in range(3)) for r in range(3))


def _neg(X: Matrix3) -> Matrix3:
    return tuple(tuple(-x for x in row) for row in X)


def _unimodular(rng: random.Random, bound: int, proper: bool) -> Matrix3:
    """A random unimodular 3x3 matrix with entries up to ``bound`` (determinant 1 if ``proper``)."""
    while True:
        X = tuple(tuple(rng.randint(-bound, bound) for _ in range(3)) for _ in range(3))
        if cells._det3(X) == 1 or (not proper and cells._det3(X) == -1):
            return X


def _label(
    it: int, sites: Sequence[Any], rows: Sequence[Any], pc: bool = True, shapes: Any = None, torsions: Any = None
) -> Any:
    """Every part of a label: the net with its shapes and torsion letters, and the D3 class order."""
    result = _canonical_net(it, sites, rows, preserve_chirality=pc, shapes=shapes, torsions=torsions)
    classes = min(r.classes for r in result.realisations)
    return result.groups, result.slots, result.codes, result.shapes, result.torsions, classes


@contextmanager
def _cold() -> Iterator[None]:
    """The search's cache cleared before and after: a check cannot read a result cached elsewhere."""
    protonet._search.cache_clear()
    try:
        yield
    finally:
        protonet._search.cache_clear()


# ---------------------------------------------------------------------------------------------
# the nets: every rank and the mixed kinds (test_protonet_cells), and P-1 nets whose classes force
# the linear class of the action (three or four occupied inversion centres in classes of distinct
# sizes, so the bare key tells them apart)
# ---------------------------------------------------------------------------------------------
def _forced(letters: str, rank: int) -> tuple[list[Any], list[Any]]:
    """Classes ``p i i i / q i i / r i / s`` on the centres ``letters``; e3 at p, e2 next, e1 last by rank."""
    sites = [(cls, letter) for cls, centre, n in zip("XYZW", letters, (3, 2, 1, 0)) for letter in centre + "i" * n]
    rows = [(0, 0, T3), (1, 1, T2), (2, 2, T1)][:rank]
    return sites, rows


def _mixed(it: int) -> tuple[list[Any], list[Any]]:
    """A molecule with torsion letters (a chain Z X X X X X Z) beside two chain families (Codex's public check)."""
    general, centres = ("i", "ehcg") if it == 2 else ("a", "aaaa")
    sites = (
        [(cls, general) for cls in "ZXXXXXZ"]
        + list(zip("WABC", centres))
        + [("W", general), ("A", general), ("W", general)]
    )
    rows = [(i, i + 1, IDENTITY) for i in range(6)] + [(7, 7, T1), (8, 8, T2)]
    return sites, rows


# valid torsion letters of the nets that have them, by unordered site pair
TORSIONS = {"molecule with torsions beside two chains": {frozenset((2, 3)): "t", frozenset((3, 4)): "g"}}
# P-1 nets whose form has sign symmetries the net lacks (Fable): the de-duplication may pair L G only
# with -L G, and P-1 needs every rank-3 cell; all rows on the site at the centre a
SIGN_LOOPS = {
    "sign framework": ((1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 0, 2), (2, 0, -1)),
    "sign layer": ((1, 0, 2), (2, 0, -1)),
}


def _nets(it: int) -> dict[str, tuple[list[Any], list[Any]]]:
    nets = _triclinic_nets(it)
    nets["molecule with torsions beside two chains"] = _mixed(it)
    if it == 2:
        for name, loops in SIGN_LOOPS.items():
            nets[name] = (_forced("abcd", 0)[0], [(0, 0, (0, *v)) for v in loops])
        for letters, rank in (("adcb", 1), ("ahcb", 1), ("hcf", 1), ("abhc", 2), ("geb", 2), ("abdg", 3), ("dah", 3)):
            nets[f"forced {letters} rank {rank}"] = _forced(letters, rank)
        centres = [("X", "i"), ("A", "a"), ("A", "d"), ("B", "c"), ("C", "b"), ("B", "i")]
        nets["chain bonded to centres"] = (centres, [(0, 0, (0, 1, -1, 1)), (0, 1, IDENTITY), (5, 3, IDENTITY)])
        nets["layer bonded to centres"] = (centres, [(0, 0, (0, 1, 2, 0)), (0, 0, (0, 0, 1, 1)), (0, 1, IDENTITY)])
    return {name: (sites, _canonical_rows(it, sites, rows)) for name, (sites, rows) in nets.items()}


NETS = [(it, pc, name) for it in (1, 2) for pc in HANDS[it] for name in _nets(it)]


def _moves(it: int, pc: bool, rng: random.Random, extended: bool) -> list[tuple[Matrix3, tuple[F, F, F]]]:
    """Cell changes and origin shifts: shears a + k b, permutations, signs and random cells (entries ±3).

    In P1 with a kept hand the cell changes are proper: an improper one describes the mirror image.
    """
    proper = it == 1 and pc
    shears = [_elementary(0, 1, k) for k in range(1, 6)]
    signed = [
        tuple(tuple(s[r] * int(p[r] == c) for c in range(3)) for r in range(3))
        for p in permutations(range(3))
        for s in product((1, -1), repeat=3)
    ]
    signed = [X for X in signed if X != UNIT3 and (cells._det3(X) == 1 or not proper)]
    changes = shears + rng.sample(signed, 4) + [_unimodular(rng, 3, proper) for _ in range(3)]
    if not extended:
        changes = [shears[4], rng.choice(signed), _unimodular(rng, 3, proper)]

    def shift() -> tuple[F, F, F]:
        if it == 2:  # the half shifts normalise P-1
            return (F(rng.randint(0, 1), 2), F(rng.randint(0, 1), 2), F(rng.randint(0, 1), 2))
        return (F(rng.randint(0, 6), 7), F(rng.randint(0, 6), 7), F(rng.randint(0, 6), 7))

    return [(X, shift()) for X in changes]


def _torsions(rows: Sequence[Any], letters: dict[frozenset[int], str | None]) -> list[str | None]:
    """The torsion letter per row from letters by unordered site pair."""
    return [letters.get(frozenset((i, j))) for i, j, _ in rows]


def _redescribed(
    it: int,
    sites: Sequence[Any],
    rows: Sequence[Any],
    shapes: Sequence[Any],
    torsions: Sequence[Any],
    X: Matrix3,
    t: Any,
    rng: random.Random,
) -> tuple[list[Any], list[Any], list[Any], list[Any]]:
    """The net in the cell ``X`` with the origin shifted by ``t``, then scrambled; shapes go with their
    sites and torsion letters with their unordered site pairs."""
    tables = _tables(it)
    action = tables._compile(AffineOperation(X, t), tables)
    tagged = [((cls, s), action.letter(letter)[0]) for s, (cls, letter) in enumerate(sites)]
    moved, moved_rows = scramble(tables, tagged, [_moved(tables, action, sites, row) for row in rows], rng)
    old = [s for (_, s), _ in moved]
    letters = {frozenset((i, j)): letter for (i, j, _), letter in zip(rows, torsions, strict=True)}
    return (
        [(cls, letter) for (cls, _), letter in moved],
        moved_rows,
        [shapes[s] for s in old],
        _torsions([(old[i], old[j], g) for i, j, g in moved_rows], letters),
    )


# ---------------------------------------------------------------------------------------------
# §5.1: the harness, one label per net under every re-description
# ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "it,pc,name,extended", _profile([(*key, False) for key in NETS], [(*key, True) for key in NETS])
)
def test_triclinic_nets_do_not_depend_on_the_cell(it: int, pc: bool, name: str, extended: bool) -> None:
    sites, rows = _nets(it)[name]
    tables, rng = _tables(it), random.Random(f"triclinic-{it}-{pc}-{name}-{extended}")
    shapes = random_shapes(tables, sites, rows, rng)
    # any letters by unordered pair: the search carries them without judging the geometry
    letters: dict[frozenset[int], str | None] = {}
    torsions = [letters.setdefault(frozenset((i, j)), rng.choice((None, "t", "g"))) for i, j, _ in rows]
    expected = _label(it, sites, rows, pc, shapes, torsions)
    for X, t in _moves(it, pc, rng, extended):
        moved, moved_rows, moved_shapes, moved_torsions = _redescribed(it, sites, rows, shapes, torsions, X, t, rng)
        assert _label(it, moved, moved_rows, pc, moved_shapes, moved_torsions) == expected, (X, t)


# ---------------------------------------------------------------------------------------------
# §5.2: fixed points through the public constructors, both strict parsers and both record kinds
# ---------------------------------------------------------------------------------------------
SPECIES = {cls: Species(name, (name,), (1,)) for cls, name in zip("XYZWABC", ("Si", "O", "Cl", "Na", "Cu", "V", "I"))}


def _assert_writable(value: Any, pc: bool, canonical_value: bool = True) -> None:
    """A value parses strictly, is its own constructor's value and survives its record; a canonical one
    (``canonical_value``) is also its own canonical value."""
    canonical, parse, to_record, from_record = (
        (canonical_protonettype, parse_protonettype_label, _protonettype_record_from_value, _protonettype_from_record)
        if isinstance(value, Protonettype)
        else (
            canonical_protonetstructure,
            parse_protonetstructure_label,
            _protonetstructure_record_from_value,
            _protonetstructure_from_record,
        )
    )
    if canonical_value:
        with _cold():
            assert canonical(value, preserve_chirality=pc, on_limit="raise") == value
    with _cold():
        assert parse(str(value.label)) == value
    with _cold():
        assert type(value)(value.spacegroup, value.occupations, value.net, value.shapes, value.torsions) == value
    record = to_record(value)
    with _cold():
        type(record).__httk_validate__(record)
    with _cold():
        assert from_record(record) == value


def _values(
    it: int, sites: Sequence[Any], rows: Sequence[Any], shapes: Sequence[Any], torsions: Sequence[Any] | None = None
) -> tuple[Any, Any]:
    """The protonettype and the protonetstructure of an abstract net, its sites put into class runs."""
    group = Spacegroup.standard(it)
    letters: dict[Any, list[str]] = {}
    for cls, letter in sites:
        letters.setdefault(cls, []).append(letter)

    def run(cls: Any) -> tuple[Any, ...]:
        found = tuple(sorted(letters[cls]))
        return class_order_key(found, sum(group.wyckoff_position(x).multiplicity for x in found))[:2]

    order = sorted(range(len(sites)), key=lambda s: (run(sites[s][0]), sites[s][0], sites[s][1]))
    new = {old: index for index, old in enumerate(order)}
    net = [(new[a] + 1, new[b] + 1, g[0] + 1, *g[1:]) for a, b, g in rows]
    ordered, ordered_shapes = [sites[s] for s in order], [shapes[s] for s in order]
    runs = list(dict.fromkeys(cls for cls, _ in ordered))
    anonymous = Protonettype(
        it, [(letter, anonymous_symbol(runs.index(cls))) for cls, letter in ordered], net, ordered_shapes, torsions
    )
    assigned = Protonetstructure(it, [(letter, SPECIES[cls]) for cls, letter in ordered], net, ordered_shapes, torsions)
    return anonymous, assigned


@pytest.mark.parametrize("it,pc,name", NETS)
def test_triclinic_canonical_nets_are_fixed_points(it: int, pc: bool, name: str) -> None:
    sites, rows = _nets(it)[name]
    shapes = random_shapes(_tables(it), sites, rows, random.Random(f"fixed-{it}-{name}"))
    torsions = _torsions(rows, TORSIONS[name]) if name in TORSIONS else None
    if torsions is not None:  # the chain's inner sites bent, so its letters are valid
        shapes[1:6] = ["A2"] * 5
    for value in _values(it, sites, rows, shapes, torsions):
        canonical = canonical_protonettype if isinstance(value, Protonettype) else canonical_protonetstructure
        with _cold():
            result = canonical(value, preserve_chirality=pc, on_limit="raise")
        _assert_writable(result, pc)


def test_old_si_cl_rows_give_a_writable_label() -> None:
    # form 13 wrote this net, whose re-canonicalisation gave ...@455...; the old text is no longer
    # canonical, so the regression feeds its decoded rows
    old = "A2B_aP3_2_i_a__2~1.1@1@456:Si-Cl"
    with pytest.raises(ValueError):
        parse_protonetstructure_label(old)
    with _cold():
        result = canonical_protonetstructure(Protonetstructure(*_protonetstructure_parts(old)), on_limit="raise")
    _assert_writable(result, True)
    assert str(result.label) == "A2B_aP3_2_i_a__2~1.1@1@554:Si-Cl"


# ---------------------------------------------------------------------------------------------
# §5.6: negative controls; each part removed gives two labels, all parts one
# ---------------------------------------------------------------------------------------------
@contextmanager
def _patched(patch: pytest.MonkeyPatch, name: str, value: Any) -> Iterator[None]:
    with patch.context() as context, _cold():
        context.setattr(cells, name, value)
        yield


def _modulo_sign(original: Callable[..., Any]) -> Callable[..., Any]:
    return lambda it, H: cells._modulo_sign(original(it, H))


def _first_cell(original: Callable[..., Any]) -> Callable[..., Any]:
    return lambda it, G: original(it, G)[:1]


CHAIN = [(0, 0, T1), (0, 1, IDENTITY), (0, 1, T1), (0, 1, (0, 3, 0, 0))]
CHIRAL_LAYER = [(0, 1, IDENTITY), (1, 2, IDENTITY), (0, 2, T1), (0, 1, T2), (1, 2, (0, 1, 1, 0))]
# name -> (sites, rows, the cell change that the broken set does not absorb, private name, its replacement)
P1_CONTROLS = {
    # P1 rank 2: the reduced cells A of one sign only (P's chiral layer)
    "P1 A without -A": (
        [("X", "a"), ("Y", "a"), ("Z", "a")],
        CHIRAL_LAYER,
        ((0, 1, -1), (-1, -1, 1), (0, 1, 0)),
        "_reduced_cells",
        _modulo_sign,
    ),
    # P1 rank 1: one direction of a chain whose loop tells its ends apart (D §6: x, y with an x loop e1
    # and x-y bonds of gains 0, e1, 3e1; reversing e1 changes the gaps 1, 2 into 2, 1)
    "P1 chain without its reversal": (
        [("X", "a"), ("Y", "a")],
        CHAIN,
        ((0, 1, -1), (-1, -1, 1), (0, 1, 0)),
        "_triclinic_cells",
        _first_cell,
    ),
}


@pytest.mark.parametrize("name", list(P1_CONTROLS))
def test_p1_controls_need_every_cell(name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    sites, rows, X, private, broken = P1_CONTROLS[name]
    moved = _move3(1, sites, rows, X)
    for pc in (True, False):
        with _cold():
            assert _label(1, sites, rows, pc) == _label(1, *moved, pc)
    with _patched(monkeypatch, private, broken(getattr(cells, private))):
        assert _label(1, sites, rows) != _label(1, *moved)  # with a kept hand: -I is not there to help


@pytest.mark.parametrize("name", list(SIGN_LOOPS))
def test_p1bar_sign_symmetries_of_the_form_keep_the_label(name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    # Fable's nets: X = diag(1, 1, -1) keeps the form but not the net; one label all the same, and the
    # framework's two labels when only the first rank-3 cell is searched
    sites, rows = _nets(2)[name]
    moved = _move3(2, sites, rows, ((1, 0, 0), (0, 1, 0), (0, 0, -1)))
    with _cold():
        assert _label(2, sites, rows) == _label(2, *moved)
    if name == "sign framework":
        with _patched(monkeypatch, "_triclinic_cells", _first_cell(cells._triclinic_cells)):
            assert _label(2, sites, rows) != _label(2, *moved)


def test_p1bar_needs_every_action_after_every_cell(monkeypatch: pytest.MonkeyPatch) -> None:
    # D §7: separate classes on the centres a and b, an e1 loop at a; with the eight half shifts alone
    # after the cells, the letters a, b are not reached: the net's bare part differs from the bare label
    sites, rows = [("X", "a"), ("Y", "b")], [(0, 0, T1)]
    tables = _tables(2)
    with _cold():
        assert _canonical_net(2, sites, rows).groups == (("a",), ("b",))
    shifts = tuple(coset for coset in tables.cosets if coset.P == (1, 0, 0, 0, 1, 0, 0, 0, 1))
    assert len(shifts) == 8
    with monkeypatch.context() as patch, _cold():
        patch.setattr(tables, "cosets", shifts)
        patch.setattr(protonet, "_P1BAR_SHORTCUTS", False)  # the class tabulation needs all of E
        assert _canonical_net(2, sites, rows).groups != (("a",), ("b",))


# RC's witnesses for the P-1 residues and lifts: deterministic re-descriptions of forced nets, one label
RC_WITNESSES = {
    "rank 1 residues": ("adcb", 1, _elementary(2, 1, 1), "adgb"),
    "rank 1 lifts": ("ahcb", 1, ((0, 1, 0), (1, 0, 0), (0, 0, 1)), "ahdb"),
    "rank 2 residues": ("abhc", 2, _elementary(2, 0, 1), "abec"),
}


@pytest.mark.parametrize("name", list(RC_WITNESSES))
def test_rc_witnesses_keep_their_label(name: str) -> None:
    letters, rank, X, moved_letters = RC_WITNESSES[name]
    sites, rows = _forced(letters, rank)
    moved = _move3(2, sites, rows, X)
    assert "".join(letter for _, letter in moved[0] if letter != "i") == moved_letters
    assert _label(2, sites, rows) == _label(2, *moved)


# ---------------------------------------------------------------------------------------------
# §5.8: the shortcuts equal the naive loop; Lemma A directly; the own bare key
# ---------------------------------------------------------------------------------------------
def _naive_and_fast(sites: Sequence[Any], rows: Sequence[Any], own_bare: bool) -> list[Any]:
    out = []
    for shortcuts in (True, False):
        with pytest.MonkeyPatch.context() as patch, _cold():
            patch.setattr(protonet, "_P1BAR_SHORTCUTS", shortcuts)
            result = _canonical_net(2, sites, rows, own_bare=own_bare)
        keys = {(r.classes, r.letters, r.number) for r in result.realisations}
        out.append((result.groups, result.slots, result.codes, keys))
    return out


def _equivalence_nets(kind: str) -> dict[str, tuple[list[Any], list[Any]]]:
    """The harness nets, or 24 random nets of P-1 (``random_net``)."""
    if kind == "harness":
        return _nets(2)
    nets: dict[str, tuple[list[Any], list[Any]]] = {}
    tables, rng = _tables(2), random.Random("p1bar-random-nets")
    while len(nets) < 24:
        sites, rows = random_net(tables, rng)
        if rows:
            nets[f"random {len(nets)}"] = (sites, rows)
    return nets


@pytest.mark.parametrize(
    "kind,own_bare", _profile([("harness", False), ("harness", True)], [("random", False), ("random", True)])
)
def test_p1bar_shortcuts_equal_the_naive_loop(kind: str, own_bare: bool) -> None:
    # the class tabulation, the running filter and the de-duplication against the naive loop over every
    # (cell, action) pair: the same net and the same realisations, for each net and one re-description.
    # Both loops share the tier code, so this is no tier test: the tier is checked by the harness, the
    # pins, the baseline's literal E x T cases and the reference oracle's form= callback
    rng = random.Random(f"shortcuts-{kind}-{own_bare}")
    tables = _tables(2)
    for name, (sites, rows) in _equivalence_nets(kind).items():
        moved = _move3(2, *scramble(tables, sites, rows, rng), _unimodular(rng, 2, False))
        for net in ((sites, rows), moved):
            fast, naive = _naive_and_fast(*net, own_bare)
            assert fast == naive, name


def _single_key(it: int, sites: Sequence[Any], rows: Sequence[Any]) -> Any:
    """The key of one description: identity cell and identity action, minimised over gauges and numberings."""
    tables = _tables(it)
    identity = next(
        c for c in tables.cosets if c.P == (1, 0, 0, 0, 1, 0, 0, 0, 1) and not any(c.action.vector.to_fractions())
    )
    with pytest.MonkeyPatch.context() as patch, _cold():
        patch.setattr(protonet, "_cell_candidates", lambda *_: ((UNIT3,), False))
        patch.setattr(tables, "cosets", (identity,))
        patch.setattr(protonet, "_P1BAR_SHORTCUTS", False)
        return _label(it, sites, rows)


def _stabiliser_word(rank: int, d: int, rng: random.Random, odd: bool) -> Matrix3:
    """A random element of ``U*`` at the target, the span last; ``odd`` starts with an odd shear (not ``U*``)."""
    unbonded = 3 - rank
    # the bonded rows gain multiples of the unbonded coordinates
    h = _elementary(rng.randrange(unbonded, 3), rng.randrange(unbonded), 1) if odd else UNIT3
    for _ in range(rng.randint(1, 4)):
        k = d * rng.choice((1, -1, 2))
        kind = rng.choice(("shear", "unbonded", "sign"))
        if kind == "shear":
            g = _elementary(rng.randrange(unbonded, 3), rng.randrange(unbonded), k)
        elif kind == "unbonded" and unbonded == 2:
            g = _elementary(*rng.sample((0, 1), 2), k)
        else:  # a sign on an unbonded coordinate (= I mod 2)
            c = rng.randrange(unbonded)
            g = tuple(tuple(-x if r == c else x for x in row) for r, row in enumerate(UNIT3))
        h = cells._mul3(g, h)
    return h


@pytest.mark.parametrize("it", [1, 2])
def test_lemma_a_single_description_key(it: int) -> None:
    # Y in U_D (= I on the bonded span, = I mod d) keeps the key of one description, and so does -Y in
    # P-1; Y fixing the span but not = I mod 2, or = I mod 2 but moving the span, changes some keys
    tables, rng = _tables(it), random.Random(f"lemma-a-{it}")
    d = 2 if it == 2 else 1
    changed = {"U": 0, "-U": 0, "fixes the span, odd": 0, "= I mod 2, moves the span": 0}
    tried = dict.fromkeys(changed, 0)
    for sites, rows in _nets(it).values():
        G = cells._full_bond_gram(tables, sites, rows)
        if cells._det3(G) or not any(x for row in G for x in row):
            continue
        rank = 1 if all(G[i][j] * G[k][l] == G[i][l] * G[k][j] for i, j, k, l in product(range(3), repeat=4)) else 2
        X0 = cells._triclinic_cells(it, G)[0]
        base = _single_key(it, sites, rows)
        trials = [("U", False, False)] * 2
        if it == 2:
            trials += [("-U", False, True), ("fixes the span, odd", True, False)] * 2
        for label, odd, negate in trials:
            Y = cells._mul3(cells._mul3(cells._inverse3(X0), _stabiliser_word(rank, d, rng, odd)), X0)
            assert cells._form3(Y, G) == G
            Y = _neg(Y) if negate else Y
            changed[label] += _single_key(it, *_move3(it, sites, rows, Y)) != base
            tried[label] += 1
        for _ in range(2):
            Y = _elementary(*rng.sample(range(3), 2), 2 * rng.choice((1, -1)))
            if cells._form3(Y, G) != G:
                changed["= I mod 2, moves the span"] += _single_key(it, *_move3(it, sites, rows, Y)) != base
                tried["= I mod 2, moves the span"] += 1
    assert changed["U"] == changed["-U"] == 0 and tried["U"] > 0, (changed, tried)
    assert changed["= I mod 2, moves the span"] > 0, (changed, tried)
    if it == 2:
        assert changed["fixes the span, odd"] > 0 and tried["-U"] > 0, (changed, tried)


# name -> (occupations, rows): own bare keys the global search would leave
OWN_BARE = {
    # c, e: not the least bare key of two centres in separate classes (a, b is)
    "non-least bare key": ([("c", "A"), ("e", "B")], [(1, 1, 1, 1, 0, 0), (1, 2, 1, 0, 0, 0)]),
    # a, b: the chain along a cannot reach the reduced target (a chain along c) without moving b
    "form above the reduced target": ([("a", "A"), ("b", "B")], [(1, 1, 1, 1, 0, 0)]),
}
# cell changes = I mod 2 keep every P-1 letter
LETTER_PRESERVING = (_elementary(0, 1, 2), _elementary(2, 0, -2), _neg(UNIT3), _neg(_elementary(1, 2, 2)))


@pytest.mark.parametrize("name", list(OWN_BARE))
def test_own_bare_key_values_are_fixed_points(name: str) -> None:
    occupations, net = OWN_BARE[name]
    value = Protonettype(2, occupations, net, default_shapes(2, [letter for letter, _ in occupations], net))
    # its own bare key
    assert sorted(o.wyckoff for o in value.occupations) == sorted(letter for letter, _ in occupations)
    _assert_writable(value, True, canonical_value=False)
    with _cold():
        canonical = canonical_protonettype(value, on_limit="raise")
    # the global search leaves the first own bare key; the second is the least, and its form is not
    assert (canonical.occupations != value.occupations) == (name == "non-least bare key")
    sites = [(o.label, o.wyckoff) for o in value.occupations]
    rows = [(i - 1, j - 1, (k - 1, *n)) for i, j, k, *n in value.net]
    if name == "form above the reduced target":
        G = cells._full_bond_gram(_tables(2), sites, rows)
        target = cells._form3(cells._triclinic_cells(2, G)[0], G)
        assert cells._kappa(G) > cells._kappa(target)
    for X in LETTER_PRESERVING:
        moved_sites, moved_rows = _move3(2, sites, rows, X)
        assert moved_sites == sites
        moved = [(i + 1, j + 1, g[0] + 1, *g[1:]) for i, j, g in moved_rows]
        assert Protonettype(2, [(letter, cls) for cls, letter in moved_sites], moved, value.shapes) == value, X


# ---------------------------------------------------------------------------------------------
# §5.9: real structures through the public API, and RC's D4 record
# ---------------------------------------------------------------------------------------------
def _structure(path: str, X: Matrix3) -> ASUStructure:
    """The structure of a CIF described in the cell ``X``: exact free parameters, lattice rows ``X⁻ᵀ A``."""
    loaded = httk.core.load(path)
    it = loaded.space_group_it_number
    group, action = Spacegroup.standard(it), AffineOperation(X)
    inverse = cells._inverse3(X)  # det ±1: the adjugate times the determinant is the inverse
    A = [[F(x) for x in row] for row in FracVector(loaded.lattice_vectors).to_fractions()]
    lattice = [[sum(inverse[k][r] * A[k][c] for k in range(3)) for c in range(3)] for r in range(3)]
    sites = []
    for site in loaded.wyckoff_sites:
        compiled = compile_wyckoff_action(group, action, site.wyckoff)
        values = tuple(compiled.apply(site.free_params.to_fractions()).to_fractions())
        sites.append(WyckoffSite(compiled.target_letter, FracVector(values), site.species))
    return ASUStructure(Cell(lattice), it, sites, list(loaded.species))


REAL_CELLS = (
    UNIT3,
    _elementary(0, 1, 1),
    ((0, 1, 0), (0, 0, 1), (1, 0, 0)),
    ((1, 0, 0), (0, 1, 0), (1, 2, 1)),
    _elementary(1, 0, 3),
    ((2, 1, 1), (1, 1, 0), (1, 1, 1)),
)


@pytest.mark.parametrize("name", ["2.cif", "1.cif"])  # SbTeI (P-1) and CuVO3 (P1)
def test_real_triclinic_structures_do_not_depend_on_the_cell(name: str) -> None:
    path = str(TESTS_DIR / "fixtures" / "structreading" / name)
    labels = set()
    for X in REAL_CELLS:
        with _cold():
            labels.add(str(canonical_protonetstructure(distance_bonds(_structure(path, X)), on_limit="raise").label))
    assert len(labels) == 1, labels


def test_rc_d4_record_stays_writable() -> None:
    # under the earlier P-1 action set with the new cells this record's canonical net needed a
    # translation outside -5..+4 (D4): the 0/1 action matrices keep it writable
    text = "A7B5C3D_aP16_2_a3i_b2i_ci_d__1I~1@1@545.1@1@554.1@1@445.1@1@465"
    with _cold():
        value = canonical_protonettype(Protonettype(*_protonettype_parts(text)), on_limit="raise")
    _assert_writable(value, True)
