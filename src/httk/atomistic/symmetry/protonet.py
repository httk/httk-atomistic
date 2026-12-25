"""Canonical symmetric bonding nets on top of a bare prototype (private).

An *element* ``(k, n1, n2, n3)`` is operation ``k`` (0-based branch of the standard setting's
general Wyckoff position, identity ``0``) followed by the lattice translation ``n``.  A *row*
``(i, j, g)`` bonds the reference atom of site ``i`` to ``g`` applied to the reference atom of
site ``j``; the reference atom is the first-listed Wyckoff coordinate at the site's free
parameters, not reduced modulo one.  ``_canonical_net`` returns the smallest key over every
equivalent description, numbering and gauge, together with every realisation of it: the bare key
(the least, or with ``own_bare`` the input's own), in P-1 with a periodic component then the form
key κ, then the numbering pattern, listed pairs, codes, shapes and torsion letters; the assigned
level then takes the least class-name tuple over the realisations (D3).  In groups 1 to 15 the
descriptions follow the cells chosen from the net (``_protonet_cells``).  Everything is exact:
integers in the search, :class:`~fractions.Fraction` while the per-space-group tables are built and
for the bond Gram form the cells are chosen from.
"""

import math
from collections import Counter
from collections.abc import Collection, Hashable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from functools import cache, cached_property, lru_cache
from itertools import combinations, groupby, permutations, product

from httk.atomistic.models.prototype.notation import _listing_positions, class_order_key
from httk.atomistic.symmetry._protonet_cells import (
    _UNIT3,
    _cell_candidates,
    _det3,
    _full_bond_gram,
    _Matrix3,
    _mul3,
)
from httk.atomistic.symmetry._wyckoff_actions import compile_wyckoff_action
from httk.atomistic.symmetry.affine_operation import AffineOperation
from httk.atomistic.symmetry.canonical_classification import (
    _actions,
    _chirality_target,
    _proper_only,
    _tabulated_actions,
    _target_letter,
)
from httk.atomistic.symmetry.limits import _checkpoint
from httk.atomistic.symmetry.shapes import _bond_counts
from httk.atomistic.symmetry.spacegroup import Spacegroup

__all__: list[str] = []

type _Element = tuple[int, int, int, int]
type _Point = tuple[Fraction, Fraction, Fraction]
type _IntMatrix = tuple[tuple[int, int, int], tuple[int, int, int], tuple[int, int, int]]
type _Row = tuple[int, int, _Element]
type _Pattern = tuple[tuple[int, int], ...]  # sorted 0-based site-number pairs
type _Sym = tuple[int, tuple[int, ...], tuple[tuple[int, ...], ...]]  # (k, c, M): translation c + M v
type _Assign = tuple[_Sym | None, ...]
type _State = tuple[_Assign, int, frozenset[int]]  # reference atoms, unknown count, rows used
type _Constraint = tuple[list[list[int]], int, tuple[int, ...]]  # (U, rank, z): v = U[:, :rank] z + kernel
type _Rank = tuple[int, tuple[str, ...]]
type _Candidate = tuple[
    tuple[_Rank, ...],  # 1. the bare key
    tuple[tuple[int, int], ...],  # 2. the numbering pattern
    tuple[tuple[int, int], ...],  # 3. the listed pairs (listing site, target) in label order
    tuple[tuple[int, int, int, int, int], ...],  # 4. the code keys in label order
    tuple[str, ...],  # 5. the shapes by site number, "" for none
    tuple[str, ...],  # 6. the torsion letters of the listed pairs in label order, "" for none
]

_IDENTITY: _Element = (0, 0, 0, 0)
_PROBE: _Point = (Fraction(13, 97), Fraction(29, 101), Fraction(41, 103))  # generic free-parameter values
# lattice range in which the finitely many classes of gauge moves of a special position are looked up
# (not a search range for the minimum, which is exact)
_FLAT_BOX = 2
# ponytail: b is the nearest lattice shift within +-2 of the home cell (the reference's choice); widen if it raises
_B_BOX = sorted(product(range(-2, 3), repeat=3), key=lambda d: d[0] * d[0] + d[1] * d[1] + d[2] * d[2])
_ZERO: _Point = (Fraction(0), Fraction(0), Fraction(0))
_INVERSION = AffineOperation(((-1, 0, 0), (0, -1, 0), (0, 0, -1)), (0, 0, 0))
# the numbering search sorts a node's children (order only, never the result) up to this many
_SORTED_CHILDREN = 720
# P-1 at positive rank: tabulate letters and forms and search one description per class of equal
# strings; False runs the naive loop over every (cell, action) pair, for the equivalence tests
_P1BAR_SHORTCUTS = True


def _key(e: _Element) -> tuple[int, int, int, int, int]:
    """Order elements inside a double coset: shortest translation, then operation, then translation."""
    return (e[1] * e[1] + e[2] * e[2] + e[3] * e[3], e[0], e[1], e[2], e[3])


def _floor(x: Fraction) -> int:
    """Return the exact floor of a fraction."""
    return x.numerator // x.denominator


def _int_matrix(operation: AffineOperation) -> _IntMatrix | None:
    """Return an operation's matrix as integers, or ``None`` when it is not integral."""
    rows = operation.matrix.to_fractions()
    if any(Fraction(x).denominator != 1 for row in rows for x in row):
        return None
    a, b, c = (tuple(int(x) for x in row) for row in rows)
    return (a[0], a[1], a[2]), (b[0], b[1], b[2]), (c[0], c[1], c[2])


def _vector(values: Iterable[Fraction | int]) -> _Point:
    """Return three exact fractions."""
    x, y, z = (Fraction(v) for v in values)
    return x, y, z


def _mat_mul(a: _IntMatrix, b: _IntMatrix) -> _IntMatrix:
    """Multiply two integer matrices."""
    r0, r1, r2 = (
        (
            a[r][0] * b[0][0] + a[r][1] * b[1][0] + a[r][2] * b[2][0],
            a[r][0] * b[0][1] + a[r][1] * b[1][1] + a[r][2] * b[2][1],
            a[r][0] * b[0][2] + a[r][1] * b[1][2] + a[r][2] * b[2][2],
        )
        for r in range(3)
    )
    return r0, r1, r2


def _apply(matrix: _IntMatrix, vector: _Point, point: _Point) -> _Point:
    """Apply ``x -> W x + w`` exactly."""
    return (
        matrix[0][0] * point[0] + matrix[0][1] * point[1] + matrix[0][2] * point[2] + vector[0],
        matrix[1][0] * point[0] + matrix[1][1] * point[1] + matrix[1][2] * point[2] + vector[1],
        matrix[2][0] * point[0] + matrix[2][1] * point[1] + matrix[2][2] * point[2] + vector[2],
    )


def _column_echelon(
    rows: Sequence[Sequence[int]], ncols: int, reduce: bool = False
) -> tuple[list[list[int]], list[list[int]], list[int]]:
    """Bring an integer matrix to column echelon form ``H = A U`` by integer column operations.

    :param rows: The rows of ``A``.
    :param ncols: The number of columns of ``A``.
    :param reduce: Whether to reduce the entries left of each pivot.
    :return: ``(H, U, pivots)``: ``pivots[i]`` is the row of column ``i``'s positive leading entry; the
        columns ``len(pivots)..`` of ``H`` are zero, so the same columns of ``U`` span the integer kernel.
    """
    A = [list(r) for r in rows]
    U = [[1 if i == j else 0 for j in range(ncols)] for i in range(ncols)]
    pivots: list[int] = []
    col = 0
    for row in range(len(A)):
        if col == ncols:
            break
        while True:
            live = [x for x in range(col, ncols) if A[row][x]]
            if len(live) <= 1:
                break
            p = min(live, key=lambda x: abs(A[row][x]))
            for x in live:
                q = A[row][x] // A[row][p] if x != p else 0
                if q:
                    for R in A:
                        R[x] -= q * R[p]
                    for R in U:
                        R[x] -= q * R[p]
        if not live:
            continue
        p = live[0]
        for M in (A, U):
            for R in M:
                R[p], R[col] = R[col], R[p]
        if A[row][col] < 0:
            for M in (A, U):
                for R in M:
                    R[col] = -R[col]
        if reduce:
            for x in range(col):
                q = A[row][x] // A[row][col]
                if q:
                    for R in A:
                        R[x] -= q * R[col]
                    for R in U:
                        R[x] -= q * R[col]
        pivots.append(row)
        col += 1
    return A, U, pivots


def _coset_minimum(
    H: Sequence[Sequence[int]], pivots: Sequence[int], b: Sequence[int]
) -> tuple[int, tuple[int, ...], tuple[int, ...]]:
    """Return the smallest ``m = b + H z`` (``z`` integer) under ``(m.m, m1, m2, m3)``, with ``z``.

    ``H`` has three rows in column echelon form.  Exact: every vector not longer than the best one
    found so far is enumerated, pivot row by pivot row.

    :param H: The lattice basis in column echelon form.
    :param pivots: The pivot rows of ``H``.
    :param b: The coset offset.
    :return: ``(m.m, m, z)``.
    """
    m, z0 = list(b), []
    for i, p in enumerate(pivots):  # first candidate: round in each pivot row
        d = H[p][i]
        z = -((2 * m[p] + d) // (2 * d))
        z0.append(z)
        m = [m[x] + z * H[x][i] for x in range(3)]
    best = (m[0] * m[0] + m[1] * m[1] + m[2] * m[2], tuple(m))
    best_z = tuple(z0)

    def descend(i: int, m: list[int], z: list[int], used: int) -> None:
        nonlocal best, best_z
        if i == len(pivots):
            candidate = (m[0] * m[0] + m[1] * m[1] + m[2] * m[2], tuple(m))
            if candidate < best:
                best, best_z = candidate, tuple(z)
            return
        p = pivots[i]
        d = H[p][i]
        room = best[0] - used
        if room < 0:
            return
        s = math.isqrt(room)
        for zi in range(-((s + m[p]) // d), (s - m[p]) // d + 1):
            m2 = [m[x] + zi * H[x][i] for x in range(3)]
            descend(i + 1, m2, [*z, zi], used + m2[p] * m2[p])

    descend(0, list(b), [], 0)
    return best[0], best[1], best_z


@dataclass(frozen=True)
class _Letter:
    """Probe reference point, flat equations and site-symmetry group of one Wyckoff letter."""

    letter: str
    ref: _Point
    normal: tuple[tuple[int, int, int], ...]  # integer rows annihilating the chart's free columns
    offset: tuple[Fraction, ...]  # normal . point == offset on the flat
    H: tuple[_Element, ...]
    lattice: tuple[tuple[int, int, int], ...]  # basis of the lattice translations along the flat
    multiplicity: int
    free_count: int

    @property
    def general(self) -> bool:
        """Whether the site symmetry is trivial."""
        return len(self.H) == 1

    def on_flat(self, point: Sequence[Fraction]) -> bool:
        """Exact rank test: whether ``point`` lies on the first-listed coordinate's flat.

        :param point: An exact reduced coordinate.
        :return: Whether the point is on the flat.
        """
        return all(
            row[0] * point[0] + row[1] * point[1] + row[2] * point[2] == value
            for row, value in zip(self.normal, self.offset, strict=True)
        )


class _Coset:
    """One compiled equivalent description, or a chirality transfer into another group.

    The per-letter data (target letter and ``b``) is compiled on first use: a structure needs only
    its own letters, and the exact Wyckoff-action proof dominates the table cost of large domains.

    :param source: The tables of the group the action starts from.
    :param target: The tables of the group the action lands in.
    :param action: The affine action.
    :param relabel: Per source operation ``k`` the target operation and integer residue.
    """

    def __init__(
        self,
        source: "_GroupTables",
        target: "_GroupTables",
        action: AffineOperation,
        relabel: tuple[tuple[int, tuple[int, int, int]], ...],
    ) -> None:
        matrix = _int_matrix(action)
        if matrix is None:
            raise ValueError("only integer-matrix actions can be compiled")
        self.action = action
        self.relabel = relabel
        self.P = matrix[0] + matrix[1] + matrix[2]
        self._matrix, self._vector = matrix, _vector(action.vector.to_fractions())
        self._source, self._target = source, target
        self._letters: dict[str, tuple[str, _Element]] = {}

    def letter(self, letter: str) -> tuple[str, _Element]:
        """Return the target letter and the element ``b`` putting the moved reference atom on its chart.

        :param letter: The source Wyckoff letter.
        :return: ``(target letter, b)``.
        """
        hit = self._letters.get(letter)
        if hit is None:
            source, target = self._source, self._target
            name = (
                _target_letter(source.spacegroup, self.action, letter)
                if target is source
                else compile_wyckoff_action(
                    source.spacegroup, self.action, letter, target_spacegroup=target.spacegroup
                ).target_letter
            )
            q = _apply(self._matrix, self._vector, source.letter(letter).ref)
            hit = self._letters[letter] = (name, target._onto_chart(target.letter(name), q))
        return hit


class _GroupTables:
    """Exact per-space-group element algebra, Wyckoff data and equivalent descriptions.

    :param it_number: The International Tables number of the standard setting.
    """

    def __init__(self, it_number: int) -> None:
        self.spacegroup = spacegroup = Spacegroup.standard(it_number)
        general = max(spacegroup.wyckoff, key=lambda w: (w.free_count, w.multiplicity))
        self.operations = tuple(branch.operation for branch in general.branches)
        if not self.operations[0].is_identity():
            raise ValueError(f"operation 1 of space group {it_number} is not the identity")
        self.nops = len(self.operations)
        matrices = [_int_matrix(op) for op in self.operations]
        if any(m is None for m in matrices):
            raise ValueError(f"space group {it_number} has a non-integral operation matrix")
        self.W: tuple[_IntMatrix, ...] = tuple(m for m in matrices if m is not None)
        self.w: tuple[_Point, ...] = tuple(_vector(op.vector.to_fractions()) for op in self.operations)
        self.Wi = tuple(tuple(x for row in m for x in row) for m in self.W)
        scale = math.lcm(*(x.denominator for v in self.w for x in v))
        ws = [tuple(int(x * scale) for x in v) for v in self.w]
        self._lookup = {(self.Wi[k], tuple(x % 1 for x in self.w[k])): k for k in range(self.nops)}
        scaled = {(self.Wi[k], tuple(x % scale for x in ws[k])): k for k in range(self.nops)}
        if len(scaled) != self.nops:
            raise ValueError(f"space group {it_number} repeats an operation modulo the lattice")
        self.mulk: list[list[tuple[int, tuple[int, int, int]]]] = []
        for a in range(self.nops):
            Wa, wa, row = self.W[a], ws[a], []
            for b in range(self.nops):
                m, wb = _mat_mul(Wa, self.W[b]), ws[b]
                t = [Wa[r][0] * wb[0] + Wa[r][1] * wb[1] + Wa[r][2] * wb[2] + wa[r] for r in range(3)]
                k = scaled.get((m[0] + m[1] + m[2], (t[0] % scale, t[1] % scale, t[2] % scale)))
                if k is None:
                    raise ValueError(f"operation list of space group {it_number} is not closed")
                wk = ws[k]
                row.append((k, ((t[0] - wk[0]) // scale, (t[1] - wk[1]) // scale, (t[2] - wk[2]) // scale)))
            self.mulk.append(row)
        self.invk: list[tuple[int, tuple[int, int, int]]] = []
        for a in range(self.nops):
            b = next(b for b in range(self.nops) if self.mulk[a][b][0] == 0)
            r, Wb = self.mulk[a][b][1], self.Wi[b]
            s0, s1, s2 = (-(Wb[3 * i] * r[0] + Wb[3 * i + 1] * r[1] + Wb[3 * i + 2] * r[2]) for i in range(3))
            self.invk.append((b, (s0, s1, s2)))
        self._letters: dict[str, _Letter] = {}
        self._moves: dict[str, list[_Element]] = {}
        self._reps: dict[str, list[_Element]] = {}

    # --- element algebra ---------------------------------------------------------------------
    def mul(self, a: _Element, b: _Element) -> _Element:
        """Compose two elements.

        :param a: The left element.
        :param b: The right element.
        :return: ``a * b``.
        """
        k, r = self.mulk[a[0]][b[0]]
        W = self.Wi[a[0]]
        return (
            k,
            a[1] + W[0] * b[1] + W[1] * b[2] + W[2] * b[3] + r[0],
            a[2] + W[3] * b[1] + W[4] * b[2] + W[5] * b[3] + r[1],
            a[3] + W[6] * b[1] + W[7] * b[2] + W[8] * b[3] + r[2],
        )

    def inv(self, a: _Element) -> _Element:
        """Invert an element.

        :param a: The element.
        :return: ``a`` inverted.
        """
        k, s = self.invk[a[0]]
        W = self.Wi[k]
        return (
            k,
            s[0] - (W[0] * a[1] + W[1] * a[2] + W[2] * a[3]),
            s[1] - (W[3] * a[1] + W[4] * a[2] + W[5] * a[3]),
            s[2] - (W[6] * a[1] + W[7] * a[2] + W[8] * a[3]),
        )

    def apply(self, e: _Element, point: _Point) -> _Point:
        """Apply an element to an exact point.

        :param e: The element.
        :param point: The exact reduced coordinate.
        :return: The moved, unreduced coordinate.
        """
        x, y, z = _apply(self.W[e[0]], self.w[e[0]], point)
        return x + e[1], y + e[2], z + e[3]

    def canon(self, Hi: Sequence[_Element], Hj: Sequence[_Element], g: _Element, same_site: bool = False) -> _Element:
        """Return the smallest element of ``Hi g Hj``, and of its inverse for a bond inside one orbit.

        :param Hi: The site-symmetry group of the bond's first site.
        :param Hj: The site-symmetry group of the bond's second site.
        :param g: The bond element.
        :param same_site: Whether both ends are the same site.
        :return: The code of the bond orbit.
        """
        best: _Element | None = None
        for x in (g, self.inv(g)) if same_site else (g,):
            for h1 in Hi:
                y = self.mul(h1, x)
                for h2 in Hj:
                    z = self.mul(y, h2)
                    if best is None or _key(z) < _key(best):
                        best = z
        assert best is not None
        return best

    # --- per Wyckoff letter --------------------------------------------------------------------
    def letter(self, letter: str) -> _Letter:
        """Return the probe data of one Wyckoff letter (without gauge moves).

        :param letter: The Wyckoff letter.
        :return: The letter's reference point, flat and site-symmetry group.
        """
        info = self._letters.get(letter)
        if info is None:
            position = self.spacegroup.wyckoff_position(letter)
            chart = position.representative
            M = _int_matrix(chart.operation)
            if M is None:
                raise ValueError(f"Wyckoff letter {letter!r} has a non-integral chart")
            v = _vector(chart.operation.vector.to_fractions())
            ref = _apply(M, v, _PROBE)
            U = [tuple(int(Fraction(x)) for x in row) for row in chart._unimodular.to_fractions()]
            normal = tuple((row[0], row[1], row[2]) for row in U[position.free_count :])
            if any(sum(row[i] * M[i][c] for i in range(3)) for row in normal for c in range(3)):
                raise ValueError(f"Wyckoff letter {letter!r} has a chart outside its echelon form")
            offset = tuple(row[0] * v[0] + row[1] * v[1] + row[2] * v[2] for row in normal)
            H = []
            for k in range(self.nops):
                n = [a - b for a, b in zip(ref, _apply(self.W[k], self.w[k], ref), strict=True)]
                if all(x.denominator == 1 for x in n):
                    H.append((k, int(n[0]), int(n[1]), int(n[2])))
            if len(H) * position.multiplicity != self.nops:
                raise ValueError(f"site-symmetry group of Wyckoff letter {letter!r} has the wrong order")
            lattice: tuple[tuple[int, int, int], ...] = ((1, 0, 0), (0, 1, 0), (0, 0, 1))
            if len(H) > 1:  # lattice translations t that keep the flat: W_h t = t for every h in H
                fixed = [[self.W[h[0]][r][x] - (r == x) for x in range(3)] for h in H for r in range(3)]
                _, kernel, pivots = _column_echelon(fixed, 3)
                lattice = tuple((kernel[0][c], kernel[1][c], kernel[2][c]) for c in range(len(pivots), 3))
            info = _Letter(letter, ref, normal, offset, tuple(H), lattice, position.multiplicity, position.free_count)
            self._letters[letter] = info
        return info

    def moves(self, letter: str) -> list[_Element]:
        """Return the gauge moves of one Wyckoff letter within the lookup box, in the reference's order.

        Every letter uses the +-2 lookup; the oracle uses +-1 for general positions, where its moves
        only serve the scramble test.  The search never reads general-position moves (:meth:`reps`
        returns one element per operation there), which is why ``test_cosets_match_oracle`` compares
        moves for special positions only.

        :param letter: The Wyckoff letter.
        :return: One element per distinct moved reference point on the flat.
        """
        moves = self._moves.get(letter)
        if moves is None:
            info = self.letter(letter)
            box = range(-_FLAT_BOX, _FLAT_BOX + 1)
            moves, seen = [], set()
            for k in range(self.nops):
                base = _apply(self.W[k], self.w[k], info.ref)
                lo = [-_floor(x) for x in base]
                gap = [
                    value - (r[0] * base[0] + r[1] * base[1] + r[2] * base[2])
                    for r, value in zip(info.normal, info.offset)
                ]
                for d in product(box, repeat=3):
                    n = (lo[0] + d[0], lo[1] + d[1], lo[2] + d[2])
                    if all(r[0] * n[0] + r[1] * n[1] + r[2] * n[2] == g for r, g in zip(info.normal, gap)):
                        point = (base[0] + n[0], base[1] + n[1], base[2] + n[2])
                        if point not in seen:
                            seen.add(point)
                            moves.append((k, n[0], n[1], n[2]))
            self._moves[letter] = moves
        return moves

    def reps(self, letter: str) -> list[_Element]:
        """Return one gauge move per class modulo lattice translations along the letter's flat.

        A general position takes every operation; a special position's finitely many classes are
        collected from :meth:`moves`.

        :param letter: The Wyckoff letter.
        :return: The class representatives.
        """
        reps = self._reps.get(letter)
        if reps is None:
            info = self.letter(letter)
            if info.general:
                reps = [(k, 0, 0, 0) for k in range(self.nops)]
            else:
                basis, _, pivots = _column_echelon([[v[x] for v in info.lattice] for x in range(3)], len(info.lattice))

                def in_lattice(t: Sequence[int]) -> bool:
                    rest = list(t)
                    for i, p in enumerate(pivots):
                        if rest[p] % basis[p][i]:
                            return False
                        q = rest[p] // basis[p][i]
                        rest = [rest[x] - q * basis[x][i] for x in range(3)]
                    return not any(rest)

                reps = []
                for e in self.moves(letter):
                    if not any((d := self.mul(e, self.inv(rho)))[0] == 0 and in_lattice(d[1:]) for rho in reps):
                        reps.append(e)
            self._reps[letter] = reps
        return reps

    def _onto_chart(self, target: _Letter, q: _Point) -> _Element:
        """Return the element moving ``q`` onto ``target``'s flat: first operation, nearest shift."""
        for k in range(self.nops):
            x = _apply(self.W[k], self.w[k], q)
            gap = [value - (r[0] * x[0] + r[1] * x[1] + r[2] * x[2]) for r, value in zip(target.normal, target.offset)]
            if any(g.denominator != 1 for g in gap):
                continue
            lo = [-_floor(c) for c in x]
            for d in _B_BOX:
                n = (lo[0] + d[0], lo[1] + d[1], lo[2] + d[2])
                if all(r[0] * n[0] + r[1] * n[1] + r[2] * n[2] == g for r, g in zip(target.normal, gap)):
                    return (k, n[0], n[1], n[2])
        raise ValueError("cannot move a Wyckoff reference point onto its target chart")

    # --- equivalent descriptions ---------------------------------------------------------------
    @cached_property
    def polar_axes(self) -> tuple[int, ...]:
        """Cell axes fixed by every operation: origin shifts along them change no code."""
        return tuple(
            axis
            for axis in range(3)
            if all(W[3 * r + axis] == (1 if r == axis else 0) for W in self.Wi for r in range(3))
        )

    def _coset_form(self, P: _IntMatrix, p: _Point) -> tuple[object, ...]:
        """Normal form of an action modulo the group, the lattice and continuous polar shifts."""
        polar = self.polar_axes
        forms = []
        for W, w in zip(self.W, self.w, strict=True):
            matrix = _mat_mul(W, P)
            moved = _apply(W, w, p)
            forms.append((matrix, tuple(Fraction(0) if r in polar else moved[r] % 1 for r in range(3))))
        return min(forms)

    @cached_property
    def cosets(self) -> tuple[_Coset, ...]:
        """One compiled representative per coset of httk's finite same-group action domain."""
        kept: dict[tuple[object, ...], AffineOperation] = {}
        for action in _actions(self.spacegroup):
            _checkpoint()
            P = _int_matrix(action)
            if P is None:
                continue  # not an automorphism of this lattice basis
            kept.setdefault(self._coset_form(P, _vector(action.vector.to_fractions())), action)
        return tuple(self._compile(action, self) for action in kept.values())

    @cached_property
    def tabulated(self) -> tuple[int, ...]:
        """Indices of the cosets that are httk's tabulated actions, without the added cell changes."""
        tabulated = set(_tabulated_actions(self.spacegroup))
        return tuple(index for index, coset in enumerate(self.cosets) if coset.action in tabulated)

    def _compile(self, action: AffineOperation, target: "_GroupTables") -> _Coset:
        """Compile an action into ``target``: operation relabelling, translation matrix and ``b`` per letter."""
        P, Pinv = _int_matrix(action), _int_matrix(action.inverse())
        if P is None or Pinv is None:
            raise ValueError("only integer-matrix actions can be compiled")
        p = _vector(action.vector.to_fractions())
        relabel = []
        for k in range(self.nops):
            Wc = _mat_mul(_mat_mul(P, self.W[k]), Pinv)
            moved = _apply(Wc, _ZERO, p)
            wc = [a - b for a, b in zip(_apply(P, p, self.w[k]), moved, strict=True)]
            k2 = target._lookup.get((tuple(x for row in Wc for x in row), tuple(x % 1 for x in wc)))
            if k2 is None:
                raise ValueError("action does not normalise the group")
            c0, c1, c2 = (int(a - b) for a, b in zip(wc, target.w[k2], strict=True))
            relabel.append((k2, (c0, c1, c2)))
        return _Coset(self, target, action, tuple(relabel))

    def conjugate(self, coset: _Coset, g: _Element) -> _Element:
        """Return ``nu g nu^-1`` for the coset's action ``nu``.

        :param coset: The compiled coset (or chirality transfer).
        :param g: The element in the source numbering.
        :return: The element in the target numbering.
        """
        k, c = coset.relabel[g[0]]
        P = coset.P
        return (
            k,
            P[0] * g[1] + P[1] * g[2] + P[2] * g[3] + c[0],
            P[3] * g[1] + P[4] * g[2] + P[5] * g[3] + c[1],
            P[6] * g[1] + P[7] * g[2] + P[8] * g[3] + c[2],
        )


@cache
def _tables(it_number: int) -> _GroupTables:
    """Return the cached tables of one standard-setting space group."""
    return _GroupTables(it_number)


@cache
def _transfer(source_it: int, target_it: int) -> _Coset:
    """Compile the inversion from one group's numbering and letters into its enantiomorphic partner's."""
    return _tables(source_it)._compile(_INVERSION, _tables(target_it))


@lru_cache(maxsize=1024)
def _cell(it_number: int, X: _Matrix3) -> _Coset:
    """Compile the integer 3x3 cell change ``X`` chosen from a net into the group's own tables."""
    tables = _tables(it_number)
    return tables._compile(AffineOperation(X), tables)


def _moved(tables: _GroupTables, coset: _Coset, sites: Sequence[tuple[Hashable, str]], row: _Row) -> _Row:
    """Map one row through a compiled coset into ``tables``' group: ``b_a (nu g nu^-1) b_b^-1``."""
    a, b, g = row
    ba, bb = coset.letter(sites[a][1])[1], coset.letter(sites[b][1])[1]
    return a, b, tables.mul(tables.mul(ba, tables.conjugate(coset, g)), tables.inv(bb))


# ---------------------------------------------------------------------------------------------
# numbering of sites: smallest list of (i, j) pairs
# ---------------------------------------------------------------------------------------------
def _minimal_numberings(
    blocks: Sequence[Sequence[int]],
    rows: Sequence[tuple[int, int]],
    *,
    bound: _Pattern | None = None,
    collapse: Collection[int] = frozenset(),
) -> tuple[_Pattern | None, Iterator[dict[int, int]]]:
    """Return the smallest sorted pair list and, one at a time, every 1-based numbering that realises it.

    Twins (sites of one block with equal neighbours) are swapped by an automorphism of the pairs:
    every permutation of a twin class is returned, except for a class that lies entirely in
    ``collapse``, which keeps only its numbering in block order.  A first block of leaves is
    numbered by :func:`_leaf_first`, with the same pattern and numberings.

    :param blocks: Interchangeable sites in label order.
    :param rows: The bonded site pairs.
    :param bound: An incumbent pattern of full length: only numberings that tie or beat it are wanted.
    :param collapse: Sites whose twin classes are not permuted.
    :return: ``(pattern, numberings)``; ``(None, no numberings)`` when no numbering ties or beats ``bound``.
    """
    reduced = _leaf_first(blocks, rows, bound, collapse)
    return reduced if reduced is not None else _unreduced_numberings(blocks, rows, bound, collapse)


def _leaf_first(
    blocks: Sequence[Sequence[int]],
    rows: Sequence[tuple[int, int]],
    bound: _Pattern | None,
    collapse: Collection[int],
) -> tuple[_Pattern | None, Iterator[dict[int, int]]] | None:
    """Number a first block of leaves after the rest, exactly; ``None`` for any other first block.

    When every site of the first block has at most one row, of multiplicity one, to a site outside
    it, those rows come first in every pattern, and they are smallest exactly when every other block
    numbers its sites by descending leaf count.  So the other blocks are split into sub-blocks by
    leaf count, the rows between their sites are numbered by :func:`_minimal_numberings`, the
    leaves follow their neighbours' numbers (each neighbour's leaves a twin class) and the unbonded
    sites of the first block come last.  A site whose rows all go to leaves is unbonded in the
    inner search, which numbers it last in its sub-block in one order; here it takes every order.
    The bound is split the same way: its leaf rows against the forced ones, the rest for the inner search.
    """
    if not blocks:
        return None
    inside = set(blocks[0])
    host: dict[int, int] = {}  # leaf of the first block -> its neighbour
    for a, b in rows:
        if a in inside and b in inside:
            return None  # a row inside the first block
        for leaf, other in ((a, b), (b, a)):
            if leaf in inside:
                if leaf in host:
                    return None  # a second row, or the same pair twice
                host[leaf] = other
    leaves: dict[int, list[int]] = {}  # neighbour -> its leaves in block order
    for s in blocks[0]:
        if s in host:
            leaves.setdefault(host[s], []).append(s)
    sub = [
        [s for s in block if len(leaves.get(s, ())) == count]
        for block in blocks[1:]
        for count in sorted({len(leaves.get(s, ())) for s in block}, reverse=True)
    ]
    n0 = len(blocks[0])
    targets: list[int] = []  # the forced leaf rows: the sites of a sub-block with c leaves, each c times
    number = n0
    for part in sub:
        for _ in part:
            targets.extend([number] * len(leaves.get(part[0], ())))
            number += 1
    prefix = tuple(enumerate(targets))
    inner_bound = None
    if bound is not None:
        if bound[: len(prefix)] < prefix:
            return None, iter(())
        if bound[: len(prefix)] == prefix:
            inner_bound = tuple((a - n0, b - n0) for a, b in bound[len(prefix) :])
    rest = [(a, b) for a, b in rows if a not in inside and b not in inside]
    # a site with leaves is never a full-graph twin of another site (its leaves are its own), so an
    # inner twin class with leaves (holders, say) is always permuted: only sites without leaves collapse
    pattern, inner = _minimal_numberings(sub, rest, bound=inner_bound, collapse=set(collapse).difference(leaves))
    if pattern is None:
        return None, iter(())
    linked = {s for pair in rest for s in pair}
    spare = [c for c in ([s for s in part if s in leaves and s not in linked] for part in sub) if len(c) > 1]
    twins = [c for c in leaves.values() if len(c) > 1 and not all(s in collapse for s in c)]
    unbonded = [s for s in blocks[0] if s not in host]

    def numberings() -> Iterator[dict[int, int]]:
        for found in inner:
            for number in _permuted({s: n + n0 for s, n in found.items()}, spare):
                order = [leaf for j in sorted(leaves, key=number.__getitem__) for leaf in leaves[j]] + unbonded
                yield from _permuted({**number, **{s: x for x, s in enumerate(order, 1)}}, twins)

    return prefix + tuple((a + n0, b + n0) for a, b in pattern), numberings()


def _permuted(number: dict[int, int], classes: Sequence[Sequence[int]]) -> Iterator[dict[int, int]]:
    """Yield ``number`` with the numbers of each class permuted among its members, one at a time."""
    if not classes:
        yield number
        return
    first = classes[0]
    for values in permutations(sorted(number[s] for s in first)):
        _checkpoint()
        yield from _permuted({**number, **dict(zip(first, values, strict=True))}, classes[1:])


def _orders(group: Sequence[int], twin_of: Mapping[int, int]) -> Iterator[tuple[int, ...]]:
    """Yield the orders of ``group`` that keep the members of each twin class in their given order."""
    heads: dict[int, int] = {}
    for s in group:
        heads.setdefault(twin_of[s], s)
    if not heads:
        yield ()
    for s in heads.values():
        rest = [t for t in group if t != s]
        for tail in _orders(rest, twin_of):
            yield (s, *tail)


def _choices(groups: Sequence[Sequence[int]], twin_of: Mapping[int, int]) -> Iterator[tuple[tuple[int, ...], ...]]:
    """Yield every combination of one order (:func:`_orders`) per group, one at a time."""
    if not groups:
        yield ()
        return
    for order in _orders(groups[0], twin_of):
        for rest in _choices(groups[1:], twin_of):
            yield (order, *rest)


def _unreduced_numberings(
    blocks: Sequence[Sequence[int]],
    rows: Sequence[tuple[int, int]],
    bound: _Pattern | None,
    collapse: Collection[int],
) -> tuple[_Pattern | None, Iterator[dict[int, int]]]:
    """Search the numberings site by site: :func:`_minimal_numberings` without the leaf-first reduction."""
    nsites = sum(len(b) for b in blocks)
    block_of: dict[int, int] = {}
    first = []
    start = 0
    for index, block in enumerate(blocks):
        first.append(start)
        for site in block:
            block_of[site] = index
        start += len(block)
    owner = [index for index, block in enumerate(blocks) for _ in block]  # number -> block
    neighbours: dict[int, Counter[int]] = {s: Counter() for b in blocks for s in b}
    for a, b in rows:
        neighbours[a][b] += 1
        if a != b:
            neighbours[b][a] += 1
    isolated = {s for s, c in neighbours.items() if not c}
    # twins (one block, equal neighbours) are swapped by an automorphism of the pairs, which keeps
    # every pattern: search only numberings that number each twin class in block order, then permute
    # (isolated sites keep their one fixed order)
    twins: dict[tuple[int, frozenset[tuple[int, int]]], list[int]] = {}
    for index, block in enumerate(blocks):
        for site in block:
            if site not in isolated:
                twins.setdefault((index, frozenset(neighbours[site].items())), []).append(site)
    before = {s: c[x - 1] for c in twins.values() for x, s in enumerate(c) if x}  # site -> previous twin
    twin_of = {s: x for x, c in enumerate(twins.values()) for s in c}
    rank = {s: x for block in blocks for x, s in enumerate(block)}
    total = len(rows)
    # an incumbent bound prunes from the start and is replaced by the first pattern that beats it
    best_pattern: _Pattern | None = bound
    best_numberings: list[dict[int, int]] = []

    def descend(m: int, number: dict[int, int], free: list[int], pattern: _Pattern) -> None:
        nonlocal best_pattern, best_numberings
        _checkpoint()
        if m == nsites:
            if best_pattern is None or pattern < best_pattern:
                best_pattern, best_numberings = pattern, []
            if pattern == best_pattern:
                best_numberings.append(dict(number))
            return
        holder = next((s for s, n in number.items() if n == m), None)
        if holder is not None:
            candidates = [holder]
        else:
            pool = [s for s in blocks[owner[m]] if s not in number]
            connected = [s for s in pool if s not in isolated and (s not in before or before[s] in number)]
            candidates = connected if connected else pool[:1]  # isolated sites: any fixed order
        starts, count = [], 0
        for site in candidates:
            number2, free2 = dict(number), list(free)
            if site not in number2:
                number2[site] = m
                free2[owner[m]] = m + 1
            pending: dict[int, list[int]] = {}
            for other in neighbours[site]:
                if other not in number2:
                    pending.setdefault(block_of[other], []).append(other)
            # twins share their neighbours, so pending twins are pending together: only the orders
            # that keep each twin class in block order are generated
            starts.append((site, number2, free2, [sorted(group, key=rank.__getitem__) for group in pending.values()]))
            choices = 1
            for group in pending.values():
                if len(group) > 1:
                    choices *= math.factorial(len(group))
            count += choices
        # a few children: collect and visit smallest first, so an early small best prunes the rest;
        # many (a factorial of pending neighbours): visit lazily, in memory linear in the depth
        ordered, lazy = 1 < count <= _SORTED_CHILDREN, count > _SORTED_CHILDREN
        children = []
        for site, number2, free2, groups in starts:
            for choice in _choices(groups, twin_of):
                if lazy:
                    _checkpoint()
                number3, free3 = dict(number2), list(free2)
                for chosen in choice:
                    for other in chosen:  # next free numbers of that block
                        number3[other] = free3[block_of[other]]
                        free3[block_of[other]] += 1
                group_rows = sorted(
                    (m, number3[other])
                    for other, mult in neighbours[site].items()
                    if number3[other] >= m
                    for _ in range(mult)
                )
                pattern3 = pattern + tuple(group_rows)
                if ordered:
                    children.append((pattern3, number3, free3))
                elif best_pattern is None or len(best_pattern) < total or pattern3 <= best_pattern[: len(pattern3)]:
                    descend(m + 1, number3, free3, pattern3)
        children.sort(key=lambda child: child[0])
        for pattern3, number3, free3 in children:
            if best_pattern is not None and len(best_pattern) == total and pattern3 > best_pattern[: len(pattern3)]:
                break  # sorted: every later child is larger too
            descend(m + 1, number3, free3, pattern3)

    descend(0, {}, list(first), ())
    if not best_numberings:
        return None, iter(())  # nothing ties or beats the bound
    assert best_pattern is not None
    classes = [c for c in twins.values() if len(c) > 1 and not all(s in collapse for s in c)]
    return best_pattern, (
        {s: n + 1 for s, n in moved.items()} for found in best_numberings for moved in _permuted(found, classes)
    )


# ---------------------------------------------------------------------------------------------
# reference atoms: smallest list of codes for one numbering, exact
#
# A reference atom is  a_s = (k_s, c_s + M_s v):  a fixed operation, a fixed lattice translation and
# a part linear in a vector v of integer unknowns.  A general position contributes three unknowns,
# a special position one per independent translation along its flat, and its finitely many other
# gauge-move classes are tried one by one.  The translation of a_i g a_j^-1 is then b + M v, so the
# smallest code of a row is the smallest vector of a lattice coset, found exactly.  Fixing it is a
# linear condition on v; it is solved, substituted, and the next row is treated the same way.  No
# search range is involved.
# ---------------------------------------------------------------------------------------------
def _sym(e: _Element, D: int) -> _Sym:
    """Lift a plain element to a symbolic one with ``D`` (absent) unknowns."""
    return (e[0], (e[1], e[2], e[3]), ((0,) * D,) * 3)


def _smul(tables: _GroupTables, a: _Sym, b: _Sym) -> _Sym:
    """Compose two symbolic elements."""
    k, r = tables.mulk[a[0]][b[0]]
    W = tables.Wi[a[0]]
    c = tuple(a[1][x] + W[3 * x] * b[1][0] + W[3 * x + 1] * b[1][1] + W[3 * x + 2] * b[1][2] + r[x] for x in range(3))
    M = tuple(
        tuple(
            a[2][x][d] + W[3 * x] * b[2][0][d] + W[3 * x + 1] * b[2][1][d] + W[3 * x + 2] * b[2][2][d]
            for d in range(len(a[2][0]))
        )
        for x in range(3)
    )
    return (k, c, M)


def _sinv(tables: _GroupTables, a: _Sym) -> _Sym:
    """Invert a symbolic element."""
    k, s = tables.invk[a[0]]
    W = tables.Wi[k]
    c = tuple(s[x] - (W[3 * x] * a[1][0] + W[3 * x + 1] * a[1][1] + W[3 * x + 2] * a[1][2]) for x in range(3))
    M = tuple(
        tuple(
            -(W[3 * x] * a[2][0][d] + W[3 * x + 1] * a[2][1][d] + W[3 * x + 2] * a[2][2][d])
            for d in range(len(a[2][0]))
        )
        for x in range(3)
    )
    return (k, c, M)


def _put(assign: _Assign, pos: int, value: _Sym) -> _Assign:
    """Return ``assign`` with one entry replaced."""
    out = list(assign)
    out[pos] = value
    return tuple(out)


def _with_new_site(
    assign: _Assign, D: int, pos: int, rep: _Element, lattice: Sequence[Sequence[int]]
) -> tuple[_Assign, int]:
    """Give the site at ``pos`` the move ``rep`` plus free translations along its lattice."""
    d = len(lattice)
    grown: list[_Sym | None] = [
        None if e is None else (e[0], e[1], tuple(row + (0,) * d for row in e[2])) for e in assign
    ]
    grown[pos] = (rep[0], (rep[1], rep[2], rep[3]), tuple((0,) * D + tuple(v[x] for v in lattice) for x in range(3)))
    return tuple(grown), D + d


def _assignments(
    tables: _GroupTables,
    info: dict[int, _Letter],
    assign: _Assign,
    D: int,
    si: int,
    sj: int,
    g: _Element,
) -> Iterator[tuple[_Assign, int]]:
    """Yield every way to give the two ends ``si <= sj`` of a row a reference atom, as far as they have none yet."""
    ai, aj = assign[si], assign[sj]
    letter_i, letter_j = info[si], info[sj]
    if si == sj:
        if ai is not None:
            yield assign, D
        else:
            for rep in tables.reps(letter_i.letter):
                yield _with_new_site(assign, D, si, rep, letter_i.lattice)
        return
    if ai is not None or (aj is not None and letter_i.general):
        starts = [(assign, D)]
    else:
        starts = [_with_new_site(assign, D, si, rep, letter_i.lattice) for rep in tables.reps(letter_i.letter)]
    for A1, D1 in starts:
        _checkpoint()
        ai, aj = A1[si], A1[sj]
        if ai is None:  # general position next to a fixed atom: a_i = h a_j g^-1
            assert aj is not None
            y = _smul(tables, aj, _sinv(tables, _sym(g, D1)))
            for h in letter_j.H:
                yield _put(A1, si, _smul(tables, _sym(h, D1), y)), D1
        elif aj is not None:
            yield A1, D1
        elif letter_j.general:  # general position next to a fixed atom: a_j = h a_i g
            y = _smul(tables, ai, _sym(g, D1))
            for h in letter_i.H:
                yield _put(A1, sj, _smul(tables, _sym(h, D1), y)), D1
        else:
            for rep in tables.reps(letter_j.letter):
                yield _with_new_site(A1, D1, sj, rep, letter_j.lattice)


def _row_minima(
    tables: _GroupTables, Hi: Sequence[_Element], Hj: Sequence[_Element], x: _Sym, D: int, same_site: bool
) -> Iterator[tuple[tuple[int, ...], _Element, _Constraint | None]]:
    """Yield ``(key, code, constraint)`` for every way to reach each candidate code of ``x``'s double coset.

    The caller keeps the minima; ``constraint`` is the linear condition on the unknowns that fixes it.
    """
    for xs in (x, _sinv(tables, x)) if same_site else (x,):
        for h1 in Hi:
            _checkpoint()
            y = _smul(tables, _sym(h1, D), xs)
            free = D > 0 and any(any(row) for row in y[2])
            H, U, pivots = _column_echelon(y[2], D) if free else ([], [], [])
            for h2 in Hj:
                z = _smul(tables, y, _sym(h2, D))
                if free:
                    n2, m, coeff = _coset_minimum(H, pivots, z[1])
                    yield (n2, z[0], *m), (z[0], m[0], m[1], m[2]), (U, len(pivots), coeff)
                else:
                    m = z[1]
                    yield (m[0] * m[0] + m[1] * m[1] + m[2] * m[2], z[0], *m), (z[0], m[0], m[1], m[2]), None


def _substitute(assign: _Assign, D: int, constraint: _Constraint | None) -> tuple[_Assign, int]:
    """Impose the linear condition that fixed a row's code: ``v = v0 + K w``."""
    if constraint is None:
        return assign, D
    U, r, coeff = constraint
    v0 = [sum(U[d][i] * coeff[i] for i in range(r)) for d in range(D)]
    out: list[_Sym | None] = []
    for e in assign:
        if e is None:
            out.append(None)
            continue
        c = tuple(e[1][x] + sum(e[2][x][d] * v0[d] for d in range(D)) for x in range(3))
        M = tuple(tuple(sum(e[2][x][d] * U[d][col] for d in range(D)) for col in range(r, D)) for x in range(3))
        out.append((e[0], c, M))
    return tuple(out), D - r


def _normalise(assign: _Assign, D: int) -> tuple[_Assign, int]:
    """Return a unique description of the same set of reference-atom choices, so equal states merge."""
    if D == 0:
        return assign, 0
    used = [p for p, e in enumerate(assign) if e is not None]
    entries = [e for e in assign if e is not None]
    stack = [list(e[2][x]) for e in entries for x in range(3)]
    const = [e[1][x] for e in entries for x in range(3)]
    H, _, pivots = _column_echelon(stack, D, reduce=True)
    for i, p in enumerate(pivots):
        q = const[p] // H[p][i]
        if q:
            const = [const[x] - q * H[x][i] for x in range(len(const))]
    out = list(assign)
    for n, (p, e) in enumerate(zip(used, entries, strict=True)):
        out[p] = (
            e[0],
            tuple(const[3 * n : 3 * n + 3]),
            tuple(tuple(H[3 * n + x][: len(pivots)]) for x in range(3)),
        )
    return tuple(out), len(pivots)


@lru_cache(maxsize=65536)
def _component_codes(
    tables: _GroupTables, letters: tuple[str, ...], rows: tuple[_Row, ...]
) -> tuple[tuple[_Element, ...], tuple[_Element | None, ...]]:
    """Run the exact state search over one connected component, in slot order (memoised).

    The component is in local form: site ``s`` has number ``s + 1`` and every row has ``a <= b``, so
    equal components met under other numberings or in other components share one search.  Sites
    joined by the rows seen so far form fragments whose state sets are independent (a row's code
    depends on its own fragment only), so they are kept per fragment and multiplied only when a
    row joins two fragments, instead of as one product over every fragment.

    :param tables: The group tables.
    :param letters: The Wyckoff letter per local site.
    :param rows: The oriented local rows, sorted.
    :return: The codes in slot order and one gauge per local site (``None`` if it took none).
    """
    info = {s: tables.letter(letter) for s, letter in enumerate(letters)}
    slots = sorted((a + 1, b + 1) for a, b, _ in rows)
    empty: _State = ((None,) * len(letters), 0, frozenset())
    fragment = list(range(len(letters)))  # site -> fragment root
    found: dict[int, set[_State]] = {}  # fragment root -> its state set
    codes: list[_Element] = []
    for i, j in slots:
        si, sj = i - 1, j - 1
        Hi, Hj = info[si].H, info[sj].H
        fi, fj = found.pop(fragment[si], None), found.pop(fragment[sj], None)
        if fi is None or fj is None:  # a new site, or both ends in one fragment
            states = fi or fj or {empty}
        else:
            states = {_join(x, y) for x in fi for y in fj}
        best: tuple[int, ...] | None = None
        keep: list[tuple[_Element, _Assign, int, _Constraint | None, frozenset[int]]] = []
        for assign, D, used in states:
            _checkpoint()
            for r, (a, b, g) in enumerate(rows):
                if r in used or a != si or b != sj:
                    continue
                for assign2, D2 in _assignments(tables, info, assign, D, si, sj, g):
                    ai, aj = assign2[si], assign2[sj]
                    assert ai is not None and aj is not None
                    x = _smul(tables, _smul(tables, ai, _sym(g, D2)), _sinv(tables, aj))
                    for key, code, constraint in _row_minima(tables, Hi, Hj, x, D2, si == sj):
                        if best is None or key < best:
                            best, keep = key, []
                        if key == best:
                            keep.append((code, assign2, D2, constraint, used | {r}))
        codes.append(keep[0][0])
        root, other = fragment[si], fragment[sj]
        fragment = [root if f == other else f for f in fragment]
        found[root] = set()
        for _, assign2, D2, constraint, used2 in keep:
            _checkpoint()
            found[root].add((*_normalise(*_substitute(assign2, D2, constraint)), used2))
    assign = next(iter(found.pop(fragment[0])))[0]
    assert not found, "a component's rows connect all its sites"
    return tuple(codes), tuple(None if e is None else (e[0], e[1][0], e[1][1], e[1][2]) for e in assign)


def _join(x: _State, y: _State) -> _State:
    """Combine the states of two fragments: disjoint sites, unknowns stacked."""
    (ax, dx, ux), (ay, dy, uy) = x, y
    joined: list[_Sym | None] = []
    for ex, ey in zip(ax, ay, strict=True):
        if ex is not None:
            joined.append((ex[0], ex[1], tuple(row + (0,) * dy for row in ex[2])))
        elif ey is not None:
            joined.append((ey[0], ey[1], tuple((0,) * dx + row for row in ey[2])))
        else:
            joined.append(None)
    return tuple(joined), dx + dy, ux | uy


def _exact_codes(
    tables: _GroupTables, letters: dict[int, str], number: dict[int, int], rows: Sequence[_Row]
) -> tuple[list[tuple[int, int]], list[_Element], dict[int, _Element | None]]:
    """Return the slots, the smallest codes in slot order and one gauge realising them.

    Connected components of the site graph are searched separately (a row's code depends only on
    its own component's reference atoms, so the lexicographic minimum of the interleaved list is the
    per-component minimum) and merged back into slot order; their state sets never multiply.

    :param tables: The group tables.
    :param letters: Site -> Wyckoff letter.
    :param number: Site -> 1-based number.
    :param rows: The rows.
    :return: ``(slots, codes, gauge per site)``; ``None`` for a site in no row.
    """
    oriented = [(a, b, g) if number[a] <= number[b] else (b, a, tables.inv(g)) for a, b, g in rows]
    slots = sorted((number[a], number[b]) for a, b, _ in oriented)
    root = {s: s for s in letters}

    def find(s: int) -> int:
        while root[s] != s:
            root[s] = root[root[s]]
            s = root[s]
        return s

    for a, b, _ in oriented:
        root[find(a)] = find(b)
    members: dict[int, list[int]] = {}
    for s in sorted(letters, key=number.__getitem__):
        members.setdefault(find(s), []).append(s)
    site_of = {n: s for s, n in number.items()}
    codes: list[_Element] = [_IDENTITY] * len(slots)
    gauge: dict[int, _Element | None] = dict.fromkeys(letters)
    for component, sites in members.items():
        indices = [x for x, (i, _) in enumerate(slots) if find(site_of[i]) == component]
        if not indices:
            continue
        local = {s: n for n, s in enumerate(sites)}
        part, local_gauge = _component_codes(
            tables,
            tuple(letters[s] for s in sites),
            tuple(sorted((local[a], local[b], g) for a, b, g in oriented if find(a) == component)),
        )
        for x, code in zip(indices, part, strict=True):
            codes[x] = code
        for s, e in zip(sites, local_gauge, strict=True):
            gauge[s] = e
    return slots, codes, gauge


# ---------------------------------------------------------------------------------------------
# the canonical form
# ---------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class _Realisation:
    """One description that produces the canonical net, in terms of the input sites.

    :param coset: Index into the target group's ``_GroupTables.cosets``, applied after ``cell``.
    :param classes: Input class ids in label order.
    :param letters: Canonical Wyckoff letter per input site.
    :param number: 1-based site number per input site.
    :param gauge: Accumulated reference-atom change per input site.
    :param cell: The 3x3 cell change chosen from the net (the identity outside groups 1 to 15),
        applied first; compiled by ``_cell``.
    """

    coset: int
    classes: tuple[Hashable, ...]
    letters: tuple[str, ...]
    number: tuple[int, ...]
    gauge: tuple[_Element, ...]
    cell: _Matrix3 = _UNIT3


@dataclass(frozen=True)
class _CanonicalNet:
    """The canonical bonding net and every realisation of it.

    :param it_number: The target group (differs from the input only without preserved chirality).
    :param groups: Sorted Wyckoff letters per class, in label order.
    :param slots: 1-based site pairs ``(i, j)`` in label order, each from its listing site ``i``
        (the end that comes first in the listing order), so ``i > j`` occurs.
    :param codes: One element (0-based operation) per slot, in the listed direction.
    :param realisations: The descriptions giving this net, de-duplicated by ``(classes, letters,
        number)``; a coset repeating an earlier coset's letters and bond orbits is skipped.  Other
        ``(cell, coset, gauge)`` triples of an equal realisation are therefore not kept, which
        matters only for a future geometric round trip (D9).  Twin leaves (one class and letter, one
        row to one common site, a general position, equal bond count, shape and torsion letter) are
        numbered in one order only: the realisations that differ by a permutation of such twins,
        which changes no part of the net or of a label, are not listed.  Their order, and so which one is
        first, is a search detail that may change between versions: a caller may take the first
        only for what every realisation shares, and otherwise picks by an order-free rule (D3).
    :param shapes: The shape per site number, ``None`` for a site with fewer than two bonds.
    :param torsions: The torsion letter per slot, ``None`` for none.
    """

    it_number: int
    groups: tuple[tuple[str, ...], ...]
    slots: tuple[tuple[int, int], ...]
    codes: tuple[_Element, ...]
    realisations: tuple[_Realisation, ...]
    shapes: tuple[str | None, ...]
    torsions: tuple[str | None, ...]


def _canonical_net(
    it_number: int,
    sites: Sequence[tuple[Hashable, str]],
    rows: Iterable[tuple[int, int, _Element]],
    *,
    shapes: Sequence[str | None] | None = None,
    torsions: Sequence[str | None] | None = None,
    preserve_chirality: bool = True,
    own_bare: bool = False,
) -> _CanonicalNet:
    """Return the canonical bonding net of one standard-setting description.

    :param it_number: The International Tables number of the standard setting.
    :param sites: ``(class id, Wyckoff letter)`` per site, in any order.
    :param rows: ``(i, j, element)`` with 0-based site indices and elements relative to the
        sites' reference atoms; any lattice translation.
    :param shapes: The shape symbol per site (``None`` for none), carried with the sites; ``None``
        for no shapes at all.
    :param torsions: One torsion letter or ``None`` per entry of ``rows``; ``None`` for no letters
        at all. The letters are carried by unordered site pair.
    :param preserve_chirality: Whether to keep the higher enantiomorphic group.
    :param own_bare: Search only the descriptions with the input's own bare key (its sorted class
        letter groups) instead of the smallest one; the constructors' canonicalization.
    :return: The canonical net and its realisations.
    :raises ValueError: If a row index is out of range, a letter or operation is unknown, or two
        rows of one site pair have different torsion letters.
    """
    tables = _tables(it_number)
    rows = list(rows)
    letters: dict[tuple[int, int], str] = {}
    if torsions is not None:
        torsions = tuple(torsions)
        if len(torsions) != len(rows):
            raise ValueError(f"torsions give {len(torsions)} entries for {len(rows)} rows")
        spelled: dict[tuple[int, int], str | None] = {}
        for (i, j, _), letter in zip(rows, torsions, strict=True):
            pair = (min(i, j), max(i, j))
            if spelled.setdefault(pair, letter) != letter:
                raise ValueError(f"rows of the site pair {pair} have different torsion letters")
        letters = {pair: letter for pair, letter in spelled.items() if letter}
    sites = tuple((cls, letter) for cls, letter in sites)
    known = {position.letter for position in tables.spacegroup.wyckoff}
    for _, letter in sites:
        if letter not in known:
            raise ValueError(f"space group {it_number} has no Wyckoff letter {letter!r}")
    normalised = set()
    for i, j, g in rows:
        if not (0 <= i < len(sites) and 0 <= j < len(sites)):
            raise ValueError(f"row ({i}, {j}) refers to a site outside 0..{len(sites) - 1}")
        if len(g) != 4 or not 0 <= g[0] < tables.nops:
            raise ValueError(f"element {g!r} is not an operation index plus three lattice translations")
        if i > j:
            i, j, g = j, i, tables.inv(g)
        normalised.add((i, j, tables.canon(tables.letter(sites[i][1]).H, tables.letter(sites[j][1]).H, g, i == j)))
    shaped = (None,) * len(sites) if shapes is None else tuple(shapes)
    if len(shaped) != len(sites):
        raise ValueError(f"shapes give {len(shaped)} entries for {len(sites)} sites")
    torsion_key = tuple(sorted(letters.items()))
    return _search(it_number, sites, frozenset(normalised), shaped, torsion_key, preserve_chirality, own_bare)


def _class_groups(
    tables: _GroupTables, sites: Sequence[tuple[Hashable, str]], letters: Mapping[int, str]
) -> tuple[dict[Hashable, tuple[str, ...]], dict[Hashable, _Rank]]:
    """Return each class's sorted letter group and its rank in the class order."""
    by_class: dict[Hashable, list[str]] = {}
    for s, (cls, _) in enumerate(sites):
        by_class.setdefault(cls, []).append(letters[s])
    group_of = {cls: tuple(sorted(ls)) for cls, ls in by_class.items()}
    rank: dict[Hashable, _Rank] = {
        cls: class_order_key(ls, sum(tables.letter(x).multiplicity for x in ls))[:2] for cls, ls in group_of.items()
    }
    return group_of, rank


type _Classes = tuple[dict[int, str], dict[Hashable, tuple[str, ...]], dict[Hashable, _Rank], tuple[_Rank, ...]]


def _letter_class(
    tables: _GroupTables,
    sites: Sequence[tuple[Hashable, str]],
    coset: _Coset,
    cell_sites: Sequence[tuple[Hashable, str]],
) -> _Classes:
    """Return the letters a description gives, their class groups and ranks, and its bare key.

    :param tables: The group's tables.
    :param sites: The sites ``(class, letter)`` of the input.
    :param coset: The description's action.
    :param cell_sites: The sites in the description's cell.
    :return: ``(letters, group_of, rank, bare key)``.
    """
    letters = {s: coset.letter(letter)[0] for s, (_, letter) in enumerate(cell_sites)}
    group_of, rank = _class_groups(tables, sites, letters)
    return letters, group_of, rank, tuple(sorted(rank.values()))


@lru_cache(maxsize=4096)
def _search(
    it_number: int,
    sites: tuple[tuple[Hashable, str], ...],
    rows: frozenset[_Row],
    shapes: tuple[str | None, ...],
    torsions: tuple[tuple[tuple[int, int], str], ...],
    preserve_chirality: bool,
    own_bare: bool = False,
) -> _CanonicalNet:
    """Search every cell, coset, class order, numbering and gauge for the smallest net (memoised).

    Candidates compare by the bare key, the numbering pattern, the listed pairs, the codes, the
    shapes by site number and the torsion letters of the listed pairs, in that order. In P-1 with a
    periodic component only the descriptions with the least form key after the bare key are
    searched, one per class of equal strings (``_P1BAR_SHORTCUTS``). Bond
    counts, and so the listing order of a numbering, are site invariants, computed once on the
    input description.
    """
    tables = _tables(it_number)
    torsion_of = dict(torsions)
    ordered = sorted(rows)
    counts = _bond_counts(tables, [tables.letter(letter).H for _, letter in sites], ordered)
    pairs = [(a, b) for a, b, _ in ordered]
    target = _chirality_target(tables.spacegroup, preserve_chirality).it_number
    if target != it_number:
        transfer = _transfer(it_number, target)
        tables = _tables(target)
        ordered = [_moved(tables, transfer, sites, row) for row in ordered]
        sites = tuple((cls, transfer.letter(letter)[0]) for cls, letter in sites)
    connected = {sites[a][0] for a, _, _ in ordered} | {sites[b][0] for _, b, _ in ordered}
    sites_of: dict[Hashable, list[int]] = {}
    for s, (cls, _) in enumerate(sites):
        sites_of.setdefault(cls, []).append(s)
    touching: dict[int, list[tuple[int, int]]] = {}
    for a, b, _ in ordered:
        for s in {a, b}:
            touching.setdefault(s, []).append((min(a, b), max(a, b)))
    # leaf -> its one row (a site pair counts once per row; a self-loop is no leaf)
    leaf_rows = {s: pair for s, (pair, *more) in touching.items() if not more and pair[0] != pair[1]}
    best: _Candidate | None = None
    result: tuple[tuple[tuple[int, int], ...], list[_Element], list[tuple[str, ...]]] | None = None
    realisations: dict[tuple[object, ...], _Realisation] = {}
    seen: set[tuple[object, ...]] = set()
    # groups 1 to 15: the cells chosen from the net come first (tasks 4.2, 4.3); a monoclinic net of
    # rank 0 with a component periodic along b gets every linear class from its cells, so the
    # tabulated set suffices
    # P-1 with a periodic component: descriptions x -> L x + v (L = P X) compete by the bare key, then
    # the form key κ(L G Lᵀ) of the bond Gram form G; two with equal (L mod 2, ±L G, 2v mod 2) give
    # equal strings (Lemma A), so one is searched
    exact = gram = None
    if target == 2:  # scaled to integers: the order and the equality of forms are kept
        exact = _full_bond_gram(tables, sites, ordered)
        scale = math.lcm(*(x.denominator for row in exact for x in row))
        gram = tuple(tuple(int(x * scale) for x in row) for row in exact)
    cells: tuple[_Matrix3, ...] = (_UNIT3,)
    indices: Sequence[int] = range(len(tables.cosets))
    if target <= 15:
        cells, rank0 = _cell_candidates(tables, sites, ordered, exact)
        if rank0:
            indices = tables.tabulated
    tiered = gram is not None and any(x for row in gram for x in row)
    shortcuts = tiered and _P1BAR_SHORTCUTS
    # 2v mod 2 per action: v = P h is in (1/2) Z^3
    shifts = {index: tuple(int(2 * x) % 2 for x in tables.cosets[index]._vector) for index in indices} if tiered else {}
    own = None
    if own_bare:
        # the input's own bare key first (filtering globally first could discard every description with it)
        own = tuple(sorted(_class_groups(tables, sites, dict(enumerate(letter for _, letter in sites)))[1].values()))
    # with the shortcuts the letters depend only on the class (L mod 2, 2v mod 2), tabulated on the
    # identity cell: E holds every 0/1 matrix with every half shift, so each class is reached there
    # ponytail: no fallback; in the global search a class missing here (E changed) is a KeyError below,
    # never a smaller search
    classes: dict[tuple[tuple[int, ...], tuple[int, ...]], _Classes] = {}
    floors: dict[tuple[int, ...], tuple[_Rank, ...]] = {}  # per L mod 2 the least bare key reached
    if shortcuts:
        for index in indices:
            _checkpoint()
            parity: tuple[int, ...] = tuple(x % 2 for x in tables.cosets[index].P)
            if (parity, shifts[index]) not in classes:
                classes[parity, shifts[index]] = _letter_class(tables, sites, tables.cosets[index], sites)
        for (parity, _), (*_, bare) in classes.items():
            if own is None or bare == own:
                floors[parity] = min(floors.get(parity, bare), bare)
    # the actions in runs of one matrix (in P-1 every matrix is one run): the form key once per (P, X)
    runs = [(P, tuple(run)) for P, run in groupby(indices, key=lambda index: tables.cosets[index].P)]
    # the running least filter key (bare key, form key): only descriptions reaching it (with own_bare:
    # within the own bare key) are searched; with the shortcuts a whole run is skipped when even the
    # least bare key of its L mod 2 cannot reach it
    # a kept hand in a Sohncke group: proper descriptions only (cell change times coset action)
    proper = _proper_only(tables.spacegroup, preserve_chirality)
    least: tuple[tuple[_Rank, ...], tuple[int, ...]] | None = None
    # the descriptions with the least filter key so far, in (cell, action) order
    described: list[
        tuple[
            _Matrix3,
            tuple[tuple[Hashable, str], ...],
            list[_Row],
            int,
            dict[int, str],
            dict[Hashable, tuple[str, ...]],
            dict[Hashable, _Rank],
            tuple[_Rank, ...],
            tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]] | None,
        ]
    ] = []
    for X in cells:
        cell_sites, cell_rows = sites, ordered
        hand = _det3(X)
        if X != _UNIT3:
            cell = _cell(target, X)
            cell_sites = tuple((cls, cell.letter(letter)[0]) for cls, letter in sites)
            cell_rows = [_moved(tables, cell, sites, row) for row in ordered]
        # per row p of an action's matrix: (p X, p X G, p X mod 2); the rows of L and L G
        images: dict[tuple[int, ...], tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]] = {}
        XG = _mul3(X, gram) if gram is not None else X
        for P, run in runs:
            _checkpoint()
            form: tuple[int, ...] = ()  # the form key, () outside the tier
            parity = ()
            signed: tuple[int, ...] = ()
            if tiered:
                for p in (P[0:3], P[3:6], P[6:9]):
                    if p not in images:
                        row = _mul3((p,), X)[0]
                        images[p] = row, _mul3((p,), XG)[0], tuple(x % 2 for x in row)
                (l0, g0, m0), (l1, g1, m1), (l2, g2, m2) = images[P[0:3]], images[P[3:6]], images[P[6:9]]
                # κ(L G Lᵀ) = (F11, F22, F33, F23, F13, F12) with F_ij = (L G)_i . L_j
                entries = (g0, l0), (g1, l1), (g2, l2), (g1, l2), (g0, l2), (g0, l1)
                form = tuple(g[0] * l[0] + g[1] * l[1] + g[2] * l[2] for g, l in entries)
                parity = m0 + m1 + m2
                if shortcuts:
                    # every L mod 2 has a floor in the global search; with own_bare only those reaching own
                    floor = floors[parity] if own is None else floors.get(parity)
                    if floor is None or (least is not None and (floor, form) > least):
                        continue
                flat = g0 + g1 + g2
                signed = max(flat, tuple(-x for x in flat))  # one global sign rule for ±L G
            for index in run:
                _checkpoint()
                coset = tables.cosets[index]
                if proper and hand * coset.action.determinant() < 0:
                    continue
                if shortcuts:
                    letters, group_of, rank, bare = classes[parity, shifts[index]]
                else:
                    letters, group_of, rank, bare = _letter_class(tables, sites, coset, cell_sites)
                if own is not None and bare != own:
                    continue
                # the filter key: the bare key, then (P-1 at positive rank) the form key
                tier = bare, form
                if least is None or tier < least:
                    least, described = tier, []
                if tier == least:
                    unique = (parity, signed, shifts[index]) if shortcuts else None
                    described.append((X, cell_sites, cell_rows, index, letters, group_of, rank, bare, unique))
    searched: set[tuple[object, ...]] = set()
    for X, cell_sites, cell_rows, index, letters, group_of, rank, bare_key, unique in described:
        _checkpoint()
        if unique is not None:
            if unique in searched:
                continue
            searched.add(unique)
        coset = tables.cosets[index]
        # in one gauge, cosets and interchangeable sites that differ only by reference atoms collide below
        pre, moved = _pregauge(tables, letters, [_moved(tables, coset, cell_sites, row) for row in cell_rows])
        # a coset that yields the same letters and bond orbits as an earlier one adds no realisation
        seen_key = (tuple(letters.values()), frozenset(moved))
        if seen_key in seen:
            continue
        seen.add(seen_key)
        # classes with identical letter groups are interchangeable in the anonymous label
        tied: dict[_Rank, list[Hashable]] = {}
        for cls in group_of:
            tied.setdefault(rank[cls], []).append(cls)
        # a tie group of one-site classes is one block of interchangeable sites: the numbering search
        # orders it, instead of a factorial enumeration of class orders
        single = {
            cls
            for group in tied.values()
            if len(group) > 1 and all(len(group_of[c]) == 1 for c in group)
            for cls in group
        }
        # twins (one block, one neighbour) that no candidate part can tell apart are numbered in block
        # order only: leaves in a general position, whose row code is the identity whatever their
        # number (their reference atom ranges over the whole group), with equal bond count, shape and
        # torsion letter of their row; never in a tie block of one-site classes
        leaf_twins: dict[tuple[int, Hashable, str], list[int]] = {}
        for s, (a, b) in leaf_rows.items():
            if sites[s][0] not in single and tables.letter(letters[s]).general:
                leaf_twins.setdefault((a + b - s, sites[s][0], letters[s]), []).append(s)
        collapse = {
            s
            for twins in leaf_twins.values()
            if len({(counts[t], shapes[t], torsion_of.get(leaf_rows[t], "")) for t in twins}) == 1
            for s in twins
        }
        parts = [
            [tuple(sorted(tied[key], key=str))] if tied[key][0] in single else _arrangements(tied[key], connected)
            for key in sorted(tied)
        ]
        for arrangement in product(*parts):
            _checkpoint()
            blocks = []
            for part in arrangement:
                if part[0] in single:
                    blocks.append([s for cls in part for s in sites_of[cls]])
                else:
                    blocks.extend(
                        [s for s in sites_of[cls] if letters[s] == letter]
                        for cls in part
                        for letter in sorted(set(group_of[cls]))
                    )
            # every description searched here has the bare key ``least``, so the best pattern so far
            # bounds the numbering search: a larger pattern would lose to it below
            pattern, numberings = _minimal_numberings(
                blocks, [(a, b) for a, b, _ in moved], bound=None if best is None else best[1], collapse=collapse
            )
            if pattern is None:
                continue
            for number in numberings:
                _checkpoint()  # memo hits in _exact_codes reach no other checkpoint
                ordered_classes = [
                    cls
                    for part in arrangement
                    for cls in (sorted(part, key=lambda c: number[sites_of[c][0]]) if part[0] in single else part)
                ]
                # the codes are minimised in label order: each site's listing position stands for its number
                numbers = [number[s] for s in range(len(sites))]
                pos = dict(enumerate(_listing_positions(counts, pairs, numbers)))
                listed = sorted((pos[a], pos[b]) if pos[a] <= pos[b] else (pos[b], pos[a]) for a, b, _ in moved)
                numbered = {p: numbers[s] for s, p in pos.items()}
                step3 = tuple((numbered[p], numbered[q]) for p, q in listed)
                if best is not None and (bare_key, pattern, step3) > best[:3]:
                    continue
                _, codes, gauge = _exact_codes(tables, letters, pos, moved)
                step5 = tuple(shapes[s] or "" for s in sorted(range(len(sites)), key=numbers.__getitem__))
                # the letters by input site pair, read back through the listing positions: in a finite
                # piece two orbits between one site pair (or a site and itself) are both ring bonds, so
                # a pair with a letter has one row and the letter is a function of the unordered pair
                site_at = {p: s for s, p in pos.items()}
                step6 = tuple(
                    torsion_of.get((min(site_at[p], site_at[q]), max(site_at[p], site_at[q])), "") for p, q in listed
                )
                candidate = (bare_key, pattern, step3, tuple(_key(c) for c in codes), step5, step6)
                if best is None or candidate < best:
                    best, result, realisations = candidate, (step3, codes, [group_of[c] for c in ordered_classes]), {}
                if candidate == best:
                    real = _Realisation(
                        index,
                        tuple(ordered_classes),
                        tuple(letters[s] for s in range(len(sites))),
                        tuple(number[s] for s in range(len(sites))),
                        tuple(tables.mul(gauge[s] or _IDENTITY, pre[s]) for s in range(len(sites))),
                        X,
                    )
                    realisations.setdefault((real.classes, real.letters, real.number), real)
    assert result is not None and best is not None
    slots, codes, groups = result
    by_number = tuple(symbol or None for symbol in best[4])
    by_slot = tuple(letter or None for letter in best[5])
    return _CanonicalNet(target, tuple(groups), slots, tuple(codes), tuple(realisations.values()), by_number, by_slot)


def _pregauge(
    tables: _GroupTables, letters: Mapping[int, str], rows: Sequence[_Row]
) -> tuple[list[_Element], list[_Row]]:
    """Move general-position reference atoms along a spanning forest so its rows become the identity.

    The state search minimises over every reference atom of a general position, so no code changes;
    descriptions that differ only by such a gauge (other cosets, interchangeable sites) then give
    equal rows, which the coset de-duplication and the component memo merge.  Special positions
    keep their reference atoms.

    :param tables: The group tables.
    :param letters: Site -> Wyckoff letter, sites ``0..n-1``.
    :param rows: The rows ``(a, b, g)``.
    :return: ``(change per site, rows in the new reference atoms, each its double-coset minimum)``.
    """
    pre: dict[int, _Element] = {}
    adjacent: dict[int, list[_Row]] = {}
    for row in sorted(rows):
        adjacent.setdefault(row[0], []).append(row)
        adjacent.setdefault(row[1], []).append(row)
    for root in range(len(letters)):
        if root in pre:
            continue
        pre[root] = _IDENTITY
        queue = [root]
        for s in queue:
            for a, b, g in adjacent.get(s, ()):
                if b not in pre:  # e_a g e_b^-1 = 1
                    pre[b], other = tables.mul(pre[a], g), b
                elif a not in pre:
                    pre[a], other = tables.mul(pre[b], tables.inv(g)), a
                else:
                    continue
                if not tables.letter(letters[other]).general:
                    pre[other] = _IDENTITY
                queue.append(other)
    gauge = [pre[s] for s in range(len(letters))]
    H = [tables.letter(letters[s]).H for s in range(len(letters))]
    return gauge, [
        (a, b, tables.canon(H[a], H[b], tables.mul(tables.mul(gauge[a], g), tables.inv(gauge[b])), a == b))
        for a, b, g in rows
    ]


def _arrangements(group: Sequence[Hashable], connected: set[Hashable]) -> list[tuple[Hashable, ...]]:
    """Return the orders of one tie group of classes that can differ in pattern, codes or D3 minimum.

    Classes without rows are interchangeable tokens: only their positions among the connected classes
    matter, and filling those positions in sorted order gives the smallest name tuple.

    :param group: The tied classes.
    :param connected: The classes that appear in some row.
    :return: The distinct arrangements.
    """
    live = [c for c in group if c in connected]
    tokens = sorted((c for c in group if c not in connected), key=str)
    out = []
    for spots in combinations(range(len(group)), len(tokens)):
        for perm in permutations(live):
            fill, rest = iter(tokens), iter(perm)
            out.append(tuple(next(fill) if p in spots else next(rest) for p in range(len(group))))
    return out
