"""The exact conventional-basis searches of the recell lift tier against the original Fraction enumeration.

:func:`_primitive_conventional_bases` and :func:`_search_conventional_basis` run on the coprime integer
Gram and find a doubly-perpendicular ``c`` axis by cross product.  The reference below is the original
enumeration with a scan of the whole box for that axis; the two must agree exactly.  It runs over the
exact rational Gram on reduced boxes, and over the integer Gram on the real box, which keeps it fast.
"""

import itertools
import math
import random
from fractions import Fraction as F

import pytest

import httk.atomistic.symmetry.lift as lift_module
from httk.atomistic.symmetry.lift import _integer_determinant, _integer_gram, _metric_requirements

type Gram = tuple[tuple[F | int, ...], ...]
type Basis = tuple[tuple[int, ...], ...]


def _gram(*rows: tuple[int | str, ...]) -> Gram:
    return tuple(tuple(F(value) for value in row) for row in rows)


def _bilinear(gram: Gram, left: tuple[int, ...], right: tuple[int, ...]) -> F | int:
    return sum(left[i] * gram[i][j] * right[j] for i in range(3) for j in range(3))


def _reference_bases(gram: Gram, system: str, bound: int, long_c: bool) -> list[Basis]:
    """The original exact enumeration: every metric-valid basis in canonical order."""
    equal_lengths, fixed_angles = _metric_requirements(system)
    if not equal_lengths and not fixed_angles:
        return []
    everything = [n for n in itertools.product(range(-bound, bound + 1), repeat=3) if any(n)]
    everything.sort(key=lambda n: (_bilinear(gram, n, n), n))
    norms = sorted({_bilinear(gram, n, n) for n in everything})
    cap = norms[min(len(norms) - 1, 9)]
    short = [n for n in everything if _bilinear(gram, n, n) <= cap]
    right = F(90)
    c_perpendicular_to_a = any(index == 1 and degrees == right for index, degrees in fixed_angles)
    c_perpendicular_to_b = any(index == 0 and degrees == right for index, degrees in fixed_angles)

    def angle_ok(rows: Basis, index: int, degrees: F) -> bool:
        first, second = ((1, 2), (0, 2), (0, 1))[index]
        product = _bilinear(gram, rows[first], rows[second])
        if degrees == right:
            return product == 0
        length = _bilinear(gram, rows[first], rows[first])
        return 2 * product == -length and length == _bilinear(gram, rows[second], rows[second])

    found: list[Basis] = []
    for a, b in itertools.product(short, short):
        if (0, 1) in equal_lengths and _bilinear(gram, a, a) != _bilinear(gram, b, b):
            continue
        if any(not angle_ok((a, b, a), index, degrees) for index, degrees in fixed_angles if index == 2):
            continue
        pool = everything if long_c and c_perpendicular_to_a and c_perpendicular_to_b else short
        pool = [
            c
            for c in pool
            if (not c_perpendicular_to_a or _bilinear(gram, a, c) == 0)
            and (not c_perpendicular_to_b or _bilinear(gram, b, c) == 0)
        ]
        for c in pool:
            rows = (a, b, c)
            if _integer_determinant(rows) == 0:
                continue
            if not all(
                _bilinear(gram, rows[i], rows[i]) == _bilinear(gram, rows[j], rows[j]) for i, j in equal_lengths
            ):
                continue
            if all(angle_ok(rows, index, degrees) for index, degrees in fixed_angles):
                found.append(rows)
    found.sort(key=lambda rows: (abs(_integer_determinant(rows)), tuple(_bilinear(gram, r, r) for r in rows), rows))
    return found


def _reference_search(gram: Gram, system: str, bound: int) -> Basis | None:
    bases = _reference_bases(gram, system, bound, long_c=False)
    if not bases:
        return None
    a, b, c = bases[0]
    return (a, b, c) if _integer_determinant(bases[0]) > 0 else (a, b, tuple(-value for value in c))


def _use_box(monkeypatch: pytest.MonkeyPatch, bound: int) -> None:
    monkeypatch.setattr(lift_module, "_BASIS_BOUND", bound)
    box = tuple(n for n in itertools.product(range(-bound, bound + 1), repeat=3) if any(n))
    monkeypatch.setattr(lift_module, "_BASIS_BOX", box)


_FCC_PRIMITIVE = _gram(("25/2", "25/4", "25/4"), ("25/4", "25/2", "25/4"), ("25/4", "25/4", "25/2"))
# Grams the P1 NaCl-FCC and Bi-R climbs actually search (the NaCl one took 134 s in the old enumeration).
_NACL_ORTHORHOMBIC = _gram(("25/2", 25, "-25/4"), (25, 75, -25), ("-25/4", -25, "25/2"))
_BI_PRIMITIVE = _gram(("81/4", "81/8", "81/8"), ("81/8", "81/4", 0), ("81/8", 0, "19999/900"))

# (gram, system, box bound): bound 3 where the reference is cheap enough, so the long-c arm of the
# primitive enumeration differs from the short-vector search (bound 2 hides that difference); bound 2
# where the Fraction reference is costly; the real bound 5 (integer reference) for the full box, its
# cap filter and the clipping of the cross-product multiples.
_CASES = {
    "cubic": (_gram((25, 0, 0), (0, 25, 0), (0, 0, 25)), "cubic", 2),
    "fcc-primitive-cubic": (_FCC_PRIMITIVE, "cubic", 2),
    "fcc-primitive-tetragonal": (_FCC_PRIMITIVE, "tetragonal", 2),
    "tetragonal": (_gram((16, 0, 0), (0, 16, 0), (0, 0, 36)), "tetragonal", 3),
    "orthorhombic": (_gram((4, 0, 0), (0, 9, 0), (0, 0, 25)), "orthorhombic", 3),
    "nacl-orthorhombic": (_NACL_ORTHORHOMBIC, "orthorhombic", 2),
    "monoclinic": (_gram((4, 0, 1), (0, 9, 0), (1, 0, 16)), "monoclinic", 3),
    "hexagonal": (_gram((16, -8, 0), (-8, 16, 0), (0, 0, 36)), "hexagonal", 3),
    "bi-primitive-trigonal": (_BI_PRIMITIVE, "trigonal", 3),
    "bi-primitive-rescaled": (tuple(tuple(v * F(36, 25) for v in row) for row in _BI_PRIMITIVE), "trigonal", 3),
    "tetragonal-rescaled": (_gram((4, 0, 0), (0, 4, 0), (0, 0, 9)), "tetragonal", 3),
    "fcc-primitive-cubic-full-box": (_FCC_PRIMITIVE, "cubic", 5),
    "fcc-primitive-tetragonal-full-box": (_FCC_PRIMITIVE, "tetragonal", 5),
    "monoclinic-full-box": (_gram((4, 0, 1), (0, 9, 0), (1, 0, 16)), "monoclinic", 5),
}


@pytest.mark.parametrize("name", list(_CASES))
def test_integer_basis_searches_match_the_fraction_enumeration(monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    gram, system, bound = _CASES[name]
    _use_box(monkeypatch, bound)
    integer_gram = _integer_gram(gram)
    reference_gram = integer_gram if bound == 5 else gram
    # ``__wrapped__`` bypasses the caches, which hold full-box results.
    bases = lift_module._primitive_conventional_bases.__wrapped__(integer_gram, system)
    assert bases == tuple(_reference_bases(reference_gram, system, bound, long_c=True))
    assert lift_module._search_conventional_basis.__wrapped__(integer_gram, system) == _reference_search(
        reference_gram, system, bound
    )


def test_integer_gram_is_the_scale_invariant_cache_key() -> None:
    for gram, _system, _bound in _CASES.values():
        integer_gram = _integer_gram(gram)
        assert math.gcd(*(value for row in integer_gram for value in row)) == 1
        ratio = gram[0][0] / integer_gram[0][0]
        assert all(gram[i][j] == ratio * integer_gram[i][j] for i in range(3) for j in range(3))
        for factor in (F(36, 25), F(1, 7), F(12)):
            assert _integer_gram(tuple(tuple(value * factor for value in row) for row in gram)) == integer_gram
    assert _integer_gram(_CASES["tetragonal"][0]) == _integer_gram(_CASES["tetragonal-rescaled"][0])
    assert _integer_gram(_CASES["bi-primitive-trigonal"][0]) == _integer_gram(_CASES["bi-primitive-rescaled"][0])


@pytest.mark.parametrize("name", ["fcc-primitive-tetragonal", "nacl-orthorhombic", "bi-primitive-trigonal"])
def test_cross_product_axis_is_the_perpendicular_box_scan(name: str) -> None:
    # Over the full box: the vectors perpendicular to both a and b (what the old scan collected) are
    # exactly the box multiples of the primitive cross product; parallel a, b give no candidate, as
    # every c makes a singular basis there.
    gram = _integer_gram(_CASES[name][0])
    box = lift_module._BASIS_BOX
    products = {n: tuple(sum(n[i] * gram[i][j] for i in range(3)) for j in range(3)) for n in box}
    near = [n for n in box if max(map(abs, n)) <= 1]
    rng = random.Random(7)
    pairs = [*itertools.product(near, near), *((rng.choice(box), rng.choice(box)) for _ in range(100))]
    lines = 0
    for a, b in pairs:
        scan = {n for n in box if lift_module._dot(products[a], n) == 0 and lift_module._dot(products[b], n) == 0}
        multiples = lift_module._perpendicular_multiples(products[a], products[b])
        if all(_integer_determinant((a, b, axis)) == 0 for axis in ((1, 0, 0), (0, 1, 0), (0, 0, 1))):
            assert multiples == ()
            assert all(_integer_determinant((a, b, c)) == 0 for c in scan)
        else:
            assert len(multiples) == len(set(multiples)) == len(scan)
            assert set(multiples) == scan
            lines += bool(scan)
    assert lines > 0
