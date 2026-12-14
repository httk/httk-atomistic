"""
Exactness tests for the migrated numeric model: SurdVector cell matrices, FracVector reduced
coordinates, exact lengths/angles/volume, exact Cartesian positions, and VectorLike inputs.
"""

import fractions
import math
from pathlib import Path

import httk.core
import pytest
from conftest import TESTS_DIR
from httk.core import FracVector, SurdVector

from httk.atomistic import ASUStructure, Cell, CellParams, Sites, UnitcellStructure
from httk.atomistic.models.cell.params import _params_to_basis
from httk.atomistic.symmetry.canonical_classification import canonical_bare_protostructure
from httk.atomistic.symmetry.canonical_protostructure import _metric_keeps_group

F = fractions.Fraction


def _hexagonal(a: int, c: int, alpha: int = 90, beta: int = 90, gamma: int = 120) -> Cell:
    return Cell(CellParams((a, a, c, alpha, beta, gamma)).basis)


# --------------------------------------------------------------- exact params -> matrix -> params


def test_hexagonal_end_to_end_is_exact() -> None:
    params = CellParams((3, 3, 5, 90, 90, 120))
    matrix = params.basis
    # The hexagonal matrix carries a genuine sqrt(3).
    assert 3 in matrix.radicands
    cell = Cell(matrix)
    # Angles come back exactly through the reverse-Niven table; volume is (45/2)*sqrt(3).
    assert cell.angles == (F(90), F(90), F(120))
    assert cell.volume == SurdVector.from_radicand_map({3: F(45, 2)})
    assert cell.lengths == (SurdVector(3), SurdVector(3), SurdVector(5))
    # params -> matrix -> params round-trips exactly.
    assert params.params == (F(3), F(3), F(5), F(90), F(90), F(120))


def test_rhombohedral_60_exact_reconstruction() -> None:
    cell = Cell(CellParams((1, 1, 1, 60, 60, 60)).basis)
    assert cell.angles == (F(60), F(60), F(60))
    assert cell.lengths == (SurdVector(1), SurdVector(1), SurdVector(1))
    # Rhombohedral volume with a=1: sqrt(1 - 3/4 + 2/8) = sqrt(1/2).
    assert cell.volume == SurdVector.sqrt_of(F(1, 2))


def test_non_niven_angle_falls_back_deterministically() -> None:
    # c differs from a and b, so not rhombohedral axes: the standard-orientation fallback
    first = CellParams((1, 1, F(11, 10), 73, 73, 73)).basis
    second = CellParams((1, 1, F(11, 10), 73, 73, 73)).basis
    # The deterministic rational fallback is byte-identical across calls.
    assert first == second
    # ...and matches the float reference reconstruction to a tight tolerance.
    ca = math.cos(math.radians(73))
    sg = math.sin(math.radians(73))
    cy = (ca - ca * ca) / sg
    floats = first.to_floats()
    assert floats[1][0] == pytest.approx(ca, abs=1e-9)
    assert floats[1][1] == pytest.approx(sg, abs=1e-9)
    assert floats[2][1] == pytest.approx(1.1 * cy, abs=1e-9)


def test_rational_fallback_keeps_the_rational_cosines_and_sines_exact() -> None:
    # a non-Niven angle forces the rational fallback; cos 90 = 0, sin 90 = 1 and cos 120 = -1/2
    # stay exact there, only the irrational values are approximated
    monoclinic = CellParams((5, 6, 7, 90, F(1053, 10), 90)).basis
    rows = monoclinic.coefficient(1).to_fractions()
    assert monoclinic.radicands == (1,) and rows[:2] == [[5, 0, 0], [0, 6, 0]] and rows[2][1] == 0
    metric = monoclinic * monoclinic.T()
    two_fold = SurdVector([[-1, 0, 0], [0, 1, 0], [0, 0, -1]])
    assert two_fold.T() * metric * two_fold == metric
    hexagonal = CellParams((3, 3, 5, F(1003, 10), 90, 120)).basis
    assert hexagonal.radicands == (1,) and hexagonal.coefficient(1).to_fractions()[1][0] == F(-3, 2)


@pytest.mark.parametrize("angle", [F("57.3"), F(72), F(75), F("109.4712206"), F("119.9"), F(1, 3)])
def test_approximated_rhombohedral_metric_keeps_the_threefold_axis(angle: F) -> None:
    # a non-Niven angle, or Niven angles with an irrational cz**2: the symmetric orientation gives
    # three edges of exactly the stated length at one exactly common angle, within 1e-10 in cosine
    basis = CellParams((5, 5, 5, angle, angle, angle)).basis
    metric = basis * basis.T()
    threefold = SurdVector([[0, 1, 0], [0, 0, 1], [1, 0, 0]])
    assert threefold.T() * metric * threefold == metric
    assert metric.is_rational and basis.det().sign() > 0
    gram = metric.coefficient(1).to_fractions()
    assert gram[0][0] == 25
    assert abs(gram[0][1] / 25 - F(math.cos(math.radians(angle)))) < F(1, 10**10)
    # the standard orientation, for Cartesian data stated in it, is still available
    assert _params_to_basis((F(5), F(5), F(5), angle, angle, angle), standard=True).to_floats()[0][1:] == [0, 0]


_R3M = "x,y,z z,x,y y,z,x -z,-y,-x -y,-x,-z -x,-z,-y -x,-y,-z -z,-x,-y -y,-z,-x z,y,x y,x,z x,z,y"
_R3C = (
    "x,y,z z,x,y y,z,x -z+1/2,-y+1/2,-x+1/2 -y+1/2,-x+1/2,-z+1/2 -x+1/2,-z+1/2,-y+1/2 "
    "-x,-y,-z -z,-x,-y -y,-z,-x z+1/2,y+1/2,x+1/2 y+1/2,x+1/2,z+1/2 x+1/2,z+1/2,y+1/2"
)


@pytest.mark.parametrize(
    ("a", "angle", "operations", "sites", "label"),
    [
        ("4.7459", "57.23", _R3M, ["Bi1 Bi 0.2339 0.2339 0.2339"], "A_hR2_166_c:Bi"),
        ("4.5", "72", _R3M, ["Sb1 Sb 0.233 0.233 0.233"], "A_hR2_166_c:Sb"),
        (
            "5.128",
            "55.28",
            _R3C,
            ["Al1 Al 0.3523 0.3523 0.3523", "O1 O 0.5561 -0.0561 0.25"],
            "A3B2_hR10_167_e_c:O-Al",
        ),
    ],
    ids=("Bi", "Sb", "Al2O3"),
)
def test_rhombohedral_axes_cif_keeps_its_group_exactly(
    tmp_path: Path, a: str, angle: str, operations: str, sites: list[str], label: str
) -> None:
    # a CIF on rhombohedral axes (:R) with an angle that has no exact cosine (or 72 degrees)
    lines = ["data_r"] + [f"_cell_length_{axis} {a}" for axis in "abc"]
    lines += [f"_cell_angle_{name} {angle}" for name in ("alpha", "beta", "gamma")]
    lines += ["loop_", "_symmetry_equiv_pos_as_xyz", *operations.split()]
    lines += ["loop_", "_atom_site_label", "_atom_site_type_symbol"]
    lines += [f"_atom_site_fract_{axis}" for axis in "xyz"] + sites
    path = tmp_path / "r.cif"
    path.write_text("\n".join(lines) + "\n")
    structure = httk.core.load(str(path))
    assert isinstance(structure, ASUStructure)
    assert _metric_keeps_group(structure)
    assert str(canonical_bare_protostructure(structure).label) == label


FIXTURES = TESTS_DIR / "fixtures"
# no structure (format tests) or no cell
NOT_STRUCTURES = ("cif_lossless/", "structural_modulation.cif")


@pytest.mark.parametrize(
    "name",
    sorted(
        name
        for name in (str(path.relative_to(FIXTURES)) for path in FIXTURES.rglob("*.cif"))
        if not name.startswith(NOT_STRUCTURES)
    ),
)
def test_fixture_metric_is_exactly_invariant_under_its_group(name: str) -> None:
    # a cell built from the stated parameters keeps every angle the group fixes exactly (90 and
    # 120 degrees), in the stored setting: W^T G W == G for every point operation W
    structure = httk.core.load(str(FIXTURES / name), repair=True)
    assert isinstance(structure, ASUStructure)
    if structure.spacegroup.it_number <= 2:
        pytest.skip("triclinic: no angle is fixed")
    assert _metric_keeps_group(structure)


# --------------------------------------------------------------- scale factoring


def test_scale_factors_out_exactly() -> None:
    sqrt3_over_2 = (SurdVector.sqrt_of(3) / 2)._as_scalar()
    zero = SurdVector(0)._as_scalar()
    one = SurdVector(1)._as_scalar()
    unscaled = SurdVector._from_scalar_grid(
        [
            [one, zero, zero],
            [SurdVector(F(-1, 2))._as_scalar(), sqrt3_over_2, zero],
            [zero, zero, SurdVector(F(5, 3))._as_scalar()],
        ],
        (3, 3),
    )
    scaled = Cell(unscaled, scale=3)
    absolute = Cell(scaled.basis)  # a plain matrix, scale == 1
    assert scaled.basis == absolute.basis
    assert scaled.scale == SurdVector(3)
    # Volume scales as scale**3; angles are scale-independent.
    unit = Cell(unscaled)
    assert scaled.volume == (unit.volume * SurdVector(27))._as_scalar()
    assert scaled.angles == unit.angles


# --------------------------------------------------------------- exact Cartesian positions


def test_exact_cartesian_and_metric_bond_length() -> None:
    cell = _hexagonal(3, 5)
    structure = UnitcellStructure(
        cell=cell,
        sites=[[F(0), F(0), F(0)], [F(1, 3), F(1, 3), F(0)]],
        species=[{"name": "Fe", "chemical_symbols": ["Fe"], "concentration": [1.0]}],
        species_at_sites=["Fe"] * 0 + ["Fe", "Fe"],
    )
    cartesian = structure.cartesian_sites()
    assert cartesian.dim == (2, 3)
    # The exact Cartesian positions keep the sqrt(3).
    assert 3 in cartesian.radicands

    # Bond squared length two ways: via the exact Cartesian difference, and via the rational metric.
    diff = FracVector([F(1, 3), F(1, 3), F(0)])
    cart_diff = SurdVector(diff) * cell.basis
    lsq_cartesian = cart_diff.lengthsqr()
    metric = cell.metric()
    lsq_metric = (SurdVector(diff) * metric).dot(SurdVector(diff))
    assert lsq_cartesian == lsq_metric
    assert lsq_cartesian.is_rational  # magnitudes are rational-exact even when positions are surds


# --------------------------------------------------------------- VectorLike inputs


def test_vectorlike_inputs_fraction_string_fracvector() -> None:
    identity = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
    # Fraction leaves.
    frac_cell = Cell([[F(1, 2), 0, 0], [0, F(3, 2), 0], [0, 0, 1]])
    assert frac_cell.basis == SurdVector([[F(1, 2), 0, 0], [0, F(3, 2), 0], [0, 0, 1]])
    # Rational strings.
    str_sites = Sites([["1/3", "1/3", "1/3"]])
    assert str_sites.reduced_coords == FracVector([[F(1, 3), F(1, 3), F(1, 3)]])
    # FracVector directly.
    fv_cell = Cell(FracVector(identity))
    assert fv_cell.basis == SurdVector(identity)
    # A UnitcellStructure accepts these forms.
    structure = UnitcellStructure(
        cell=[["1/3", 0, 0], [0, 1, 0], [0, 0, 1]],
        sites=FracVector([[F(1, 4), F(1, 4), F(1, 4)]]),
        species=[{"name": "Si", "chemical_symbols": ["Si"], "concentration": [1.0]}],
        species_at_sites=["Si"],
    )
    assert structure.cell.basis.coefficient(1)[0][0] == FracVector(F(1, 3))
    assert structure.sites.reduced_coords == FracVector([[F(1, 4), F(1, 4), F(1, 4)]])


def test_vectorlike_numpy_input() -> None:
    numpy = pytest.importorskip("numpy")
    cell = Cell(numpy.array([[2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 2.0]]))
    assert cell.basis == SurdVector([[2, 0, 0], [0, 2, 0], [0, 0, 2]])
    sites = Sites(numpy.array([[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]]))
    assert sites.reduced_coords == FracVector([[0, 0, 0], [F(1, 2), F(1, 2), F(1, 2)]])
