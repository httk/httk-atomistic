"""Tests for the ``httk symmetry`` command-line interface."""

import argparse
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import pytest
from httk.core import CLIContext, FracVector, load, save

from httk.atomistic import ASUStructure, Cell, Sites, Species, SymopsStructure, WyckoffSite
from httk.atomistic.cli import _asu_for_info, build_parser, command
from httk.atomistic.symmetry.canonical import canonicalize


def _species(*names: str) -> list[Species]:
    return [Species(name=name, chemical_symbols=(name,), concentration=(1.0,)) for name in names]


def _rocksalt() -> ASUStructure:
    return ASUStructure(
        Cell(((5, 0, 0), (0, 5, 0), (0, 0, 5))),
        225,
        [WyckoffSite("a", FracVector(()), "Na"), WyckoffSite("b", FracVector(()), "Cl")],
        _species("Na", "Cl"),
    )


def _key(structure: ASUStructure) -> tuple[object, ...]:
    metric = structure.cell.metric()
    return (
        structure.spacegroup.it_number,
        tuple(sorted((s.species, s.wyckoff, tuple(s.free_params.to_fractions())) for s in structure.wyckoff_sites)),
        tuple(metric._element((r, c)) for r in range(3) for c in range(3)),
    )


@pytest.fixture
def cif(tmp_path: Path) -> Path:
    path = tmp_path / "nacl.cif"
    save(_rocksalt(), str(path))
    return path


@pytest.fixture
def poscar(tmp_path: Path) -> Path:
    path = tmp_path / "POSCAR"
    save(_rocksalt(), str(path))
    return path


def _run(argv: list[str]) -> int:
    return command(argv, CLIContext(program="httk", cwd=Path.cwd()))


def test_info_on_declared_symmetry(cif: Path, capsys) -> None:
    assert _run(["info", str(cif)]) == 0
    out = capsys.readouterr().out
    assert "input: ASUStructure" in out
    assert "declared space group: IT 225" in out
    assert "F m -3 m" in out
    assert "a=5 b=5 c=5" in out
    assert "a  Na" in out


def test_info_on_unitcell_has_no_declared_symmetry(poscar: Path, capsys) -> None:
    pytest.importorskip("spglib")
    assert _run(["info", str(poscar)]) == 0
    out = capsys.readouterr().out
    assert "input: UnitcellStructure" in out
    assert "none declared" in out
    assert "recognized space group: IT 225" in out


def test_info_batches_and_continues_after_failure(cif: Path, tmp_path: Path, capsys) -> None:
    second = tmp_path / "second.cif"
    save(_rocksalt(), str(second))

    assert _run(["info", str(cif), str(tmp_path / "missing.cif"), str(second)]) == 1
    captured = capsys.readouterr()
    assert captured.out.count("input: ASUStructure") == 2
    assert f"==> {cif} <==" in captured.out
    assert f"==> {second} <==" in captured.out
    assert "missing.cif" in captured.err


def test_info_repairs_cif_and_logs_warning(capsys, caplog) -> None:
    fixture = Path(__file__).parent / "fixtures" / "malformed_auxiliary_loop.cif"
    with caplog.at_level("WARNING", logger="httk"):
        assert command(["info", str(fixture)], CLIContext("httk", Path.cwd())) == 0

    out = capsys.readouterr().out
    assert "input: ASUStructure" in out
    assert "sites: 1" in out
    assert any(
        record.name.startswith("httk")
        and record.levelno >= 30
        and "dropped malformed auxiliary loop" in record.getMessage()
        for record in caplog.records
    )


def test_info_no_repair_keeps_strict_cif_reading(capsys) -> None:
    fixture = Path(__file__).parent / "fixtures" / "malformed_auxiliary_loop.cif"

    assert command(["info", "--no-repair", str(fixture)], CLIContext("httk", Path.cwd())) == 1
    assert "can be dropped by loading with repair=True" in capsys.readouterr().err


def test_info_falls_back_for_poscar_reader(tmp_path: Path, capsys) -> None:
    pytest.importorskip("spglib")
    path = tmp_path / "POSCAR"
    path.write_text(
        "NaCl\n1.0\n5 0 0\n0 5 0\n0 0 5\nNa Cl\n1 1\nDirect\n0 0 0\n0.5 0.5 0.5\n",
        encoding="utf-8",
    )

    assert command(["info", str(path)], CLIContext("httk", tmp_path)) == 0
    out = capsys.readouterr().out
    assert "input: UnitcellStructure" in out
    assert "recognized space group: IT 221" in out


def test_info_reads_mcif_through_structural_asu_view(capsys) -> None:
    pytest.importorskip("spglib")
    fixture = Path(__file__).parent / "fixtures" / "magnetic_centered.mcif"

    assert _run(["info", str(fixture)]) == 0
    out = capsys.readouterr().out
    assert "input: SymopsStructure" in out
    assert "recognized space group: IT 229" in out
    assert "sites: 2 (Fe 2)" in out


def test_info_combines_mcif_disorder_before_spatial_expansion(tmp_path: Path, capsys) -> None:
    pytest.importorskip("spglib")
    path = tmp_path / "disorder.mcif"
    path.write_text(
        """data_disorder
_cell_length_a 5
_cell_length_b 5
_cell_length_c 5
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
loop_
_space_group_symop_magn_operation.xyz
'x,y,z,+1'
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
_atom_site_occupancy
Fe1 Fe 0 0 0 0.75
Mn1 Mn 0 0 0 0.25
loop_
_atom_site_moment.label
_atom_site_moment.crystalaxis_x
_atom_site_moment.crystalaxis_y
_atom_site_moment.crystalaxis_z
Fe1 1 0 0
""",
        encoding="utf-8",
    )

    assert _run(["info", "--recognize", str(path)]) == 0
    out = capsys.readouterr().out
    assert "recognized space group: IT 221" in out
    assert "sites: 1 (Fe1/Mn1 1)" in out


def test_info_uses_structure_tolerance_after_mcif_spatial_projection() -> None:
    pytest.importorskip("spglib")
    structure = SymopsStructure(
        Cell(((10, 0, 0), (0, 11, 0), (0, 0, 12)), precision=Fraction(1, 1000)),
        Sites(
            ((Fraction(1, 10), Fraction(1, 5), Fraction(3, 10)), (Fraction(89, 100), Fraction(4, 5), Fraction(7, 10))),
            Fraction(1, 100),
        ),
        (Species("Fe", ("Fe",), (1,)),),
        ("Fe", "Fe"),
        ("x,y,z,+1",),
    )

    recognized = _asu_for_info(structure, tolerance=None)

    assert recognized.spacegroup.it_number == 2


def test_info_prints_floats_by_default_and_rationals_with_exact(tmp_path: Path, capsys) -> None:
    path = tmp_path / "fractional.cif"
    path.write_text(
        """data_fractional
_cell_length_a 5
_cell_length_b 5
_cell_length_c 5
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
_space_group_IT_number 1
loop_
_space_group_symop_operation_xyz
'x,y,z'
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
Si1 Si 1/3 0 0
""",
        encoding="utf-8",
    )

    assert _run(["info", str(path)]) == 0
    assert "free params: 0.333333, 0, 0" in capsys.readouterr().out
    assert _run(["info", "--exact", str(path)]) == 0
    assert "free params: 1/3, 0, 0" in capsys.readouterr().out


def test_info_does_not_retry_internal_repair_type_error(monkeypatch, capsys) -> None:
    from httk.atomistic import cli

    calls: list[tuple[str, dict[str, object]]] = []

    def failing_load(filename: str, **options: object) -> object:
        calls.append((filename, options))
        raise TypeError("boom repair failure")

    monkeypatch.setattr(cli, "load", failing_load)

    assert command(["info", "broken.cif"], CLIContext("httk", Path.cwd())) == 1
    assert calls == [("broken.cif", {"repair": True})]
    assert "boom repair failure" in capsys.readouterr().err


def test_info_recognize(poscar: Path, capsys) -> None:
    pytest.importorskip("spglib")
    assert _run(["info", "--recognize", str(poscar)]) == 0
    out = capsys.readouterr().out
    assert "recognized" in out
    assert "IT 225" in out


def test_canonicalize_default(cif: Path, capsys) -> None:
    pytest.importorskip("spglib")
    assert _run(["canonicalize", str(cif)]) == 0
    out = capsys.readouterr().out
    assert "canonical form (symmetry=detect)" in out
    assert "IT 225" in out


def test_normalize_chirality_flag_threads_to_both_branches(cif: Path, monkeypatch, capsys) -> None:
    pytest.importorskip("spglib")  # the default (non-exact) branch recognizes with spglib
    from httk.atomistic import cli

    calls: dict[str, bool] = {}
    real_canonicalize = cli.canonicalize

    def spy_canonicalize(*args, preserve_chirality=True, **kwargs):
        calls["exact" if kwargs.get("symmetry") == "declared" else "default"] = preserve_chirality
        return real_canonicalize(*args, preserve_chirality=preserve_chirality, **kwargs)

    monkeypatch.setattr(cli, "canonicalize", spy_canonicalize)

    # --normalize-chirality asks for the lower member -> preserve_chirality=False in both branches.
    # declared -> canonicalize(symmetry="declared")
    assert _run(["canonicalize", "--symmetry", "declared", "--normalize-chirality", str(cif)]) == 0
    assert calls["exact"] is False
    assert _run(["canonicalize", "--normalize-chirality", str(cif)]) == 0  # default -> canonical_asu
    assert calls["default"] is False
    # Flag absent -> default preserves the recognized group.
    assert _run(["canonicalize", "--symmetry", "declared", str(cif)]) == 0
    assert calls["exact"] is True


def test_canonicalize_exact_roundtrip(cif: Path, tmp_path: Path, capsys) -> None:
    out_path = tmp_path / "canon.cif"
    assert _run(["canonicalize", "--symmetry", "declared", "-o", str(out_path), str(cif)]) == 0
    assert f"saved: {out_path}" in capsys.readouterr().out
    reloaded = load(str(out_path))
    assert isinstance(reloaded, ASUStructure)
    expected = canonicalize(_rocksalt(), symmetry="declared")
    assert _key(canonicalize(reloaded, symmetry="declared")) == _key(expected)


def test_canonicalize_batch_out_dir(tmp_path: Path, capsys) -> None:
    first = tmp_path / "first.cif"
    second = tmp_path / "second.cif"
    save(_rocksalt(), str(first))
    save(_rocksalt(), str(second))
    out_dir = tmp_path / "canonical"

    assert _run(["canonicalize", "--symmetry", "declared", "--out-dir", str(out_dir), str(first), str(second)]) == 0
    assert (out_dir / first.name).is_file()
    assert (out_dir / second.name).is_file()
    assert capsys.readouterr().out.count("saved:") == 2


def test_single_output_rejects_multiple_inputs(cif: Path, tmp_path: Path, capsys) -> None:
    assert _run(["canonicalize", "-o", str(tmp_path / "one.cif"), str(cif), str(cif)]) == 2
    assert "requires exactly one FILE" in capsys.readouterr().err


def test_represent(cif: Path, capsys) -> None:
    assert _run(["represent", "--target", "166", str(cif)]) == 0
    out = capsys.readouterr().out
    assert "re-represented in IT 166" in out
    assert "IT 166" in out


def test_represent_save_poscar(cif: Path, tmp_path: Path, capsys) -> None:
    # A trigonal rerepresentation has an irrational cell that CIF cannot write exactly, but POSCAR
    # (float cell) saves it, proving the -o wiring for represent.
    out_path = tmp_path / "trigonal.POSCAR"
    assert _run(["represent", "--target", "166", "-o", str(out_path), str(cif)]) == 0
    assert f"saved: {out_path}" in capsys.readouterr().out
    assert out_path.is_file()


def test_represent_all_count_and_letters(cif: Path, capsys) -> None:
    assert _run(["represent", "--all", "--target", "166", str(cif)]) == 0
    out = capsys.readouterr().out
    assert "representations in IT 166: 2" in out
    # Both letter assignments of the deterministic pair are present.
    assert "a  Na" in out
    assert "b  Na" in out


def test_represent_all_rejects_output(cif: Path, tmp_path: Path, capsys) -> None:
    out_path = tmp_path / "all.POSCAR"
    assert _run(["represent", "--all", "--target", "166", "-o", str(out_path), str(cif)]) == 2
    assert _run(["represent", "--all", "--target", "166", "--out-dir", str(tmp_path / "all"), str(cif)]) == 2
    assert "not allowed with argument" in capsys.readouterr().err
    assert not out_path.exists()


def test_unrelated_target_errors(cif: Path, capsys) -> None:
    assert _run(["represent", "--all", "--target", "191", str(cif)]) == 1
    assert "unrelated" in capsys.readouterr().err


def test_exact_on_unitcell_errors(poscar: Path, capsys) -> None:
    assert _run(["canonicalize", "--symmetry", "declared", str(poscar)]) == 1
    assert "requires an input with declared symmetry" in capsys.readouterr().err


def test_no_subcommand_prints_help(capsys) -> None:
    assert _run([]) == 0
    assert "Inspect and canonicalize" in capsys.readouterr().out


@pytest.mark.parametrize("verb", ["info", "canonicalize", "supergroups", "represent"])
def test_every_argument_has_a_help_string(verb: str) -> None:
    parser = build_parser("httk symmetry")
    subparsers = next(action for action in parser._actions if isinstance(action, argparse._SubParsersAction))
    for action in subparsers.choices[verb]._actions:
        assert action.help, f"{verb} {action.dest} has no help string"


def test_end_to_end_registration_smoke(cif: Path) -> None:
    # Prove the registry discovers and dispatches the command through the real `httk` console script.
    httk = Path(sys.executable).with_name("httk")
    if not httk.is_file():
        pytest.skip("httk console script is not installed in this environment")
    result = subprocess.run(
        [str(httk), "symmetry", "info", str(cif)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "declared space group: IT 225" in result.stdout


def test_module_reports_repair_warning_to_stderr() -> None:
    fixture = Path(__file__).parent / "fixtures" / "malformed_auxiliary_loop.cif"
    argv = [sys.executable, "-m", "httk.atomistic.cli", "info", str(fixture)]
    result = subprocess.run(
        argv,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "dropped malformed auxiliary loop" in result.stderr
    assert "input: ASUStructure" in result.stdout

    merged = subprocess.run(
        argv,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=False,
    )
    assert merged.returncode == 0, merged.stdout
    assert merged.stdout.index("dropped malformed auxiliary loop") < merged.stdout.index("input: ASUStructure")


def test_declared_option_threads_timeout(cif: Path, monkeypatch, capsys) -> None:
    from httk.atomistic import cli

    calls = []
    original = cli.canonicalize

    def wrapped(*args, **kwargs):
        calls.append(kwargs)
        return original(*args, **kwargs)

    monkeypatch.setattr(cli, "canonicalize", wrapped)
    assert _run(["canonicalize", "--symmetry", "declared", "--timeout", "none", str(cif)]) == 0
    assert calls[0]["symmetry"] == "declared"
    assert calls[0]["timeout"] is None


def test_canonicalize_rejects_removed_exact_alias(cif: Path, capsys) -> None:
    assert _run(["canonicalize", "--exact", str(cif)]) == 2
    assert "unrecognized arguments: --exact" in capsys.readouterr().err


def test_incomplete_search_never_saves_canonical_output(cif: Path, tmp_path: Path, monkeypatch, capsys) -> None:
    from httk.atomistic import SupergroupSearchResult, cli
    from httk.atomistic.symmetry.lift import LiftResult

    source = _rocksalt()
    candidate = LiftResult(source, source.spacegroup, (), FracVector((0, 0, 0)), Fraction(0))
    monkeypatch.setattr(
        cli,
        "search_supergroups",
        lambda *args, **kwargs: SupergroupSearchResult((candidate,), False, ("deadline_exceeded",), 1),
    )
    target = tmp_path / "partial.cif"
    assert _run(["supergroups", "-o", str(target), str(cif)]) == 1
    assert not target.exists()
    captured = capsys.readouterr()
    assert "search complete: False" in captured.out
    assert "deadline_exceeded" in captured.out
    assert "cannot save" in captured.err
    assert _run(["supergroups", str(cif)]) == 1


def test_canonicalize_deadline_is_reported_without_traceback(cif: Path, capsys) -> None:
    assert _run(["canonicalize", "--symmetry", "declared", "--timeout", "0.000000000001", str(cif)]) == 1
    captured = capsys.readouterr()
    assert "deadline exceeded" in captured.err
    assert "Traceback" not in captured.err
