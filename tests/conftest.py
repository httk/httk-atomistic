"""Session-wide setup shared by this repository's tests.

``tests/module/test_examples.py`` runs each example script in a *subprocess* whose
working directory is a fresh temporary one, so an example that writes files
cannot pollute the checkout. That interacts badly with one thing: Python
resolves a **relative** ``PYTHONPATH`` entry against each process's own working
directory, not against the directory pytest was started in.

It matters whenever a repository is tested straight from a source checkout
rather than from an install — the sibling httk repositories are developed that
way, with invocations such as ``PYTHONPATH=src:../httk-store/src pytest``. Left
alone, those relative entries would resolve against the temporary directory in
the child process and point at nothing, so every example would fail to import
its own package: a false failure that says nothing about the example.

Absolutizing the inherited entries once, up front, makes them mean what the
caller meant — in this process and in every subprocess it spawns. It is a no-op
when ``PYTHONPATH`` is unset (the installed case, including CI) or when its
entries are already absolute.
"""

import logging
import os
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

#: The ``tests/`` directory and the repository root, for tests that read repository files.
TESTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TESTS_DIR.parent

_PYTHONPATH = os.environ.get("PYTHONPATH")
if _PYTHONPATH:
    os.environ["PYTHONPATH"] = os.pathsep.join(
        os.path.abspath(entry) if entry else entry for entry in _PYTHONPATH.split(os.pathsep)
    )


# The integration tests store into DuckDB in every xdist worker. DuckDB's default memory_limit is
# ~80% of system RAM per instance, and on DuckDB 2 each instance starts a thread per CPU plus four
# async threads per CPU: across workers that multiplies into thousands of threads against task
# limits. Cap both as httk-store's own tests do, dividing a fixed memory budget across the workers;
# an exported value always wins.
_WORKERS = int(os.environ.get("PYTEST_XDIST_WORKER_COUNT", "1"))
os.environ.setdefault("HTTK_DUCKDB_MEMORY_LIMIT", f"{max(512, min(4096, 4096 // max(1, _WORKERS)))}MB")
os.environ.setdefault("HTTK_DUCKDB_THREADS", "2")


def _small_duckdb_default_connection() -> None:
    # duckdb_engine reads DuckDB's reserved keywords through the process-wide default connection,
    # which takes no config: on DuckDB 2 that is about 140 threads in every test process whatever
    # HTTK_DUCKDB_THREADS says. Give each process a small default connection before any engine exists.
    try:
        import duckdb
    except ImportError:
        return
    install = getattr(duckdb, "set_default_connection", None)  # DuckDB 1.1 and later
    if install is None:
        return
    config: dict[str, object] = {"threads": 1}
    if int(duckdb.__version__.split(".")[0]) >= 2:
        config["async_threads"] = 1
    install(duckdb.connect(config=config))


_small_duckdb_default_connection()


@pytest.fixture(autouse=True)
def _restore_httk_logger_level() -> Iterator[None]:
    """Restore the ``httk`` logger's level after every test, as httk-workflow's tests do.

    ``httk.core.report.collect_reports`` lowers that level on entry and deliberately never raises it
    again; after a ``collect_reports(level="debug")`` test, later tests in the same xdist worker would
    see httk's DEBUG records in ``caplog``, depending on the order the worker ran them in."""

    package = logging.getLogger("httk")
    level = package.level
    yield
    package.setLevel(level)


_EXAMPLE_DATA = os.environ.get("HTTK_TEST_EXAMPLE_DATA")
# Opt-in checkout of electronic-structure-example-data (unlicensed, never vendored); None when unset or missing.
EXAMPLE_DATA: Path | None = Path(_EXAMPLE_DATA) if _EXAMPLE_DATA and Path(_EXAMPLE_DATA).is_dir() else None
EXAMPLE_DATA_SKIP_REASON = "HTTK_TEST_EXAMPLE_DATA is unset or not a directory"


def time_limit(seconds: float, ceiling: float | None = None) -> float:
    """Return the wall-clock limit for work expected to take well under *seconds*.

    Local runs keep the limit as written, so a slowdown shows first where it is cheapest to
    investigate. Remote CI (``CI`` set, as GitHub Actions does) shares a few CPUs between many
    test workers, so it multiplies the limit by 10; ``HTTK_TEST_TIME_SCALE`` overrides the factor.
    *ceiling* caps the scaled limit below the slow path the test rules out when that path is a
    fixed time, such as a timeout in the code, so a scaled limit never accepts it.
    """
    raw = os.environ.get("HTTK_TEST_TIME_SCALE", "").strip()
    if raw:
        scale = float(raw)
        if not 0 < scale < float("inf"):
            raise ValueError(f"HTTK_TEST_TIME_SCALE must be a positive number, not {raw!r}")
    else:
        scale = 1.0 if os.environ.get("CI", "").strip().lower() in ("", "0", "false") else 10.0
    scaled = seconds * scale
    return scaled if ceiling is None else min(scaled, ceiling)


PROFILES = ("normal", "extended", "full")


@dataclass(frozen=True)
class Profile:
    """The active test profile, from ``HTTK_TEST_PROFILE`` (``normal`` when unset)."""

    name: str

    def scale[T](self, *, normal: T, extended: T | None = None, full: T | None = None) -> T:
        """Return the value for the active profile; a missing deeper value repeats the shallower one."""
        values = [normal, normal if extended is None else extended]
        values.append(values[-1] if full is None else full)
        return values[PROFILES.index(self.name)]


def _profile_name() -> str:
    name = os.environ.get("HTTK_TEST_PROFILE", "").strip() or "normal"
    if name not in PROFILES:
        raise pytest.UsageError(f"HTTK_TEST_PROFILE must be one of {', '.join(PROFILES)}, not {name!r}")
    return name


_PARAMETER_SET = type(pytest.param(None))

#: The active profile, importable at collection time for loop depths (``PROFILE.scale(...)``).
PROFILE = Profile(_profile_name())


def profiled(normal: Iterable[Any] = (), extended: Iterable[Any] = (), full: Iterable[Any] = ()) -> list[Any]:
    """Return parametrize values: *normal* plain, *extended* marked ``extended``, *full* marked ``full``.

    The markers select the values (the bare run deselects both, ``make test-extended`` deselects
    ``full``); a value may be an existing ``pytest.param``, whose marks are kept.
    """

    def marked(value: Any, mark: pytest.MarkDecorator) -> Any:
        if isinstance(value, _PARAMETER_SET):
            return pytest.param(*value.values, marks=(*value.marks, mark), id=value.id)
        return pytest.param(value, marks=mark)

    return [*normal, *(marked(v, pytest.mark.extended) for v in extended), *(marked(v, pytest.mark.full) for v in full)]
