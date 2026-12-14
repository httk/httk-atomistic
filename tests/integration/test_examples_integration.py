"""Examples from ``examples/`` that need a sibling distribution (see ``test_examples.py``)."""

from pathlib import Path

import httk.serve.optimade  # noqa: F401  (serve_structures_as_optimade.py; a missing sibling fails collection)
import pytest
from test_examples import _example_id, _example_params, _run_example


@pytest.mark.parametrize("example", _example_params(integration=True), ids=_example_id)
def test_example_runs_cleanly(example: Path, tmp_path: Path) -> None:
    _run_example(example, tmp_path)
