PYTHON ?= python3
DIST_DIR ?= dist

# Base URL of the published httk documentation site, used for cross-linking docs
# between httk repositories (read by docs/conf.py via HTTK_DOCS_BASE_URL).
DOCS_BASE_URL ?= https://docs.httk.org

.PHONY: docs docs-live docs-clean docs-inventories docs-lock docs-lock-check optimade-defs clean dist-clean dist dist-check release-check release-prepare format format-check typecheck typecheck_pyright lint test test_fastfail test-extended test-extended-fastfail test-full test-integration test-all ci-all benchmarks audit

docs: docs-clean
	HTTK_DOCS_BASE_URL=$(DOCS_BASE_URL) $(PYTHON) -m sphinx -E -a -b html -W --keep-going docs docs/_build/html

docs-live:
	HTTK_DOCS_BASE_URL=$(DOCS_BASE_URL) sphinx-autobuild docs docs/_build/html

docs-clean:
	rm -rf docs/_build docs/reference/autoapi docs/examples

# Refresh the committed intersphinx inventories (the one docs task that uses the
# network); docs builds themselves resolve against these vendored files offline.
docs-inventories:
	curl -fsSL https://docs.python.org/3/objects.inv -o docs/_inventories/python.inv
	# Requires a current docs/requirements.lock; dependency release docs must be published.
	$(PYTHON) -m httk.core.docs lock-check
	$(PYTHON) -m httk.core.docs refresh-inventories --base-url $(DOCS_BASE_URL) --channel release .

# Regenerate the portable documentation lock (network target).
docs-lock:
	$(PYTHON) -m httk.core.docs lock .

# Verify the lock in a clean environment and run the strict documentation build
# (network target; the lock installation and build are intentionally transparent).
docs-lock-check: docs-clean
	@set -eu; \
	check_dir=$$(mktemp -d "$${TMPDIR:-/tmp}/httk-atomistic-docs-lock-check.XXXXXX"); \
	trap 'rm -rf "$$check_dir"' EXIT; \
	env -u PYTHONPATH -u PYTHONHOME $(PYTHON) -m venv "$$check_dir/venv"; \
	env -u PYTHONPATH -u PYTHONHOME "$$check_dir/venv/bin/python" -m pip install -r docs/requirements.lock; \
	env -u PYTHONPATH -u PYTHONHOME "$$check_dir/venv/bin/python" -m pip check; \
	env -u PYTHONPATH -u PYTHONHOME "$$check_dir/venv/bin/python" -m pip install . --no-deps --no-build-isolation; \
	env -u HTTK_DOCS_VERSION -u PYTHONPATH -u PYTHONHOME HTTK_DOCS_BASE_URL="$(DOCS_BASE_URL)" \
		"$$check_dir/venv/bin/python" -m sphinx -E -a -b html -W --keep-going docs "$$check_dir/html"

# Refresh the vendored OPTIMADE standard structures entry-type definition (the one
# source task that uses the network); the checked-in copy under
# src/httk/registry/schemas/atomistic/ is the authoritative supported version.
optimade-defs:
	curl -fsSL https://schemas.optimade.org/defs/v1.3/entrytypes/optimade/structures.json -o src/httk/registry/schemas/atomistic/structures.json
	curl -fsSL https://schemas.optimade.org/defs/v1.3/entrytypes/optimade/trajectories.json -o src/httk/registry/schemas/atomistic/trajectories.json
	curl -fsSL https://raw.githubusercontent.com/Materials-Consortia/schemas/master/LICENSE -o src/httk/registry/schemas/atomistic/LICENSE

# Refresh the vendored httk property definitions from the published schemas.httk.org
# v0.1 set (network target, like optimade-defs); the checked-in copies under
# src/httk/registry/schemas/atomistic/ are the authoritative supported versions.
HTTK_DEFS = \
	chemistry/species_charges \
	chemistry/species_labels \
	chemistry/species_spins \
	chemistry/structure_charge \
	core/fractional_coordinate_precision \
	core/length_precision \
	magnetism/site_moments \
	pointgroups/crystal_system \
	spacegroups/centring_type \
	spacegroups/hall_entry \
	spacegroups/is_reference_setting \
	spacegroups/setting_it_nc \
	symmetry/affine_transformation \
	trajectories/frame_stresses \
	trajectories/frame_temperatures \
	trajectories/frame_total_energies \
	trajectories/time_step
httk-defs:
	set -e; for def in $(HTTK_DEFS); do \
		curl -fsSL "https://schemas.httk.org/defs/v0.1/properties/$$def.json" \
			-o "src/httk/registry/schemas/atomistic/$$(basename "$$def").json"; \
	done

clean: docs-clean dist-clean
	find . -name "*.pyc" -print0 | xargs -0 rm -f
	find . -name "*~" -print0 | xargs -0 rm -f
	find . -name "__pycache__" -print0 | xargs -0 rm -rf

format:
	$(PYTHON) -m ruff check src examples tests tools --fix
	$(PYTHON) -m ruff format src examples tests tools

format-check: lint
	$(PYTHON) -m ruff format --check src examples tests tools

lint:
	$(PYTHON) tools/check_test_layout.py
	$(PYTHON) -m ruff check src examples tests tools
	pydoclint --quiet src

typecheck_pyright:
	$(PYTHON) -m pyright --pythonpath "$$($(PYTHON) -c 'import sys; print(sys.executable)')"

typecheck:
	$(PYTHON) -m mypy

test:
	$(PYTHON) -m pytest tests/module -m "not extended and not full and not timing"
	$(PYTHON) -m pytest tests/module -m "timing and not extended and not full" -n 0

test_fastfail:
	$(PYTHON) -m pytest tests/module -m "not extended and not full and not timing" -q -x
	$(PYTHON) -m pytest tests/module -m "timing and not extended and not full" -n 0 -q -x

test-extended:
	HTTK_TEST_PROFILE=extended $(PYTHON) -m pytest tests/module -q -m "not full and not timing"
	HTTK_TEST_PROFILE=extended $(PYTHON) -m pytest tests/module -q -m "timing and not full" -n 0

test-extended-fastfail:
	HTTK_TEST_PROFILE=extended $(PYTHON) -m pytest tests/module -q -m "not full and not timing" -x
	HTTK_TEST_PROFILE=extended $(PYTHON) -m pytest tests/module -q -m "timing and not full" -n 0 -x

# Every test at full depth, including the slow exhaustive checks marked full (oracle sweeps,
# large random batteries). Run only on explicit request: no other target or workflow runs it.
test-full:
	HTTK_TEST_PROFILE=full $(PYTHON) -m pytest tests/module -q -m "not timing"
	HTTK_TEST_PROFILE=full $(PYTHON) -m pytest tests/module -q -m timing -n 0

# Tests needing httk distributions beyond those pyproject.toml declares (see tests/README.md);
# run by ci-all, not by ci. Same commands as test-extended-fastfail, on tests/integration;
# pytest's exit status 5 (no test selected, e.g. no timing tests) counts as success.
test-integration:
	@if [ ! -d tests/integration ]; then echo "no integration tests"; exit 0; fi; \
	HTTK_TEST_PROFILE=extended $(PYTHON) -m pytest tests/integration -q -m "not full and not timing" -x || [ $$? -eq 5 ] || exit 1; \
	HTTK_TEST_PROFILE=extended $(PYTHON) -m pytest tests/integration -q -m "timing and not full" -n 0 -x || [ $$? -eq 5 ]

test-all: test-extended-fastfail test-integration

benchmarks:
	$(PYTHON) benchmarks/bench_lift_p1.py
	$(PYTHON) benchmarks/bench_vasp_trajectory_jsonl.py

check: format-check typecheck typecheck_pyright test

ci: format-check typecheck typecheck_pyright test_fastfail

ci-all: ci test-integration

dist-clean:
	rm -rf build $(DIST_DIR) src/httk_atomistic.egg-info

dist: dist-clean
	$(PYTHON) -m build --outdir $(DIST_DIR)

dist-check: dist
	$(PYTHON) -m twine check --strict $(DIST_DIR)/*

release-check: ci docs dist-check
	$(PYTHON) -m httk.core.docs lock-check
	@$(PYTHON) tools/check_release.py . --next-steps

release-prepare: export HTTK_RELEASE_VERSION := $(VERSION)
release-prepare:
	@$(PYTHON) tools/check_release.py . --prepare
