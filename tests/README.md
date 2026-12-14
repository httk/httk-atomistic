# Tests

```
tests/
  conftest.py, _protonet_support.py, protonet_*.py, data/, fixtures/   shared support (TESTS_DIR, REPO_ROOT, time_limit, ...)
  module/        tests needing only the httk distributions this repository declares
  integration/   tests needing further httk-* distributions (and the store-fixture build script)
```

Tests may depend only on the httk distributions this repository declares, directly or
through its `dev`/`ci` extras; for *httk-atomistic* that is *httk-atomistic* and *httk-core*.
Tests needing more (*httk-store*, *httk-serve*, ...) go in `tests/integration/` and import those
distributions unconditionally, without `importorskip`. A module test file whose tests partly need
a sibling keeps its other tests; the rest live in `tests/integration/test_<name>_integration.py`.
New integration tests of combined modules go in the module they test.

- `make test`: the module tests, normal profile (`make ci` and GitHub CI run the same, after the format, lint and type checks).
- `make test-extended`: adds the tests marked `extended`, at `HTTK_TEST_PROFILE=extended` depth; run by `make test-all` and the scheduled `extended` workflow, not by `make ci`.
- `make test-full`: every test at full depth, including the slow exhaustive checks marked `full`; never run by automation.
- `make test-integration`: the integration tests; needs the sibling modules installed.
- `make ci-all`: `make ci`, then the integration tests.

`tools/check_test_layout.py` enforces the layout; `make lint` runs it.

Time budget, measured with `-n 4`: the normal profile takes at most 10 minutes, the extended
tests add at most 10 more, and no single normal test runs longer than 30 s or extended test
longer than 60 s. A slower check that is worth keeping goes in the full profile, as a deeper
setting of the same parametrized test where possible: `profiled(...)` and `PROFILE.scale(...)`
in `tests/conftest.py`.
