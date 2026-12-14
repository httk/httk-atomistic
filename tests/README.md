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

- `make test`: the module tests (`make ci` runs them with the extended profile, as GitHub CI does).
- `make test-integration`: the integration tests; needs the sibling modules installed.
- `make ci-all`: `make ci`, then the integration tests.

`tools/check_test_layout.py` enforces the layout; `make lint` runs it.
