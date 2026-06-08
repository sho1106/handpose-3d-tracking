# Contributing

Thanks for your interest in handpose-3d-tracking! Contributions of all sizes are
welcome — bug reports, docs, tests, and features.

## Dev setup

```bash
pip install -e ".[dev]"
```

Python 3.10–3.12 is supported.

## Dev loop

Before opening a PR, make sure all three pass:

```bash
ruff check handpose3d tests     # lint
ruff format handpose3d tests    # format
mypy handpose3d                 # types (strict)
pytest -q                       # tests (camera-free)
```

The test suite is **camera-free**: tests use synthetic calibration and
landmark data (see `tests/`), so no webcam or model download is required to run
them. New code should keep this property — inject data through `ArrayCamera` or
the projection/mock helpers rather than requiring hardware.

## Pull requests

- Branch off `main`; keep PRs focused on a single change.
- Include tests for new behaviour and bug fixes.
- Run the full dev loop above (ruff + mypy + pytest) and make sure CI is green.
- Update `README.md` / the module map and `CHANGELOG.md` when you change public
  API or user-facing behaviour.
- Don't overstate results — if you add a benchmark number, say how it was
  measured.

## Adding a feature

1. Put new data types in `handpose3d/types.py`.
2. New processing step → new module under `handpose3d/`.
3. Export it from `handpose3d/__init__.py` if it's public API.
4. Add unit tests in `tests/` using synthetic data.
5. Update the README module map and `CHANGELOG.md`.

## Reporting bugs

Open an issue using the bug report template. Include OS, Python version,
camera setup (or "synthetic demo"), and the exact command + traceback.

By contributing you agree your work is licensed under the project's
[MIT License](LICENSE).
