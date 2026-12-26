# Contributing

Thank you for helping. Bug reports with a small example are already a great help.

## Setup

Python 3.11 or newer.

```bash
python -m venv .venv
.venv/bin/pip install -e ".[dev]"        # Windows: .venv\Scripts\pip
```

Activate the environment before you run the checks.

## Checks

```bash
ruff check .
ruff format --check .
mypy
pytest -q --ignore=tests/trust
pytest -q tests/trust            # simulations; slower
python scripts/codemap.py        # regenerates the code map; CI checks that it is current
```

`mypy` checks `src/judgeleague` with every function body, but does not require annotations (it is
not mypy's strict mode). Where the checker cannot follow the code, use `cast` or `assert` with a reason,
not a blanket ignore.

Tests must not call a live API. Use a fake provider, as `tests/conftest.py` does.

## Code

- All code, comments and messages are in English.
- Keep it small and plain. Every module starts with a one-line docstring.
- Data models live in `core/types.py` and `core/report_types.py`.
- A change to the public API needs a CHANGELOG line. Do not break names silently.
- Do not import other evaluation libraries.

## Adding a metric

1. Add a class to a module in `src/judgeleague/metrics/`, mark it `@register("kind")`, and
   implement `_evaluate()` (a judge metric derives from `JudgeMetric` and implements `_grade()`).
2. A judge metric sets `prompt_file` and keeps its prompt in `metrics/prompts/en/<name>.yaml`
   and `prompts/tr/<name>.yaml`.
3. Export it from `metrics/__init__.py` and `judgeleague/__init__.py`.
4. **A metric needs tests.** Unit tests in `tests/metrics/`, and at least one test that damages
   a good answer on purpose (a made-up fact, a missing part, an instruction to the judge) and
   checks that the score drops.
5. Add it to the table in `docs/configuration.md` and to the CHANGELOG.

For a metric of your own that does not belong in the library, `@metric` is enough; see
[docs/configuration.md](docs/configuration.md#custom-metrics).

## Turkish labels

The Turkish judge prompts have not been checked against human judgement yet. Labelled examples
are very welcome: a question, an answer, and your pass/fail decision, written by hand. Share
only data that you are allowed to publish under Apache-2.0, with no personal data.

## Releasing (maintainers)

The version is `__version__` in `src/judgeleague/__init__.py`; the build reads it from there.

1. Set `__version__`, for example to `0.1.0`.
2. In `CHANGELOG.md`, rename "Unreleased" to the version and date, and add a new "Unreleased".
3. Commit, then tag `v0.1.0` and push the tag. `.github/workflows/release.yml` checks that tag
   and version match and publishes to PyPI. Its comments list the one-time setup.
4. In the README, remove the "not on PyPI yet" note.

By contributing you agree that your work is licensed under Apache-2.0.
