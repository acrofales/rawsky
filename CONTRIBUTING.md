# Contributing

Test first. Every change starts with a failing test that states the behaviour,
then the smallest code that makes it pass, with the full suite green.

- Expected values in unit tests are literals, never computed by the code under test.
- Every `.py` file carries the MPL-2.0 Exhibit A notice.
- Run `ruff check .`, `coverage run -m pytest -m "not siril"` and `coverage report` before opening a pull request.
  The report fails below the 99 % line and branch coverage set in `.coveragerc`: new code comes with its tests.
  While working, `pytest -m "not slow and not siril"` skips the tests marked slow; CI runs them, and the coverage
  gate needs them. Mark a test `@pytest.mark.slow` when it takes 2 s or more (`--durations=0` shows it): on the
  author's machine the quick run then takes about 1.5 minutes, the full run about 4. Tests sharing an expensive
  fixture are marked together, or the fixture's cost moves to the one left unmarked.
- Docs build without warnings (after `pip install -e ".[docs]"`): `sphinx-build -W --keep-going -b html -d docs/_build/doctrees docs docs/_build/html`.
  Add `-D plot_gallery=0` to skip running the examples: with Siril found, they take about 15 minutes.

## Branches and releases

`main` is protected: every change reaches it through a pull request whose CI checks pass. Work happens on a branch
per change; there is no long-lived development branch, and `main` is always releasable.

Not every merge makes a release: a release gathers whatever has merged since the last one, when the maintainer
chooses. Versions follow [semantic versioning](https://semver.org): `patch` for fixes, `minor` for new features,
`major` for changes that break existing code (while the version is 0.x, a `minor` may break things too, and its
release notes say what).

Releases are made by the maintainer; see `RELEASING.md`.
