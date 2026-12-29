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

1. On a branch from an up-to-date `main`: `bump-my-version bump minor` (or `patch`, `major`). It sets the version in
   `pyproject.toml` and `CITATION.cff` and commits "release X.Y.Z". Push the branch and open a pull request named
   "release X.Y.Z"; merge it when CI passes.
2. Tag the merged commit on `main`: `git switch main && git pull && git tag vX.Y.Z && git push origin vX.Y.Z` (or
   GitHub's *Draft a new release*, which makes the tag and holds the release notes). Tagging after the merge puts
   the tag on the commit that ships. The tag starts `.github/workflows/release.yml`, which builds the sdist and
   wheel, checks that the tag matches the version, and publishes to PyPI through trusted publishing (no token is
   stored). For the first release, 0.1.0, the version is already set: skip step 1.
3. Publish the docs from a clean checkout of the tag, with Siril so every example has its figures
   (`RAWSKY_SIRIL` set; about 15 minutes and 5 GB of temporary files):

   ```
   git worktree add ../rawsky-docs vX.Y.Z && cd ../rawsky-docs
   sphinx-build -W --keep-going -b html -d docs/_build/doctrees docs docs/_build/html
   ghp-import -n -p -f docs/_build/html
   ```

   `ghp-import` replaces the `gh-pages` branch with the build, which GitHub Pages serves. A clean checkout matters:
   sphinx-gallery reuses an example's old figures when its source has not changed.

The data release (`data-v1`) is separate from code releases: `rawsky.datasets` names it, and a new one is needed only
when a dataset changes.
