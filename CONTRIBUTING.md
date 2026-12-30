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

Steps 1 and 2 need the `dev` extra installed (`pip install -e ".[dev]"`, which brings `bump-my-version`).

1. On a branch from an up-to-date `main`: `bump-my-version bump minor` (or `patch`, `major`). It sets the version in
   `pyproject.toml`, `src/rawsky/__init__.py` and `CITATION.cff` and commits "release X.Y.Z". Push the branch and open a pull request named
   "release X.Y.Z"; merge it when CI passes.
2. Tag the merged commit on `main` (or use GitHub's *Draft a new release*, which makes the tag and holds the release
   notes):

   ```
   git switch main
   git pull
   git tag vX.Y.Z
   git push origin vX.Y.Z
   ```

   Tagging after the merge puts the tag on the commit that ships. The tag starts `.github/workflows/release.yml`,
   which builds the sdist and wheel, checks that the tag matches the version and is on `main`, and then waits: open
   the run under Actions and approve the `pypi` deployment, and it publishes to PyPI through trusted publishing (no
   token is stored).

   Release tags cannot be moved or deleted (a ruleset protects `v*`), and PyPI never takes the same version twice:
   a release that fails or ships a mistake is fixed by the next patch version, never by moving its tag. Before
   tagging, `python -m build` and `twine check --strict dist/*` locally catch most metadata problems.
3. Publish the docs from a clean checkout of the tag, in a fresh environment with rawsky installed from that
   checkout (not editable: an editable install elsewhere would document that clone's working tree instead), with
   Siril so every example has its figures (`RAWSKY_SIRIL` set, as in the quickstart; about 15 minutes and 5 GB of
   temporary files). From the clone, one command per line (any shell; on Linux/macOS read `bin` for `Scripts`):

   ```
   git fetch
   git worktree add --detach ../rawsky-docs vX.Y.Z
   cd ../rawsky-docs
   python -m venv .venv-docs
   .venv-docs/Scripts/pip install ".[docs]"
   .venv-docs/Scripts/sphinx-build -W --keep-going -b html -d docs/_build/doctrees docs docs/_build/html
   .venv-docs/Scripts/ghp-import -n -p -f docs/_build/html
   cd ../rawsky
   git worktree remove --force ../rawsky-docs
   ```

   (`../rawsky` is the clone; use its folder name.)

   `ghp-import` replaces the `gh-pages` branch with the build, which GitHub Pages serves (Settings, Pages: deploy
   from the branch `gh-pages`, folder `/ (root)`). A clean checkout matters: sphinx-gallery reuses an example's old
   figures when its source has not changed.

The first release (0.1.0) runs in another order: merge the release PR, publish the docs from `origin/main` (step 3
with `origin/main` for `vX.Y.Z`), then tag that same commit, `git tag v0.1.0 <commit the docs were built from>`, and
push the tag (step 2). The version is already set, so step 1 is skipped.

PyPI publishes through a trusted publisher, set on PyPI under project `rawsky`, Publishing: owner `andrew-koster`,
repository `rawsky`, workflow `release.yml`, environment `pypi`. (0.1.0 went out through a *pending* publisher, made
before the first upload, under the account's old name `acrofales`.) PyPI matches the owner's name as well as its ID,
so renaming the GitHub account, or the repository, breaks publishing with `invalid-publisher` until the publisher on
PyPI is changed to the new name. The repository needs that environment (Settings,
Environments, `pypi`: deployments only from tags `v*`, the maintainer as required reviewer). And the docs are built
first so the Documentation link on PyPI works from the start.

The data release (`data-v1`) is separate from code releases: `rawsky.datasets` names it, and a new one is needed only
when a dataset changes.
