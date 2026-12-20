# Contributing

Test first. Every change starts with a failing test that states the behaviour,
then the smallest code that makes it pass, with the full suite green.

- Expected values in unit tests are literals, never computed by the code under test.
- Every `.py` file carries the MPL-2.0 Exhibit A notice.
- Run `ruff check .` and `pytest -m "not siril"` before opening a pull request.
