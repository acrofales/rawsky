# rawsky

Raw-to-final astrophotography processing for a mirrorless camera on a small
tracker: calibration, stacking, star colour from catalogues, and honest
stretching. The theme is that every pixel in a final comes from the frames;
nothing is painted in.

Status: pre-alpha (`0.0.1.dev0`).

## Install

```
python -m venv .venv
.venv/Scripts/pip install -e ".[dev]"   # Linux/macOS: .venv/bin/pip
pytest -m "not siril"
```

## Siril

Stacking steps call the Siril command-line program. Point `RAWSKY_SIRIL` at
the `siril-cli` executable. Tests that need it are marked `siril` and are
skipped in CI.

## Generative AI disclosure

Most of this code was written with Claude (Anthropic). The author reviewed it
and validated it against the author's earlier results.

## Licence

MPL-2.0, see `LICENSE`.
