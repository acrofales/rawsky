# rawsky

Measured corrections for deep-sky stacks from a camera on a small tracker.
[Siril](https://siril.org) calibrates, registers and stacks; rawsky measures
what is in the frames and prepares what Siril consumes. Nothing is painted in.

- `rawsky.streaks`: find satellite streaks in a sub, save them, mask them.
- `rawsky.pattern`: measure the sensor pattern that drifts through a stack
  (walking noise) and put it into the master dark.
- `rawsky.hdr`: merge stacks of different exposures, for bright cores.
- `rawsky.debayer`: bilinear debayering that keeps star colours in data without
  white balance; Siril's own makes stars too red there.
- `rawsky.siril`: write and read FITS the way Siril expects, read its
  registration, run scripts and fail loudly when a flag is ignored.

Planned: transparency weights, star colour checked against Gaia. Stretching and
a stacker are out of scope.

Status: pre-alpha (`0.0.1.dev0`).

## Install

```
python -m venv .venv
.venv/Scripts/pip install -e ".[dev]"   # Linux/macOS: .venv/bin/pip
.venv/Scripts/python -m pytest -m "not siril"
```

## Example: mask the streaks of one sub

`residual` compares a registered sub with the stack; the lines come out in the
pixels of that frame.

```python
from rawsky import siril, streaks

sub, header = siril.read_fits("r_pp_light_00001.fit")  # top-down, RGB
ref, _ = siril.read_fits("stack.fit")
bright = ref[..., 1] > 0.1  # stars and nebula: ignored by the finder

# ew_deg: direction of east-west in the frame (streaks.ew_angle gives it from a WCS);
# length_px: how far a satellite moves during the exposure
lines = streaks.find(
    streaks.residual(sub[..., 1], ref[..., 1], bright), ew_deg=0, length_px=300
)
masked = streaks.apply_zero(sub, lines)  # exact zeros are "no data" for Siril
siril.write_fits("m_00001.fit", masked, header, expect_zeros=True)
```

## Siril

`rawsky.siril.run` calls the Siril command-line program. Point `RAWSKY_SIRIL` at
the `siril-cli` executable. Tests that need it are marked `siril` and are
skipped in CI.

## Generative AI disclosure

Most of this code was written and reviewed with Claude (Anthropic), under the
author's direction. The ported methods are tested against the results of the
author's earlier scripts.

## Licence

MPL-2.0, see `LICENSE`.
