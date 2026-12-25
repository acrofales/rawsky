# rawsky

Measured corrections for deep-sky stacks from a camera on a small tracker.
[Siril](https://siril.org) calibrates, registers and stacks; rawsky measures
what is in the frames and prepares what Siril consumes. Nothing is painted in.

- `rawsky.streaks`: find the faint streaks of geostationary satellites in a
  tracked sub, save them, mask them. They all run east-west with one length, and
  that is what lets it find streaks below the sub's noise. For trails crossing
  the frame at any angle, use `acstools.findsat_mrt`; the two are complementary.
- `rawsky.pattern`: measure the sensor pattern that drifts through a stack
  (walking noise) and put it into the master dark.
- `rawsky.hdr`: merge stacks of different exposures, for bright cores and bright stars; checked on nebula, galaxy and star fields.
- `rawsky.debayer`: bilinear debayering that keeps star colours in data without
  white balance; Siril's methods shift star colours (3-13 % too red), and
  white-balancing before them still pulls coloured stars 4-19 % towards white.
- `rawsky.agreement`: which colour is real? Compare two independent stacks
  (two nights, or odd and even subs) per scale and brightness, and rebuild the
  colour keeping only the share both agree on; test small features (H II
  regions) at catalogue positions.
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
from astropy.wcs import WCS

from rawsky import siril, streaks

sub, header = siril.read_fits("r_pp_light_00001.fit")  # top-down, RGB
ref, ref_header = siril.read_fits("stack.fit")
wcs = WCS(ref_header, naxis=2)  # plate-solved stack
bright = ref[..., 1] > 0.1  # stars and nebula: ignored by the finder

# ew_deg: direction of east-west in the frame, from the stack's WCS;
# length_px: how far a geostationary satellite moves during one sub
lines = streaks.find(
    streaks.residual(sub[..., 1], ref[..., 1], bright),
    ew_deg=streaks.ew_angle(wcs, ref.shape[:2]),
    length_px=streaks.geo_length_px(exposure_s=20, pixel_scale_arcsec=1.9, dec_deg=-5.4),
)  # tilt_deg, z, width_px, ... : see help(streaks.find)
masked = streaks.apply_zero(sub, lines)  # exact zeros are "no data" for Siril
siril.write_fits("m_00001.fit", masked, header, expect_zeros=True)
```

## Siril

`rawsky.siril.run` calls the Siril command-line program. Point `RAWSKY_SIRIL` at
the `siril-cli` executable. Tests that need it are marked `siril` and are
skipped in CI.

## Generative AI disclosure

Most of this code was written with Claude (Anthropic), under the author's
direction. The author reviewed it, and the ported methods are tested against
the results of the author's earlier scripts.

## Licence

MPL-2.0, see `LICENSE`.
