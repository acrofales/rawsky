<img src="https://raw.githubusercontent.com/andrew-koster/rawsky/main/docs/_static/rawsky-hex.png" alt="rawsky logo" width="180" align="right">

# rawsky

Measured corrections for deep-sky stacks from a camera on a small tracker,
written by an amateur astrophotographer for amateur astrophotographers.
[Siril](https://siril.org) calibrates, registers and stacks; rawsky measures
what is in the frames and prepares what Siril consumes. The one thing painted in
is star colour, and each star's colour is measured on the image: Gaia only says
where the stars are and which ones are Sun-like.

Before a night, and per sub:

- `rawsky.subexp`: is the sky swamping read noise? Pick a sub length from two
  lights and two darks.
- `rawsky.streaks`: find the faint streaks of geostationary satellites in a
  tracked sub, save them, mask them. They all run east-west with one length, and
  that is what lets it find streaks below the sub's noise. For trails crossing
  the frame at any angle, use `acstools.findsat_mrt`; the two are complementary.
- `rawsky.pattern`: measure the sensor pattern that drifts through a stack
  (walking noise) and put it into the master dark.
- `rawsky.debayer`: bilinear debayering that keeps star colours in data without
  white balance; Siril's methods shift star colours (3-13 % too red), and
  white-balancing before them still pulls coloured stars 4-19 % towards white.
- `rawsky.transparency`: each sub's transparency from its stars, and the scale
  that puts hazy subs on one flux scale before Siril stacks them.
- `rawsky.grade`: keep or reject each sub against the night's best (star size,
  star count, trailing, lost light), from the raw files at the field or from
  Siril's calibrated FITS.

On the stacks:

- `rawsky.hdr`: merge stacks of different exposures, for bright cores and bright
  stars; checked on nebula, galaxy and star fields.
- `rawsky.stars`: bright stars. Place them from Gaia (`gaia`), measure each
  star's colour on the stack and paint it back (`colour.colour_stars`, with
  `sun_gains` to give the starless layer the same white), remove the optical
  rays round bright stars (`rays`), and score the colours against Gaia
  (`checks`).
- `rawsky.agreement`: which colour is real? Compare two independent stacks
  (two nights, or odd and even subs) per scale and brightness, and rebuild the
  colour keeping only the share both agree on; test small features (H II
  regions) at catalogue positions.
- `rawsky.siril`: write and read FITS the way Siril expects (top-down arrays),
  read its registration, place sky coordinates on a frame, run scripts and fail
  loudly when a flag is ignored.
- `rawsky.datasets`: download the example datasets (small real subsets) and
  check them against their sha256.

Stretching and a stacker are out of scope. Each module's docstring gives its
method, assumptions, failure cases and usage (`help(rawsky.streaks)`).

Status: pre-alpha.

## Install

```
pip install "rawsky[examples]"
```

`examples` adds what the datasets and the gallery need (pooch, matplotlib). To work on rawsky itself, from a clone:

```
python -m venv .venv
.venv/Scripts/pip install -e ".[dev]"   # Linux/macOS: .venv/bin/pip
.venv/Scripts/python -m pytest -m "not siril"
```

`pip install "rawsky[gaia]"` adds `astroquery`, which `rawsky.stars.gaia.stars`
needs to query the Gaia archive (not needed with a cache file).
`pip install "rawsky[raw]"` adds `rawpy`, which `rawsky.grade.read_raw_green`
needs to read camera raw files (grading Siril's FITS files does not).

## Example: mask the streaks of one sub

`residual` compares a sub with the stack warped back onto that sub's sensor
pixels, so the lines come out in sensor pixels: the frame `streaks.apply_zero`
masks before Siril registers, and the frame `pattern.ok_mask` takes.

```python
from rawsky import pattern, siril, streaks

# Siril: register db_pp_light_ -2pass, setref db_pp_light_ 7, seqapplyreg -framing=current, stack, plate-solve
sub, header = siril.read_fits("db_pp_light_00001.fit")  # calibrated, debayered, not registered: sensor px
ref, ref_header = siril.read_fits("stack.fit")  # the plate-solved stack, on the reference sub's grid
h = siril.read_registration("db_pp_light_.seq", rebase=True)[0]  # sensor px -> stack px
# (capture files stored top-down stay top-down in Siril: pass top_down_files=True, height=sub.shape[0])
back = pattern.stack_to_sensor(ref[..., 1], h, sub.shape[:2])  # 0 where the stack has no data
bright = back > 0.1  # stars and nebula: ignored by the finder (0-1 data, as Siril writes it)

# ew_deg: direction of east-west in the frame, from the stack's plate solution;
# length_px: how far a geostationary satellite moves during one sub
lines = streaks.find(
    streaks.residual(sub[..., 1], back, bright),
    ew_deg=streaks.ew_angle(ref_header, ref.shape[:2]),  # + the sub's rotation, if large
    length_px=streaks.geo_length_px(exposure_s=20, pixel_scale_arcsec=1.9, dec_deg=-5.4),
)  # tilt_deg, z, width_px, ... : see help(streaks.find)
streaks.write_sidecar("light_00001.streaks.txt", lines)
masked = streaks.apply_zero(sub, lines)  # exact zeros are "no data" for Siril
siril.write_fits("m_db_pp_light_00001.fit", masked, header, expect_zeros=True)
```

## Documentation

A quickstart, a gallery of worked examples on small real datasets, one guide per
problem, a glossary and the API reference: https://andrew-koster.github.io/rawsky/. To build them yourself, in a clone of
the repository:

```
.venv/Scripts/pip install -e ".[docs]"   # Linux/macOS: .venv/bin/pip
.venv/Scripts/sphinx-build -W --keep-going -b html -d docs/_build/doctrees docs docs/_build/html   # .venv/bin/sphinx-build
```

then open `docs/_build/html/index.html`. The examples that start from raw subs
run when Siril is found (below); `-D plot_gallery=0` builds without running any.

## Siril

`rawsky.siril.run` calls the Siril command-line program. Point `RAWSKY_SIRIL` at
the `siril-cli` executable. Tests that need it are marked `siril` and are
skipped in CI.

## Generative AI disclosure

Most of this code was written with Claude (Anthropic), under the author's
direction. The author reviewed it, and the ported methods are tested against
the results of the author's earlier scripts.

## Licence

Code: MPL-2.0, see `LICENSE`.

Example data (the `data-v1` release that `rawsky.datasets` downloads): the author's own images and masks are
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The Gaia catalogue caches and the VizieR H II region
table in `m33.zip` keep their sources' terms; cite them as each dataset's manifest notes say.

Logo (its M31 is the author's own stack): use it unmodified to refer to rawsky.
