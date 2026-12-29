Frame grades from the frozen per-night sorting scripts, used as references for `rawsky.grade`. Only the numbers,
each frame's exposure group and its verdict are kept; file names and times are not.

Columns as the scripts wrote them: `nstars` (stars detected), `sigma` (sky noise, ADU), `fwhm_all` and `elong_all`
(median 2D Gaussian FWHM, px, and elongation), `frac_elong` (share of stars elongated), `angle` (trail angle, deg),
`n_hfr` and `hfr` (stars used and their median half-flux radius, px), `verdict` and `why`.

| File | Night | Frames |
|---|---|---|
| `orion_2026-11-19.csv` | M42 from a suburban site, four exposure groups | 382 |
| `m33_2026-12-08.csv` | M33 from a dark site | 168 |
| `m33_2026-12-26.csv` | M33 under a bright moon, turbulent seeing | 79 |
| `night_2026-12-10.csv` | several targets, patchy cloud (the `cloud` and `thin cloud` cases) | 1184 |

The scripts' rules re-run on each file's own numbers give its verdicts exactly.
