# rawsky: core package, example gallery and private recipes — design

Date: 2026-12-19. Status: approved 20 Dec 2026; milestone 1a built.

## Intent

Andrew's astrophotography code (now `rawsky/src/`, ~75 scripts, one git repo, private on GitHub)
grew image by image. A handful of its methods do things that Siril, PixInsight and the Python astronomy libraries
do not. The aim is to lift those methods into a clean public package, **rawsky**, that could become an astropy
affiliated package (reviewed through pyOpenSci), while the code that made his finished images keeps working.

The package has one theme: **get the real sky out of raw frames by measuring, not guessing.** Every step measures
something in the data (transparency, streaks, sensor pattern, halo colour, what is repeatable) and either corrects
it or proves it. Rendering taste (stretches, saturation, framing) is not in the package.

Andrew's standing rules that shape it (from his feedback over the past weeks):
- colour must come from our own data; a catalogue may check colour, never paint it (stars may be corrected to Gaia,
  since we recorded them);
- star colours must be catalogue-correct, not skewed by optics or sensor;
- real sky elements may be scaled or placed, never reshaped; no synthetic diffraction spikes;
- natural over boosted.

## Goals

1. A public package `rawsky` holding only the novel, measured methods, built on astropy and meeting the
   affiliated-package criteria (pyOpenSci review, OSI licence, docs, tests in CI, PyPI release, citation file,
   code of conduct, generative-AI disclosure).
2. Siril does calibration, registration and stacking; rawsky measures and feeds Siril. No stacker in the core.
3. A small public example gallery: a few images, each a full worked pipeline (Siril + rawsky + StarNet) on a small
   published subset of Andrew's subs.
4. A private recipes repo that reproduces every existing final exactly, with today's scripts frozen.
5. Every core function validated twice: against frozen inputs/outputs of the old code, and by rebuilding the finals
   through Siril + rawsky and comparing measurements.

## Non-goals

- Rendering: stretches, denoise, saturation, local contrast, StarNet blending, framing. These stay in recipes.
- Our own stacker, calibration, gradient removal (Siril / existing tools do them).
  (Debayering was on this list. Moved into the core on 20 Dec 2026: Siril's methods make stars too red in data without white balance.)
- Star-trail stacking, glow removal and gap fill (recipes; Andrew moved them out of the core).
- Byte-identical finals from the new code (impossible once Siril stacks; see Validation).
- Supporting cameras other than the G9/G80 in the first release beyond what falls out of working on calibrated
  FITS (the core takes calibrated linear data, so it is camera-agnostic by construction).

## Anti-goals (failure even if it works)

- Any core function that adds colour or structure the frames do not contain.
- The public repo or its history containing Andrew's email, home coordinates (a polar-align script holds home coordinates; stays private)
  or absolute local paths.
- A final that silently changes: the frozen recipes must keep rebuilding byte-for-byte.
- Duplicating astropy / photutils / astroquery functionality (affiliation review counts it against us).

## Constraints

- Python 3.13; its own virtual environment (today `python` is another project's venv).
- Siril 1.4.5 CLI (located via `RAWSKY_SIRIL`); StarNet2 only in examples/recipes.
- Disk: C: has ~25 GB free; full stacks are 244 MB per 32-bit RGB frame. Validation runs must stream/clean up.
- Siril interface rules, measured on 19 Dec 2026 (memory `siril-masked-pixels`):
  - masked pixels = exactly 0 (not NaN); never median-stack masked frames;
  - calibrate in 32-bit (`set32bits`; 16-bit clips ~4.5 % of 30 s sky to 0, which Siril then treats as missing);
  - Siril FITS rows are bottom-up (row y ↔ H-1-y vs rawpy); `.seq` registration matrices are image → reference in
    top-down pixels, as stored, no flip (corrected 20 Dec by measurement; the earlier F·H·F rule was wrong; colour sequences
    store them on `R1`; after `register` without `setref` the S-line reference may not be frame 1, so use `setref` or `-2pass`);
  - Siril CLI default normalisation is NONE: always pass `-norm=`; weights are refused with `-nonorm`;
  - recipe for our frames: scaled by 1/transparency, sky offset removed, streaks zeroed, stacked with
    `rej w 3 3 -norm=add -weight=noise` (or `-weight=nbstack` with STACKCNT = our weight): within 1 % of the
    optimal weighted mean on the Àger M31 subs; Siril's usual `-norm=addscale -weight=noise` was 12 % worse there;
  - master darks we write (uint16 ADU, float ADU or float 0-1, BAYERPAT=RGGB, bottom-up) calibrate identically.
  - Not yet tested: `-maximize`, drizzle, CFA-level registration, hundreds of frames, sky-limited (home) data.

## Approaches considered

**Where stacking lives**
- A. Core keeps our streamed sigma-clip stacker (streak masks, transparency weights built in). Rejected: duplicates
  Siril/ccdproc, the clearest affiliation objection, and Siril proved able to take our masks and weights.
- **B. Siril stacks; rawsky prepares what Siril consumes (chosen).** Masks as zeros, transparency as pre-scaling +
  weights, walking-noise fix as a master dark. Verified by the 19 Dec spikes above.

**Repositories**
- One repo with everything. Rejected: Andrew's per-image recipes, coordinates and paths would be public.
- **Public `rawsky` (core + gallery) + private recipes repo (chosen, Andrew 19 Dec).** Proposal: the existing private
  `acrofales/rawsky` becomes the recipes repo (renamed, e.g. `acrofales/astro-recipes`; history kept, nothing
  rewritten), and the public `rawsky` starts as a fresh repo so its history is clean.

**What happens to the finals**
- A. Freeze only. B. Port only (re-verify each final with a tolerance).
- **A + B (chosen, Andrew 19 Dec): freeze the current scripts so every final rebuilds byte-for-byte, and rebuild
  the finals in parallel through Siril + rawsky to validate all the new code.**

**How the new code is validated**
- **1 + 2 (chosen, Andrew 19 Dec):**
  1. function checks: each ported function must reproduce the old function's output on frozen inputs
     (floating-point tolerance), no Siril involved;
  2. Siril rebuilds: each final rebuilt through Siril + rawsky and compared by measured quantities, plus Andrew's
     side-by-side judgement.
- Rejected: Siril rebuilds alone (a difference could not be pinned on the port vs on Siril).

## The core package (public `rawsky`)

Layout: `pyproject.toml` at the repo root, package at `src/rawsky/`, plain module names (no playful names; those
may appear in docstrings). Inputs are calibrated linear data — FITS via astropy or numpy arrays — never camera raws.

| module | contents | comes from (frozen source) |
|---|---|---|
| `rawsky.subexp` | sub-exposure calculator from measured sky and read noise | `m31_keeper/subexp.py` |
| `rawsky.transparency` | per-frame transparency from star photometry (photutils apertures); scale + weight table for Siril | `M31_2026-12-10/transparency.py` |
| `rawsky.streaks` | matched-filter satellite/asteroid streak finder; sidecar format; write zero-masked FITS for Siril | `M42_2026-12-12_nosat/find_streaks.py`, `m31_keeper/stack.py:streak_mask` |
| `rawsky.pattern` | walking-noise (drift) sensor pattern → corrected master dark | `M42_2026-12-12_nosat/pattern.py` |
| `rawsky.siril` | the Siril bridge: read `.seq` registration (bottom-up), write FITS Siril accepts, write `.ssf` scripts with the tested flags, run `siril-cli` | new, from the 19 Dec spikes |
| `rawsky.starcolour` | per-star refractor-halo colour fix (`star_total_colour`), Gaia BP-RP → blackbody sRGB with the Sun white, Gaia-calibrated camera colour for stars not in Gaia | `m31_keeper/process.py:star_total_colour`, `pl_natural.py:bb_srgb/gaia_stars`, `colour_check.py` |
| `rawsky.rays` | remove optical starburst rays round bright stars, keep parallel nebula striations | `2026-12-08_pleiades_double_cluster/pl_rays.py:derays` |
| `rawsky.hdr` | exposure HDR merge (valid ramps, scale fit, cascade) | `m31_keeper/m42/hdr.py` |
| `rawsky.checks` | night-to-night colour agreement by scale (and the agreement-weighted colour); catalogue-stacked detection test (check only, never colours); Gaia star-colour report card (per BP-RP bin, Spearman, Sun = white, cyan count) | `M31_2026-12-10/colour_real.py`, `blend2.py:real_colour`, `hydrogen/pink_repeat.py`, `pink_clouds.py`, `gaia_check.py`, `dc_solve/colour_table.py` |

Dependencies: numpy, scipy, astropy, photutils, astroquery (Gaia); opencv only if a function truly needs it.
Hand-written robust statistics (`1.4826*median`) become `astropy.stats.mad_std`/`sigma_clip`; hand-written
projections become astropy WCS/coordinates. These change numbers in the last digits, which is why function checks
use a tolerance rather than byte equality.

Note: there are two `star_total_colour` versions (`m31_keeper/colour.py`, used by M31, and the newer
`m31_keeper/process.py` with `pair_good`, used by the Double Cluster/Pleiades). The core ports the newer one;
the M31 function check must say which differences are expected.

Repo extras for affiliation: MPL-2.0 licence (file-level copyleft: changes to rawsky files stay open, code using it may use any licence; OSI-approved; Andrew, 19 Dec), README, CONTRIBUTING, CODE_OF_CONDUCT, CITATION.cff (Zenodo DOI at the
first release), docs (Sphinx, API from docstrings, quickstart, gallery), CI running the synthetic self-tests and
ruff, PyPI release, generative-AI disclosure (most of the code was written with Claude).

## The example gallery (public, in rawsky's docs)

A few images, each a complete pipeline: raw subs → Siril calibration/registration/stacking driven by
`rawsky.siril` → rawsky measurements and corrections → a plain stretch (StarNet where the image needs it). Each runs
on a small subset of Andrew's subs published with the docs (hosting: Zenodo record, to keep the repo small).
Candidates, one per module family: M42 (streaks, walking noise, HDR), Pleiades (rays, Gaia star colour),
M31 (transparency, night agreement). Final choice of images is Andrew's.

## The private recipes repo

Everything that reproduces his finals: per-project scripts, the old stacker and `process.py`, rendering choices,
coordinates, paths, notes. Today's scripts are frozen as they are (each `final/README.txt` keeps its regen
commands). New rebuild scripts live alongside, calling the installed `rawsky` package the way any user would.

## Validation

**1. Function checks (local, per module, as it is ported).** Run the old function on real inputs and store the
input/output pair (`.npz`, kept in the recipes repo or next to the data, not in the public repo). The ported
function must match within a stated tolerance; any expected difference (e.g. `mad_std` constant 1.482602 vs
1.4826) is named in the check. The public repo's CI runs the existing synthetic self-tests instead.

**2. Siril rebuilds (per final).** Rebuild through Siril + rawsky and produce a report card against the frozen
final: noise from odd/even half-stacks (not pixel-scale high-pass, which registration fools), star HFR (not FWHM),
star colour vs Gaia (Spearman, Sun-like white, cyan count), streak residue along known streak lines vs control
lines, and for M31 the night-agreement table. Then a side-by-side for Andrew. Pass = no measured regression beyond
the stated tolerance and Andrew's OK.

Finals and what they validate (order):
1. M42 deep (`orion/2026-12-09/final`, v4-v8): streaks, walking-noise dark, HDR merge.
2. Pleiades (`pleiades/2026-12-08/final`): rays, Gaia star colour, asteroid mask.
3. M31 three nights (`m31/2026-12-10/final`): transparency, night agreement, star colour (older version).
4. Double Cluster + spikes, Hyades: star colour (`pair_good`), Gaia report.
5. M33 B: star colour; no new module, regression only.
The M42 home final cannot be rebuilt (raws deleted 11 Dec). Star trails, Geminids, the crescent moon and the
Starry Night composite stay frozen-only (no core module) unless a module turns out to apply.

## Repos on disk (Andrew, 19 Dec)

- The private repo's folder is renamed `astrophotography/rawsky/` → `astrophotography/recipes/` (GitHub repo renamed
  to match, an outward step that waits for Andrew). All frozen paths are re-fixed as on 19 Dec (`rawsky/src/` →
  `recipes/src/` in scripts, `.sh` files, every `final/README.txt`, the absolute path in
  `M31_2026-12-10/hydrogen/load.py`), then checked: path checker, compileall, all self-tests, and at least one final
  rebuilt byte-for-byte. Memory notes updated.
- The public package is a new repo checked out at `astrophotography/rawsky/` (`pyproject.toml` at its root, package
  in `src/rawsky/`). This spec and the plans move into it.

## When Siril cannot supply something (Andrew, 19 Dec)

- rawsky may add measurement code around Siril's output (e.g. warping the stack back onto the sensor with Siril's
  own matrices); it never gets a stacker.
- A module whose needs Siril cannot meet gets a spike first; if the spike fails, the module is deferred.
- A rebuild that is worse only because of Siril: the frozen final stands and the gap is recorded as a known Siril
  limit. If the loss is large (more than ~10 % SNR), Andrew decides whether to revisit "Siril stacks".

## Decided by Andrew

- Name `rawsky`; aim for astropy affiliation.
- Siril stacks (option B), after the masking and transparency tests.
- Core = measured methods; HDR merge and sub-exposure belong; star trails go to recipes.
- Two recipe sets: private recipes repo reproducing the finals; small public example gallery.
- Licence MPL-2.0 (after weighing BSD-3, GPLv3, LGPLv3, Apache-2.0).
- Freeze the finals and rebuild them in parallel to validate the new code; validation = function checks + Siril
  rebuilds.

## Calls I made (Andrew to check)

- Fresh public repo; existing repo becomes the private recipes repo (keeps history, no rewrite).
- Module list and split above; `rawsky.siril` as an explicit bridge module; `rawsky.checks` grouping the three
  "is it real" tools.
- Inputs are calibrated FITS/arrays; raw reading stays in recipes.
- Sphinx docs; Zenodo for sample data. (Licence: MPL-2.0, decided by Andrew.)
- Order of rebuilds above.

## Scope of the first plan (my call)

- The first implementation plan covers milestone 1 only: package skeleton + own venv, `rawsky.siril`,
  `rawsky.streaks`, `rawsky.pattern`, `rawsky.hdr`, their function checks, and the M42 deep Siril rebuild.
  Later milestones (Pleiades, M31, star colour, checks, gallery, release) get their own plans.
- Outward-facing, hard-to-undo steps are prepared and then stop for Andrew, even when he is away: making a repo
  public, renaming the GitHub repo, PyPI/Zenodo uploads, publishing subs (and their data licence), the pyOpenSci
  submission.
- Frozen recipes keep their own locked environment, so the new package's dependencies can never change a final.

## Notes on inputs (my call)

- `transparency` and `subexp` work from Siril-converted / Siril-calibrated FITS (darks, biases, `pf_` lights),
  not from RW2; raw reading stays in recipes.
- `pattern` needs each sub's mapping onto the sensor grid. It gets it from Siril's `.seq` homographies (flip-
  corrected) and warps the debayered stack back onto the sensor itself — a measurement step, not stacking. CFA-level
  registration in Siril is not required.
- Things the old stacker did that Siril must cover in rebuilds: meridian flips (Siril registration), mixed sub
  lengths (our scaling by exposure × transparency), hundreds of frames (Siril streams), cubic registration for the
  Hyades (Siril `-disto` with a plate-solve SIP solution). Each is checked in the rebuild that needs it.

## Left to the builder

- Exact function signatures and how astropy types (CCDData/NDData/WCS) appear in them.
- Tolerances per function check (to be stated and justified per module).
- The `.ssf` templates and how `rawsky.siril` finds the Siril executable (config/env var, no hardcoded path).
- The size and selection of the sample-data subsets.
- Whether `opencv` stays a dependency.
