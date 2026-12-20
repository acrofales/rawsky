# rawsky milestone 1a Implementation Plan: the port (rev 4)

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking. REQUIRED for Tasks 4 and 6–8: superpowers:test-driven-development, one red → green → commit cycle per function.

**Goal:**
- Rename the private repo to `recipes/` and give it a locked environment.
- Start the public `rawsky` package and port `siril`, `streaks`, `hdr` and `pattern` test-first.
- Prove each port against regenerated frozen output.

**Architecture:** The frozen scripts in `recipes/` are never edited. Their outputs, regenerated in temp roots where they were deleted, are the specification. With the same cv2 build pinned, a correct port should match them to floating-point summation order. Siril behaviour is used only where it was measured on 19 Dec.

**Tech Stack:** Python 3.13, numpy, scipy, astropy, opencv-python-headless, pytest, ruff, hatchling; Siril 1.4.5 CLI for Task 4's integration tests only.

**Spec:** `docs/superpowers/specs/2026-12-19-rawsky-core-design.md` (scrubbed and moved into the public repo in Task 3).

**Out of scope (milestone 1b, planned after a Siril test; see Task 9):**
- the Siril rebuilds of the M42 HDR and deep layers;
- flat normalisation, per-channel `sat`, the sky pedestal, the disk budget;
- `seqcrop`/`setref`/`-2pass` behaviour;
- the frozen half-stacks for noise comparison.

## Global Constraints

- **Licence:** MPL-2.0. Exhibit A notice in every source file. CITATION.cff carries name and handle only.
- **Public commits and privacy:**
  - Public commits use `acrofales <2117486+acrofales@users.noreply.github.com>`.
  - A local, uncommitted `.git/hooks/pre-commit` refuses staged content matching the private patterns (home town, user-directory paths, mail domain, surname, other project names). The patterns live only in the hook.
  - Golden tests, captures and data stay in `recipes/`.
- **Frozen safety:**
  - Frozen scripts are never edited (except the Task 1 rename).
  - Every frozen run that writes happens in a temp root under `$JOB/m1/`. Inputs are hard-linked; never set file attributes and never write to a linked file. Outputs are new files.
  - Never call `find_streaks.job`/`main`, `pattern.py __main__`, or `hdr.main` on a real project root.
  - Explicit in-place exceptions, which write nothing or only new files: the Task 1 self-tests, and `process_dc.py` into a new `dc_process/`.
  - Every final must still rebuild byte-for-byte.
- **Temp roots for `stack.py`** need `lights_*` (RW2 and `.streaks.txt`), `darks_*`, `flats_*`, `bias_*`, `stars.csv`, and an empty `python_out/`.
- **Robust sigma:**
  - `astropy.stats.mad_std` only where the frozen code centres first: the `streaks.residual` global `s` and `pattern`'s per-site `e`.
  - Elsewhere, a private `_mad0(x) = 1.4826 * np.median(np.abs(x))`, commented "uncentred, as frozen": `detect_once` s, the residual block noise `n`, `bad_mask` s, `fit_scale` s.
- **Pinning:** rawsky's dev `.venv` pins `opencv-python-headless==5.0.0.93`, the same build as frozen `opencv-python 5.0.0.93`. `pyproject` is unpinned.
- **Camera facts:** the M42 subs are DC-G9. rawpy black is 146–149 per set. After `read_fits` (top-down), a converted CFA equals rawpy's `raw_image_visible`.
- **Disk:** about 26 GB free. 1a keeps about 2.5 GB of `.npz` plus about 1.5 GB for the two venvs. Re-stack temp roots (about 1.6 GB each) are deleted after each capture.
- **Job dir:** `JOB`, a scratch directory outside the repo (never copied into it).
- **Faithfulness failures:** if any capture's faithfulness assert or any baseline check fails, stop and report to Andrew. Never tune a tolerance to make it pass.
- **Tolerances:** float32 data allows `rtol=1e-6` at best. Where the frozen code uses 1.4826 and the port uses `mad_std` (1.482602), allow `rtol=2e-6`.
- **No outward steps:** no push, GitHub rename, public repo, PyPI or Zenodo.
- **Cwd:** commands run from `<projects>/astrophotography`. No shell or editor may sit inside `rawsky/` during Task 1.

## How TDD works here (Tasks 4, 6, 7, 8)

0. **Literals in unit tests** come from `capture_refs.py toys` (frozen functions on seeded toys). They are never taken from the port. Tolerances follow Global Constraints.
1. **Acceptance first.**
   - For a port: Task 5 has captured the frozen output, with a faithfulness assert. Write the golden test in `recipes/validation/m1/` (run from `rawsky/.venv`, frozen code on `sys.path`). RED (`ImportError`).
   - For new code: integration tests from the 19 Dec measurements.
2. **One function per cycle.** Unit test in `rawsky/tests/` with literal expectations; values that come from the frozen code are computed once in the capture and pasted in as literals. Old self-tests are moved over unchanged. RED for the stated reason → port only that function → GREEN, with the full suite green → commit.
3. **Close the task** when the acceptance test is GREEN. Commit in both repos.

Golden tests skip only when their `.npz` is absent, never when rawsky is missing.

## Review Focus

- Mirrored masks: Task 4's integration test uses a known asymmetric shift.
- Natural zeros mistaken for masks: `write_fits` refuses integer data and warns above 0.1 % zeros unless `expect_zeros=True`.
- A silently ignored Siril flag: `run()` raises on "ignoring weights" and "allowed only with".
- Empty or missing streak sidecar: returns (0,5), mask all False.
- A frozen function mutating its inputs (`ok` in `pattern.work`): captures copy inputs before the call.

---

### Task 1: Rename the private repo folder to `recipes/`

**Files:**
- Move `astrophotography/rawsky/` to `astrophotography/recipes/`.
- Edit `rawsky/src` and `rawsky\src` in `recipes/src/**` (`.py`, `.sh`, `README.txt`, the absolute path in `M31_2026-12-10/hydrogen/load.py`) and in the 6 `*/*/final/README.txt`.
- Create `JOB/m1/check_paths.py`: the climb regexes of `JOB/fix_paths.py`, resolving every script-relative climb and absolute path. "Missing" means the first path component after the climb (the project folder, as `fix_paths.py` captures it) does not exist; deleted data files inside a project folder don't count.
- Run each check as one script with `set -e`, plain `mkdir dc_process` (fails if it exists), and `rm -rf dc_process` at the end of every run, so a stale tif can never be compared.
- Update memory: `folder-layout-2026-12-19.md`, `package-name-rawsky.md`, `MEMORY.md`.

- [ ] Step 1: Baseline (current layout), saved to `$JOB/m1/baseline/`:
  - `git status`: clean apart from `docs/`.
  - Self-tests, output recorded verbatim: `python <s> test` for `m31_keeper/stack.py`, `m31_keeper/m42/hdr.py`, `M42_2026-12-12_nosat/find_streaks.py`, `M42_2026-12-12_nosat/wide_halo.py`, `2026-12-08_pleiades_double_cluster/pl_rays.py`, `M31_2026-12-10/combine.py`. Plus `m31_keeper/process.py`, `blend.py`, `colour.py`, `subexp.py` as their docstrings say.
  - `check_paths.py`: 0 missing.
  - Double Cluster, from `double_cluster/2026-12-08/`:
    1. `mkdir dc_process`;
    2. `python ../../rawsky/src/2026-12-08_pleiades_double_cluster/process_dc.py h4`;
    3. `python -c "import sys; sys.path.insert(0,'../../rawsky/src/2026-12-08_pleiades_double_cluster'); import process_dc as P; P.frame('h4','medium')"`;
    4. tifffile + `numpy.array_equal(dc_process/dc_h4_medium.tif, final/dc_final.tif)`. Expected: True.

  If any baseline check fails, stop and report.
- [ ] Step 2: Move the folder and replace the paths. Leave the `final/*.py` snapshots unchanged.
- [ ] Step 3: Repeat Step 1 with the new paths. Also:
  - `grep -rnI --include='*.py' --include='*.sh' --include='*.txt' "rawsky[/\\]src" recipes/src */*/final/README.txt`: zero hits;
  - `python -m compileall -q -f recipes/src`: exit 0. This rewrites the `__pycache__` that held old paths.

  Expected: identical self-test output, 0 missing, `array_equal` True. Delete `dc_process/`.
- [ ] Step 4: Update memory. GitHub is still `acrofales/rawsky`, waiting for Andrew. Commit "Rename repo folder rawsky -> recipes; paths fixed".

### Task 2: Locked environment for the recipes

**Files:** `recipes/requirements-lock.txt`, `recipes/.venv/` (gitignored).

- [ ] Step 1: Write the lock as `name==version` for every `importlib.metadata.distributions()` of the current interpreter. Exclude editable and local installs: any distribution whose `direct_url.json` has `dir_info` or a `file://` url (e.g. a private editable package). It must include `opencv-python==5.0.0.93`, `pillow==12.3.0` and `tifffile==2026.8.23`.
- [ ] Step 2: `python -m venv recipes/.venv`, then `recipes/.venv/Scripts/pip install -r recipes/requirements-lock.txt`.
- [ ] Step 3: Under `recipes/.venv`, repeat the Task 1 Step 3 checks. Expected: identical. Note the venv in `recipes/src/README.txt`. Commit.

### Task 3: Public repo skeleton at `astrophotography/rawsky/`

**Files:**
- `pyproject.toml` (hatchling; `rawsky`; `0.0.1.dev0`; `>=3.11`; deps `numpy>=2`, `scipy`, `astropy>=6`, `opencv-python-headless`; extras `dev = [pytest, ruff]`)
- `LICENSE` (MPL-2.0 text from mozilla.org)
- `README.md` (theme, install, Siril via `RAWSKY_SIRIL`, generative-AI disclosure)
- `CONTRIBUTING.md` (the TDD rule)
- `CODE_OF_CONDUCT.md` (Contributor Covenant 2.1)
- `CITATION.cff`
- `.github/workflows/ci.yml` (ruff + `pytest -m "not siril"`)
- `.gitignore`
- `src/rawsky/__init__.py`
- `tests/test_import.py`
- `docs/superpowers/specs/2026-12-19-rawsky-core-design.md` and `docs/superpowers/plans/2026-12-20-milestone-1a.md` (scrubbed copies)

- [ ] Step 1: `git init`. Set the repo-local noreply identity. Install the pre-commit hook. Check that a staged file containing the home-town name is refused.
- [ ] Step 2: Write `test_import.py::test_version` (`rawsky.__version__ == "0.0.1.dev0"`). RED.
- [ ] Step 3: Add `pyproject.toml` and `__init__.py`. Create `.venv` and `pip install -e .[dev] opencv-python-headless==5.0.0.93 rawpy==0.27.1 tifffile==2026.8.23 -c <constraints>`. `<constraints>` is `../recipes/requirements-lock.txt` minus its `opencv-python` line, written to `JOB/m1/constraints.txt`. That pins numpy, scipy and astropy to the same versions the captures use. rawpy and tifffile are for the golden tests only. GREEN. CI also pins `opencv-python-headless==5.0.0.93`, because the pasted literals depend on that build.
- [ ] Step 4: Scrub the spec and plan copies: home town, other-project names and user paths become "a polar-align script holds home coordinates (stays private)". Add the remaining files. `pytest -q && ruff check .` passes; `git log --format='%ae'` shows the noreply address only. Commit "Skeleton".

### Task 4: `rawsky.siril`, the Siril bridge (new code)

**Files:** `src/rawsky/siril.py`, `tests/test_siril.py`, `tests/test_siril_integration.py`, `tests/conftest.py` (marker `siril`; skipped when `find_siril()` raises), `tests/data/make_sample_seq.py` (throwaway generator using astropy + subprocess only), `tests/data/sample.seq`.

**Interfaces (produces):**
- `find_siril() -> Path`: env `RAWSKY_SIRIL`, else `shutil.which("siril-cli")`. If the env var is set but its file is missing, raise `FileNotFoundError` with no fallback. Also raise `FileNotFoundError` when the env var is unset and `which` finds nothing.
- `read_fits` flips rows only when the header says `ROWORDER = BOTTOM-UP`, or has no ROWORDER (the FITS default). `TOP-DOWN` is read as is.
- `write_fits(path, data, header=None, bayer: str | None = None, expect_zeros: bool = False) -> None`:
  - float only (`TypeError` otherwise);
  - top-down (H,W)/(H,W,3) in memory, bottom-up and channels-first on disk;
  - `ROWORDER=BOTTOM-UP`, `BAYERPAT` if given;
  - `UserWarning` above 0.1 % zeros unless `expect_zeros`.
- `read_fits(path) -> tuple[np.ndarray, fits.Header]`: float32, top-down, channels-last.
- `read_registration(seq_path, height: int) -> list[np.ndarray | None]`: 3x3, image → reference, top-down px.
- `stack_command(seq, out, weight: Literal["noise","nbstack"] = "noise") -> str` returns `stack {seq} rej w 3 3 -norm=add -weight={weight} -32b -out={out}`; `ValueError` for any other weight.
- `run(script, workdir, siril=None, raise_on=("ignoring weights", "allowed only with"), allow=()) -> str`: prepends `requires 1.4.0\nset32bits\n` and returns the log. `SirilError` on a non-zero exit, or on a log line containing a `raise_on` phrase unless it also matches an `allow` phrase.
- `disk_guard(path, min_free_gb=6.0) -> None`: `OSError` below the minimum.

- [ ] Step 1: Fixture and acceptance, RED.
  - Set `RAWSKY_SIRIL` pointing at `siril-cli` for this task and every later Siril run.
  - Run `make_sample_seq.py` once. It writes, bottom-up as Siril expects, frame 0 as the unshifted reference with an asymmetric star pattern, frames 1–3 shifted by (+7.0, +3.0) in top-down pixels, and frame 4 blank. Then it runs Siril `register` directly. Copy the `.seq` to `tests/data/sample.seq` and record the H lines it contains.
  - Then write the `@pytest.mark.siril` tests:
    - `test_zeros_ignored`: 12 frames of 200×200, 4 with a zeroed band; bias in the band < 0.1 σ;
    - `test_registration_convention`: the same scenario through the rawsky API; translation (−7, −3) ± 0.1 px; None for the blank frame;
    - `test_run_raises_on_ignored_weights`: `-nonorm -weight=noise` raises.

  RED (`ImportError`). These stay red until Step 8; in Steps 2–7 "full suite green" means `pytest -m "not siril"`.
- [ ] Step 2: Cycle `find_siril`. `test_find_siril_env` and `test_find_siril_env_missing` (raises even with siril-cli on PATH). RED → implement → GREEN → commit.
- [ ] Step 3: Cycle `write_fits`/`read_fits`. `test_fits_roundtrip` (raw on-disk rows reversed), `test_write_refuses_uint16`, `test_write_warns_on_zeros`, `test_write_expect_zeros_silent`. RED → implement → GREEN → commit.
- [ ] Step 4: Cycle `stack_command`. Exact strings for both weights; `ValueError` otherwise. RED → implement → GREEN → commit.
- [ ] Step 5: Cycle `run`, with `subprocess.run` monkeypatched to canned logs. `test_run_prepends_header`, `test_run_raises_on_phrase` (both phrases), `test_run_allow`, `test_run_raises_on_exit`. RED → implement → GREEN → commit.
- [ ] Step 6: Cycle `read_registration`. `test_read_registration_sample`: entries equal the recorded H lines as stored (image → reference, top-down px, no F@H@F flip; corrected 20 Dec by measurement); the blank frame gives None. RED → implement → GREEN → commit.
- [ ] Step 7: Cycle `disk_guard`, with `shutil.disk_usage` monkeypatched. 5.9 GB raises; 6.1 GB passes. RED → implement → GREEN → commit.
- [ ] Step 8: `pytest -q -m siril` must report `3 passed, 0 skipped` (a skip means Siril wasn't found: fail). Full suite green. Commit "siril bridge".

### Task 5: Golden captures from the frozen code

**Files:** `recipes/validation/m1/capture_refs.py` (sub-commands `streaks`, `pattern`, `hdr`, `ew`, `toys`) and `recipes/validation/m1/README.md` (sizes, run times, what is deleted). Run with `recipes/.venv`. Outputs go to `<project>/validation/*.npz`, with count arrays as float32 as in the frozen code.

- [ ] Step 1, `streaks` (about 1.5 h; temp about 1.6 GB, deleted; kept about 0.6 GB):
  1. Re-stack `orion/2026-12-09/deep_20s` (195 lights, temp root) with frozen `stack.py <tmp> max`. This is the deleted `find_streaks` reference.
  2. Pick 4 subs: P1089338 and P1089495 (the first two by name among the five tied at 11 rows in `nosat/deep_20s_v3/streaks.json`), plus the subs at sorted positions 64 and 128.
  3. For each, compute frozen `calibrate`/`debayer`/`match`/`warpAffine`/`residual` exactly as in `job` (without calling it), with `dk`/`fl` = `tmp/python_out/masterdark_cfa_20s1210.npy` and `masterflat_cfa_20s1210.npy` from this restack. Never use the pattern-corrected dark in `nosat/deep_20s`. Use `ew = 84.79109487354376` and `length = 20 * RATE`.
  4. Faithfulness: frozen `detect` on each residual reproduces that sub's `streaks.json` rows (order-independent, ≤ 0.1 px; rows with SNR < 6.5 may be absent or extra).
  5. Store each full residual, frozen `detect`'s output on it, and for 1 sub the full-frame `x` (warped green), `ref`, `bright` and frozen `residual` output.
- [ ] Step 2, `pattern` (about 2 h; temp about 2 GB, deleted; kept about 1.2 GB):
  1. Temp root from `nosat/deep_20s_v3` (192 lights + sidecars, darks, flats, bias, `stars.csv`). Frozen `stack.py <tmp> max` rebuilds the uncorrected dark, the flat and the stack.
  2. Run frozen `work` over the 3 chunks exactly as `pattern()` does. Keep the per-parity sums N, D, and the frozen `pattern()` outputs A, B, na, nb. Apply the frozen `__main__` formula (copied verbatim) to get `use`, k.
  3. Faithfulness: correlation of `use` with `nosat/deep_20s/python_out/pattern.npy` > 0.999.
  4. For 1 sub, record the full-frame inputs (`v` = calibrated CFA, `ch`, `M`, `ok` copied before the site loop because the loop mutates it, `back(S[..., c])` for c = 0, 1, 2) and the verbatim loop's output `r`. Assert that `r` equals frozen `work(([(i, p)], dk, fl, stack, False))[0][i % 2]`.
  5. For the same sub, also record:
     - `bad` as uint8 (frozen formula on the restack's green);
     - `M`;
     - the frozen `stack.streak_mask(p, shape)`.
  6. Faithfulness: frozen `dd + pattern * flat`, from the restack's uncorrected dark and flat and the saved 12 Dec `pattern.npy` (not the rebuilt `use`: a 4-worker re-stack is not bit-identical from run to run; changed 20 Dec, approved by Andrew), equals the on-disk corrected `nosat/deep_20s/python_out/masterdark_cfa_20s1210.npy` exactly. This also proves the dark and flat rebuild is exact.
  7. Store N, D (per parity), A, B, na, nb, `use`, k, the 1-sub record, the restack's dark and flat, and the corrected dark.
- [ ] Step 3, `hdr` (about 10 min; kept about 0.7 GB):
  1. Temp root with hard links of `nosat/stack_30s` and `nosat/stack_2.5s` (lights + `python_out/stack_linear.npy`). Run frozen `hdr.main(tmp)`.
  2. Repeat `main`'s steps verbatim up to the merge: warped unscaled layers, `cover`, ramps, fits (a, b, n), `win`, `T`, `sat`.
  3. Faithfulness: verbatim `cascade` gives `tmp/hdr/hdr_linear.npy` exactly, and a(2.5 s) = 13.226 ± 0.001.
  4. Store the layers, `cover`, `win`, `sat`, `T`, the fits, `hdr_linear` and the source map.
- [ ] Step 4, `ew` (seconds): the frozen `ew_angle` formula with M = identity (`pixel_to_world_values(W/2, H/2)`, `all_world2pix(..., 0)`, `H-1-y` flip):
  - on the WCS of `nosat/solve/stars_L_solved.fit`, shape 3826×4938;
  - on 3 synthetic TAN WCS of shape 600×800 with `pixel_shape` set (north up/east left; `PC` rotated +30°; −45°).

  Store the values for pinning.
- [ ] Step 5, `toys` (seconds): run the frozen functions on each named toy defined in Tasks 6–8, and print the literals to paste:
  - `streak_mask` on a temp toy sidecar;
  - `residual` on the 96×128 toy;
  - `window` on the L-shaped cover;
  - the 2-layer merge toy via frozen `valid_ramp`/`fit_scale`/`cascade`;
  - `bad`/`ok` on the pattern toy;
  - the 40-sub `measure` toy.

  Toys are seeded `np.random.default_rng(0)` and specified in `capture_refs.py` itself, so the unit tests rebuild the same inputs.
- [ ] Step 6: Commit the capture script and README in `recipes/` (not the data).

### Task 6: `rawsky.streaks` (port)

**Files:** `src/rawsky/streaks.py`, `tests/test_streaks.py`, `recipes/validation/m1/test_golden_streaks.py`.

**Interfaces (produces):**
- `read_sidecar(path) -> np.ndarray` (n,5), sensor px, top-down; (0,5) for a missing or empty file. `write_sidecar(path, lines)` uses `%.1f`.
- `mask(shape, lines, offset=(0, 0)) -> np.ndarray[bool]`: width `2*round(hw)+1`; `offset` (x0, y0) is subtracted from the endpoints.
- `apply_zero(img, lines, offset=(0, 0)) -> np.ndarray`: copy with masked pixels set to 0.
- `residual(sub_g, ref_g, bright) -> np.ndarray`.
- `find(residual, ew_deg, length_px, z=6.0, fan=np.arange(-9, 9.1, 1.5), width=4.5, rounds=6) -> np.ndarray` (n,6).
- `ew_angle(wcs, shape: tuple[int, int]) -> float`: frozen convention.
  - Centre `pixel_to_world_values(W/2, H/2)`; points ±0.5° in RA via `all_world2pix(..., 0)`; y flipped as `H-1-y`; returns `atan2(-dy, dx)` of west minus east.
  - The WCS is the solved (FITS, bottom-up) one; the result is in top-down pixels.

- [ ] Step 1: Golden tests, RED.
  - `test_find_matches_frozen`: vs the stored frozen `detect` on the same residual; same row count, endpoints ≤ 1e-3 px, SNR rel ≤ 1e-5.
  - `test_residual_matches_frozen`: full frame, `allclose(rtol=2e-6, atol=1e-5)` (the global `s` uses `mad_std`).
  - `test_ew_matches_frozen`: the 4 stored values ± 1e-9.
- [ ] Step 2: Cycle sidecars. `test_sidecar_roundtrip`, `test_empty_sidecar` (missing and empty). RED → port → GREEN → commit.
- [ ] Step 3: Cycle `mask`/`apply_zero`. 3 fixed lines on 60×80 with pinned True counts and corner pixels; `test_mask_offset`, `test_mask_empty`, `test_apply_zero`. RED → port → GREEN → commit.
- [ ] Step 4: Cycle `find`. `test_find_selftest` (the old `find_streaks.test` with only `detect` renamed to `find`; inputs and asserts unchanged) and `test_find_noise_only` (0 rows). RED → port with `_mad0` → GREEN → commit.
- [ ] Step 5: Cycle `residual`. `test_residual_values` on a 96×128 toy (bad block, bright blob, gradient): values pinned from the frozen function, computed once in the capture and pasted. Also `test_residual_bad_zero_and_clip`. RED → port → GREEN → commit.
- [ ] Step 6: Cycle `ew_angle`. The 3 synthetic WCS with the pinned values from Task 5 Step 4. RED → port → GREEN → commit.
- [ ] Step 7: Golden GREEN. Commit in both repos.

### Task 7: `rawsky.hdr` (port)

**Files:** `src/rawsky/hdr.py`, `tests/test_hdr.py`, `recipes/validation/m1/test_golden_hdr.py`.

**Interfaces (produces):**
- `valid_ramp(img, sat, lo=0.55, hi=0.75)`: the scalar `sat` path is verbatim frozen. A per-channel `sat` of shape (3,) normalises `img / sat` first; that path is for 1b.
- `fit_scale(x, ref, wx, wr) -> (a, b, n)` (with `_mad0`) and `cascade(layers)`: frozen.
- `window(cover) -> tuple[slice, slice]`: frozen `win`.
- `merge(layers, sat, cover=None, long_s=20) -> tuple[np.ndarray, np.ndarray, dict]`:
  - `layers` = [(registered linear RGB, exposure s, minutes)], shortest first;
  - `cover` defaults to "all layers non-zero in every channel";
  - returns the full-frame hdr, the source map, and `fits[exp] = (a, b, n)`. The caller crops with `window`.

- [ ] Step 1: Golden test, RED. `test_merge_matches_frozen` with the stored `cover`:
  - `hdr[win]` vs `hdr_linear`: `allclose(rtol=1e-6, atol=1e-3)`;
  - source map identical except ≤ 1e-5 of pixels;
  - fits equal the stored values to rel 1e-6;
  - `window(cover) == win`.
- [ ] Step 2: Cycle `valid_ramp`. The old self-test's ramp half, unchanged, plus a per-channel toy. RED → port → GREEN → commit.
- [ ] Step 3: Cycle `cascade`. The old self-test's cascade half, unchanged. RED → port → GREEN → commit.
- [ ] Step 4: Cycle `fit_scale`. Synthetic layers with ratio 13.2, offset −7.5 and star outliers: a within 0.05, b within 0.5. RED → port → GREEN → commit.
- [ ] Step 5: Cycle `window`. An L-shaped cover gives the pinned slices. RED → port → GREEN → commit.
- [ ] Step 6: Cycle `merge`. A synthetic 2-layer core: long where unclipped, scaled short in the core, source map pinned; a zero border makes `cover` False. RED → port → GREEN → commit.
- [ ] Step 7: Golden GREEN. Commit in both repos.

### Task 8: `rawsky.pattern` (port)

**Files:** `src/rawsky/pattern.py`, `tests/test_pattern.py`, `recipes/validation/m1/test_golden_pattern.py`.

**Interfaces (produces):**
- `stack_to_sensor(img, h_sensor_to_stack, shape, border=0.0) -> np.ndarray`: (H,W) or (H,W,3), `cv2.warpPerspective`, `WARP_INVERSE_MAP`, linear.
- `bad_mask(stack_g, lev) -> np.ndarray`: float 0/1, frozen formula. The caller passes a sky-subtracted stack; `lev` is "above sky" in the caller's units.
- `ok_mask(bad, h, shape, lines=None, offset=(0, 0)) -> np.ndarray[bool]`: `stack_to_sensor(bad, h, shape, border=1) < .01` and not `streaks.mask(...)`.
- `sub_residual(cfa, bayer, stack_back, ok) -> tuple[np.ndarray, float]`: frozen site loop. Does not mutate `ok` (it copies).
- `measure(N, D, hp=12.0) -> tuple[A, B, na, nb]`: normalise + high-pass of the per-parity sums, the frozen tail of `pattern()`.
- `accumulate(residuals) -> tuple[N, D]`: per-parity sums of `(index, residual)` pairs.
- `combine(A, B, na, nb) -> tuple[np.ndarray, float]`: frozen `__main__` formula, returning (use, k).
- `corrected_dark(dark, pattern, flat=None) -> np.ndarray`: `dark + pattern * flat`, or `dark + pattern` when `flat` is None.

- [ ] Step 1: Golden tests, RED.
  - `test_sub_residual_matches_frozen`: the full-frame 1-sub record. Over pixels non-zero in both, `allclose(rtol=2e-6, atol=1e-4)` ADU; zero/non-zero pattern identical except ≤ 10 px.
  - `test_measure_matches_frozen`: `measure(N, D)` vs the stored A, B, na, nb, `allclose(rtol=1e-6, atol=1e-5)`.
  - `test_combine_matches_frozen`: `combine` vs the stored `use` (`rtol=1e-6, atol=1e-6`) and k (rel 1e-6).
  - `test_masks_match_frozen`, on the recorded sub:
    - `bad_mask(S_green, 12.0) == bad`, exactly;
    - `ok_mask(bad, H(M), shape, read_sidecar(p))` vs the recorded `ok`: ≤ 0.01 % of pixels differ (`warpPerspective` vs `warpAffine` rounding);
    - `streaks.mask(shape, read_sidecar(p)) == (stack.streak_mask == 0)`, exactly.
  - `test_corrected_dark_matches_frozen`: `corrected_dark(dark, pattern_disk, flat)` equals the stored corrected dark exactly (`pattern_disk` = the saved 12 Dec pattern; the rebuilt `use` cannot match exactly).
- [ ] Step 2: Cycle `stack_to_sensor`. Identity H returns the input; shift-only H matches `cv2.warpAffine(..., WARP_INVERSE_MAP)` within 1e-4; 2-D input with `border=1` gives 1s outside. RED → implement → GREEN → commit.
- [ ] Step 3: Cycle `bad_mask`. A star and a blob above `lev` are masked and dilated 15×15; flat sky is not. RED → port → GREEN → commit.
- [ ] Step 4: Cycle `ok_mask`. Pinned toy: a warped bad region and a streak line are False. RED → implement → GREEN → commit.
- [ ] Step 5: Cycle `sub_residual`. A known per-site pattern plus noise on 64×64 is recovered; pixels where `ok` is False are 0; the caller's `ok` is unchanged. RED → port → GREEN → commit.
- [ ] Step 6: Cycle `accumulate` and `measure`. 40 subs of 64×64 (each parity > 15 contributors): counts pinned, a linear ramp removed, output non-zero. RED → port → GREEN → commit.
- [ ] Step 7: Cycle `combine`. 130 drifting synthetic subs of 64×64 (each parity > 60).
  - `test_inject_leak`: correlation with the true pattern > 0.9; filament leak rms < 10 % of the pattern rms.
  - `test_no_pattern`: k < 0.2, not NaN.

  RED → port → GREEN → commit.
- [ ] Step 8: Cycle `corrected_dark`, both forms on a toy. RED → implement → GREEN → commit.
- [ ] Step 9: Golden GREEN. Commit in both repos.

### Task 9: Hand-back, and the Siril test that gates milestone 1b

- [ ] Step 1: Report to Andrew: tests and goldens passing, commits, disk used, and the outward steps waiting for him (rename `acrofales/rawsky` on GitHub to `recipes` and update the remote; create the public `acrofales/rawsky`; first push).
- [ ] Step 2: The open questions for the Siril test (about 1 h on 24 deep_20s subs, throwaway), to be answered before the 1b plan is written:
  1. Flat normalisation: how Siril normalises the flat (per site or global; `-equalize_cfa`), measured with a constant synthetic CFA frame.
  2. Sky pedestal: the pedestal in a `-norm=add` stack.
  3. `seqcrop`: whether its origin is top-left or bottom-up (test against a numpy slice of `read_fits`).
  4. `setref`/`unselect`: 0- or 1-based indices.
  5. `register -2pass`: whether it keeps the set reference.
  6. Merging per-batch sequences into one.
  7. Whether the `.seq` H survives `seqcrop`.
  8. Exact master-dark and master-flat commands.
  9. Real MB per frame per stage and the whole peak for 192 frames.
  10. G9 orientation re-confirmed.
  11. `-maximize`: what it does to the output frame and origin, to zero-masked pixels, and to the `.seq` H.
  12. Streaming: whether one stack of hundreds of frames (192 deep_20s subs) runs within RAM and disk, with peak memory and time.
  13. Repeatability: whether Siril gives bit-identical stacks from run to run. The frozen stacker does not, so every 1b comparison needs a tolerance.
