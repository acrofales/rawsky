# Working on rawsky

rawsky is shared with people whose cameras, skies and tastes differ from the author's. Code that goes in follows these rules.
`CONTRIBUTING.md` has the workflow (test first, licence notice, ruff and pytest).

## No unjustified constants

- Every number that shapes a result is a named constant at the top of its module (or a module's constants block), never a literal in the code.
- Each constant says where its value comes from: a measurement (which data, which test), a published source, or a physical fact.
  "Looked right on one image" is not a justification.
- Fixed matrices and physical facts (a debayer kernel, a filter curve) are constants. Anything a user might reasonably want different is a parameter (below).

## Astropy and affiliated packages first

- Use astropy and its affiliated packages where they do the job: `photutils` for detection, PSF models, PSF photometry and apertures;
  `astroquery` for catalogues such as Gaia; `astropy.wcs`, `astropy.stats`, `astropy.io.fits`.
- Write custom code only when a head-to-head test on real data shows the library falls short. Record that test and its result in the
  docstring (as `streaks` does for its line search). Without the test, use the library.

## Parameterize for other users

- Anything that reflects one camera, one optical setup or one person's taste is a parameter with a documented default:
  zones, radii, catalogue depth, thresholds, strengths.
- Defaults come from measurements and say so. Bayer patterns and other fixed choices are enums (`StrEnum`), not strings or tuples.
- Never hide a setting inside a function body because it "never changes" for the author.

## Clear documentation

- Each module docstring explains the method in plain words, what it assumes, and where it fails.
- Each public function documents its parameters, units and defaults, and has a short usage example.
- Results that surprised us (a library that fell short, a default that differs from the usual one) are written down where the code is, not only in a report.
- Never claim more than the tests show.

## Results

- Multi-worker stacking is not bit-identical run to run; tests compare with a tolerance, a saved file, or one worker.
