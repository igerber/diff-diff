### Documentation
- **AI-agent guides and README describe current behaviour**: `llms.txt`,
  `llms-full.txt`, `llms-practitioner.txt`, `llms-autonomous.txt`, the repo-root
  `llms.txt` and `README.md` no longer carry internal plan ids, milestone names,
  PR numbers, source line pointers, test-suite pointers or "queued / follow-up"
  promises. Upgrade notes for names and defaults that changed in 4.0 use one
  form: "`X` was removed in 4.0 - use `Y`" or "the default changed in 4.0 from
  `A`".
- **Stale guide claims corrected**:
  - `ChaisemartinDHaultfoeuille` supports replicate-weight survey designs.
  - `HeterogeneousAdoptionDiD` honors `cluster=` on the continuous paths.
  - HAD takes `survey_design=`, not `survey=` / `weights=`.
  - The autonomous guide is published on the docs site.
  - `pip install "balance[did]"` is no longer suggested, because that extra pins
    `diff-diff<4`; install `balance>=0.21` alongside diff-diff instead.
  - The SpilloverDiD guide entry no longer quotes an SE-shift magnitude, and
    states that survey fits weight the event-study headline by treated
    survey-weight totals.
  - dCDH with `survey_design=` and `n_bootstrap > 0` runs a PSU-level wild
    bootstrap on TSL designs and raises on replicate-weight designs; it does
    not warn and fall back to a group-level bootstrap.
  - `ContinuousDiD.fit()` raises `ValueError` on duplicate `(unit, time)`
    rows; it does not overwrite them.
  - The HAD pretest section warns that Stute p-values are not meaningful
    when the survey bootstrap has no sampling variation (every stratum a
    census or a removed / certainty singleton).
  - The HAD pretest section says that only the Stute tests account for PSUs,
    strata and FPC; `yatchew_hr_test` uses the probability weights only.
  - R `rdrobust` is suggested for clustered RD variance only, not for
    weak-identification-robust fuzzy inference.
- **HAD `covariates=` guidance**: the guides, the `fit()` docstring and the
  `NotImplementedError` message no longer suggest pre-residualizing the outcome
  as a workaround, because it can remove part of the treatment signal when dose
  and covariates are correlated.

### Testing
- **Internal-language guard covers the guides and README**:
  `tests/test_docs_internal_language.py` now scans `diff_diff/guides/*.txt`,
  the repo-root `llms.txt` and `README.md`, with extra patterns for test-suite
  pointers, release-status words and bare PR numbers. Its removal-history
  check exempts only the canonical upgrade-note form; it is a scan for known
  wordings, not a full grammar check.
