### Fixed
- **`PreTrendsPower` linear violation with an interior reference period**: the
  linear weights are now the signed offsets `t_ref - t`, so the violation is a
  line through the reference period. They were `|t - t_ref|`, a V shape, when
  the tested pre-periods lay on both sides of the reference: for pre-periods
  `[1, 3]` around reference 2, weights `[1, 1]` instead of `[1, -1]`, and a
  different MDV. Power and MDV depend only on the size of the slope, so fits
  whose tested periods all precede the reference (the default) are unchanged.
- **`PreTrendsPower` linear violation on sub-day datetime labels**: offsets of
  datetime, date and timedelta period labels (pandas, Python or numpy) are now
  elapsed days from an exact integer tick difference, rounded once to float64
  days, with no range limit. They were floored to
  whole days, so hourly labels 3, 2 and 1 hours before the reference all became
  -1 day; timezone-aware Python `datetime` labels are now compared in UTC, so a
  daylight-saving change no longer adds or drops an hour. Daily and weekly
  labels are unchanged.
- **TWFE event studies on datetime / timedelta time columns on pandas < 2**:
  the event-study labels are now pandas `Timestamp` / `Timedelta` on every
  pandas / numpy version, and caller-supplied `reference_period`,
  `post_periods` and `PreTrendsPower` `pre_periods` selectors (pandas or numpy
  scalars) are resolved to the observed time values before any lookup
  (including the Bell-McCaffrey `vcov_type="hc2_bm"` contrasts), and a
  temporal selector that matches no observed period raises. Python
  `datetime` selectors are compared by instant, so the repeated hour of a
  daylight-saving fall-back selects the hour asked for, and selectors are
  matched by exact instant whatever zone they are written in. The input
  contract guarantees native `datetime64` (naive or timezone-aware) and
  `timedelta64` time columns; an `object` column of Python datetimes, or of
  values in several zones, and numpy `datetime64` selectors for a
  timezone-aware column are out of contract (convert it with
  `pd.to_datetime(col, utc=True)`). A native
  timezone-aware time column (`datetime64[ns, tz]`) now fits: its period
  indicators were built from timezone-naive values, so every event-study
  coefficient was NaN. On pandas < 2 with a `zoneinfo` zone, the repeated
  hour of a daylight-saving fall-back keeps its own instant in the fit and
  in `EventStudyResults.to_dataframe()` and in `plot_event_study()` tick
  labels (it took the earlier hour's, so a post-period effect could be
  exported or labelled under the reference timestamp); on
  pandas < 2 the `event_time` column of a result whose labels include the
  second occurrence of a repeated daylight-saving hour (zoneinfo or dateutil
  zones) is `object`
  dtype there, and every other calendar keeps the native dtype.
  `plot_event_study()` matches `reference_period`, `periods`, `pre_periods`
  and `post_periods` to the stored labels by instant, as the fit does,
  before inferring the pre/post shading (`plot_honest_event_study()` does
  the same for `reference_period` and `periods`): the second 01:00 of a
  fall-back given in UTC was missed, so the plot skipped normalization and
  drew the unshifted estimate as a hollow reference, or shaded that hour as
  pre-treatment when it was the first post-period. A DataFrame passed to
  `plot_event_study()` with a timezone-aware `period` column keeps both
  fall-back hours on pandas < 2 (the second took the first's instant, so one
  estimate replaced the other). The input
  contract now states which selector forms are guaranteed for these columns.
  On pandas
  1.5.3 / numpy 1.26.4 the fit raised ("post_periods entries ... are not in
  event_time", or a `KeyError` under `hc2_bm`),
  and an hourly timedelta column with numpy-scalar selectors silently gave
  `PreTrendsPower` integer-nanosecond labels (Wald MDV `1.28e-13` instead of
  about 11 per day).
- **`PreTrendsPower(pretest_form="wald")` MDV when the target power is at or
  below `alpha`**: the MDV is now 0 (no violation already rejects at rate
  `alpha`). A normal-approximation fallback reported a positive MDV (0.273 at
  `alpha=0.10` and target 0.05), and power at no violation is now exactly
  `alpha`. A result with an MDV of 0 (Wald, or NIS when its no-violation
  rejection rate meets the target) now says in `summary()` and
  `sensitivity_to_honest_did()` that the target is met with no violation
  (for counted planned power of declared treated units whose power at 0 is
  below the target, that it is reached at every violation above 0); see
  Behavioral Changes.
- **`PreTrendsPower` at very small `alpha`**: the NIS cutoff is now
  `norm.isf(alpha / 2)` and the Wald cutoff `chi2.isf(alpha, K)` (also in the
  design-stage pre-test check). `ppf(1 - alpha)` is infinite below `alpha`
  about `1e-16`, so power was reported as 0 and the MDV as `inf` (NIS on one
  pre-period at `alpha=1e-18`: MDV `inf` where the closed form gives 9.68
  standard errors). The Wald MDV search now brackets up to a noncentrality of
  `2**40` (it stopped at 1000, so `alpha=1e-300` on one coefficient gave
  `inf`), and Wald power is 1 once the noncentrality is far beyond the cutoff,
  without calling SciPy's noncentral chi-squared there: SciPy 1.10 aborted the
  Python process from a noncentrality of about `4.3e9` (a violation of
  100,000 standard errors on one lead), and later releases return NaN from
  about `1e20`.
- **`PreTrendsPower(pretest_form="wald")` power at the MDV**: power at the
  reported MDV now always meets the target power, so `power_adequate` is True
  there (the root solver's tolerance could leave it a hair short).
- **`PreTrendsPower.power_curve` automatic grid**: an MDV of 0 gave a grid of
  zeros, and an infinite MDV a grid in standard-error units. The grid now ends
  at 2.5 times the MDV, else 2.5 times the MDV at target 0.80, else an
  80%-power approximation for the most informative pre-period, all in the
  violation's units (`10 * max(se)` only for all-zero weights). Counted
  planned power of declared treated units uses its counted MDV at 0.80 for
  the second step. A Wald curve inverts the covariance once instead of once
  per grid point.
- **`DiagnosticReport` / `BusinessReport` pre-trends power tier**: the tier,
  whose phrasing promises 80% power, is now computed from the MDV at target
  power 0.80. A precomputed result at another target was tiered on its own
  MDV, so a result at target 0.05 (MDV 0) read `well_powered`; see Behavioral
  Changes.
- **`PreTrendsPower(pretest_form="wald")` on a singular pre-period
  covariance**: with fewer clusters than tested pre-period coefficients, the
  covariance was inverted anyway and MDV and power were rounding noise (a TWFE
  event study with 8 clusters and 9 pre-periods reported an MDV of about `1e-8`
  that flipped to `inf` when the outcome was rescaled). Such a fit now reports
  NaN power and MDV with a warning; see Behavioral Changes.

### Behavioral Changes
- **Wald pretest refused on a numerically singular or invalid covariance**:
  `PreTrendsPower(pretest_form="wald")` (`fit`, `power_at`, `power_curve`,
  `compute_pretrends_power`, `compute_mdv`, `PreTrendsPowerResults.power_at`)
  returns NaN power, MDV, noncentrality and test statistic, with one
  `UserWarning` per call, when the smallest eigenvalue of the pre-period
  correlation matrix is below `sqrt(machine eps)` (about `1.5e-8`), or when a
  covariance that reaches the Wald computation has non-finite entries, a
  non-positive variance or an asymmetric correlation matrix (an event-study
  container failing the shared integrity checks still raises `ValueError`
  first). No valid Wald pretest exists there; test fewer
  pre-periods, use more clusters, or use the default `pretest_form="nis"`, which
  is not refused. `summary()` prints the reason instead of NaN values, and
  `PreTrendsPowerCurve` gains `refusal_reason`. A full-rank covariance gives
  the same output up to floating-point rounding at ordinary `alpha` (the
  cutoffs now come from `isf`); at very small `alpha` results change from
  power 0 / MDV `inf` to finite values (see Fixed).
- **`DiagnosticReport` skips a refused precomputed Wald result**: a
  `precomputed["pretrends_power"]` Wald result whose stored covariance is
  refused is reported with status `skipped` and the reason, including a result
  saved before this release with a finite MDV. BusinessReport prints the
  reason and omits NaN MDV lines.
- **Saved results keep their old linear weights**: a `PreTrendsPowerResults`
  saved before this release stores the old `|t - t_ref|` weights, which
  `power_at()` reuses; refit to get the signed weights for an interior
  reference or the exact elapsed time for sub-day labels.
- **Pre-trends power tier on an 80%-power benchmark**: a precomputed
  `PreTrendsPowerResults` at a target power other than 0.80 is tiered on the
  MDV recomputed at 0.80, and its `mdv_share_of_att` is that benchmark ratio.
  When the 80%-power MDV is 0 (the pretest rejects at least 80% of the time
  with no violation, e.g. NIS on 20 nearly independent pre-periods at
  `alpha=0.10`) the tier is `unknown`, `mdv_share_of_att` is None and the
  summaries name the benchmark test; a benchmark that is not finite or cannot
  be recomputed is also `unknown`. Each `ran` pre-trends power section gains
  `tier_target_power`, `tier_mdv`, `tier_max_abs_pre_violation`,
  `tier_pretest_form`, `tier_alpha`, `tier_n_pre_periods`, `tier_reason_code`
  and `tier_reason`, lifted with `target_power` into BusinessReport's
  `pre_trends` block. No schema-version bump (new nested keys; `tier` keeps
  its values).
- **Zero MDV is not informative**: `PreTrendsPowerResults.is_informative` is
  False when the MDV is 0 (also in `to_dict()`), and
  `sensitivity_to_honest_did()["mdv_in_ses"]` is NaN there instead of 0.
- **Rounding-level changes**: Wald and NIS power and MDV at ordinary `alpha`
  can differ from earlier releases in the last digits (the `isf` cutoffs).
- **BusinessReport keeps pre-trends power when the parallel-trends check is
  skipped**: with `DiagnosticReport(..., run_parallel_trends=False)`, the
  `pre_trends` block now carries the power fields (`power_status`, MDV, tier
  and the `tier_*` keys) instead of dropping them, and `full_report()` prints
  them.
- **Pre-trends power tier in its own sentence, naming its test**:
  `DiagnosticReport` and `BusinessReport` summaries report the pre-trends
  verdict and the power tier in separate sentences. The power sentence names
  the test and violation shape it was measured on, e.g. "Pre-trends power is
  measured on the NIS box test (normal cutoffs) on 5 pre-periods at alpha
  0.05 against a linear violation: that test is well-powered", and limits any
  detection claim to that test; BusinessReport's "Power tier" line names the
  test too. A Wald benchmark is named "joint Wald test (chi-square
  reference)", and a survey-design verdict names its F reference and
  denominator df, because the two references give different rejection
  cutoffs (two leads, alpha 0.05, 8 denominator df: 8.92 against 5.99 on the
  Wald-statistic scale). BusinessReport's no-rejection summary sentences now
  carry the verdict's p-value and, on a survey fit, that reference, as
  DiagnosticReport's do. When the requested target power is not 0.80,
  BusinessReport's full report also prints the 80%-power benchmark MDV and
  its max pre-period level deviation, which determine the tier (labelled in
  consecutive-period terms on a varying-base fit, where no tier is given).
  Its MDV lines also name the violation shape ("MDV, linear violation"), so
  the reader knows whether the MDV is a slope, a common shift, a final-period
  shift or a multiplier on custom weights.
  The default tier uses the NIS test while the reported pre-trends p-value
  is usually the joint Wald test, and the two can fall in different tiers
  (six independent leads with t-statistics 2, 0, 0, 0, 0, 0: joint Wald
  p = 0.677; at an effect of 8, NIS well-powered, Wald moderately powered).
  The summaries previously said "the test is well-powered" right after the
  Wald p-value.
- **No power tier on varying-base fits**: on a CallawaySantAnna / DMLDiD fit
  with `base_period="varying"` (the CallawaySantAnna default), or a container
  or precomputed result from one, `DiagnosticReport` and `BusinessReport` now
  give the pre-trends power tier `unknown` (`tier_reason_code="varying_base"`,
  new `tier_varying_base` key) for every violation shape. The pre-period
  coefficients are consecutive-period comparisons, so a power benchmark on
  them is a shift in those comparisons, not a level violation comparable with
  the effect: on seven independent unit-SE leads the NIS test has 80% power
  against a shift of 1.134 in every comparison, but a level gap of 1.134 that
  closes at the reference gives 41.6%, and the reports used to call such a fit
  well-powered. The summaries say power is not tiered and point to
  `base_period='universal'` where the design supports it and every cohort
  shares one reference event time; the MDV is still reported, as a magnitude
  along the violation pattern in consecutive-period comparisons (its largest
  pre-period shift labelled as such), and a zero 80%-power MDV is explained. BusinessReport's full report now also prints the
  pre-trends power skip reason when the parallel-trends check was skipped.
- **"Power was not assessed" instead of "limited power"**: when pre-trends
  power analysis did not run (or its benchmark cannot be recomputed), the
  `DiagnosticReport` and `BusinessReport` summaries now say pre-trends power
  was not assessed, keeping the caution that a non-rejection does not prove
  parallel trends. They previously said the test had limited power, a judgment
  nothing had measured. When the 80% benchmark is computed but the effect
  estimate is zero or not finite, they give the benchmark MDV and say power
  relative to the effect is not defined.
