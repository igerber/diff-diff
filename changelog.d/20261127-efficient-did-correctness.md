### Fixed
- **`EfficientDiD` under `pt_assumption="all"` now combines its moments with the
  efficient weights, which restores the size of `EfficientDiD.hausman_pretest`
  in the single-cohort designs simulated.**
  The estimator stacked one never-treated moment per baseline period. Those
  moments are all the same long difference-in-differences against the first
  period, and the covariance formula applied to them (Eq 3.12 of Chen,
  Sant'Anna & Xie 2025) omits the cross-covariance between their two
  never-treated terms, so the weight matrix was wrong wherever a never-treated
  comparison entered. Point estimates stayed consistent, but the weights were
  not the efficient ones, and the Hausman pretest, which relied on that
  efficiency, was miscalibrated: on simulated panels where PT-All holds (three
  periods, one cohort, independent errors) its statistic averaged 0.667 where 1
  is expected and a 5% test rejected 1.7% of the time (0.96 and 4.3% now). The
  never-treated comparison now enters as a single moment, for which the formula
  is exact. On
  the paper's HRS application the fit is within 0.002 published standard errors
  of every Table 6 estimate (0.0257 before).
- **`EfficientDiD` standard errors with `covariates=` no longer grow with the
  size of the effect.** Per-unit scores were centred on the scalar ATT where
  the paper's Eq 3.10 subtracts `(G_g / pi_g) ATT(g, t)`. The two centrings
  share a mean but differ unit by unit, adding `ATT^2 (1 - pi_g) / pi_g` to the
  variance: on a noiseless constant-effect panel with an ATT of 2 and 100 + 100
  units the standard error was 0.1414 where the no-covariate fit and
  `CallawaySantAnna(estimation_method="dr")` give 0; with an ATT of 10 and unit
  noise, 0.72 against 0.21. Analytical and bootstrap standard errors, event-study
  and group aggregates and the Hausman pretest were all affected, under PT-All
  and PT-Post. Point estimates were not.
- **`EfficientDiD` no longer estimates a cohort that has no pre-treatment
  period under `pt_assumption="all"`.** A cohort with
  `g - anticipation <=` the first period has no untreated baseline. PT-Post
  already dropped such a cohort with a warning; PT-All fitted it against a
  baseline that was not one and returned estimates with no warning (near 0
  against a true effect of 2 in a probe). It is now dropped with a
  `UserWarning` in the same way, and the Hausman pretest compares the same
  cohorts on both sides on a regular panel.
- **`EfficientDiD` label arithmetic is exact.** Relative times and baseline
  periods were computed with native arithmetic on the period and cohort labels,
  which is not reliable: unsigned labels wrapped around (ATT 1.624 with
  `uint64` labels against 0.639 with `int64` in a probe), integer labels above
  `2**53` were copied to `float64` and merged cohorts (ATT 1.31 against 1.89 on
  the same panel shifted by `2**53`), differences of large or fractional float
  labels rounded onto the wrong event-study horizon, and a baseline computed in
  two rounded steps could match a period it was not equal to (ATT -7.84 with
  `p = 0` in a probe). Every label difference and cross-column comparison is now
  computed on exact numbers (`diff_diff.utils.exact_label` and companions), so a
  fit does not depend on the label dtype, or on a relabelling that preserves the
  exact differences between labels and keeps treatment periods positive (adding
  an integer to integer labels, for instance). Integer and floating-point
  label columns, fractional values included, are unaffected. `aggregate("total")` counts the cells its ATT was
  built from, which a fit now records. A floating-point label column beyond its dtype's exact integer
  range (`2**53` for `float64`, `2**24` for `float32`) raises a `ValueError`,
  as does a missing or infinite period label. So does any label column whose
  conversion to `int64`/`float64` would change a label: extended-precision
  (`np.longdouble`) values `float64` cannot represent, and object, text, bytes
  or `Decimal` columns holding a number neither type holds exactly (`"0.1"` as
  text, `Decimal("1e-400")`, a Python integer above `2**53` beside a float).
  Such a fit used to go ahead on the rounded labels, which could merge two
  cohorts or turn a finite adoption date into a never-treated marker. Convert
  the column to a numeric dtype first if the nearest `float64` is what you
  mean. A datetime, timedelta or period label column with a missing value
  (`NaT`) raises as well (the missing label used to become the earliest
  period), and so does a complex one.
- **`EfficientDiD.hausman_pretest` no longer depends on PT-All being exactly
  efficient in the sample.** The variance of the PT-Post minus PT-All contrast
  is now estimated from the paired influence-function differences, the
  alternative estimator of footnote 21 in Chen, Sant'Anna & Xie (2025). Eq A.2
  writes the variance as the difference of the two covariances, which is the
  same matrix only under exact efficiency; the
  default `omega_ridge`, `cluster=` and aggregation over cells each break that
  in a finite sample. On null panels whose first two periods are nearly
  collinear the old form averaged 0.20 with no rejections at the 5% level (0.99
  and 4.6% now); with treatment assigned by cluster the pretest now rejects 6.4%
  of the time. The estimated variance is positive semidefinite by construction,
  so the negative-eigenvalue warning is gone; the degrees of freedom are its
  effective rank (at most the number of post-treatment horizons). On staggered designs the
  pretest is conservative (about 3% rejections at the 5% level in simulation),
  as the old form also was; see the REGISTRY Hausman Note.

- **`EfficientDiD.hausman_pretest` compares the same cohorts on both sides.**
  When periods have gaps, PT-Post can drop a cohort that PT-All keeps, and the
  pretest then contrasted event studies of different cohorts (on a panel with
  one missing period and cohort effects of 6 and 2 the contrast was 1.9 where
  PT-All held). It now aggregates only the group-time cells both fits estimate
  and warns, naming the cohorts left out; when one side can estimate nothing it
  returns the inconclusive result with a warning instead of raising.

- **`EfficientDiD` no longer builds inference on floating-point residue.** When
  a statistic has no sampling variation (a deterministic panel, or contributions
  that cancel exactly within every unit or cluster) its standard error is
  roundoff, near 1e-17 instead of 0, and the t-statistic was noise: a noiseless
  panel with a true effect of 0 could report `p < 0.01`, analytically and under
  the bootstrap. Every standard error is now tested before it is reported: it is
  residue when `se * sqrt(n)` is at most `1e4` machine epsilons times the
  largest outcome magnitude. A residue standard error is reported as 0 on the
  analytical path and as NaN under the bootstrap, and the t-statistic, p-value
  and confidence interval are NaN in both cases, for cells, the overall ATT,
  event-study and group aggregates; the Hausman pretest is inconclusive; a
  warning says what was affected. A standard error that is NaN because the
  survey design supports no variance stays NaN. Sampling noise as small as 1e-9
  of the outcome scale keeps its inference. The test is a shared helper,
  `diff_diff.utils.se_is_roundoff`; the other influence-function estimators do
  not use it yet.

- **`EfficientDiD` refuses cohort labels that belong to no group.** A missing or
  negative `first_treat` is neither a treatment period nor one of the
  never-treated markers (0, `inf`); such units stayed in the sample but entered
  no estimate, with no warning. They now raise a `ValueError`, as in
  `ContinuousDiD` and `DMLDiD`.

### Behavioral Changes
- **`EfficientDiD` results change.** Under PT-All, point estimates and standard
  errors move slightly on every path (a 300-unit, 10-period example: ATT 1.9808
  to 1.9797, SE 0.0366 to 0.0362); PT-Post point estimates do not move. With
  `covariates=`, standard errors change under both assumptions, typically
  falling, and by more the larger the effect. `results.efficient_weights`
  vectors are shorter and start with the never-treated moment.
  `hausman_pretest` statistics and degrees of freedom change, so its
  `recommendation` and the parallel-trends verdict `DiagnosticReport` derives
  from it can change; it no longer emits the negative-eigenvalue warning, and it
  returns a NaN statistic when PT-All and PT-Post coincide. A cohort
  with no pre-treatment period contributes no cells under PT-All. Results and
  design locks saved by an earlier release keep their old numbers until they
  are refitted or re-run.
- **Post-fit aggregation of an `EfficientDiD` result saved by an earlier
  release can now ask for a refit.** Such a result has no record of the cells
  its estimates were built from, and `aggregate("total")`, `aggregate("group")`
  and `aggregate("event_study")` (analytical or bootstrap replay) have to decide
  that from the labels. With integer period and cohort labels of ordinary size
  the earlier release's label arithmetic was exact and nothing changes. With
  fractional labels and `anticipation > 0`, labels of mixed precision that do
  not all fit the narrowest one, or labels near the limits of their dtype, which
  cells were selected depended on the NumPy version that ran the fit; those
  three levels then raise a `ValueError` instead of reporting an aggregate that
  might be built from other cells than the estimates stored beside it. The
  event study also asks for a refit for any fractional labels (its horizons
  were truncations of rounded differences); the total and the group aggregation
  of single-dtype fractional labels without anticipation are unchanged.
  `aggregate("simple")` always relays the stored row.
