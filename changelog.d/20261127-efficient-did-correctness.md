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
- **Unsigned period or cohort labels in `EfficientDiD`.** `first_treat - anticipation`
  and `time - first_treat` wrapped around for unsigned integer columns, which
  bypassed the cohort guards and let an already anticipating cohort serve as a
  comparison (ATT 1.624 with `uint64` labels against 0.639 with `int64` in a
  probe). Unsigned columns are converted to signed integers on entry.
- **Integer period or cohort labels above `2**53` in `EfficientDiD`.** Cohort
  labels were copied to `float64`, which cannot tell `2**53 + 3` from
  `2**53 + 5`: distinct cohorts merged and an anticipating period could serve
  as a baseline (ATT 1.31 against 1.89 on the same panel with every label
  shifted by `2**53`, with no warning). Labels are now normalised on entry to
  `int64` or `float64`: integer labels stay integers and narrow floats are
  widened (`float32` rounds `g - 1` back to `g` from `2**24`), and every
  difference between a period and a cohort label is checked against exact
  arithmetic: when rounding would change an event-time bucket or a baseline
  lookup, integral float columns are converted to integers (a period was
  otherwise placed one event-study horizon early, or several horizons merged).
  Ordinary labels, decimals included, are unaffected. A fit does not depend on
  the label dtype, or on where the labels start as long as treatment periods
  stay positive. Labels that cannot be handled exactly raise a `ValueError`: a
  floating-point column beyond its dtype's exact integer range (`2**53` for
  `float64`, `2**24` for `float32`), integer labels of magnitude `2**62` or
  more, and fractional float labels for which such a decision would change.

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
