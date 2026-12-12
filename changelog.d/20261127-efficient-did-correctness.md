### Fixed
- **`EfficientDiD` under `pt_assumption="all"` now combines its moments with the
  efficient weights, and `EfficientDiD.hausman_pretest` is close to its nominal
  size on single-cohort designs.**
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
  is exact. On the paper's HRS application the fit is within 0.002 published standard errors
  of every Table 6 estimate (0.0257 before).
- **`EfficientDiD` standard errors with `covariates=` no longer grow with a
  constant effect.** Per-unit scores were centred on the scalar ATT where
  the paper's Eq 3.10 subtracts `(G_g / pi_g) ATT(g, t)`. The two centrings
  share a mean but differ unit by unit, adding `ATT^2 (1 - pi_g) / pi_g` to the
  variance: on a noiseless constant-effect panel with an ATT of 2 and 100 + 100
  units the standard error was 0.1414 where the no-covariate fit and
  `CallawaySantAnna(estimation_method="dr")` give 0; with an ATT of 10 and unit
  noise, 0.72 against 0.21. Analytical and bootstrap standard errors, event-study
  and group aggregates and the Hausman pretest were all affected, under PT-All
  and PT-Post. Point estimates were not. A constant effect now leaves the
  standard error unchanged; effect heterogeneity across units still adds
  variance, as it should.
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
- **`EfficientDiD.hausman_pretest` no longer depends on PT-All being exactly
  efficient in the sample.** The variance of the PT-Post minus PT-All contrast
  is now estimated from the paired influence-function differences, the
  alternative estimator of footnote 21 in Chen, Sant'Anna & Xie (2025). Eq A.2
  writes it as the difference of the two covariances, which is the same matrix only under exact efficiency; the
  default `omega_ridge`, `cluster=` and aggregation over cells each break that
  in a finite sample. On null panels whose first two periods are nearly
  collinear the old form averaged 0.20 with no rejections at the 5% level (0.99
  and 4.6% now); with treatment assigned by cluster the pretest now rejects 6.4%
  of the time. The estimated variance is positive semidefinite by construction,
  so the negative-eigenvalue warning is gone and the degrees of freedom are its
  effective rank. The rank cutoff is now relative to the two estimators' own
  variances instead of an absolute `1e-15` (on a near-collinear panel the
  absolute cutoff turned a rejection into an inconclusive result at outcome
  scale `1e-4`). The weight solvers' own absolute guards are unchanged and can
  still move the rank under rescaling (tracked in `TODO.md`). A contrast
  in a direction with no estimated sampling variation is no longer ignored:
  the pretest warns and is inconclusive (it recommended PT-All at
  `p = 0.999996` on a clustered panel whose untested contrast was 1.4). On staggered designs the
  pretest is conservative (about 3% rejections at the 5% level in simulation),
  as the old form also was; see the REGISTRY Hausman Note.
- **`EfficientDiD.hausman_pretest` compares the same cells on both sides.** When
  periods have gaps, PT-Post can drop a cohort that PT-All keeps, and each side
  was aggregated over its own cohorts, contrasting two different estimands (a
  difference of 1.9 on a panel where PT-All held). Both sides now aggregate only
  the cells both fits estimate, with a `UserWarning` naming the cohorts left
  out. When one side can estimate no cell at all the pretest returns an
  inconclusive result with a warning instead of raising.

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
