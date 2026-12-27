### Fixed
- **`WooldridgeDiD(method="logit")` with groups that have only one outcome value** (all 0 or all 1,
  such as never-treated units without any event), or that a covariate splits into zeros and ones
  without error: the fit reported ATTs that the data do not identify, and standard errors that
  depended on the solver's iteration limit (from 0.07 to 7e5 in one example). As in the Poisson
  fit, `fit()` now raises `ValueError` naming the cells whose counterfactual is not identified.
  When all are identified, it warns and reports the ATTs with standard errors that use only what
  the data determine. The fit also raises if all outcomes with positive weight are 0, or if all are
  1. Other logit fits are unchanged to the last digit (#1090), except those of the next entry.
- **`WooldridgeDiD` without covariates (logit, Poisson, and OLS with `vcov_type="classical"`,
  `"hc2"` or `"hc2_bm"`) on an unbalanced panel where no comparison observations connect a cell with
  its cohort's periods before treatment**: the reported ATT was not identified and depended on which
  cohort or period effect was dropped as collinear, with only a rank warning, or none with
  `rank_deficient_action="silent"`. `fit()` now raises `ValueError` naming the cells, as fits with
  covariates already did. Fits that demean the data (the default OLS fit) refuse when the demeaned
  columns show the tie. When demeaning converges slowly it can stay hidden, as before: the fit then
  reports an ATT that is not identified, usually with an enormous standard error, but with a small
  one if the outcome has almost no noise.
- **`WooldridgeDiD(cohort_trends=True)` with a covariate that has a time trend, such as age**:
  `cohort_trend_coefs` reported a slope that the data cannot determine and that changed with the
  covariate's units. It is now NaN, and a warning names the cohort. The ATTs are unchanged (#1071).
- **`WooldridgeDiD(cohort_trends=True)` when a cohort has fewer than two pre-treatment periods with
  comparison units**: its trend, and so its ATTs, are not identified, but the fit reported them
  (-6.2 instead of 2 in one example, with only a rank warning). It now raises `ValueError` naming
  the cells, as it already did in fits with covariates.
- **`WooldridgeDiD(method="poisson")` refused some identified ATTs** ("it cannot be determined
  numerically whether the model has a finite estimate"): with groups of only zero counts and a
  covariate that varies at least 50 times less before treatment, a treated covariate value on or
  near the edge of the range of the zero counts could raise, depending on the row order. Such
  close cases are now decided in exact arithmetic, except ties within an estimated rounding error
  of at most `1e-10`, which count as identified as before. A covariate that varies about 10,000
  times less is still refused (#1116).
- **`WooldridgeDiD(method="poisson")` with groups of only zero counts could, rarely, report an ATT
  that is not identified**: SciPy's `nnls` (seen in 1.18) sometimes returns weights that miss the
  target and reports a distance of zero. The distance is now recomputed, and another search is
  used when the two disagree.
- **`WooldridgeDiD` reported p = 0 when the standard error was only rounding residue** (an outcome
  that the model explains exactly, or a variance that is zero by construction, such as a logit or
  Poisson fit in which the counterfactual is exactly 0 and all treated units share one cluster).
  A positive standard error of at most `1e-12` of the outcome's largest magnitude is now NaN,
  with its t-statistic, p-value and interval, and a `RuntimeWarning` names the estimates, as in
  `CallawaySantAnna`. This applies to all three methods, in `fit()` and in every `aggregate()`
  level, to estimates that would otherwise report a p-value. The ATTs are unchanged. The bootstrap standard error is not screened. With a covariate,
  rounding can leave more than the cutoff when all treated units share one cluster; a clustered
  standard error is not reliable there in any case (#1133).
