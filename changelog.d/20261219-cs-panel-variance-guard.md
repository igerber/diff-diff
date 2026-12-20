### Fixed
- **`CallawaySantAnna` no longer reports a falsely small standard error on panel cells
  whose sampling variance it cannot estimate**. Each group's influence-function
  component is centered within the group, so outcome variation confined to one sampling
  unit (a unit, or a cluster under `cluster=` or a survey PSU) that the group's fit
  absorbs never reached the standard error. On two-period panels (120 replications) the
  reported mean SE against the sampling SD of the ATT was 0.14 against 1.81 with one
  comparison unit, 0.14 against 1.06 with 100 comparison units in one cluster, 0.51
  against 1.16 with a treated cohort in one cluster, and 0.16 against 0.74 under each of
  `reg`, `dr` and `ipw` with a comparison covariate constant within two comparison
  clusters, with no warning. On the default panel route such a cell now keeps its point
  estimate, and its standard error, t-statistic, p-value and confidence interval, and
  those of every aggregate over it, are NaN under the analytical path and the multiplier
  bootstrap, with one warning naming the cells. This applies when the comparison group
  has fewer than two positive-weight units or all of them in one cluster, when the
  treated cohort has two or more units all in one cluster, or when the comparison
  covariate design puts a unit or a cluster at leverage 1: the design of the outcome
  regression of `reg` and `dr`, and under `ipw` the same check as a conservative proxy
  for what the propensity correction absorbs (skipped when the propensity fit falls back
  to the unconditional propensity). With fewer comparison units than regression
  parameters, `dr`, `reg` with a survey design or `cluster=`, and `reg` with
  `rank_deficient_action="error"` still raise instead of fitting the cell, as before
  (plain `reg` fits the reduced design). Strata of zero design variance (certainty or
  full census) are exempt, and the cluster jackknife, which builds its standard errors
  from refits, is unchanged. The `panel=False` and `allow_unbalanced_panel=True` routes
  already applied the same rule to `reg` and `dr`, and now apply it to `ipw` as well
  (mean SE 0.15 against a sampling SD of 0.70 on repeated cross-sections with a
  covariate constant within each of two comparison clusters).
- **A categorical unit column with unused categories no longer adds a phantom unit on
  pandas < 3.** Estimators that check one row per unit and period on entry now drop the
  unused categories first, as do `ContinuousDiD` after it drops zero-dose treated units
  and the balance check of `decompose_twfe_weights`. Before, `CallawaySantAnna` with a
  survey design gained an all-missing unit whose missing PSU was counted as another PSU,
  so a four-PSU design with `fpc=5` could be read as a census: the variance rule above
  was skipped (a finite cell SE of 0.096 where plain labels give NaN with the warning),
  the overall SE was NaN, and the multiplier bootstrap raised `ValueError`.
  `ContinuousDiD` with a zero-dose treated unit and `decompose_twfe_weights` refused
  such balanced panels as unbalanced.

### Behavioral Changes
- **`CallawaySantAnna` panel fits that hit the variance rule above change from a finite
  SE to NaN inference with a warning.** With `cluster=`, a comparison group or a treated
  cohort of two or more units that sits in one cluster is now NaN, and covariates that
  encode cluster membership (state dummies with `cluster="state"`, for instance) now
  withhold inference on every cell they enter, under `reg`, `dr` and `ipw` alike, on
  both the panel and the repeated-cross-section routes. A fit with fewer comparison
  units than covariate columns on the vectorized `reg` route is also now NaN.
- **A treated cohort of a single unit keeps its standard error but now warns that it is
  usually understated**, together with the standard errors of every aggregate over its
  cells: that unit's own sampling variance is not in the influence function (mean SE
  0.16 against a sampling SD of 1.67 in the same simulation). When the unit also enters
  other cells as a comparison unit or shares a cluster with comparison units the error
  can go either way, which the warning says. The castle-doctrine and divorce-law panels
  have such cohorts, so their fits now show this warning.
