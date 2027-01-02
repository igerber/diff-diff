### Behavioral Changes
- **`CallawaySantAnna` and `DMLDiD` weight cohorts by their size on unbalanced panels too**: without
  `cluster=` and `survey_design=`, the overall ATT and the event study weighted each (group, time)
  cell by the units left in it, so a cohort that lost observations lost weight, and the standard
  error belonged to other weights. They now use the number of units of each cohort, as with
  `cluster=`, as in Callaway & Sant'Anna (2021) and as in R `did`. This changes the overall ATT, the
  event study and their inference (analytical, multiplier bootstrap and jackknife) when rows,
  outcomes or covariates are missing; `cluster=` with the unit column now averages
  the same estimated cells with the same weights (it still leaves out cells with fewer comparison
  units than regression coefficients, which a fit without it keeps). In a simulation with effects 1 and 3 in which one cohort loses 45% of its
  rows and the other 15%, the mean overall ATT was 2.22 and is 1.82, against 1.81 without losses.
  - The ATT(g,t) cells and the estimates by cohort do not change; the jackknife now counts every
    unit of a cohort, so its standard errors for them can. Complete panels, `panel=False`,
    `allow_unbalanced_panel=True` and survey designs give the same results as before.
  - `aggregate("total")` now raises `NotImplementedError` without `cluster=` too when a treated unit
    is missing from a cell that the overall ATT uses: the overall ATT times the number of treated
    observations is then not their total effect.
  - Refit results of unbalanced panels that were saved with an earlier version before calling
    `aggregate()` on them: their stored estimates and jackknife replicates have the old weights.

### Fixed
- **`BusinessReport` and `DiagnosticReport` on `CallawaySantAnna` fits with `anticipation`**: the
  description of the overall ATT named the cells `t >= g`; it averages the cells from
  `g - anticipation` on.
