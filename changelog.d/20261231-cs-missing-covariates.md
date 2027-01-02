### Added
- **`CallawaySantAnna` warns about poor overlap** (`ipw`, `dr`): one warning names the cells in which at
  least half of the treated units have a covariate value outside the range of the comparison units used,
  also when those units left because of a missing covariate. Estimates do not change.

### Fixed
- **`CallawaySantAnna` with missing covariates**: one unit with a missing covariate made a whole
  (group, time) cell, and often the whole fit, lose its covariate adjustment, with a warning. In a
  simulated panel with a true effect of 1, one such comparison unit moved the ATT from 0.97 to 1.65.
  Now only that unit is left out of the cells that need the value (of the sample, if it has no
  complete row), as R's `did` leaves it out, and one warning gives the counts. What changes (#1460):
  - Estimates of every fit that gave the old warning, and of fits with
    `allow_unbalanced_panel=True` in which a covariate is missing in any period: those rows are now
    dropped first, as in R.
  - A cell with no treated or no comparison unit left is NaN and named in the warning. A covariate
    recorded only once, for example at baseline, has to be filled into every period.
  - Such data can now be refused: a cohort with no complete covariates at its universal base period,
    a covariate with no value at all, `attgt_weights()` on a fit in which a unit left a cell, and
    `aggregate("total")` with `cluster=` when a treated unit left one.
- **`CallawaySantAnna` with fewer comparison units than coefficients in a cell**: `dr`, and `reg`
  with `cluster=` or a survey design, stopped the whole fit. Only that cell is now NaN, with
  `skip_reason="non_finite_regression"`. With a survey design only units with a positive weight
  count, so a cell that units of weight zero lifted above the limit is NaN too. `rank_deficient_action="error"` still raises.
