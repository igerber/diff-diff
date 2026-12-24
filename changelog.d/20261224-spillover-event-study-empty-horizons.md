### Behavioral Changes
- **`SpilloverDiD(event_study=True)`: leads use only untreated, unexposed rows**: a future adopter
  already exposed to an earlier cohort's spillover entered both a lead and a ring coefficient.
  When spillovers differed within a ring, the lead absorbed part of the difference, the ring
  coefficient missed the ring's average and the parallel-trends check rejected under common
  trends. Such rows now enter only the ring coefficients. Lead and ring estimates change for every
  fit that has exposed future adopters in an estimated lead bin, even when spillovers are equal.
  Post-treatment horizon estimates and `att` do not change; their standard errors can change
  slightly through the parameter count when a lead becomes empty. A lead whose rows are all
  exposed is reported with `coef=NaN` and `n_obs=0`, with a warning.

### Fixed
- **`SpilloverDiD(event_study=True)`: horizons emptied by sample filtering no longer turn `att` into NaN**:
  when a baseline-treated cohort was dropped, or `SurveyDesign.subpopulation()` excluded a cohort,
  post-treatment horizons left without rows made the scalar `att` NaN (and raised under
  `rank_deficient_action="error"`) although every other horizon was estimated. Lead, horizon and
  ring columns without rows are now dropped before the fit with a warning that names them; their
  rows stay in the output with `coef=NaN` and `n_obs=0`, they no longer appear in `coefficients`,
  and `att` averages the post-treatment horizons that have rows. Per-horizon estimates and
  standard errors are unchanged. A horizon with rows but no finite coefficient still gives
  `att = NaN` with a warning.

### Documentation
- **`SpilloverDiD` survey x Conley variance**: the Methodology Registry's reduction formulas now
  state the centering set and the survey multiplier of each term (`G_t/(G_t-1)` per period for the
  spatial term, the panel-wide `G/(G-1)` for the serial term) and the single-PSU rules. The
  computed standard errors are unchanged.
