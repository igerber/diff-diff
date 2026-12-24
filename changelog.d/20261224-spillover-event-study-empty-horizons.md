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
