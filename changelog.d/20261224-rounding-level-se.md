### Fixed
- **`CallawaySantAnna` and staggered `TripleDifference` no longer report inference from a standard
  error that is only rounding residue**: on an outcome the model explains exactly, the standard
  error came out near `1e-17` with a finite t-statistic, p-value and interval. A positive standard
  error of at most `1e-12` of the outcome's largest magnitude is now NaN with the rest of its
  inference, and one `RuntimeWarning` names the affected estimates. Point estimates are unchanged.
  (Where undefined survey degrees of freedom already make inference NaN, the standard error is left
  as computed.)
  This covers analytical and bootstrap inference, and the `CallawaySantAnna` jackknife, in `fit()`
  and in `aggregate()`; a withheld event time also leaves `vcov` and the simultaneous band. The other estimators follow
  (#1077 to #1082).
- **`diagnose_design(event_study=True)`** leaves such horizons out of the recorded placebo event
  studies too, so planned pre-trend power matches the fit it plans for. Before, a horizon whose
  standard error was rounding residue could give power 1 and a minimum detectable violation of 0.
- **`simulate_power`, `simulate_mde` and `simulate_sample_size`** count a replicate whose standard
  error was withheld this way (for example `sigma=0`) as a failed simulation, and raise
  `RuntimeError` when every replicate fails. Before, power was computed from arbitrary p-values.
- **`simulate_power`, `simulate_mde` and `simulate_sample_size` use a given `result_extractor` for
  every estimator** (#1091): it was ignored, without a warning, for estimators with a built-in
  profile, so the headline ATT was scored instead. Bias, RMSE and coverage still compare with the
  simulated effect, so ignore them when the extracted statistic has another true value (#1122).
