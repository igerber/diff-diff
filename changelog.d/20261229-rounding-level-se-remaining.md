### Behavioral Changes
- **`EfficientDiD`, `DMLDiD`, `ChainedDiD`, `SyntheticDiD`, `TROP`, `ChangesInChanges` and
  `TripleDifference` without `first_treat=` report no standard error that is only rounding
  residue** (#1080): a positive standard error of at most `1e-12` of the outcome's largest
  magnitude is NaN with its t-statistic, p-value and confidence interval, and one warning names
  the estimates. The estimates are kept. On an outcome without noise these fits reported
  p-values near 0 for effects of the size of a rounding error.
  - `EfficientDiD`, `DMLDiD` and `ChainedDiD` apply this to every group-time effect and in
    `aggregate()`; `ChangesInChanges` to every quantile effect, and a withheld one takes no part
    in the critical value of `uniform_bands()`.
  - `EfficientDiD.hausman_pretest()` leaves out event times at which the two fits differ by
    rounding only. It could reject parallel trends on data without noise.
  - `bootstrap_results.bootstrap_distribution` of `EfficientDiD`, `CallawaySantAnna`, `DMLDiD` and
    staggered `TripleDifference`, and `TROPResults.bootstrap_distribution`, are None when the
    overall standard error is withheld for this reason.
  - `DMLDiD.bad_control_summary()` judges the effects on the bad control by that column's own size.
  - `TROP(method="local")` on data without noise needs a smaller `tol` (for example `1e-10`):
    at the default its solver error is larger than the limit, and inference stays finite.
