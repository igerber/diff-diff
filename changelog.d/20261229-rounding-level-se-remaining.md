### Behavioral Changes
- **`EfficientDiD`, `DMLDiD`, `ChainedDiD`, `SyntheticDiD`, `TROP`, `ChangesInChanges` and
  `TripleDifference` without `first_treat=` report no standard error that is only rounding
  residue** (#1080): a positive standard error of at most `1e-12` of the outcome's largest
  magnitude is NaN with its t-statistic, p-value and confidence interval, and one warning names
  the estimates. The estimates are kept. On an outcome without noise these fits reported
  p-values near 0 for effects of the size of a rounding error.
  - `EfficientDiD`, `DMLDiD` and `ChainedDiD` apply this to every group-time effect and in
    `aggregate()`; `ChangesInChanges` to every quantile effect, and a withheld one leaves the
    maximum behind the critical value of `uniform_bands()`.
  - `ChangesInChangesResults.uniform_bands()` now uses for its endpoints the scale its critical value
    was computed with, instead of the standard error. This changes the bands on ordinary data too:
    some get narrower, some wider. Before, a band could be too narrow. `sup_t_crit`, standard errors and
    pointwise intervals are unchanged. A result saved by an earlier version lacks that scale: its
    bands are NaN, with a warning to fit again.
  - `BusinessReport` names a `TROP` fit's inference as bootstrap also when its draws are gone, and
    says that there is no confidence interval when the fit has none.
  - `EfficientDiD.hausman_pretest()` leaves out event times at which the two fits differ by
    rounding only. It could reject parallel trends on data without noise.
  - `bootstrap_results.bootstrap_distribution` of `EfficientDiD`, `CallawaySantAnna`, `DMLDiD` and
    staggered `TripleDifference`, and `TROPResults.bootstrap_distribution`, are None when the
    overall standard error is withheld for this reason.
  - `DMLDiD.bad_control_summary()` judges the effects on the bad control by that column's own size.
  - `TROP(method="local")` is not reliably covered: on data without noise its solver error can be
    larger than the limit, and inference then stays finite. A smaller `tol` helps, but no value is
    guaranteed to be enough.
