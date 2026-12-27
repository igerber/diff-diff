### Fixed
- **`ContinuousDiD`: standard errors that are only rounding residue no longer give inference.** On
  an outcome without noise, ATT(d), ACRT(d), the overall ACRT, the overall ATT and the event study
  could report a standard error near `1e-16` with a p-value near 0 and no warning. A positive
  standard error of at most `1e-12` of the outcome's largest magnitude (for ACRT, in outcome units
  per dose) is now NaN, with its p-value and interval, and one `RuntimeWarning` names the estimates.
  Point estimates do not change. Applies with and without the bootstrap and to
  `aggregate("event_study")`; other estimators already follow this rule (#1080).
