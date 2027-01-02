### Behavioral Changes
- **`EfficientDiD(cluster=..., n_bootstrap=...)` standard errors are no longer too small with few clusters**
  (#1445): the multiplier bootstrap now centers its draws and applies the `n/(n-1)` factor, as the
  analytical standard errors do. They were too small by about `sqrt((n-1)/n)` for `n` clusters: 13%
  with 4 clusters, 6% with 8, 1% with 40. Estimates do not change; bootstrap standard errors, p-values
  and intervals do.
  - The same correction applies to `EfficientDiD` and `ContinuousDiD` bootstraps under a survey design
    with weights only, where `n` is the number of units (0.4% with 120 units).
  - `aggregate("event_study")` and `aggregate("group")` on such an `EfficientDiD` bootstrap result saved
    by an earlier version ask for a refit, because new draws would not match its stored standard errors.
