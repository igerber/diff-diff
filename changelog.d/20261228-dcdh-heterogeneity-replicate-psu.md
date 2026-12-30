### Fixed
- **`ChaisemartinDHaultfoeuille(...).fit(heterogeneity=...)` with replicate weights gives no
  standard error when one PSU alone identifies the coefficient** (#1187): the coefficient is
  kept; its standard error, t-statistic, p-value and confidence interval are NaN, with the
  warning that `SurveyDesign(psu=...)` already gave. This happens, for example, when only
  switchers of one PSU have the covariate. The standard error was then about a fourth of the true
  spread of the coefficient, for JK1, JKn, BRR, Fay and SDR weights. Groups with the same
  replicate factors, up to rounding of the weights, count as one PSU. Replicate weights that are
  post-stratified or raked within a PSU are not recognized. Other results do not change.
