### Behavioral Changes
- **`EfficientDiD` gives no standard error when one side is a single cluster or unit** (#1133): the
  estimate is kept; its standard error, t-statistic, p-value and confidence interval are NaN, with a
  warning that names the estimates and the side. This holds for the analytical and bootstrap
  inference, with covariates, `cluster=` and survey designs, for ATT(g, t), the overall effect and
  `aggregate()`. With one treated and 20 never-treated units and no effect, the mean standard error
  was 0.25 against a true spread of 1.40.
  - With `pt_assumption="all"` (the default), every cohort with an untreated period after the first is a comparison
    for all estimates, and the efficient weights favour a cohort of one unit. One such cohort
    therefore withholds the inference of the whole fit; the warning names it.
    `pt_assumption="post"` withholds only the estimates that rest on that cohort alone.
  - `EfficientDiD.hausman_pretest()` is `"inconclusive"` when a compared cohort or the comparison
    side is a single cluster or unit. With one treated unit it rejected in 92% of panels without
    an effect.
  - Two or three units on a side, one unit with a dominating weight, and a covariate value that only
    one comparison unit holds still give standard errors that are too small. Replicate-weight fits
    are not checked.

### Fixed
- **`LWDiD` checks a cluster column whose name is an empty string** like any other: treated units in a
  single cluster withhold the standard error there too.
