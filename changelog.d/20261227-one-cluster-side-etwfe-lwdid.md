### Behavioral Changes
- **`WooldridgeDiD` and `LWDiD` give no standard error when one side is a single cluster or unit**
  (#1133): the estimate is kept; its standard error, t-statistic, p-value and confidence interval
  are NaN, with a warning that names the estimates and the side. With one treated and 20
  comparison units and no effect, their standard errors were about a fifth of the true spread.
  - Every ATT(g, t), cohort, event time and the overall effect (`WooldridgeDiD`: calendar periods
    too) is judged on its own. The cells of a cohort with one unit are withheld; an average that
    also rests on other treated units keeps its standard error (not in `LWDiD` with `"hc2"` or `"hc3"`). One period in which a single unit is left to compare
    with is enough to withhold the averages that contain it.
  - `WooldridgeDiD`: all three methods, every variance option and the bootstrap, and
    `aggregate()`. A survey PSU that the design fixes is exempt.
  - `LWDiD`: `hc1`, `cluster=`, `ipw` and `dr`, the unit bootstrap of a common-timing fit (also
    with `vcov_type="classical"`) and `wild_cluster_bootstrap()`. `vcov_type="classical"` without
    a bootstrap keeps its inference, which assumes normal errors with equal variance on both sides,
    and `randomization_test()` is unchanged. In staggered fits it keeps the inference of every
    cell, but of an average over cells only if they all have the same units: with 30% of the
    comparison rows after treatment missing, 1 treated and 20 comparison units had p < 0.05 in 11%
    of panels without an effect. `control_group="never_treated"` gets the overall effect from one
    regression (`rolling="demean"` or `"detrend"`, no covariates), which is not affected if it drops no unit. The default is `hc1`, so a fit with one treated unit
    now needs `vcov_type="classical"` for a p-value.
