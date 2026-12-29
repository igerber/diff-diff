### Behavioral Changes
- **`ImputationDiD` and `TwoStageDiD` give no standard error when one side is a single cluster or
  unit** (#1133): the estimate is kept; its standard error, t-statistic, p-value and confidence
  interval are NaN, with a warning that names the estimates and the side. With one treated and 20
  comparison units and no effect, their standard errors were about a fifth of the true spread.
  - The overall ATT, every event time and every cohort are judged on their own, in `fit()` and in
    `aggregate()`, with and without a bootstrap. The standard errors of a cohort with one unit are
    withheld; an average that also rests on other treated units keeps its own, if both of its
    sides then rest on several clusters and units. One treated unit and period that only a single comparison unit can be
    compared with is enough to withhold the averages that contain it. A survey PSU that the design fixes is exempt, and fits with replicate weights
    are not checked.
  - Leads before treatment are judged in the same way. `ImputationDiDResults.pretrend_test()` returns
    NaN for `f_stat` and `p_value` when it includes such a lead; with one treated or one comparison
    unit it rejected in about 90% of panels without a pre-trend. With one PSU on a side and a survey
    design without degrees of freedom, the lead's standard error is now NaN too.
  - `TwoStageDiD` leads that the unit and period effects absorb are zero by construction. They were
    reported with a p-value of 0 and now have no inference.
