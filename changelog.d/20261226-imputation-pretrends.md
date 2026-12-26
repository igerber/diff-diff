### Fixed
- **`ImputationDiD` pre-trends when periods are more than one apart, such as two-year survey waves**: the
  reference period was fixed at event time -1, which then does not occur. The leads were measured from an
  arbitrary other lead, so a pre-trend could appear with the wrong sign, and `pretrend_test()` returned
  NaN. The reference is now the last event time before the treatment and its anticipation window that
  occurs in the data (-2 for two-year waves), and every event-study surface marks that row, also with
  `pretrends=False`. Without `balance_e`, yearly and two-year labels of the same data now give the same
  leads, standard errors and F test (`balance_e` still requires every integer event time in its window, and two-year
  labels do not have the odd ones): in the example of the issue the leads were -0.20, NaN, 0.32, 0.64, 0.96 with F = NaN and are
  now -1.16, -0.96, -0.64, -0.32, 0 with F = 88.0. Post-treatment effects are unchanged, and so are the
  leads where event time `-1 - anticipation` occurs, apart from the rules below. Fixes #1204.
  - Cohorts that share no pre-treatment event time with the others, such as two-year waves with cohorts
    treated in odd and in even years, form a group with its own reference period. Each reference row is
    marked (`reference_periods`; the scalar `reference_period` is then None), and a warning names the groups:
    compare leads within a group only. Before, the leads of one group were measured from an arbitrary lead
    and the test was NaN. In an example with a rising pre-trend, the leads at -8, -6, -4 and -2 were NaN,
    0.37, 0.33 and 0.69 and are now -0.69, -0.32, -0.36 and 0 (reference), with F = 5.0.
  - With `balance_e`, the reference is taken from the cohorts that are balanced. It moves only when none
    of them is observed at -1.
  - In a survey fit, an event time that occurs only on rows of weight zero (a subpopulation) is no longer
    a lead. Such leads were NaN and made `pretrend_test()` NaN.
- **`ImputationDiD`: `pretrend_test()` of an earlier result used the data of the latest fit**: after a
  second `fit()` with the same estimator, or `set_params()`, the first result returned the test of the new
  data or settings without a warning (p = 0.74 instead of 4.5e-10 in the example of the issue). A result
  now uses its own fit. It no longer refers to the estimator, so its pickle no longer includes the
  estimator and its later fits. A result pickled before 3.9 has to be fitted again for this test, as
  for `aggregate()`. Fixes #1203.
- **`ImputationDiD`: `pretrend_test()` with more leads than the clusters or survey PSUs can support**: the
  covariance of the leads is then singular, and the test returned rounding error, such as F = 6e17 and
  p = 2e-18 for 11 leads and 3 clusters. `f_stat` and `p_value` are now NaN, with a warning that gives the
  number of leads and of clusters or PSUs. The test also warns when a lead has no variance, as with a single
  survey PSU; it returned NaN without saying why. Pass a smaller `n_leads`. The single leads are unchanged, and so
  is every test whose covariance passes the numerical rank check.
- **`ImputationDiD` and `TwoStageDiD`: `aggregate("event_study", balance_e=...)` in survey fits with weights
  of zero**: rows of weight zero could make a cohort count as balanced, or extend the horizons that every
  cohort must cover. Only rows of positive weight count now. With or without a survey design, when the
  last horizon is before `-balance_e` (treated units seen in the anticipation window only), every cohort
  counted as balanced; now none does, with the existing warning.
- **`TwoStageDiD` event studies when periods are more than one apart**: the table marked a reference row at
  event time -1 that does not occur, next to the row of the last pre-treatment period. That period is now
  the reference row, as on yearly data. The other rows are unchanged.
  A lead that occurs only on survey rows of weight zero is left out.
- **`ImputationDiD` leads with a variance of rounding error only**, as with one cluster per arm: SE,
  t-statistic, p-value and interval of the lead and the joint test are now NaN with a warning; before, the
  test returned values such as F = 3e31. The estimates are unchanged. To tell such a variance from a real
  one on unbalanced panels, the lead regression removes the fixed effects more precisely. On the
  panels tested with outcomes of ordinary size, leads and standard errors move by about 1e-10 or less,
  relative; with an outcome of about 1e-12 in size, a standard error moved by 3.5%, to the correct value.
  On rotating panels with a short overlap it can still go unnoticed (#1133).
- **`ImputationDiD.pretrend_test()` with a survey design without degrees of freedom** (one PSU in every
  stratum and `lonely_psu="adjust"`): `f_stat` is now NaN with a warning; before, a number was returned next
  to a NaN p-value, which could be rounding error only (F = 1e21).
- **`plot_event_study` on a result whose event study has several reference rows**: every reference row is
  drawn hollow and without an interval, as already for an `EventStudyResults` container; only the first one was.
