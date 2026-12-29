### Fixed
- **`did_had_pretest_workflow(..., trends_lin=True)` names the trend-adjusted specification in its
  verdict**: the joint tests check outcomes adjusted for unit-specific linear trends, but the verdict
  read as if they had tested plain TWFE. When nothing is rejected it now says that TWFE with
  unit-specific linear trends is admissible and that TWFE without them was not tested, and a
  rejection names Assumption 7, or heterogeneity bias, with unit-specific linear trends. P-values,
  `all_pass` and the verdict with `trends_lin=False` are unchanged. Fixes #1354.
