### Fixed
- **`HeterogeneousAdoptionDiD` event studies measure elapsed time** (#1324): event times and the
  `trends_lin=True` adjustment counted periods by position. On unevenly spaced periods,
  `trends_lin=True` left part of each unit's trend in the estimates, with small standard errors;
  the same held for `joint_pretrends_test`, `joint_homogeneity_test` and
  `did_had_pretest_workflow`, which could reject wrongly. They now use differences of numeric
  period labels, and warn when the periods in the data are not evenly spaced (counting those of
  dropped cohorts too).
- **The joint pretests of `HeterogeneousAdoptionDiD` with `trends_lin=True` accept periods in the
  other byte order** (`joint_pretrends_test`, `joint_homogeneity_test`,
  `did_had_pretest_workflow`), as the fit does; they raised pandas' "Big-endian buffer" error.
- **`HeterogeneousAdoptionDiD` event studies accept whole-number periods stored as `object`** (input
  contract IC-13); they were refused as a column without an order.
- **`HeterogeneousAdoptionDiD` event studies accept run-end-encoded Arrow periods**, and so do the joint
  pretests and `did_had_pretest_workflow` with `trends_lin=True` (input contract IC-10); counting the periods raised `ArrowNotImplementedError`.

### Changed
- **Event-time labels of `HeterogeneousAdoptionDiD` on periods more than one apart**: periods 2010,
  2012, 2014, 2016 with treatment from 2014 are labeled `-4, 0, 2` instead of `-2, 0, 1`. The
  estimates do not change when the spacing is even. Code that selects a horizon by its number
  needs the new labels.
- **`HeterogeneousAdoptionDiD` event studies refuse fractional and very large period labels**
  (`2**53` or more in magnitude; input contract IC-11 and IC-19), and so do the joint pretests with
  `trends_lin=True`: number half-year or quarterly periods with whole numbers, for example
  `4 * year + quarter`, and `first_treat` the same way. Two-period fits are not
  affected.
- **`trends_lin=True` refuses dates and ordered categoricals as periods** in
  `HeterogeneousAdoptionDiD.fit()`, `joint_pretrends_test`, `joint_homogeneity_test` and
  `did_had_pretest_workflow` (`TypeError`; input contract IC-12 and IC-13). They have no
  elapsed time, and periods were taken as evenly spaced without a warning. Fits on evenly
  spaced dates or categories worked before: number the periods, and the treatment dates in
  `first_treat`, the same way. Without `trends_lin` nothing changes for them.
