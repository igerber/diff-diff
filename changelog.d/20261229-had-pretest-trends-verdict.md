### Fixed
- **`did_had_pretest_workflow(trends_lin=True)` verdict names the trend adjustment.** The joint tests
  then check outcomes net of unit-specific linear trends, but the verdict read "TWFE admissible under
  Section 4 assumptions", as without the adjustment. It now says that only TWFE with unit-specific
  linear trends is admissible, and a rejection names the trend-adjusted assumption. Test statistics,
  p-values and `all_pass` are unchanged. Fixes #1354.
