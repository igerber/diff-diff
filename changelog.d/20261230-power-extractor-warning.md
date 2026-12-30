### Fixed
- **`simulate_power` warns when a custom `result_extractor` is passed**: `bias`, `rmse` and
  `coverage` compare its output with the simulated effect, which is wrong for a statistic that
  estimates something else, such as a pre-treatment horizon. They were reported without any
  warning. The numbers themselves are unchanged. Fixes #1122.
