### Fixed
- **`SyntheticDiD` checks an explicit `post_periods` list**: a repeated period now counts once
  (it counted twice), and a list that is not the end of the calendar raises `ValueError` (a treated
  period that was left out was used as a pre-treatment period). Both changed the estimate without
  naming the cause. `SyntheticControl` already did this. A list that starts after the true start of
  treatment cannot be detected; the docstring says so. (#1201)
