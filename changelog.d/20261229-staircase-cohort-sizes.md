### Fixed
- **`plot_staircase(results=...)` counts each unit once on unbalanced panels**: with
  `CallawaySantAnna(base_period="universal", allow_unbalanced_panel=True)` and missing outcomes, the
  plot counted the rows of a cohort, so 100 units over 7 periods were drawn as 700. A cohort
  without a reference cell still shows its largest cell. The estimates were not affected. Fixes #1317.
