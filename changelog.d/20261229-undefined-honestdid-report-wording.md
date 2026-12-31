### Fixed
- **`BusinessReport` and `DiagnosticReport` wording when the HonestDiD interval is undefined**: when the robust
  interval is NaN at every M on the sensitivity grid (for example, a survey design with no residual degrees of
  freedom), both reports now say that robustness to parallel-trends violations could not be assessed. They no
  longer say the confidence interval includes zero at the smallest M or call the result fragile, and
  both leave out the breakdown value; `BusinessReport` also leaves out the fragility caveat. In `to_dict()`
  the `conclusion` of the sensitivity block is now `not_assessed` instead of `fragile`; the numbers of that
  block are unchanged, and NaN bounds still mark the undefined interval. For this
  new value the schema versions go up: `BusinessReport` to 5.0, `DiagnosticReport` to 4.0 (#1393).
