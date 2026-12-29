### Fixed
- **`BusinessReport` and `DiagnosticReport` wording when the HonestDiD interval is undefined**: when the robust
  interval is NaN at every M on the sensitivity grid (for example, a survey design with no residual degrees of
  freedom), both reports now say that robustness to parallel-trends violations could not be assessed. They no
  longer say the confidence interval includes zero at the smallest M or call the result fragile, and
  `BusinessReport` leaves out the fragility caveat and the breakdown value in this case. The numbers in
  `to_dict()` are unchanged: NaN bounds still mark the undefined interval (#1393).
