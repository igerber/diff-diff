### Fixed
- **`BusinessReport` and `DiagnosticReport` name the average that HonestDiD analyzed** when it is not
  the headline. By default HonestDiD weights the post-treatment event times equally, while the headline
  of a staggered fit weights cohorts by size, so "the result is fragile" could be about another number.
  In that case `headline["breakdown_M"]` of the `BusinessReport` schema is now `None`, and the value
  stays in the `sensitivity` block. New keys there: `target_label` and `target_is_headline` in both
  schemas, `original_estimate` in that of `BusinessReport`. `SensitivityResults` has a new
  `target_label`.
