### Fixed
- **`WooldridgeDiD` uses the `cluster=` column also when its name is empty** (`cluster=""`). The logit
  and Poisson fits and the bootstrap took the empty name for no cluster and clustered by unit, and
  fits with a survey design did not cluster by the column, without a warning. Estimates do not
  change, only their standard errors, p-values and intervals.
