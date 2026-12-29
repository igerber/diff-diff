### Fixed
- **`WooldridgeDiD` uses the `cluster=` column also when its name is empty** (`cluster=""`). The logit
  and Poisson fits, the bootstrap and the survey path took the empty name for no cluster and
  clustered by unit without a warning. Estimates do not change, only their standard errors.
