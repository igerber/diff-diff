### Fixed
- **`WooldridgeDiD` and `SunAbraham` with `vcov_type="hc2_bm"`** could report
  p-values that were too small and confidence intervals that were too narrow
  for the overall ATT when one unit adopted on its own. Clustered inference
  now excludes directions removed by the CR2 adjustment from the degrees of
  freedom calculation. Estimates and standard errors are unchanged. Fixes #1366.
