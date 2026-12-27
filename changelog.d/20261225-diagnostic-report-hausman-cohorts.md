### Fixed
- **DiagnosticReport / BusinessReport Hausman cohort coverage**: carry
  `HausmanPretestResult.cohorts_compared` and left-out `cohorts_excluded`
  (derived against `results.groups` when available) through both the automatic
  and precomputed parallel-trends paths, record cohort-exclusion warnings in
  `DiagnosticReport`'s `parallel_trends["warnings"]` and top-level `warnings`,
  surface a `hausman_cohorts_excluded` warning caveat in `BusinessReport`, and
  name left-out cohorts in rendered summary and full-report prose (#1128).
