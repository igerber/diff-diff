### Fixed
- **Design lock with a run-end-encoded covariate**: `DesignLock.fit` on a lock of
  declared treated units raised an Arrow error when the analysis frame held a
  run-end-encoded column other than the outcome (a covariate, say), and
  `DesignLock.reconcile` reported `data_sha256` as deviating on unchanged data
  (and `n_units`, `is_balanced` or the timing items when the unit, treatment or
  post column was the encoded one).
  `diagnose_design`, `lock(data=...)` and `fit` now decode every
  run-end-encoded column that pyarrow can decode to its plain Arrow type
  before taking rows, without converting a value, so the window is taken and
  the fingerprint matches; `reconcile` decodes the columns it reads (the
  outcome, unit, calendar, cohort, treatment and post columns, and the
  fingerprinted columns). A column pyarrow cannot decode (a nested encoding,
  or a value type without a decoding kernel) is left as it is.
