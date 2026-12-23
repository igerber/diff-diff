### Fixed
- **Design lock with a run-end-encoded covariate**: `DesignLock.fit` on a lock of
  declared treated units raised an Arrow error when the analysis frame held a
  run-end-encoded column other than the outcome (a covariate, say), and
  `DesignLock.reconcile` reported `data_sha256` as deviating on unchanged data
  (and `n_units`, `is_balanced` or the timing items when the unit, treatment or
  post column was the encoded one).
  `diagnose_design`, `lock(data=...)` and `fit` now decode every
  run-end-encoded column that pyarrow can decode before taking rows, without
  converting a value: a column of floats becomes the NumPy column of the same
  type (a missing value becoming NaN), and a column of integers or booleans
  with no missing value the NumPy column of the same type; any other column
  (text, or integers or booleans with a missing value) keeps its plain Arrow
  type. A fit on the encoded frame is then the fit on the frame with each
  column stored as decoded: one that fails there, such as `CallawaySantAnna`
  with a `bool` covariate next to a `float64` one or with an Arrow-backed
  covariate among several (#1043), fails the same way.
  `reconcile` decodes the columns it reads (the locked outcome, the analysis's
  unit, calendar, cohort, treatment and post columns, the lock's calendar, and
  the fingerprinted columns). A column pyarrow cannot decode (a nested
  encoding, or a value type without a decoding kernel) is left as it is.
