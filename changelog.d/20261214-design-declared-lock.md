### Added
- **Design lock for declared treated units** (experimental):
  `DesignDiagnosisResults.lock()` now accepts a diagnosis made with
  `treated_units=` and `n_pre=`.
  - With several estimators the chosen one is rerun alone, as with random
    placebo assignment, but only the random-units check can be redrawn: the
    placebo dates are the panel's own history, so their rates repeat the ones
    the estimator was chosen on when the placebo-date fits are reproducible
    (the estimator's bootstrap, if any, is seeded), and so does the minimum
    detectable effect when both runs report it (the rerun passed). A warning
    says so and quotes how much choosing on the same dates overstated the
    chosen estimator's power in the library's simulations.
  - The lock records the declared units, `n_pre`, one fingerprint per
    diagnosed period (`period_sha256`) and both size checks (`size_checks`).
  - `DesignLock.fit` fits the window each placebo fit used (`n_pre` periods
    before the real adoption and the post periods from it) and warns when it
    leaves periods of the data out; it refuses data with several adoption
    periods, no treated unit, or a `post` column that is not 0/1 or not one
    contiguous post window.
  - `DesignLock.reconcile` adds `treated_units` and `n_pre` to its checks and
    compares the fingerprint on the diagnosed periods the analysis holds.
- **`DesignDiagnosisResults.to_dict()["size_checks"]`**: with declared treated
  units, each estimator's placebo-date and random-units checks (rejection rate,
  scored and lost fits, the bound, and the verdict; a check also fails on lost
  fits or a bound at its ceiling, so it can fail with a rate below the bound);
  `None` otherwise.

### Behavioral Changes
- **`diagnose_design` refuses a missing, `-inf` or negative `first_treat`
  code** (input contract IC-15), where it used to read a missing code as never
  treated: code never-treated units `0` or `inf`. `DesignLock.fit` refuses
  such codes in a numeric cohort column too and `DesignLock.reconcile` reports
  them as a deviation, so a
  lock saved from `NaN`-coded data needs the data recoded to `0` and
  diagnosed again.

### Changed
- **`diagnose_design` reads the outcome by the library's outcome rule**
  (input contract IC-01), so it accepts what estimators accept: a `bool`
  outcome as 0/1, Arrow dictionary- or run-end-encoded outcomes, `object`
  columns of real numbers, and a Sparse outcome whose fill value is `bool`. It
  used to refuse any outcome pandas did not report as a non-`bool` numeric
  dtype, or a Sparse `bool` fill value, and to cast a complex outcome to its
  real part; a complex outcome is now refused, as estimators refuse it (IC-02).
- **`DESIGN_LOCK_SCHEMA_VERSION` is `"1.1"`.** The new lock fields are left out
  of the JSON when unset, so a lock of random placebo assignment has the same
  keys as before, and 1.0 lock files still load and verify.
- **`diagnose_design(treated_units=...)` now warns about a parameter that
  cannot be recorded in a design lock**, as it already did without
  `treated_units`.

### Fixed
- **The design-lock fingerprint compares the outcome as the diagnosis fits
  it**: the outcome is read by the library's outcome rule before
  fingerprinting, so an analysis (or `lock(data=...)`) holding the diagnosed
  outcome in another exact form, such as `Fraction` values or a Sparse
  boolean column, no longer reports a changed `data_sha256`, and an outcome
  an estimator refuses (numeric strings, for example) is reported as a
  deviation.
- **A big-endian `float64` outcome no longer breaks `lock(data=...)` or
  `DesignLock.reconcile`**: columns in non-native byte order are converted to
  native order before rows are taken. A run-end-encoded Arrow outcome no
  longer breaks `diagnose_design`, `lock(data=...)`, `DesignLock.fit` or
  `DesignLock.reconcile` either: it is decoded before rows are taken, and only
  the rows used are checked.
- **A design lock can no longer report `match` for a fit that left out
  controls coded `NaN` in a numeric cohort column**: `CallawaySantAnna` drops a unit whose cohort is
  missing, so `DesignLock.fit` now refuses such a numeric cohort column and
  `DesignLock.reconcile` reports it as a deviation.
- **A design lock can no longer report `match` for a treatment column coded
  other than 0/1**: `TwoWayFixedEffects` multiplies the raw codes, so controls
  coded `2` change the estimate while the treated set looks right.
  `DesignLock.reconcile` now reports such a column as a deviation, for every
  lock. For a lock of declared treated units, `DesignLock.fit` also refuses
  it before fitting, along with a treatment that varies within a unit and
  rows with a missing unit or period label (which would otherwise move the
  locked window onto other periods); for a lock of random placebo assignment
  `fit` returns the estimate with a `deviates` reconciliation.
- **A categorical period column with unused categories no longer shifts the
  locked window**: on pandas 2.x, `DesignLock.fit` and `DesignLock.reconcile`
  counted unused period categories as periods when reading `post`, so `fit`
  could take the wrong window and `reconcile` miscount `n_pre`. Only observed
  values are grouped now.
- **`StackedDiD` fits a nullable or Arrow integer cohort column** (`Int64`,
  for example) with never-treated units coded `0`: it used to raise
  `TypeError` when recoding them to `inf`. The column is now read as its
  NumPy copy, so the estimate equals the `int64` one.
