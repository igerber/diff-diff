### Fixed
- **Covariates of mixed or Arrow-backed storage**: `CallawaySantAnna` (panel
  route), `ImputationDiD`, `TwoStageDiD` and `ChaisemartinDHaultfoeuille`
  raised `TypeError` when the covariates did not share one NumPy numeric type:
  a `bool` covariate next to a `float64` one, Arrow-backed columns (for
  example from `pd.read_parquet(..., dtype_backend="pyarrow")`), or nullable
  `Float64`, `Int64` and `boolean` columns. A covariate whose dtype holds
  numbers or booleans, or an `object` column holding only numbers, is now read
  as `float64`, a missing value as `NaN`, so each fit equals the fit on
  `float64` covariates, including the error a fit raises for a missing
  covariate. This conversion does not read text, datetime, timedelta or
  categorical covariates as numbers, even when every value is missing; such a
  covariate behaves as before (`ChaisemartinDHaultfoeuille` keeps converting
  its controls with `pd.to_numeric`).
  `ImputationDiD` and `TwoStageDiD` leave NumPy integer and float columns as
  they are, and a column whose values `float64` cannot hold exactly, so a
  covariate that is also the cluster column keeps its labels.
  `CallawaySantAnna(panel=False)` already converted its covariates; both routes
  now share one conversion, under which an all-missing text column is no
  longer read as numbers there either. The caller's frame is not changed.
  (#1043)
- **`ChaisemartinDHaultfoeuille` with a missing control it did not see**: a
  missing date (`NaT`) in a datetime control was converted to a finite integer
  before the missing-value check, and a `NaN` stored as a value in an Arrow
  float column (which pandas does not count as missing) passed that check;
  both gave a wrong estimate without an error. Both are now refused like any
  other missing control.
- **`ChaisemartinDHaultfoeuille` with the group or time column also a
  covariate**: the covariate's cell means replaced the column that identifies
  the cells. With integer labels above `2**53`, the fit could merge distinct
  labels and report a wrong estimate and standard error, or raise an unrelated
  error; with `survey_design=` it always raised. The labels are now kept, so the
  fit equals the one on a separate copy of the column.
