### Fixed
- **`CallawaySantAnna` no longer gives a wrong answer for narrow outcome dtypes.**
  An unsigned-integer outcome wrapped around in the cohort differences: on a
  60-unit, 6-period staggered panel whose outcome holds the integers 0 to 11,
  the overall ATT was 2.348 as `float64`, -63.73 as `uint8` and -16913.8 as
  `uint16`, with no warning. A `float16` outcome gave 2.3486, and a nullable
  `Int64` or `bool` outcome raised an unrelated `TypeError`. Each of these
  dtypes now gives the `float64` result, as does any numeric outcome the
  input check accepts (see Behavioral Changes for what it refuses).

### Behavioral Changes
- **One shared input check runs at the start of every estimator's `fit`**
  (input contract IC-01 and IC-02, `docs/input-contract.md`). It applies to
  every exported estimator whose `fit` takes an outcome column.
  - Numeric outcomes of any dtype are converted to `float64` exactly. That
    includes integers of any width, `bool`, and the pandas nullable, Sparse
    and Arrow numeric dtypes. An `object` column that holds only real numbers
    (exact fractions included) is converted too; `DurationDiD` used to refuse
    one. A run-end- or dictionary-encoded Arrow column over a plain numeric
    type is decoded; a nested encoding or an Arrow extension type (such as
    `arrow.bool8`) is refused with `TypeError`. A value `float64` cannot hold exactly, such as the integer
    `2**53 + 1`, raises `ValueError`.
  - A missing or infinite value (`NaN`, `+/-inf`, `pd.NA`, `None` or
    `pd.NaT`) in a numeric outcome column that is not native `float64`
    (`float32`, big-endian `float64`, a 64-bit `longdouble`, nullable,
    Arrow, Sparse or `object`) raises `ValueError`, instead of being passed on
    (IC-03, below, lets the estimators it lists accept the missing values); the
    message gives the count when the column is otherwise valid. Before, most of these inputs raised an
    unrelated error, and some fitted with the rows dropped: `LPDiD` with no warning, `BaconDecomposition` with only an
    unrelated convergence warning, and `RegressionDiscontinuity`, `RDPlot`,
    `ChangesInChanges` and `DMLDiD` with a dropped-rows warning. A
    `float32` or `float16` outcome with `NaN` used to be handled as
    `float64` is (except in `TROP`, which raised); it now follows the same
    IC-03 rules as native `float64` (refused, except by the estimators that
    accept missing outcomes).
    A big-endian `float64` or Apple-silicon `longdouble` outcome, which
    used to raise an unrelated error in many estimators, now fits as native
    `float64` when its values are finite. A native `float64` outcome with
    `NaN` or `inf` is covered by IC-03 (below).
  - Non-numeric outcomes now raise `TypeError` naming the estimator, the
    column and a fix. This covers strings, including digit strings, and
    categorical, datetime, timedelta, complex, `Decimal` and mixed `object`
    columns, and the Sparse and Arrow forms of these. Before,
    `DifferenceInDifferences`, `TwoWayFixedEffects`, `SunAbraham`,
    `StackedDiD` and `WooldridgeDiD` converted digit strings and fitted.
  - `RegressionDiscontinuity` and `RDPlot` refuse an outcome column that is
    not numeric. Before, they parsed digit strings and fitted, and dropped
    the values that did not parse with a warning. Rows with a missing
    outcome are still dropped with a warning; an infinite outcome is refused
    (IC-03, below).
  - A non-numeric or complex outcome in `DurationDiD` or `DMLDiD` raises
    `TypeError` instead of `ValueError`. `DMLDiD` also refuses an integer
    outcome that `float64` cannot hold exactly, which it used to round.
