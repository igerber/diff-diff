### Behavioral Changes
- **Time and treatment-date labels are checked at entry** (input contract IC-11
  to IC-15 and the new IC-19) by every estimator that computes event times from
  them. These inputs now raise an error that names the column, a value and the
  fix, where they used to give a wrong number, drop units or fail later:
  - a missing or `-inf` treatment date: use `0` or `np.inf` for never-treated
    units (`data["first_treat"].fillna(0)` if that is what a missing date
    means), and drop units whose date is unknown. `ImputationDiD`,
    `TwoStageDiD` and `WooldridgeDiD` used to read it as never treated,
    `CallawaySantAnna` and `SunAbraham` to drop the units;
  - a treatment date of `0` when the time column has labels below 0: mark
    never-treated units `np.inf`;
  - a negative treatment date, in `CallawaySantAnna`, `ContinuousDiD`,
    `DMLDiD`, `EfficientDiD`, `SunAbraham`, `WooldridgeDiD` and staggered
    `TripleDifference`: add a constant to both columns;
  - dates, `Period` values, strings, categoricals, booleans and `Decimal`
    values: number the periods first, for example `data["date"].dt.year`, or
    use `pd.to_numeric`;
  - fractional labels such as half years: renumber the periods 1, 2, 3, ...;
  - a missing or infinite time label: drop or fix the row;
  - labels at or above `2**53`, or spanning that much or more.
- **A warning when the periods are not evenly spaced**: event times and
  `anticipation` are differences between labels, so labels such as `20241`
  (year and quarter) do not count periods.
- `LWDiD` keeps its own rules for dates, categoricals and missing cohorts, and
  `DurationDiD` for its whole time column.

### Fixed
- **Calendars with periods below 0 no longer give a wrong effect silently.** On a
  panel with a true average effect of about 1.8, a cohort adopting at period 0
  gave 0.91 (`CallawaySantAnna`, `SunAbraham`) or 0.53 (`ImputationDiD`,
  `TwoStageDiD`, `WooldridgeDiD`), and negative treatment dates gave 1.58
  (`CallawaySantAnna`, `SunAbraham`) or 1.57 (`EfficientDiD`, `WooldridgeDiD`).
  These panels are now refused; add a constant to the time column and to the
  treatment dates so that all are positive (recipe in the Troubleshooting
  guide). When no period is below 0, a treatment date of `0` still always means
  never treated.
- **`ImputationDiD` and `TwoStageDiD` report cohorts with negative treatment
  dates**: they were left out of `groups` and `aggregate("group")`, and a panel
  whose treatment dates were all negative raised "No treated units found".
- **`WooldridgeDiD` accepts `np.inf` as the never-treated marker**: it fitted
  those units as a cohort of their own, counted them as treated and, with
  `control_group="never_treated"`, raised "no never-treated units".
- **`WooldridgeDiD(cohort_trends=True)` no longer depends on the size of the
  time labels**: with labels of about 2e7 (dates written `20240101`) the trend
  columns were dropped as collinear, so an ATT of 2.20 (SE 0.269) came out as
  2.28 (SE 0.079).
- **Narrow floating-point labels**: `float32` labels above `2**24` gave
  `EfficientDiD` a baseline equal to the adoption period. All floating-point
  label columns are now read as `float64`.
- Warnings about `first_treat=inf` no longer recommend `0`, which is the wrong
  marker when periods go below 0.
- **`diagnose_design` on calendars with periods below 0**: a declared-units
  diagnosis no longer refuses placebo dates at or below 0, and a treatment date
  of `0`, which is ambiguous there, is refused by `diagnose_design` and
  `DesignLock.fit` and reported by `DesignLock.reconcile`.
