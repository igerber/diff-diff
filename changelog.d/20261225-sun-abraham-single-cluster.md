### Behavioral Changes
- **`SunAbraham` withholds inference where one side of an estimate rests on a
  single cluster**: an event time or an overall ATT that cannot be computed
  without one cluster (by default one unit; one PSU in a survey fit) keeps its
  estimate and now has NaN standard error, t, p-value and interval, with a
  `UserWarning` that names it. The standard error was far too small: 0.27
  against a true spread of 1.32 with one treated and 20 comparison clusters,
  and 0.35 against 1.69 for an event time that a single treated cluster
  reaches. This applies to the clustered fit, survey fits and every bootstrap;
  before, only a bootstrap over named clusters or with an `fpc` did it. Most
  staggered panels in which one unit alone reaches the longest lead or lag are
  affected at that event time only: on the Castle Doctrine data 2 of 14 event
  times (-9 and 5), while the overall ATT is unchanged. `DiagnosticReport` and
  `BusinessReport` call the joint pre-trends check of such a fit inconclusive
  when a pre-period is affected. Analytical fits without clusters
  (`cluster=False`, `"hc2"`, `"classical"`, Conley without `cluster=`) are
  unchanged. With `n_bootstrap > 0` the first three resample units, and the rule
  applies to the units (to the PSUs if a `SurveyDesign` names them). Replicate weights and the standard errors in `cohort_effects` are
  unchanged.

### Fixed
- **Plotly confidence bands stop where an interval is missing**:
  `plot_event_study`, `plot_honest_event_study` and `plot_sensitivity` with
  `backend="plotly"` shaded across a row without an interval, as if it had one.
  They now draw one band per run of consecutive intervals, and a vertical bar for
  a run of one row. This also leaves a gap at a reference period without an
  interval, and in `plot_event_study` where a period without an estimate is left out. `plot_sensitivity` draws that bar on matplotlib too.
  `plot_dose_response` draws every interval of an isolated dose that has several;
  it drew only the first, on both backends.
- **`SunAbraham` bootstrap with `vcov_type="hc2"`, `"hc2_bm"` or `"classical"`**:
  a draw with fewer rows than unit and period effects failed and was dropped,
  although its estimates were identified. Draws are now fitted for their point
  estimates only and are kept.
- **`SunAbraham` survey bootstrap with frequency weights**: with
  `SurveyDesign(weight_type="fweight")` and strata or a PSU (no `fpc`), every
  draw was refused because its rescaled weights are not integers, and all
  bootstrap inference was NaN. The draws now run and equal those of the same
  weights as `pweight`. With an `fpc` the fit still returns NaN inference with
  a warning.
