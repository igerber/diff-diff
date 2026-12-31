### Behavioral Changes
- **`CallawaySantAnna`: which standard errors exist when a cell has one treated unit, or its treated
  units in one cluster (PSU)** (#1133). The data do not show how a single unit or cluster varies, and
  a standard error for it was several times too small (0.23 against a true spread of 1.11 for one unit
  with 20 comparison units). One rule now covers panels, `panel=False`, `cluster=` and survey PSUs:
  - Such a cell keeps its estimate and has no standard error, t-statistic, p-value or interval,
    analytical or bootstrap. On a panel, a single unit used to keep them with a warning.
  - An average (overall ATT, event time, cohort) keeps its standard error if at least one of its
    cells has two or more treated clusters (units without clustering). So the overall standard
    error is back where one cohort is a single cluster, for example county data clustered by state in
    which one state adopts alone, and where attrition leaves one cluster of a cohort; before, such a
    cell made the standard error and inference of the overall ATT NaN.
  - An average over cells with a single unit or cluster only is withheld, also when these are
    different units or clusters (two single units: 0.45 against 0.73). It leaves the sup-t band and
    the event-study covariance.
  - PSUs that `lonely_psu="remove"` leaves out of the variance (alone in their stratum) do not
    count as clusters, on the treated or the comparison side. A cell with fewer than two others on
    a side used to report a standard error without that side's variance. Use
    `lonely_psu="adjust"` to keep them. Census and certainty PSUs do not count next to sampled
    ones either; a side that lies in such PSUs only keeps its standard error. Exception: under
    `"adjust"` a PSU alone in its stratum counts even if it is a full census (`fpc` 1), because
    the survey variance then uses its score (#1174).
  - The warning says that a kept standard error misses the variance of the single units or
    clusters: it is usually too small when few other treated clusters remain. It names methods for
    one treated unit.

  No estimate changes. Fits with replicate weights or `vcov_type="jackknife"` do not change.
  `diagnose_design()` leaves out a simulated draw whose estimate has no standard error for this
  reason; a rollout in which every wave is one unit has no `CallawaySantAnna` result.

- **HonestDiD and the reports: event times without a standard error** (#1133). HonestDiD now warns
  when it leaves out a post-treatment event time that has an estimate but no standard error, and
  names the event times kept for the analysis; before, only Chaisemartin-D'Haultfoeuille results did.
  The bounds do not change. `HonestDiDResults` and `SensitivityResults` list both sets
  (`post_periods_used`, `post_periods_left_out`), and `HonestDiDResults.to_dict()` exports both.
  `BusinessReport` and `DiagnosticReport` name the event times kept and left out (new keys
  `event_times_used` and `event_times_left_out`); if the reported fit estimates one
  that is left out, `target_is_headline` is `False` and `headline["breakdown_M"]` is `None`.

### Fixed
- **`ChainedDiD` withholds inference when one side is a single cluster** (#995). With all treated or
  all never-treated units of a pair of dates in one cluster, or covariates that fit one never-treated
  unit or cluster exactly, it reported a standard error that was several times too small (0.25 against
  1.27 with one treated cluster). The cells that use the pair, and the averages over them, now
  have NaN inference and a warning. When a whole cohort lies in one cluster, the rule of
  `CallawaySantAnna` above applies: averages that also use a cohort with two or more clusters keep
  their standard error. No estimate changes.
