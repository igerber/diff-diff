### Behavioral Changes
- **`ContinuousDiD` counts every copy of frequency weights with `strata` or `fpc` too**: with
  `weight_type="fweight"` and no named `psu`, standard errors of the overall ATT, the event study,
  `ATT(d)`, `ACRT(d)` and overall ACRT are now those of the same data written out, for the same
  fitted model and apart from a side with one stored unit (below). They counted each
  stored unit once and were too large, about twice with frequencies of 1 to 4. Degrees of freedom and
  `n_psu` count copies, and an `fpc` below the sum of the frequencies now raises. Estimates do not
  change. With weights only and several post periods, standard errors of the dose curve change
  slightly (by less than 0.1% in our checks). Fixes #1479.
- **`ContinuousDiD`: a cohort with one stored treated unit of frequency above 1 has no standard
  errors**, with a warning, for every estimate it enters, also with weights only. Identical copies do
  not show how treated units vary; the fit reported a standard error from the controls alone. This
  holds without a named `psu`, and not for a unit in a census stratum. With one stored control,
  estimates that use the control mean still have no standard error, unless it is in a census stratum or
  alone in its stratum under `lonely_psu="certainty"`. The other slopes can have none, or
  another one than in the written-out data, when there are few treated units. The methodology registry
  lists all exceptions.
