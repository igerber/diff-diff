### Added
- **`diagnose_design` can score a declared set of treated units (experimental)**
  (`treated_units`, `n_pre`). When the units that will be treated are known, a
  placebo adoption date is moved through the untreated history instead of
  drawing placebo units at random (the procedure of Doudchenko, Gilinson,
  Taylor & Wernerfelt 2019): every other unit of the panel is a control, each
  period where `n_pre` baseline periods and the declared post window fit is
  used once, and every estimator is fitted on that window. The result is the
  usual `DesignDiagnosisResults`, with new fields `treated_units` and `n_pre`.
  The mode is experimental: its arguments, its checks and what it reports may
  change in a later release.
  - One call runs two checks, and `size_controlled` and `mde` need both. The
    placebo-date check uses the declared units at every placebo date, so it
    also reflects how they moved relative to their controls before treatment;
    dates that share data count as the number of dates divided by the window
    length, so it rules out gross over-rejection only. The random-units check
    draws a placebo date and the same number of units at random
    (`n_simulations` times, seeded by `seed`) and tests the standard errors at
    that number of treated units; default standard errors fail it when very
    few units are treated. `summary()` prints both rates, both thresholds and
    which check failed.
  - `mde` is the larger of the two directions (the effect detected at the target
    power whichever sign it has), read from the no-effect intervals and reported
    only after the effect has really been injected with each sign. `power_se`
    and `power_ci` are NaN for the placebo-date cells.
  - Everything pools the whole history, so it assumes the outcome behaves in
    the campaign as it did before. `summary()` also shows the `mde` read from
    the more recent half of the scored placebo dates; a large gap to the reported one
    says the history may not resemble the campaign period.
  - The declared units are taken as given: if they were chosen by comparing
    sets on the same history, the rates and `mde` are in-sample and optimistic.
    Choose on one part of the history and diagnose the chosen set on another.
  - Refused: fewer placebo dates than twice the window length, fewer
    random-units draws than the check needs (81 at `alpha=0.05`), and an
    estimator that clusters on a column other than `unit`.
  - Not yet supported with declared units (`NotImplementedError`): several
    adoption periods, `event_study=True`, `lock()`, and `PreTrendsPower` /
    `HonestDiD.power_by_M` on the result.

### Behavioral Changes
- **`diagnose_design(resample_units=...)` defaults to `None`** (was `True`).
  `None` means resample under random assignment, exactly as before, and no
  resampling with `treated_units`. An explicit `resample_units=None`, which was
  never a documented value and used to act as `False`, now means that default.

### Fixed
- **`diagnose_design` requires `alpha` to equal each estimator's own `alpha`
  exactly.** A level that was only close (within the tolerance of
  `numpy.isclose`) was accepted, and fits with a p-value between the two
  levels were counted as rejections against intervals built at the other.
- **`diagnose_design` fits the outcome as `float64` in every placebo fit.**
  The no-effect fits kept the column's own dtype while fits with an injected
  effect used `float64`, so `CallawaySantAnna` on an unsigned integer outcome
  wrapped on a decline in the size check only (with declared treated units it
  passed both checks and reported an MDE of 133 on counts between 30 and 59),
  and a nullable integer outcome raised a `TypeError`. The outcome is now
  converted once, exactly; a value `float64` cannot hold, or a non-finite
  value, is refused. Declared treated units may also be given from a
  `float16` unit column.
- **`diagnose_design` refuses an injected effect that the outcome cannot
  hold.** On an outcome whose level is so large that `float64` addition rounds
  the effect away (counts at a level of `2**36`, effect `1e-5`), power was scored
  against an effect that was never applied. The diagnosis now raises and asks
  for the outcome to be recentred.
- **`diagnose_design` reads a sparse outcome column exactly.** Its stored
  values and its fill value are checked as given; densifying first would cast
  the fill value to the storage type (a fill of 2049 stored as `float16`
  becomes 2048).
- **`diagnose_design` holds unsigned integer periods as `int64` and widens
  `float16` unit labels before any other step.** `StackedDiD` subtracts the
  adoption period in the period column's own dtype, so with `uint8` periods
  event time -1 wrapped to 255 and every placebo fit failed; `float16` unit
  labels failed with `first_treat=` and in a lock's rerun. Both conversions
  are exact; unsigned periods beyond the `int64` range are refused.
- **`diagnose_design` no longer scores placebo fits whose inference is
  rounding residue.** When a candidate's model fits the outcome exactly (for
  example unit and period effects on an outcome with no other variation, or
  covariates, fixed effects or absorbed columns that explain it), standard
  errors are rounding residue and no-effect rejection rates came out anywhere
  between 0% and 100% (37% to 100% measured, in both modes). Such fits, recognised from a standard error
  at most `1e-12` of the outcome's magnitude or, on a window with no noise
  beyond unit and period effects, from a standard error that moves when a
  constant is added to the outcome, are now counted as lost with a warning
  that names the cause, and a panel where every fit is of that kind is
  refused. An effect too small to add to the outcome
  exactly, in the MDE search or in the injected check of the MDE with
  `treated_units`, withholds the MDE with a warning instead of raising.
