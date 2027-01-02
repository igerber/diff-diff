### Fixed
- **Fuzzy `RegressionDiscontinuity` with automatic bandwidths: one clear error when take-up does not vary near the
  cutoff.** When everyone near the cutoff had the same take-up, which varied only further away, the fit stopped with a
  `ZeroDivisionError` or a message about too few observations, or returned an effect in the hundreds, because the
  bandwidth selection divided by a change in take-up of zero. It now says that the observations
  near the cutoff show no jump in take-up, so that the fuzzy effect cannot be estimated from them. When take-up is
  constant near the cutoff on one side only, the same could happen although the effect exists; the error then names `sharpbw=True`, which selects the bandwidths without take-up. (#1451)
