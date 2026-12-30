### Fixed
- **`ChaisemartinDHaultfoeuille(...).fit(trends_linear=True)` gave wrong standard errors for the
  cumulated effects**: `linear_trends_effects[l]` and `path_cumulated_event_study[path][l]` added up
  the standard errors of horizons 1 to `l`. They now come from one influence function over the
  switchers of horizon `l`, as in R `DIDmultiplegtDYN`, for analytical, survey and bootstrap
  standard errors. Estimates and `l = 1` do not change; for `l >= 2` the standard errors, p-values and
  intervals change in both directions. They become larger where many switchers of the early horizons
  are not observed at `l`: with 10 switchers left of 210, the 95% interval at horizon 2 covered 78% of
  the time, now 89%. They become smaller, by about 15-20%, where all horizons have the same
  switchers. When the horizons cancel up to rounding, the standard error is NaN, with a
  warning. The warning about cumulated effects that cover fewer switchers is gone. When a survey
  design splits a group's rows across PSUs, the new standard errors can be too small, as those of
  the other effects; the fit warns.
