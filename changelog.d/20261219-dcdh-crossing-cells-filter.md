### Behavioral Changes
- **`ChaisemartinDHaultfoeuille` keeps groups whose treatment changes more
  than once**: the default `drop_larger_lower=True` used to drop every such
  group. It now applies R `DIDmultiplegtDYN`'s rule and removes only the
  periods from the point where a group's treatment has been both above and
  below its first-period value. Binary on-off groups are never affected.
  Estimates, standard errors and counts change on panels with such groups.
  With `L_max >= 1`, the event-study points, placebos and `delta` match R's
  defaults on the tested panels (one row per group and period, no weights).
  To get the old sample, drop the groups with more than one treatment change
  before fitting; that also removes them from the TWFE diagnostic and the
  survey design.
  - A plain fit (`L_max=None`) raises when a kept group has a non-binary dose
    in its remaining periods, for example `0 -> 2 -> 1`. Pass `L_max=1` or
    more.
  - `n_groups_dropped_crossers` now counts the groups that lost at least one
    period.
  - `by_path`, `paths_of_interest` and `design2` no longer require
    `drop_larger_lower=False`.
  - `drop_larger_lower=False` no longer warns about a biased standard error,
    which simulations do not support. It warns only when periods that the
    filter would remove are kept.
- **The `ChaisemartinDHaultfoeuille` warning about periods without controls
  says what they do to the result**: their switches count as zero, which
  pulls `DID_M` toward zero, away from the average over the other switches.
  `L_max >= 1` avoids it.
- **`ChaisemartinDHaultfoeuille` warns about known limitations that were
  silent**. The results are unchanged. It now warns when:
  - an effect rests all or mostly on one to three comparison groups, survey
    PSUs or sets of replicate factors, so its standard error can be far too
    small (a placebo lag or path can still go unnamed when one PSU holds a
    whole cohort);
  - a survey design puts one group's rows in different PSUs or gives them
    different replicate-weight ratios, which affects all standard errors, not
    only the cost-benefit `delta`;
  - `covariates` are used: effects are wrong if the groups that have not
    switched yet cannot identify a covariate's coefficient, or if covariate
    changes are related to `trends_linear` or `trends_nonparam` trends;
  - the `heterogeneity` covariate hardly varies within switching cohorts, or
    its regression includes switchers without a comparison group;
  - a `by_path` or `paths_of_interest` path includes groups without controls
    at some horizon;
  - cumulated `trends_linear` effects cover fewer switchers at later horizons,
    so their standard errors can be too small;
  - `trends_linear` is not a Python boolean, for example `np.True_`, and is
    ignored.

### Fixed
- **`ChaisemartinDHaultfoeuille` `heterogeneity` standard errors under a
  survey design no longer depend on the covariate's units or level**: they
  could collapse toward zero for a covariate with very small values, or one
  that lies far from zero compared with its spread.
- **`ChaisemartinDHaultfoeuille` survey bootstrap respects PSUs when periods
  are dates**: with numpy older than 2.2, or with time zones, it drew one
  multiplier per group instead of per PSU, which changed the standard errors.
- **`ChaisemartinDHaultfoeuille` placebos use only observed switchers**:
  `DID^{pl}_l` counted switchers that are not observed `l` periods after
  their last untreated period, which R leaves out. Placebos, and any
  `honest_did` bounds built on them, change on panels where groups leave
  early.
- **`ChaisemartinDHaultfoeuille` covariate fits no longer crash when a
  first-period treatment group is too small for the first-stage regression**:
  under pandas 3 the fit raised an unrelated error. Those groups are now left
  out of the whole fit, with the existing warning.
- **`ChaisemartinDHaultfoeuille` reads fractional doses exactly**: with
  several rows per cell, averaging a constant dose could change its last
  digit, so a group returning to an earlier dose looked as if it had changed
  again.
- **`ChaisemartinDHaultfoeuille` `normalized_effects` use the bootstrap**: with
  `n_bootstrap > 0` they still reported analytical standard errors, p-values
  and intervals next to bootstrap ones for the same horizon. They now rescale
  the bootstrap results, and are NaN when those are.
- **`ChaisemartinDHaultfoeuille` survey bootstraps keep `uint64` group labels
  apart on both sides of `2**63`**: they could share a bootstrap draw, which
  changed the standard errors, or raise an error.

### Documentation
- **`ChaisemartinDHaultfoeuille` docs say when to use `L_max`**: `DID_M`
  averages over every switch and assumes past treatment has no lasting
  effect. The guides no longer equate it with the dynamic `DID_1`.

### Testing
- **`ChaisemartinDHaultfoeuille` with repeated switches**: four new R parity
  scenarios under R's default filter, and a simulation of the standard errors
  on six designs.
