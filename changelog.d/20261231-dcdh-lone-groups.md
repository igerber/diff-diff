### Behavioral Changes
- **`ChaisemartinDHaultfoeuille` reports a standard error for effects that include the only group of a
  cohort** (part of #1155). Differences between the groups of a cohort say nothing about such a group
  (the only one with its first-period treatment, date and direction of the first change). Until now
  the standard error left such groups out; survey fits gave none when they carried more than 20% of the
  variance. Now the standard error comes from leaving out one group at a time and
  estimating again: comparison means, dose weights and covariate slopes included. It is computed in
  closed form (only a covariate regression is fitted again, without a group that has most of the
  variation of a covariate). This is an extension of the paper by this library.
  - It applies to every effect with such a group (horizons, placebos, `delta`, normalized and cumulated
    effects, paths, `DID_M`, `DID_+`, `DID_-`), also with a bootstrap, and in survey fits to cohorts in
    a single PSU, with strata, `fpc` and all five replicate types. Estimates and all other effects do
    not change.
  - In simulations with 10 to 40 groups, 95% intervals covered 98-99% on average over the effects that
    had no standard error under the 20% rule. Single cases were lower, down to 91% (`delta` with rare
    0/1 outcomes). The standard error is larger than with two groups in each cohort: by 50-70% with 10
    groups, 10-25% with 40.
  - With `covariates`, these standard errors include the uncertainty of the covariate slopes. Those of
    the other effects still do not, and the fit warns as before.
  - The standard error stays NaN, with a warning and the reason, when nothing is left to estimate
    without one of the groups (for example a single comparison group). In survey designs whose PSUs
    change within groups, the 20% rule still applies.
