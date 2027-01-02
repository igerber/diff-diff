### Behavioral Changes
- **`ChaisemartinDHaultfoeuille` with `survey_design` and `n_bootstrap > 0`: the bootstrap follows the
  design.** Its draws ignored strata, `fpc` and `lonely_psu`. They now come from the generator that the
  other estimators use, so the bootstrap standard error of every effect is the analytical survey
  standard error up to simulation error, with the same degrees of freedom. Estimates, fits without
  a survey design (but see the last point) and fits with `n_bootstrap=0` do not change. All bootstrap standard errors, p-values, intervals and
  bands of survey fits do, also because the random draws differ:
  - With `fpc` they shrink by `sqrt(1 - n / N)` in each stratum. In simulated samples of half the
    PSUs the standard error was 1.36 times the sampling standard deviation, now 0.99 times.
  - With strata they can move either way: down when strata differ (from 1.42 to 1.03 times the sampling
    standard deviation with regional strata within each treatment arm), up by `sqrt(n / (n - 1))` for `n`
    PSUs per stratum when they are alike. Strata with one PSU follow `lonely_psu`.
  - Without strata and `fpc` they grow by `sqrt(n / (n - 1))` for `n` PSUs: 7% with 8, 1% with 50.
  - In a census (`fpc` equal to the number of PSUs in every stratum) the bootstrap standard error and
    inference are NaN; they were positive and finite. Exception, as in the analytical standard error:
    with `lonely_psu="adjust"` a stratum of one PSU can keep a variance.
  - A horizon with an analytical survey standard error of 0 has no bootstrap standard error, but adds
    zero to `delta` and to the cumulated effects of `trends_linear`.
  - The warnings that the bootstrap ignores `fpc`, and that it may cover less than linearization when
    PSUs are larger than groups, are gone.
  - Without a survey design one case changes: with so few draws that all of them are equal, an effect
    that uses the leave-one-group-out variance has no bootstrap standard error, with a warning. It was
    zero up to rounding.
