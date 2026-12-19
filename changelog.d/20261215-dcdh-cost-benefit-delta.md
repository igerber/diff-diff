### Fixed
- **`ChaisemartinDHaultfoeuille` cost-benefit `delta` now follows Equation
  17**: at `L_max >= 2` the headline `att` is the summed switcher effects
  divided by the summed treatment increments (Lemma 4 weights
  `w_l = N_l / total_dose`), an effect per unit of treatment. Before, the
  horizon weights were each horizon's share of the dose, so doubling every
  dose left `att` unchanged and groups back at their baseline were
  under-weighted. Estimates match R `DIDmultiplegtDYN`'s `Av_tot_eff`
  exactly on the parity scenarios, including a new non-binary one.
- **The `delta` SE now carries the covariance between horizons**: the
  analytical SE comes from one combined influence function (plug-in,
  survey Taylor linearization and replicate weights alike), and under
  `n_bootstrap > 0` the delta draws are the weighted sum of the shared
  per-horizon draws. The previous diagonal formula understated the SE (mean
  SE 17% below the sampling SD in a Monte Carlo). Against R's `Av_tot_eff`
  SE it is now about 4% lower on the short pure-direction parity scenarios
  and about 9% lower on the mixed-direction and long ones (previously 28%
  lower on the first).
- **Warning on survey designs that split a group**: when a group's rows sit
  in different PSUs (or carry different replicate-weight ratios), the
  `delta` SE omits covariance carried through the shared baseline period and
  can be too small; the fit now warns, and the Methodology Registry records
  the measured coverage.
- **Warning when a survey `fpc` meets the bootstrap**: dCDH's multiplier
  bootstrap does not apply the finite-population correction, so with
  `n_bootstrap > 0` its SEs and intervals ignore `fpc` (a census design
  still shows bootstrap variance). The fit now warns; the analytical route
  applies the correction.
- **Warning on covariate-adjusted fits**: `ChaisemartinDHaultfoeuille` with
  `covariates` now warns that its SEs (analytical and bootstrap) treat the
  first-stage covariate coefficients as known, so its intervals can be too
  narrow (95% coverage about 0.70 in a simulation where the covariates
  shift after adoption).
- **Warning when a tiny comparison cohort drops most of the variance**: a
  group alone in its `(D_{g,1}, F_g, S_g)` cohort, such as a lone
  never-treated control, has a zero cohort-recentered score, so its outcome
  variance is missing from the analytical and bootstrap SEs (one control
  against 100 switchers: 95% coverage 0.19). `ChaisemartinDHaultfoeuille`
  now warns, naming each event-study horizon, the cost-benefit `delta` or
  `DID_M` / `DID_+` / `DID_-` for which such groups carry more than half of
  the variance. The share is the larger of two cell-variance models:
  independent rows, where each squared cell coefficient is weighted by
  `1 / N` (`N` the cell's row count, or with survey weights its Kish
  effective size), and a shock shared by a cell's rows, where every cell
  gets the same weight, so a lone control with many rows per cell is
  still caught. Under a survey design a cohort whose score for an effect
  lands in one PSU (or one set of weight-averaged replicate factors)
  counts as erased too, since its recentered scores sum to zero inside
  that unit; only the periods that carry the effect's score are compared. The share treats groups'
  cell means as independent and equally variable, so a much noisier
  comparison group, or shocks shared by the groups of one PSU, can keep it
  below one half while the variance is still lost.
  Standard errors are unchanged.
- The `DID_M` zero-variance warning no longer blames singleton cohorts when
  the cohorts have several groups whose contributions are identical, and
  no longer fires when the SE is NaN for another reason (a survey design
  whose strata were all removed).

### Documentation
- `ChaisemartinDHaultfoeuille` with `covariates`: the Methodology Registry
  no longer says that holding the first-stage coefficients fixed is
  valid. It omits the first stage's uncertainty, so covariate-adjusted SEs
  (per-horizon and `delta` alike) can be too small when the switchers'
  covariate change differs from the controls'; the measured coverage is
  recorded there.

### Behavioral Changes
- `ChaisemartinDHaultfoeuille` at `L_max >= 2`:
  - `att` changes whenever a switcher's treatment increment is not 1
    (non-binary doses, returns to baseline); `se`, `t_stat`, `p_value` and
    `conf_int` change on every fit.
  - With `n_bootstrap > 0` the `delta` p-value and CI are percentile
    bootstrap (previously analytical), so `aggregate('simple')` reports a
    NaN df for it. `bootstrap_results.overall_*` and
    `bootstrap_distribution` describe `delta`, named by the new
    `bootstrap_results.overall_target` (`"DID_M"`, `"DID_1"` or `"delta"`);
    for the `DID_M` bootstrap on binary treatment, fit with `L_max=None`
    (the library computes `DID_M` only for binary treatment; on non-binary
    fits the `DID_1` bootstrap inference is in `event_study_effects[1]`),
    dropping the options that need a dynamic horizon (`covariates`,
    `trends_linear`, `trends_nonparam`, `heterogeneity`, `honest_did`,
    `by_path` / `paths_of_interest`); a binary `trends_linear` fit at
    `L_max >= 2` reports no headline, so its `overall_*` already describes `DID_M`.
    On non-binary fits with `trends_linear=True`, the nested bootstrap's
    `DID_M` statistics and joiners/leavers fields are now NaN / `None`
    instead of a per-period contrast over only the 0/1 switches.
  - `cost_benefit_delta` gains `total_dose` and `has_baseline_crossing`;
    its `weights` sum to 1 only when the average increment is 1.
    `delta_joiners` / `delta_leavers` are reported even when the pooled
    denominator is not positive (the headline is then NaN).
  - The Assumption 7 warning also fires when a switcher's treatment crosses
    back past its baseline.
  - On replicate-weight fits the delta's valid-replicate count joins the
    survey df minimum.
  - When the horizons' influence functions cancel (the delta's SE is zero,
    or negligible next to the weighted horizon SEs), the fit warns and the
    delta's inference is NaN instead of reporting a rounding-sized SE. An
    outcome with no noise, whose horizon SEs are themselves rounding
    residue, is not detected (a library-wide known limitation). When
    every horizon SE is exactly zero (for example a survey census under
    the finite-population correction), the delta's inference is NaN
    without that warning.
- The survey split-group delta warning now checks each contrast of the
  delta's positive-weight horizons: it fires when a contrast's baseline
  and outcome cells differ in PSU (or in weight-averaged replicate factor)
  for a group that enters it, or that shares a variance cohort with one that does. A split
  confined to the shared baseline period now warns; a split between periods
  no contrast spans, or in a group dropped by the multi-switch filter or
  alone in its cohort, does not.
- Survey fits whose cell allocator applies (PSU varying within groups, or
  replicate weights) now check for zero variance on the per-cell scores
  rather than the group totals, so a surface whose group totals are all
  zero but whose cells are not gets the allocator's variance instead of
  NaN.
