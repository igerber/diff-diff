### Fixed
- **Survey multiplier bootstrap now targets the design-based variance**: the
  PSU multipliers were drawn independently in each stratum and never centered,
  so the bootstrap variance was `sum_h (1 - f_h) sum_j z_hj^2` rather than the
  Taylor-linearization variance `sum_h (1 - f_h) n_h/(n_h - 1) sum_j
  (z_hj - zbar_h)^2`, and bootstrap SEs were wrong, in either direction,
  whenever stratum means of the influence function differ (two strata of three
  PSUs: bootstrap SE 0.670 against an analytical 0.471). The multipliers are now
  centered within strata and rescaled by `sqrt(n_h / (n_h - 1))` (an
  unstratified PSU design is one stratum), so the bootstrap variance of the
  scores it perturbs equals their design-based (Taylor) variance. The bootstrap
  and analytical SEs agree wherever the analytical SE applies that variance to
  the same scores. Two documented exceptions predate this release:
  EfficientDiD's overall and event-study bootstrap holds the cohort shares fixed
  (tracked), and the per-cell analytical SEs of `CallawaySantAnna`, `DMLDiD` and
  staggered `TripleDifference` on strata-only or FPC-only designs keep their
  non-PSU convention while the per-cell bootstrap SEs target the full design
  variance. Survey multiplier-bootstrap SEs,
  intervals, simultaneous bands and p-values change for `ContinuousDiD`,
  `CallawaySantAnna`, `TripleDifference`, `DMLDiD`, `EfficientDiD`,
  `ImputationDiD` and `TwoStageDiD` on fits whose design has strata, PSUs or
  an FPC, including PSUs built from a bare `cluster=` and the unit PSUs that
  `ImputationDiD`, `TwoStageDiD` and `CallawaySantAnna`'s unbalanced-panel route
  add themselves:
  - stratified designs move in either direction, by as much as the example
    above;
  - unstratified PSU and cluster designs rise by about `sqrt(G / (G - 1))` for
    `G` PSUs or clusters: negligible for unit PSUs, about +8% at 7 clusters.
    `TwoStageDiD` keeps its raw draws on designs with neither strata nor FPC,
    where its analytical variance is the uncentered did2s meat.
  - `HeterogeneousAdoptionDiD` already applied this correction itself and is
    numerically unchanged.
- **`lonely_psu="adjust"` in the survey multiplier bootstrap follows the
  Taylor rule**: each singleton PSU total is centered at the grand mean of all
  PSU totals, as in the analytical variance. This replaces pooling singletons
  into one pseudo-stratum, under which a lone singleton contributed zero
  variance and warned; it now contributes variance and does not warn. The
  Rao-Wu bootstrap (`SunAbraham`, `TROP`) is unchanged.
- **Post-fit bootstrap replay refuses fits saved before this fix**: a
  bootstrapped `CallawaySantAnna`, `DMLDiD`, `EfficientDiD` or staggered
  `TripleDifference` fit that drew survey multipliers (a design with strata,
  PSUs or an FPC, including the PSUs `CallawaySantAnna` and `DMLDiD` build
  from `cluster=`, bare or added to a weights-only design, or from the
  unbalanced-panel route), saved by an earlier
  version, raises `NotImplementedError` on `aggregate('event_study')`,
  `aggregate('group')` and, for staggered `TripleDifference`,
  `aggregate('simple', weights='event_time')`, instead of pairing new draws
  with its stored inference; refit. `aggregate('simple')` still relays the
  stored inference.

### Changed
- `generate_survey_multiplier_weights_batch` returns centered, design-calibrated
  multipliers and takes a keyword-only `center_unstratified` (default `True`).
