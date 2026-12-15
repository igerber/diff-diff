### Fixed
- **JKn replicate variance no longer centres on single-column strata**: with
  `replicate_method="JKn"`, no `replicate_rscales` and the default `mse=False`,
  a replicate stratum holding a single column has variance factor
  `(n_h - 1) / n_h = 0`, but its replicate estimate still entered the mean the
  variance is centred on, while the equivalent explicit `replicate_rscales`
  (with a 0 for that column) left it out. The implicit scales now decide the
  centre the same way, so implicit and explicit scales give the same standard
  error. This applies to every estimator that accepts replicate-weight designs,
  on both the influence-function route (e.g. `CallawaySantAnna`,
  `EfficientDiD`, `ContinuousDiD`) and the refit route (e.g. `SunAbraham`,
  `ImputationDiD`). On a 90-unit panel with replicate strata `[0, 0, 1]` the
  overall SE moves from 0.3741 (influence-function route) and 0.3829 (refit
  route) to 0.3672, the explicit-scales value. Fits without a single-column
  JKn stratum, JK1/JKn fits with explicit `replicate_rscales` and `mse=True`
  fits are unchanged. When a dropped replicate leaves only one positive-scale replicate
  beside a single-column stratum, the variance is now 0 and inference is NaN,
  as it already was with the equivalent explicit scales.
- **BRR, Fay and SDR ignore custom replicate scales for centering too**: these
  methods warn that custom `replicate_rscales` are ignored (fixed scaling), but
  with `mse=False` a zero in those scales still removed that replicate from the
  centre, changing the standard error (replicate estimates `[0, 4, 2, 6]` with
  scales `[1, 1, 1, 0]`: SE 2.449 instead of 2.236). They now centre on every
  valid replicate, as the warning says; fits without custom scales are
  unchanged.
