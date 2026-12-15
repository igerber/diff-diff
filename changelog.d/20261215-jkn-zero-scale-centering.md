### Fixed
- **JKn replicate variance no longer centres on single-column strata**: with
  `replicate_method="JKn"`, no `replicate_rscales` and the default `mse=False`,
  a replicate stratum holding a single column has variance factor
  `(n_h - 1) / n_h = 0`, but its replicate estimate still entered the mean the
  variance is centred on, while the equivalent explicit `replicate_rscales`
  (with a 0 for that column) left it out. The implicit scales now decide the
  centre the same way, so implicit and explicit scales give the same standard
  error for every estimator that accepts replicate-weight designs, on both the
  influence-function and the refit routes. On a 90-unit panel with replicate
  strata `[0, 0, 1]`, the overall SE of `CallawaySantAnna` and `EfficientDiD`
  moves from 0.3741 to 0.3672, and that of `SunAbraham` and `ImputationDiD`
  from 0.3829 to 0.3672, the explicit-scales value; `ContinuousDiD` likewise
  now gives the same SE with implicit and explicit scales (its level is
  affected by a separate, tracked survey-weighting defect). Fits without a
  single-column JKn stratum, JK1/JKn fits with explicit `replicate_rscales`
  and `mse=True` fits are unchanged. When a dropped replicate leaves only one
  positive-scale replicate beside a single-column stratum, the variance is now
  0 and inference is NaN, as it already was with the equivalent explicit
  scales.
- **Zero-scale replicates no longer overflow the variance**: a replicate with
  scale 0 (an explicit zero in `replicate_rscales`, or a single-column JKn
  stratum) is now skipped in the variance sum instead of being squared and
  multiplied by 0, so a replicate estimate far from the centre can no longer
  turn a finite variance into NaN (`0 * inf`). The JKn stratum factor
  `(n_h - 1) / n_h` is also applied to each term before summing, as explicit
  `replicate_rscales` already were, so an intermediate sum can no longer
  overflow to an infinite variance when the result itself is finite. Results
  are otherwise unchanged up to floating-point rounding.
- **BRR, Fay and SDR ignore custom replicate scales for centering too**: these
  methods warn that custom `replicate_rscales` are ignored (fixed scaling), but
  with `mse=False` a zero in those scales still removed that replicate from the
  centre, changing the standard error (replicate estimates `[0, 4, 2, 6]` with
  scales `[1, 1, 1, 0]`: SE 2.449 instead of 2.236). They now centre on every
  valid replicate, as the warning says; fits without custom scales are
  unchanged.
