### Fixed
- **JKn replicate variance no longer centres on single-column strata**: with
  `replicate_method="JKn"`, no `replicate_rscales` and the default `mse=False`,
  a replicate stratum holding a single column has variance factor
  `(n_h - 1) / n_h = 0`, but its replicate estimate still entered the mean the
  variance is centred on, while the equivalent explicit `replicate_rscales`
  (with a 0 for that column) left it out. The implicit scales now decide the
  centre the same way, so implicit and explicit scales give the same standard
  error (up to floating-point rounding) for every estimator that accepts replicate-weight designs, on both the
  influence-function and the refit routes. On a 90-unit panel with replicate
  strata `[0, 0, 1]`, the overall SE of `CallawaySantAnna` and `EfficientDiD`
  moves from 0.3741 to 0.3672, and that of `SunAbraham` and `ImputationDiD`
  from 0.3829 to 0.3672, the explicit-scales value; `ContinuousDiD` likewise
  now gives the same SE with implicit and explicit scales. Fits without a
  single-column JKn stratum, JK1/JKn fits with explicit `replicate_rscales`
  and `mse=True` fits are unchanged. When a dropped replicate leaves only one
  positive-scale replicate beside a single-column stratum, the variance is now
  0 and inference is NaN, as it already was with the equivalent explicit
  scales.
- **Replicate variance sums no longer overflow or underflow in intermediate
  steps when the variance itself fits in `float64`** (up to a few units in the
  last place of rounding, so a variance at the very edge of the `float64` range
  can still overflow or underflow): every replicate method (JK1, JKn, BRR, Fay, SDR,
  explicit `replicate_rscales`) squared the centred replicate deviations and
  summed them before applying the method factor, `replicate_scale` and
  per-replicate scales, so with outcomes near `1e154`, or very large or very
  small scales, a square, a product of scales or a partial sum overflowed or
  underflowed and the fit reported an infinite, NaN or zero standard error. A
  replicate with scale 0 also gave `0 * inf = NaN`. One shared accumulation now
  drops zero-scale replicates and forms `sqrt(factor) * deviation` in
  mantissa-exponent form before squaring (JKn estimates
  `[1.35, -0.45, -0.45, -0.45, 1.5] x 1e154` on replicate strata
  `[0, 0, 1, 1, 2]`: variance `1.215e308` instead of `inf`). This covers the
  sum once the replicate estimates and their centred deviations are finite;
  forming those is ordinary `float64` arithmetic, which can still overflow or
  lose precision. Other results are unchanged up to
  floating-point rounding.
- **BRR, Fay and SDR ignore custom replicate scales for centering too**: these
  methods warn that custom `replicate_rscales` are ignored (fixed scaling), but
  with `mse=False` a zero in those scales still removed that replicate from the
  centre, changing the standard error (replicate estimates `[0, 4, 2, 6]` with
  scales `[1, 1, 1, 0]`: SE 2.449 instead of 2.236). They now centre on every
  valid replicate, as the warning says; fits without custom scales are
  unchanged.

### Documentation
- **Numerical range guidance**: the methodology registry now gives
  floating-point range guidance for every estimator: keep the inputs (outcomes,
  covariates, weights, survey scales) and the quantities a method forms from
  them (weight ratios, replicate estimates and their deviations, point
  estimates and standard errors) of magnitude between about `1e-150` and
  `1e150` (roughly the square root of the `float64` range, where second moments
  stay representable). It is not an accuracy guarantee: ordinary `float64`
  rounding still applies within it. Data outside it is still accepted.
