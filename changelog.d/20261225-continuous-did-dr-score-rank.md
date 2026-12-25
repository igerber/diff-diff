### Fixed
- **`ContinuousDiD` with `estimation_method="dr"`: SEs with two nearly collinear covariates are those
  of the fits the estimate used**: the outcome regression and the propensity model keep a direction
  down to a singular-value ratio of about `1e-7`, but the influence function dropped it below about
  `1e-5`, with no warning. Every `dr` SE could then be that of a smaller model: on one two-dose panel
  the SE of `ATT(1)` was 0.041, against 0.120 when the same covariates are coded without the near
  collinearity. Both first-stage terms are now built on the directions their own fit kept, for the
  analytical and bootstrap SEs, the dose curve and the event study, as `reg` already does. The
  propensity model is fitted on covariates scaled to unit root mean square, so a covariate of tiny
  scale no longer loses a direction; the large-coefficient separation warning now reads the
  coefficients on that scale. SEs of designs without near collinearity change only by rounding.
  Part of #1006.
- **`ContinuousDiD` with `estimation_method="dr"`: SEs when `pscore_trim` clips propensities**: the
  influence function treated the clipped propensities as the fitted ones, and the weights of clipped
  controls as if they still moved with the propensity model. It now uses the fitted probabilities,
  and no propensity term for clipped controls. On a panel where `pscore_trim=0.4` binds, the SE of the
  overall ATT goes from 0.0657 to 0.0714, the value refitting gives. Estimates are unchanged.
