### Fixed
- **Clustered standard errors when clusters differ much more than the noise**: the CR1 and CR2
  variances were formed in an order that lost half the digits when large differences between
  clusters cancel from the effect: units with very different levels in a regression without unit
  effects, or a steep common trend in `StackedDiD`. The standard error could then be several times
  too large, zero or NaN; with levels in steps of 0.5 and noise of sd 1e-7 it was 5 times (NumPy)
  or 11 times (Rust) its exact value. It is now accurate on both backends. Ordinary fits agree
  with earlier releases to about 1e-14 (#1077). Survey-design variances still have this limitation
  (#1078).
- **`DifferenceInDifferences`, `TwoWayFixedEffects` (static and event study), `StackedDiD`,
  `LinearRegression` and `wild_bootstrap_se` withhold a positive standard error at or below
  `1e-12` of the outcome's largest magnitude**, as `CallawaySantAnna` already does. Such a value
  cannot be told apart from rounding, and typically comes from an outcome the model explains
  exactly: SE, t-statistic, p-value and interval are NaN with one `RuntimeWarning`, and the point
  estimate is kept. The same now happens on ordinary data when one treated and one control cluster
  leave the clustered variance zero by construction and it comes out as positive residue, where
  p-values near 1e-14 were reported. (An analytical standard error of exactly 0 stays 0, with NaN
  inference and no warning; the wild bootstrap returns NaN for the standard error too.) A withheld
  period also leaves the event-study covariance, and `simulate_power` counts such a replicate as
  failed. `LinearRegression` and `wild_bootstrap_se` measure a coefficient in its regressor's
  units, and also withhold a coefficient whose clustered variance is zero by construction but
  comes out as positive residue, such as a unit dummy in a fit clustered by unit. Noiseless data
  can still give finite inference where the residue is above that cutoff: with a survey design
  (#1078), or on an unbalanced `TwoWayFixedEffects` panel with a very small outcome (#1083).
- **Wild cluster bootstrap with noise below about 1e-7 of the outcome's level**
  (`wild_bootstrap_se`, and `inference="wild_bootstrap"` of `DifferenceInDifferences` and
  `TwoWayFixedEffects`; also the wild bootstrap of `LWDiD`): the variances of the bootstrap draws
  lost their digits, so p-values and intervals could be far too small (0.02 instead of 0.15 in one
  exact comparison). They are now computed relative to the estimate. A draw without any variance
  counts as more extreme than the sample whether its variance comes out as exactly 0 or as
  residue, and has an infinite statistic in the returned distribution; one whose effect is zero
  too has no statistic and is left out. On ordinary data p-values are unchanged.
- **`wild_bootstrap_se` with a design matrix of a small integer type** (such as `int8`) could
  overflow and return a wrong p-value and interval. The design is now converted to float64.
