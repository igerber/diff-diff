### Fixed
- **`ContinuousDiD` survey-weighted analytical standard errors no longer apply the
  survey weights twice**. The per-unit influence functions already carry the survey
  weights; the Taylor-linearization route multiplied them by the weights again for
  probability and frequency weights, and the replicate-weight route did so for every
  weight type. The overall ATT and ACRT, the dose-response curves `ATT(d)` / `ACRT(d)`
  and the analytical event study were all affected, and the SEs could be too large or
  too small: on a two-period panel with probability weights of 10 on every fifth unit,
  the overall ATT SE was 1.40 against 0.40 from a once-weighted 2x2 linearization, and
  where the high-weight units had small residuals the SE was too small, so a fit could
  show false significance. The influence functions now go directly to the design-based
  variance (Taylor linearization or replicate weights), so the reported SEs, t-statistics,
  p-values and confidence intervals change on these fits, in either direction.
  Analytic weights under Taylor linearization and the survey multiplier bootstrap are
  unchanged.
  - Refit to get the corrected SEs. A saved analytic result keeps its stored overall and
    dose-response SEs; on a result that carries the post-fit aggregation kit,
    `aggregate("event_study")` recomputes the event-study SEs with the corrected code,
    so the two disagree until the model is refit.
  - Frequency weights under a survey design now get the same variance as probability
    weights, as in the library's other survey estimators. That variance does not yet
    treat a frequency weight as expanded copies of the unit (equal frequency weights
    of 2 give an SE about sqrt(2) larger than the expanded panel), a library-wide
    survey convention tracked separately.
