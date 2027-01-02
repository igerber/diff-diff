### Added
- **`ForecastedTreatmentEffects` (experimental)**: the average effect of a launch that reached every
  unit on the same date, with no untreated group (Botosaru, Giacomini & Weidner 2027, FAT). Each unit
  is forecast from its own past with a polynomial trend (`forecast_window`, `trend_degree`), with an
  optional seasonal difference (`season_length`), and the effect is the average of actual minus forecast.
  - The default standard error, `variance_method="placebo_dates"`, is a library addition: it repeats the
    calculation at earlier dates and builds the standard error from how far those placebo launches miss
    zero, which captures shocks that units share. It needs 12 placebo dates; with fewer, the estimate is
    reported without a standard error. `variance_method="cross_sectional"` is the paper's standard error,
    which assumes independent units.
  - Estimates and the cross-sectional standard error match the authors' R package `fatEstimator`.
  - `BusinessReport` and `DiagnosticReport` refuse the results, because both describe parallel trends.

### Fixed
- Confidence intervals no longer depend on the dtype of `alpha`: a very small NumPy `float16` or
  `float32` value, such as `np.float16(1e-4)`, could give an infinite interval.
