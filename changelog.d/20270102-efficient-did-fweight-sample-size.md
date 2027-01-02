### Fixed
- **`EfficientDiD` with `covariates=` and frequency weights gives the estimate of the data
  written out**: the kernel bandwidth, the choice of the sieve degree and the upper limit of
  the inverse propensities counted the stored rows instead of the units they stand for, so
  the same data gave another estimate and standard error in the two forms. Results with
  sampling weights, or without covariates, do not change (#1490).
