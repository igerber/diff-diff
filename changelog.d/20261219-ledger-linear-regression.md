### Added
- **`FitLedger` records `LinearRegression.fit()`**: one entry per call that your
  code makes, with the number of coefficients as the result. `X`, `y`, weights,
  cluster ids and other arrays or lists among its parameters and arguments are
  stored as digests, not as values. As for every estimator, the entry of a fit
  that raises keeps the exception's message, which can quote values from the
  data. Regressions that the library runs inside its own estimators are not
  recorded.
