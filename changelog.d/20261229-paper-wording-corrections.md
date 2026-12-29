### Documentation
- **Descriptions of the source papers corrected** (no estimate changes):
  - `WooldridgeDiD(method="ols")` on a binary or count outcome: the `UserWarning` and the docs no
    longer say that the linear model is biased in all of the Wooldridge (2023) simulations with a
    correct nonlinear mean. It is less precise in all four designs and strongly biased in two.
    They also say that parallel trends in levels "can be unrealistic" for such outcomes, as the
    paper does, and not that it is implausible or invalid.
  - `WooldridgeDiD` with a single cohort keeps one effect per post-treatment period. The
    ATT of the unweighted OLS fit equals the 2x2 DiD on a balanced panel with a never-treated
    group, one pre-treatment and one post-treatment period, and no covariates.
  - `ImputationDiD`: in the unweighted fit, under the model of the pre-trend test and spherical
    errors, the test's coefficients are uncorrelated with the effect estimate, and independent of
    it if the errors are also normal.
  - `ContinuousDiD`: strong parallel trends gives `ATT(d|d) = ATT(d)` only together with parallel
    trends, and `ACRT` changes with the unit of the dose.
  - Paper reviews of Wooldridge (2023, 2025) and Borusyak, Jaravel and Spiess (2024): precision
    figures, aggregation definitions and the scope of several cited results.
