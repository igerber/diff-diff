### Fixed
- **Standard errors with covariates of a large level, or nearly collinear, in `CallawaySantAnna`,
  `TripleDifference` and `LPDiD`**: the influence functions now cover the directions the propensity
  and outcome fits used, instead of applying a stricter rank rule of their own.
  - A covariate whose level is `4e4` standard deviations or more (a Unix timestamp with a spread
    below about 12 hours) changed the standard error of `CallawaySantAnna` with `ipw` or `dr` (with
    `panel=False` also `reg`), of `TripleDifference` with any method, and of
    `LPDiD(reweight=True)`, the last without a warning. In staggered `TripleDifference` the effect
    changed too where a cell has several comparison groups. The same happened with near-identical
    covariates (#1003, #1006, part of #1064).
  - `CallawaySantAnna` with `reg` gave a wrong standard error for a covariate that is constant
    among the comparison units at a value such as 0.1.
  - `TripleDifference` ignored that a covariate was dropped only among the comparison units, and
    gave a standard error that was far too small in a simulated case (0.30 instead of 1.08; a
    bootstrap gives 1.05).
  - `TripleDifference` applied the correction of a regression in cells so small that a mean replaces
    the regression.
  - The rank warnings now say "rank-deficient first-stage fit" instead of "rank-guarded inverse",
    and appear only when a fit dropped a column or a direction. `LPDiD(reweight=True)` has a new one
    for a direction dropped among columns that were kept.
