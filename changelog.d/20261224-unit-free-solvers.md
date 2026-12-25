### Fixed
- **`WooldridgeDiD(method="poisson")` raises instead of returning an ATT it cannot estimate**
  (#1068): when the fit does not converge, when every outcome is zero, when the data carry
  almost no information about a coefficient, and when a cell's counterfactual is not identified because the observations behind it have only zero counts (for example,
  all never-treated units) or when rounding could decide whether it is (a near tie still counts as a tie when the estimated rounding error is at most `1e-10`). These fits returned numbers with a "did not converge" warning. Zero
  counts that leave the ATTs identified, such as a treated cell with no events, now give a
  warning that says so; their ATTs are unchanged and their standard errors change slightly,
  because coefficients without a finite estimate no longer enter the variance.
- **`WooldridgeDiD(method="poisson")` with a survey design: standard errors no longer depend
  on the scale of the outcome.** Outcomes with fitted means below `1e-20` got standard errors
  that were far too small.
- **`StackedDiD(balance="entropy")` no longer depends on a covariate's units** (#1065). The
  balancing tolerance was absolute, so covariates with large units (a standard deviation of
  `1e3` or more, such as income) could make a valid fit raise, and small ones (`1e-6` or less)
  were balanced only partly or not at all, without a warning. A covariate that is constant
  among the controls must now equal the treated mean up to rounding, and so must a linear
  combination of covariates. Two nearly equal covariates, which used to raise or could be left
  unbalanced on their difference, are balanced; if they agree to about 11 digits or more, but
  not exactly, the fit raises.
