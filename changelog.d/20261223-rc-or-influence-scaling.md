### Fixed
- **Repeated cross-section OR uncertainty**: Correct the scaling of both control-period
  OLS estimation effects in `CallawaySantAnna` with covariates and
  `estimation_method="reg"`, including survey-weighted and unbalanced-panel
  fits, without changing the ATT.
