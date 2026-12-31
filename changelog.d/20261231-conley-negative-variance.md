### Fixed
- **The ATT of `TwoWayFixedEffects` and `DifferenceInDifferences` and the cohort effects of `SunAbraham` with `vcov_type="conley"`: no standard error of 0 for a negative variance.**
  A Conley kernel, mostly `"uniform"`, can give a negative variance. The standard error was
  then reported as 0. It is now NaN, like the rest of the inference, and a warning names the
  estimates. `LinearRegression` returns NaN as well. Estimates and all other standard errors
  are unchanged. (#1403)
