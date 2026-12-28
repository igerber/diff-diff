### Fixed
- **`LWDiD(estimation_method="ipw")`: standard errors with clipped propensities** (#1199): the
  influence function divided the comparison units' terms by the number of treated units, while the
  estimate divides by the sum of their clipped odds. When `pscore_trim` clipped comparison units,
  the standard error was too small on average (0.133 instead of 0.145 in a simulation with
  `pscore_trim=0.25`, where the estimates had a standard deviation of 0.142). It now follows
  from the derivatives of the estimate in the unit weights. Standard errors without clipping, or with the
  default `pscore_trim`, can change too, in either direction: by 1-2% in the median of simulations with 100 to
  400 units, and by more than 10% in some samples. The ATT and `estimation_method="dr"` are unchanged.
