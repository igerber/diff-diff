### Fixed
- **`ContinuousDiD` B-spline knots and the default dose grid snap onto an observed dose when a
  quantile lands within 1e-9 of the dose range of it.** `np.linspace(0, 1, 6)[3]` is `0.6000000000000001`, so a knot
  meant for dose 19 landed at `19.000000000000004` and `ACRT(19)` returned the slope to its left
  instead of the right-hand slope documented in REGISTRY. A point of the default grid just below a
  knot had the same effect, also at a knot between two doses.
