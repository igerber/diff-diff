### Fixed
- **CR2 Bell-McCaffrey DOF warnings for nuisance dummies (`#1495`)**:
  `TwoWayFixedEffects` (static and event-study) and `DifferenceInDifferences`
  with `vcov_type="hc2_bm"` now warn about leverage-one or noise-floor
  Satterthwaite degrees of freedom only when a reported effect coefficient is
  affected, reusing `_effect_cols` on `LinearRegression.fit`. All degrees of
  freedom and NaN guards are unchanged; direct `LinearRegression` and
  `linalg` calls still warn across all columns by default.
