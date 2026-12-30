### Fixed
- **`EfficientDiD` inverse propensity cap and overlap warning ignore zero-weight units.** In
  `estimate_inverse_propensity_sieve`, the upper clipping bound and overlap warning threshold now
  use the positive-weight unit count (`n_units_pos`) instead of the total row count (`n_units`),
  preventing zero-weight survey rows from raising the cap and changing the ATT or SE under poor
  overlap. Fixes #1374.
