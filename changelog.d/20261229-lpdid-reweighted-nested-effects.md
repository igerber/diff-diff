### Fixed
- **LPDiD with `reweight=True` and nested fixed effects** now fits horizons
  and pooled windows where redundant dummies bring the column count above
  the number of clean controls. When each city belongs to one state, absorbing both
  gives the same estimate and standard error as absorbing city alone (#1392).
