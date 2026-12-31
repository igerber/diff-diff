### Fixed
- **LPDiD with `reweight=True` and nested fixed effects** now fits horizons
  and pooled windows where redundant dummies bring the column count above
  the number of clean controls. When each city belongs to one state, absorbing both
  gives the same estimate and standard error as absorbing city alone (#1392).
- **`LPDiD(reweight=True)` withholds inference that rests on one control unit of a city** (#1427), or
  of another absorbed effect or covariate value. The regression fits that unit exactly, so its noise
  was in the estimate but not in the standard error, which was too small without a warning. The
  estimate is unchanged; the standard error, t-statistic, p-value and interval are now NaN with a
  `UserWarning`. To get them, absorb a coarser effect or merge the city with another one.
