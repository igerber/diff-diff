### Added
- **`HeterogeneousAdoptionDiD(design="mass_point")` accepts untreated units as the
  mass point (`d_lower=0`)**: the estimate is the mean outcome change minus that of the
  untreated units, divided by the mean dose, and it targets the WAS. This extends the
  paper's Section 3.2.4. It was refused before; `design="auto"` never selects it.
  `vcov_type` defaults to `"hc1"` there and stays `"classical"` for `d_lower > 0`. With one
  untreated (or one treated) unit or cluster, or a standard error at rounding level, the
  inference is NaN with a warning.

### Changed
- **`HeterogeneousAdoptionDiD` warns about doses that make a continuous-design fit
  unreliable**: at most one `UserWarning` per fit, when the gap from 0 to the lowest
  positive dose is wider than the span of the lowest 21 distinct positive doses (the
  baseline depends on the fit across the gap), or when a local polynomial fit has fewer distinct doses than
  coefficients (coarsely rounded doses). Estimates do not change.

### Fixed
- **`HeterogeneousAdoptionDiD` names the cause when too few distinct doses lie near the
  lowest one** (#1271): untreated units next to doses that start well above 0, or coarsely
  rounded doses, ended in a Cholesky or `float()` error, and fewer than 21 units in one that
  advised a bandwidth setting the estimator does not have. The `ValueError` now gives the
  counts and the alternatives, for two-period and event-study fits. Some of these samples
  returned NaN without a message.
- **`HeterogeneousAdoptionDiD` refuses a two-period panel in which treatment ends**: with
  positive doses in the first period and none in the second, it took the later period as the
  baseline and reported the effect with the wrong sign. Time labels without an order (strings)
  are not checked.
