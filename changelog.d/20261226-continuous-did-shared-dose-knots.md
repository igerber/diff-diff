### Fixed
- **`ContinuousDiD` with `num_knots >= 1` when many treated units share a dose**: interior knots are
  placed at quantiles of the treated doses, so one could fall on the highest or lowest dose. The dose
  curve was then wrong (highest) or every slope was 0 (lowest). Such a knot is now left out, with a
  warning that gives the number used, and `ATT(d)` and `ACRT(d)` are reported where the doses
  identify them. When several knots fall on one interior dose, `degree - 1` of them are kept (one for a linear spline); with more, the
  curve had a corner or a jump at that dose and no slope there. `num_knots` on the results is the
  number of knots used. Fits that keep all their knots are unchanged. Fixes #1209.
- **`ContinuousDiD` with `num_knots >= 1` on part of a survey**: units outside a
  `SurveyDesign.subpopulation()`, or with zero weight, no longer place the knots or the default dose
  grid. With one interior knot, `ATT(5)` was 15.0 where a fit on the subpopulation's rows gave 11.25;
  both now give the same curve. The default `num_knots=0` still fits the same polynomial, and its
  default grid covers the doses of the units that count; where zero-weight units had stretched the
  dose range so far that the curve was withheld, it is now reported. Fixes #1229.
