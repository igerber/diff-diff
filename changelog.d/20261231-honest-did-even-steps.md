### Fixed
- **`HonestDiD` accepts event studies on evenly spaced periods with any step** (#1437), such as
  a survey held in 2002, 2004, 2006. `CallawaySantAnna` and `DMLDiD` event studies on such
  panels were refused as having gaps although no period was missing. The bounds equal those of
  the same data with the waves numbered 1, 2, 3, so for `method="smoothness"` `M` is per wave,
  not per year. An event time that is missing or has no standard error between two others is
  still refused, and so are unevenly spaced periods whose event times are not 1 apart; the
  message now says which of these it is. Bounds for periods 1 apart do not change.
- **`HonestDiD` refuses event times that are closer than the periods of the panel**: with
  `base_period="varying"` and first-treatment dates at different offsets from the periods
  (2012 and 2013 in a panel of 2010, 2012, 2014), neighbouring event times came from different
  cohorts, and the bounds compared them as if they were neighbouring periods. The message says
  how to set the dates. Dates that are all offset alike (2011 and 2013) are accepted.
- **`HonestDiD` warns when a varying base hides part of an anticipated effect**: with
  `anticipation` of two or more periods and `base_period="varying"` (the default of
  `CallawaySantAnna` and `DMLDiD`), later anticipated periods are compared with a period that may
  be affected already. The warning names these event times and recommends
  `base_period="universal"`. Bounds do not change.
