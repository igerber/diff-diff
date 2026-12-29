### Fixed
- `WooldridgeDiD(method="logit", rank_deficient_action="error")` no longer refuses a
  full-rank fit because events are few: few events per variable only warn, whatever
  `rank_deficient_action` says. The warnings of this fit speak of the outcome model instead
  of a propensity score model, and no longer advise `estimation_method='reg'`, which
  `WooldridgeDiD` does not have. Fractional outcomes no longer get the warning: they have no
  events to count. Fixes #1308.
