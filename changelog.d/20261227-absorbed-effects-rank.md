### Fixed
- **Standard errors with three or more absorbed fixed effects**: `DifferenceInDifferences(absorb=)`
  counted redundant levels twice, for example with `absorb=["unit", "state", "time"]` where each unit
  belongs to one state, or with unit, state-year and industry-year effects. Standard errors, p-values
  and intervals were too wide without a warning (typically by 3 percent in 200 simulated panels, by up
  to 41 percent when the effects use up much of the sample), or NaN. They now equal those of the same model with
  `fixed_effects=`, wherever that can be fitted (it needs at least as many rows as columns). With `fixed_effects=`, and with `LPDiD(absorb=)`, three or more effects nested in
  the cluster were subtracted too often, which made the standard error too small, or NaN; that is
  fixed too. `LPDiD` still needs more rows than design columns at each horizon, redundant dummies included
  (#1283).
  Estimates do not change, nor do fits with one or two such effects. Above 2,000 connected
  levels, effects that overlap without containing each other get a bound instead. It can only make
  the standard error larger, or withhold inference (NaN) when the effects use up nearly the whole sample (#1219).
