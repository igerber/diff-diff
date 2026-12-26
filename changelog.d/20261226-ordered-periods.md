### Fixed
- **`ChaisemartinDHaultfoeuille` and `SyntheticDiD` follow the declared order of an ordered
  categorical time column** (`Jan < Feb < Mar`). They sorted the periods alphabetically,
  which gave wrong estimates and standard errors. Refit results from such a column; numeric, date
  and string columns are not affected. `SyntheticControl`, `TROP` and `check_parallel_trends`, which
  stopped with an error, now accept the column. `profile_panel` no longer counts categories without
  units as cohorts. The other parallel-trends checks, the placebo tests, `rank_control_units`,
  `balance_panel` and `summarize_did_data` follow the order too. Fixes #1154.
- **`check_parallel_trends_robust` and `equivalence_test_trends` without `unit=`** compare the two
  groups over the same spans of time when one group has no data in some periods, and warn. They
  compared, say, two-year changes of one group with one-year changes of the other (#1200).
