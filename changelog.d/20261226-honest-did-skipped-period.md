### Behavioral Changes
- **`HonestDiD` on a `TwoWayFixedEffects` event study now raises `ValueError` when the periods used
  are not evenly spaced**, such as yearly data without 2003. The restrictions compare consecutive
  periods, but 2002 and 2004 were read as one step apart, without a warning: with a linear trend
  and no effect, `M=0` gave an interval around the trend of the skipped year instead of 0. The
  message names the long steps. A gap in names such as "Jan" or "wave 1" still cannot be seen. A
  column that mixes date formats ("2024-01" and "2024-01-02") is refused. Evenly spaced periods are
  unaffected, and so are consecutive months, weekdays (Friday to Monday is one step) and codes such
  as 202312, 202401. For irregular waves or trading days, number the periods 0, 1, 2, ... Results
  from data with a skipped period should be recomputed. Fixes #1172.
