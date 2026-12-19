### Fixed
- **Design lock for declared treated units: period order.** `DesignLock.fit`
  with `treatment=` / `post=` could fit the wrong periods and still report
  `match` when the period column was an ordered categorical whose labels sort
  differently (`m9` before `m10`), and refused a valid window when an unordered
  categorical listed its periods out of order. An ordered categorical is now
  read in its own order and any other column in label order.
- **`DesignLock.reconcile` and the `post` column.** A `post` column that holds a
  value other than 0 and 1 is now reported as a deviation for every lock, and
  for declared treated units so is one that returns to 0 after its first 1.
  Both could be reported as `match`.
