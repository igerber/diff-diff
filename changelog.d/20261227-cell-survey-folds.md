### Fixed
- **`DMLDiD` survey fits could skip an estimate depending on the seed** (#1236).
  A primary sampling unit (PSU) with weight only in another cohort could take a fold
  in the current comparison and leave no weight for training. Panel and repeated
  cross-section fits now count PSUs with positive weight in each comparison and
  reduce the fold count when needed. A cell with only one such PSU still skips.
  The full survey design remains in the variance calculation.
