### Fixed
- `PowerAnalysis.sample_size_curve()` no longer returns an empty table when the required sample is very small, and the power in a row is that of its own total, from 4 units on: with a very unequal `treat_frac` a small total counted one unit too many.
