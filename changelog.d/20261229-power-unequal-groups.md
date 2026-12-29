### Fixed
- `PowerAnalysis.sample_size()` with unequal groups rounds each group up, so the returned sizes reach the target power, and reports the power of those sizes instead of the target.
