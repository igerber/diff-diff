### Fixed
- `PowerAnalysis.sample_size()` rounds each group up, so the returned sizes reach the target power also with unequal groups, and reports the power of those sizes instead of the target. With equal groups, an odd total becomes the next even one (337 is now 338). `required_n` in the results of `power()` follows the same rule.
