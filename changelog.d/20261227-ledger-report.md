### Added
- **`FitLedger.report()` lists every recorded fit for a write-up**: a Markdown section with the
  settings in which the fits differ, the data, the estimates and intervals, robustness checks,
  failed calls, and what the list can miss. A fit without one overall estimate shows its number of
  coefficients, which `to_dataframe()` holds. `presented=` marks the fits behind the headline and
  `derivation=` adds the author's own sentence on how it follows from them. For a project ledger,
  `label=`, `script=` and `since=` select fits, and the section says how many are left out.
  `python -m diff_diff ledger report` prints the same section. Nothing is written to a file.

### Changed
- `python -m diff_diff ledger show` starts each line with the row number that
  `ledger report --presented` takes.

### Fixed
- `FitLedger` records the standard errors of a `LinearRegression` as its `get_se()` gives them. With
  one cluster per treatment arm, for example, it recorded rounding residue (about 1e-16) where
  `get_se()` is NaN. Records made before this version keep the old values.

### Documentation
- Tutorial 36 shows a `with FitLedger()` block, its export and check, and the new section.
