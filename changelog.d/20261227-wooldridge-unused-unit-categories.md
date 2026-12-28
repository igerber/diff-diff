### Fixed
- **`WooldridgeDiD` with survey weights and a categorical unit column**: on pandas 2, a fit with at
  least one zero-weight row was refused with "Survey weights sum to zero for unit(s)" when the
  column still listed units that had been filtered out. Those units are now ignored, as with
  integer ids. No estimate changes. Fixes #1291.
