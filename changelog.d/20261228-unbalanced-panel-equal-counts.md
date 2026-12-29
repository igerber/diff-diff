### Fixed
- **`BaconDecomposition`, `LWDiD` and `validate_did_data()` warn about an unbalanced panel also when
  every unit misses the same number of periods**, as in a rotating panel. They compared the units
  only with each other, so such a panel passed for balanced, and the weighted sum of the Bacon
  components could differ from the two-way fixed effects estimate without a warning. The warning of
  `validate_did_data()` now gives the number of units with missing periods. No estimate changes.
