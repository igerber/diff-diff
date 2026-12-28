### Fixed
- **`SyntheticControl`, `SyntheticDiD` and `LWDiD` keep large integer unit ids apart**: with a
  `uint64` unit column that holds both small ids and ids above `2**63`, the units were looked up
  with a plain list, which numpy reads as `float64`. Neighbouring large ids were rounded to the same
  number, so a unit could be given another unit's outcomes, or its cluster in `LWDiD` with a
  `cluster` column other than the unit, without an error. The conformal tests and intervals of
  `SyntheticControl` read the donors in the same way and are fixed too, and the bootstrap of `LWDiD`
  with one treatment date no longer stops with an error on such ids. Results from such ids should
  be recomputed. So should clustered bootstrap results of `LWDiD` when the unit column stores negative
  ids and ids above `2**63` as Python integers. Results with other unit ids are unchanged. Fixes #1310.
- **`LWDiD(cluster=...)` with the unit column as the cluster**: the bootstrap with one treatment
  date no longer stops with a `KeyError`.
