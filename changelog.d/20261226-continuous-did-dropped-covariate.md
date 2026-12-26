### Fixed
- **`ContinuousDiD` with covariates no longer reports a cell whose control regression drops a nearly
  collinear covariate that differs from the others**: the fit printed only the generic "Rank-deficient
  design matrix" warning, and its estimates depended on how the covariates were written. On a panel
  with doses 1 and 2 and covariates `z` and `z + 2**-26 u`, `ACRT(2)` was 6.97 (SE 0.97), against 1.96
  (SE 0.03) with `z` and `u`. Such a cell is now withheld whole under `reg` and `dr`, with a warning
  naming the cell and the covariates. A covariate that duplicates others up to rounding (the same
  variable in other units, standardized, or a sum of the others) is still dropped without effect, unless
  it tips the rank check near its `1e-7` cutoff, which withholds the cell with the warning; a
  copy that float32 storage has changed can count as different. A difference near the rounding of the covariates' own
  values, or a small one on a covariate that mixes very different magnitudes, can pass as a duplicate and
  is then still reported (REGISTRY ContinuousDiD Note 17). Part of #1004.
