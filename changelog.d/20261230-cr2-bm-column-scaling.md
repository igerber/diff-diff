### Fixed
- **CR2 Bell-McCaffrey column equilibration (#1390)**: column-equilibrated the
  design matrix, bread matrix, and contrasts by `sqrt(diag(bread_matrix))`
  inside `_compute_cr2_bm_vcov_and_dof` (and normalized the DOF noise-floor
  guard by contrast squared norm on both unweighted and weighted paths) so
  `vcov_type="hc2_bm"` standard errors, p-values, and Satterthwaite degrees of
  freedom do not depend on covariate units such as GDP in dollars.
