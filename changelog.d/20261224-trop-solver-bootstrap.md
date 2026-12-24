### Fixed
- **TROP survey bootstrap: the finite population correction is no longer understated**
  (#1028). Treated and control arms of a survey stratum now use the stratum's own
  sampling fraction. Before, standard errors with `SurveyDesign(fpc=...)` were too large,
  and a fully enumerated stratum still added variance.
  - An `fpc` smaller than the number of units, when no PSU column is given, now raises
    `ValueError`.
- **TROP(method="global")** no longer drops unit or period effects whose kernel weights are
  very small. When units lay far apart relative to `lambda_unit`, the fit could return a
  wrong ATT with no warning, or refuse with "All weights are zero". Other fits change only
  at rounding level.
- **TROP(method="global")** no longer depends on how units are labelled when a
  cross-validation fold holds out a unit's only usable control outcome. Before,
  relabelling units on such a panel could change the selected penalties and the ATT.
- **TROP**: control cells whose kernel weight is too small for double precision (a kernel
  exponent above about 708) no longer count as support. Treated cells with no other
  support get no effect, with a warning; before, they could get a wrong one.
- **TROP** survey bootstrap: the global method keeps draws whose control weights are all
  zero, as the local method does.
- **TROP(method="global")** with the Rust backend: with `lambda_unit=0`, a unit without an
  observed pre-period outcome switched the factor term off in cross-validation. It now has
  weight zero, as in the Python backend.
- **TROP(method="local")** with the Rust backend: with `lambda_nn=0`, cross-validation and
  bootstrap refits now use the exact unpenalized factor term, as the Python backend does.
  Before, they stopped short of it when the kernel weights were not uniform.
- **TROP** bootstraps with the Rust backend now warn when replicate fits do not converge,
  as the Python backend does.
- **TROP** bootstrap with the Rust backend: draws in which a treated cell loses its control
  support, or in which no treated cell has survey weight, are now handled as in the Python
  backend. Before, the standard error could be wrong or `NaN` with no warning.
- **TROP** reports `NaN` standard errors and inference, with a `RuntimeWarning`, when all
  bootstrap draws are exactly equal, for example when all treated units share one PSU.
  Before, it could report a standard error near 1e-16 and a p-value of 0. Draws that
  differ only by rounding still give a finite standard error, a known limitation of the
  library's bootstraps.

### Changed
- **TROP** bootstrap standard errors divide by the number of draws `B`, as Algorithm 3 of
  Athey et al. (2025) does, instead of `B - 1` (#991). They are smaller by a factor
  `sqrt((B - 1) / B)`: 0.25% at the default 200 draws.

### Performance
- **TROP** bootstraps on panels with missing cells use the Rust backend, and the global
  method's fixed-effects solve is faster on both backends.
