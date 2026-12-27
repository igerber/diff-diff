### Fixed
- **`TripleDifference` with unequal survey weights gave wrong standard errors, and in the staggered
  design wrong effects**: the influence functions mixed row counts with weight totals. Standard errors
  of weighted fits change in both designs and with every method, and so do staggered effects where a
  cell has several comparison groups. Unweighted fits are not affected.
  - In simulations without an effect, with one group weighted three times as much, the 95% interval
    covered 85% (staggered), 90% to 91% (`dr` and `ipw`) and 99.8% (`reg`, far too wide). It now
    covers 94% to 95%.
  - The standard error of a single staggered cell can still be too small when the panel has cohorts
    that take no part in it, with or without weights (#1256). Where `pscore_trim` clips fitted propensities, the standard
    errors of `ipw` and `dr` are still only approximate, in both designs (#1265).
  - For 2x2x2 `reg` fits without covariates, the Taylor-linearized standard error now equals that of
    the three-way interaction in R's `svyglm` (#1248).
- **`TripleDifference` (2x2x2) with `estimation_method="dr"` and covariates**: one term of the standard
  error had the wrong sign. It matters most when the treated group's covariates shift between the
  periods (16% too large in one example); otherwise the change is usually small. R had the same error
  until `DRDID` 1.4.0 and `triplediff` 0.3.0; the result now equals the latter (#1268).
