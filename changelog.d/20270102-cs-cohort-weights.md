### Fixed
- **`CallawaySantAnna` and `DMLDiD` averages on unbalanced panels**: the overall ATT and the event study
  weighted each (group, time) cell by the units observed in it, so a cohort with more missing rows got
  less weight. They now weight by the size of the whole cohort, as the estimand, R's `did` and the same
  fit with `cluster=` do. In a simulated panel with effects of 1 and 3 and 15% / 5% of the rows missing,
  the ATT was 1.94 and is now 1.82; with no rows missing it is 1.83 before and after (#1501). What changes:
  - The overall ATT, the event study and their inference, where missing rows, outcomes or covariates
    take a unit out of a cell. Cell estimates, group estimates and complete panels do not change.
  - `aggregate("total")` keeps its estimate, the sum of `n_treated` times effect. On such panels it has a
    standard error of its own; the one before was wrong, in simulations too small. It now also works with `cluster=`. A
    bootstrapped fit replays its draws for it, so a fit whose draws cannot be reproduced raises, as
    `aggregate("event_study")` does.
  - `vcov_type="jackknife"` without `cluster=`: a unit that enters no cell but belongs to a cohort in the
    averages now counts as a deletion unit, which can change every jackknife standard error slightly.
  - Results saved before this release keep their old `att`; refit them. `aggregate()` refuses unclustered
    jackknife results from before, except for `"simple"`.
