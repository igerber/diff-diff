### Added
- **Declared treated units that start at different times** (experimental): `diagnose_design` accepts a dict
  `treated_units={97: ["A", "B"], 101: ["C"]}` beside `cohort_periods=[97, 101]`. The placebo runs move the
  whole schedule through the history, and the random-units check keeps the wave sizes. The placebo event
  study with `PreTrendsPower` and `HonestDiD.power_by_M`, and the design lock with `fit` and `reconcile`,
  work for such a rollout too. The periods must be evenly spaced, and an estimator whose settings leave a
  wave out is refused. `StackedDiD(weighting="population")` needs one population per unit for all periods.
  - `DesignDiagnosisResults` and `DesignLock` gain `treated_periods`, the adoption period of each entry of
    `treated_units` (`None` with one adoption period).
  - The lock file schema is 1.2; files of 1.0 and 1.1 load unchanged.
  - The warning of a lock of declared units now says that choosing among estimators on the same placebo
    dates overstated power by 5 percentage points or less in the simulations (2 before). In the simulated
    rollouts the estimate was up to 2.3 points, and its upper 95% bound 4.6.
