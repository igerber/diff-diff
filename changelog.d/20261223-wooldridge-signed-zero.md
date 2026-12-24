### Fixed
- **WooldridgeDiD** now centers time-varying covariates within cells defined
  by cohort and period values. Mixing `0.0` and `-0.0` in a label column
  could split a cell and change the estimated treatment effect (#1017).
