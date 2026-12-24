### Documentation
- **Units and level of a covariate**: REGISTRY.md, "Numerical conventions", now states that
  changing a covariate's units or adding a constant to it should not change effects or
  standard errors, and lists where this does not hold today, among them covariates with a
  level of about `1e7` standard deviations in most estimators (#1064),
  `StackedDiD(balance="entropy")` (#1065), `ChangesInChanges` in small cells (#1066) and
  `WooldridgeDiD(method="poisson")` (#1068). For most of them, centering and rescaling the
  covariates before the fit avoids the problem.
- **Input contract, unit labels and row order (IC-07, IC-08)**: the page now names the
  exceptions: seeded draws and `DMLDiD` folds, `SyntheticControl` when its donor weights are
  not unique, the default bin count of `RDPlot` with tied running values (#1067),
  `LWDiD` matching with tied propensity scores or without replacement (#1085), and
  `ChangesInChanges` with covariates and tied outcomes.

### Testing
- **Every estimator that takes an outcome column is refitted with shuffled rows, with
  relabelled units where the data name units, and with shifted and rescaled covariates where
  it takes them**, in `tests/test_input_contract.py`. New estimators are enrolled automatically,
  and known failures are expected failures that name their issue: strict ones, except two
  that rounding makes pass on some platforms.
