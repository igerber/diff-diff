### Documentation
- **Methodology Registry corrections**: the `SpilloverDiD` notes cite Gardner (2022)
  section 3.3 for the two-stage GMM variance (also in docstrings and `llms-full.txt`),
  no longer claim that the first-stage correction raises SEs by a few percent (it can
  raise or lower them), and
  state the centering rule of the serial Conley x survey term instead of a wrong
  size for the uncentered version. The `HeterogeneousAdoptionDiD` covariates note
  no longer suggests pre-residualizing the outcome, and the `SyntheticDiD` placebo
  note says that `fpc` is dropped from a copy of the survey design rather than kept
  in the results.
