### Documentation
- **Staggered-estimator tutorials repaired** (`10_trop`, `11_imputation_did`,
  `12_two_stage_did`, `13_stacked_did`, `14_continuous_did`, `15_efficient_did`,
  `16_wooldridge_etwfe`). Each states what it estimates and assumes before the first
  fit, checks its estimates against a stated truth, and is committed with executed
  outputs and a drift test. Corrections of substance:
  - `10`: the tutorial raises the iteration cap, loosens the tolerance and explains
    both, including how the backends report non-convergence during cross-validation. The bootstrap interval is described as
    conditional on the selected tuning parameters. The claim that TROP recovers the effect where Synthetic DiD is
    biased, which the notebook's own numbers contradicted, is replaced by a comparison
    across 12 simulated panels: DiD is unreliable under factor confounding, and TROP
    and Synthetic DiD have similar errors in that design. The time weights are
    described as centred on the period being predicted, and `effective_rank` and
    `factor_matrix` as properties of the average of the per-observation fits.
  - `11`, `12`, `13`: the simulated effect grew over time while every table said "True
    effect = 2.0" (the true average was about 2.42); the data now have a constant
    effect.
  - `11`: Imputation DiD is no longer described as efficient "under homogeneous
    effects". It is unbiased under arbitrary effect heterogeneity and efficient under
    spherical errors; the pre-test result (Proposition 9) is stated for the
    pre-treatment coefficients.
  - `12`: the pre-treatment coefficients the prose described are now produced
    (`pretrends=True`), and the comparison with Imputation DiD separates what is
    identical (the overall and post-treatment estimates) from what differs.
  - `13`: the overall estimate is an average over the event window; the clustering
    section no longer claims `unit_subexp` gives narrower standard errors; clean-control
    definitions are no longer ranked.
  - `14`: the removed `overall_att` name is gone; strong parallel trends is stated as an
    assumption about outcomes under treatment (no selection into dose on gains);
    `control_group="lowest_dose"` is described with its requirements and what it
    identifies.
  - `15`: the PT-All comparison set is described as the estimator now builds it, with a
    single never-treated comparison; the hard-coded condition-number flag is gone;
    `EfficientDiD.hausman_pretest` is shown.
  - `16`: ETWFE and Callaway-Sant'Anna are compared on the same control group and
    reference period, where they coincide on a balanced panel without covariates; the
    `mpdta` section adds a state-clustered fit; the Poisson and logit examples check
    against a known truth.
- **Imputation DiD efficiency condition corrected across the documentation** (README,
  the three `llms` guides, the estimator-choice page, references and the
  Imputation, Two-Stage and Efficient DiD API pages): efficient under spherical errors
  and robust to effect heterogeneity, not "efficient under homogeneous effects". The
  Two-Stage API comparison table no longer says the two-stage and imputation
  estimators are consistent only under homogeneity.
- The `did2s` reference (Butts & Gardner 2022) is cited as *The R Journal* 14(3), not
  14(1).

### Testing
- Drift tests for tutorials 10 to 15 and `16_wooldridge_etwfe`; their entries leave
  the tutorial-conventions ratchet. Each also checks that the notebook still calls its
  data generator with the test's arguments (new helper `notebook_calls` in
  `tests/_tutorial_drift.py`). Tutorial 16's real-data checks load the committed,
  checksum-matched `mpdta` file through the loader, so they run offline, and a test
  runs its real-data cells on the synthetic fallback and asserts they fit nothing.
