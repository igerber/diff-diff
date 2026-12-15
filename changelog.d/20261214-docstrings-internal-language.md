### Documentation
- **Public docstrings describe current behaviour**: outside the
  `HeterogeneousAdoptionDiD` family, the docstrings and `#:` attribute
  comments that the API reference and `help()` show no longer cite internal
  milestone names, ledger ids, design-spec sections, PR labels, tracking
  files or promises of future work; release history a reader needs is kept
  as a `versionchanged` note.
- **`ChaisemartinDHaultfoeuille` docstrings corrected**: the estimator and
  results docstrings no longer say `DID_M` equals the dynamic `DID_1` (it
  uses period-based stable controls and can differ on mixed-direction
  panels); `att`, `se`, `coef_var`, `is_significant` and
  `significance_stars` now describe the overall estimand for each `L_max`
  (`DID_M`, `DID_1`, or the cost-benefit `delta`, NaN with
  `trends_linear=True` and `L_max >= 2`); and the multi-switch filter is no
  longer described as matching R `DIDmultiplegtDYN`, whose default keeps
  binary `0 -> 1 -> 0` groups. The results and bootstrap-results docstrings,
  and the Methodology Registry's dCDH bootstrap-inference and delta-SE
  Notes, now state the inference for each `L_max`: with bootstrap, the
  `L_max >= 2` `delta` uses analytical inference (a survey-df t reference
  on survey fits) while `event_study_effects[1]` keeps its bootstrap
  inference, and the top-level joiners/leavers fields are NaN for
  `L_max >= 1`.
- **dCDH cost-benefit `delta` caveats documented**: the docstrings and
  Methodology Registry now state that the `L_max >= 2` `delta` SE omits the
  covariance between horizons, so its interval can be too narrow (the
  coverage statement cites Theorem 1 of the dynamic paper and its
  conditions for each `DID_l` of a fit without covariates, trends or a
  survey design, and calls the `DID_M` interval a library extension, as
  distinct from the 2020 appendix's own variance and Theorem S6), and
  that `delta` is a ratio
  truncated at `L_max` which, outside sustained binary adoption (dose
  increments other than 1, or returns to baseline), is a dose-share
  weighted average on the outcome scale rather than the paper's per-dose
  ratio (a labeled Registry Note). Both are tracked for a code fix.
- **dCDH `summary()` inference note**: under a `delta` headline the note
  states the covariance caveat (and, with bootstrap, that the p-value and
  CI are analytical rather than "normal-theory", since survey fits use a
  t reference); under a `DID_M` or `DID_1` headline it points to the
  Methodology Registry for its variance method and the scope of the
  coverage results instead of asserting coverage (naming the survey-design variance on survey fits); without a
  finite headline SE and CI endpoints (for example
  `trends_linear=True` with `L_max >= 2`, or a `delta` whose horizon SEs
  are partly NaN) it prints neither the coverage note nor the `delta` note.
- **dCDH `DiagnosticReport` target description**: the `delta` definition
  now describes the weights as each horizon's share of the summed current
  dose increments and says when `delta` matches Lemma 4, instead of
  "cumulative dose".

### Testing
- **Docstring guard**: `tests/test_docstring_internal_language.py` scans the
  published docstrings and `#:` comments of `diff_diff` (public names in
  public modules, objects re-exported through `__all__`, and members
  inherited from private base classes) with the shared internal-language
  patterns, which gain design-spec, release-program, cut-sequence, internal
  PR label, review-round and line-reference forms, plus a docstring-only
  check for pointers to repository test files.
