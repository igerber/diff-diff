### Added

- Add experimental native Python `ChainedDiD` for overlapping incomplete
  panels: never-treated controls, PT-post, normalised IPW and fixed
  identity-weighted GMM. Results include explicit support diagnostics,
  original-unit population accounting, full joint covariance, analytical
  unit/cluster inference and canonical post-fit aggregation. The pinned R
  comparison agrees on eight fixtures, with a documented propensity-fitting
  difference for incomplete continuous covariates. Fresh simulation coverage
  qualification remains incomplete. This does not implement conditional
  attrition correction or the complete `cdid` feature set.

- Require at least 20 observed units per arm and control ESS at least 20 for
  chained comparisons. Exclude failed pair logits with reasons and continue
  using remaining supported paths; the exclusion warning counts reasons and
  quotes the most frequent propensity failure. Outcome overflow raises with or
  without covariates. Restore the EPV check with `epv_threshold=10`: one warning
  per fit summarises retained low-EPV pairs, and contributing-pair
  `epv_diagnostics` is exposed for each estimable cell.
- Align the unreleased result API: plain-dict cells, `effect` and `skip_reason`
  in per-cell tables, `get_aggregation_weights_df(level)` with `skip_reason`,
  and standard group/time/observation/cluster metadata. Table `skip_reason`
  columns hold `None` for estimable cells on pandas 2 and 3; `n_obs` counts
  observed outcomes. Replace attribute access
  such as `cell.effect` with `cell["effect"]`; the old weights method is removed.
- Document the reference/free-pre-period construction, identity sandwich,
  clustering and per-pair propensity fit as explicit library choices. Retained
  thin pairs still cost precision; optimal weighting remains follow-up work.

- Add a reproducible same-panel Gaussian diagnostic comparing native HC0 with
  known covariance and benchmark-only design precision weighting. Preserve the
  production metric and failed qualification gates; the prototype's bounded
  simulation agreement is not general inference qualification.
