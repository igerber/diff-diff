### Fixed
- **`HonestDiD(method="smoothness")` extends the FLCI standard-error search above the
  minimum-bias weight bound when using finite degrees of freedom**: under small
  degrees of freedom (`df_survey`), folded non-central $t$ interval half-lengths can
  decrease at standard errors above `h0`, so stopping the search at `h0` left
  smoothness intervals slightly longer than optimal (especially around 1–2 degrees of
  freedom). When `df` is finite and `num_pre >= 2` with non-constant variance, the search
  now covers `[hmin, max(h0, W_ref / cv(0))]` at exact `var(w) == h^2` above `h0` and
  scores each candidate using its own standard error; normal-distribution intervals
  (`df=None`) remain unchanged. Fixes #1432.
