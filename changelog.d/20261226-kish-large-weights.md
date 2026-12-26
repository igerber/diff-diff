### Fixed
- **Survey fits no longer stop with `OverflowError` on very large weights**: the Kish effective
  sample size and design effect were formed from `sum(w)**2`, which overflows for weights of about
  1e149 and up, inside the documented input range. They are now formed from weights rescaled by a
  power of two, so ordinary results are unchanged. The same applies to `cell_n_eff` in
  `aggregate_survey`. Fixes #1149.
