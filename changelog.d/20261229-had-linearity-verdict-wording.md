### Fixed
- **HAD pretest linearity rejection verdicts now state what was tested.** All five linearity
  rejection verdict messages in `diff_diff/had_pretests.py` previously reported
  `"heterogeneity bias"`, even when the rejection was caused by nonlinear untreated trends with
  zero treatment effect. They now report that outcome changes (or outcome changes net of
  unit-specific linear trends when `trends_lin=True`) are not linear in dose (heterogeneous
  effects or nonlinear trends). Test statistics, p-values, and rejections are unchanged.
  Fixes #1372.
