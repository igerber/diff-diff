### Added

- **`ChainedDiD` (experimental)**: Bellégo, Benatia & Dortet-Bernadet (2025)
  chained difference-in-differences for panels in which units are observed at
  different subsets of dates. For each cohort, never-treated IPW comparisons
  over every observed pair of dates are chained into group-time ATTs with
  identity-weighted GMM, under parallel trends from the period before
  treatment. Missing outcomes (`NaN`, or `pd.NA`/`None` in nullable and
  `object` columns) mark unobserved unit-dates and are kept; `first_treat`
  takes `0` or `np.inf` for never-treated units; dates must be
  integer-valued (gaps allowed). Pairs need at least 20
  observed units per arm and control effective sample size 20; failed pair
  propensity fits are excluded with a warning and recorded reasons. Analytical
  unit-level or CR1 cluster inference; post-fit `aggregate("simple")` and
  `aggregate("event_study")`. Point estimates and standard errors match
  `CallawaySantAnna` IPW with a universal base on balanced panels on a regular
  calendar where every pair is supported and its propensity trimming does not
  bind (ChainedDiD does not trim), and R `cdid` 1.4.0.0 on 8 of 9 reference
  fixtures (the incomplete continuous-covariate fixture uses a different
  propensity criterion). Identity weighting ignores pair precision, so sparse designs can
  give wide or under-covering intervals; optimal weighting, bootstrap and
  simultaneous bands, not-yet-treated controls and survey designs are not
  offered.
- **Input boundary**: `check_inputs` gains `missing_outcome="unobserved"`,
  used by `ChainedDiD`: converted missing outcomes pass on as `NaN`, infinite
  values are still refused. Other estimators are unchanged.
