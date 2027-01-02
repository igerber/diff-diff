### Documentation
- **Methodology notes checked against the papers** (no estimate changes):
  - `WooldridgeDiD`: the review of Wooldridge (2023) said that `exovar` covariates are not interacted.
    All three covariate parameters get the same interactions. The Poisson note now says that the
    exception from the incidental parameters problem is about unit dummies, and that cohort dummies
    cause no such problem in any of the models. (#1526)
  - Survey bootstrap of `SunAbraham` and `TROP`, and the survey-weight step of the `SyntheticDiD`
    bootstrap: the notes now name the sources of the weights, Eq. 3.4 of Rao, Wu and Yue (1992), and
    of the finite population correction, Eq. 4.1 of Rao and Wu (1984). The `TROP` note no longer
    says that the treatment effects are computed only once for all draws. (#1030)
