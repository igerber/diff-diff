### Behavioral Changes
- **`ImputationDiD`: which pre-treatment event times are left out when the data do not identify all** (#1228):
  without never-treated units some leads are tied to each other. The covariates now come first, then the
  leads from the one closest to the treatment backwards, so usually the earliest tied leads are left out.
  Before, a pivoted QR chose, and with several ties (cohorts 4, 6 and 8, for example) the order of the rows
  could change the choice.
  - Single pre-treatment coefficients in `aggregate("event_study")` and `pretrend_test()` can therefore
    differ from earlier versions in designs with leads left out. They are relative to those: a deviation
    at an event time that stays appears there, one at an event time that is left out moves the
    coefficients of the others. Size and sign depend on the design: with cohorts 4, 6 and 8 a jump of 1
    at -6 shows as -1 at -4 and -2.
  - The ATT and the post-treatment rows do not change. Joint tests that gave a number do not change either,
    with four exceptions: a covariate that equals or nearly equals a lead or a combination of leads; a
    covariate whose unit levels are millions of times larger than its variation within units; residuals at
    the rounding level of the covariates (then NaN with a warning); and, also
    without covariates, a combination of leads whose variance is at most 1e-14 of the largest. The
    covariance then counts as singular, and the test is NaN with a warning.
  - `n_leads` and `df` in the result of `pretrend_test()` count the leads tested, not the leads asked for.
    The others stay in `lead_coefficients` as NaN, and `summary()` lists them.
  - `rank_deficient_action="error"` also raises when a lead and the covariates are too close to collinear
    to be told apart.

### Fixed
- **`ImputationDiD`: the order of the rows could change the pre-treatment coefficients**: in an example with
  cohorts 4, 6 and 8 and a jump at event time -2, sorting the rows differently hid that coefficient and gave
  significant ones of the opposite sign at -4 and -6.
- **`ImputationDiD`: `pretrend_test()` with its default settings returned NaN when no unit is never
  treated**: the data then do not identify every lead, and one left out made the test NaN. The test now uses
  the leads that are identified. In the example of the issue (cohorts 4, 6 and 8 over 8 periods) p is
  0.640 with 4 of 6 leads, as with `n_leads=4`. The same holds when a lead is absorbed by itself, as when
  all untreated rows of a period belong to that lead. Fixes #1228.
  - One warning names the leads left out, in the test and in `aggregate("event_study")`, instead of the
    general one on a rank-deficient design with internal column names. It also says which coefficients are
    relative to the leads left out.
  - Without never-treated units no `n_leads` can detect a trend that is the same linear function of event
    time in every cohort. It biases the ATT only if it stops or changes at treatment.
- **`ImputationDiD`: leads that are collinear or nearly collinear with a covariate**: a covariate equal to a
  lead could be dropped in favour of it, depending on its units, and the test then reported variation that
  the covariate explains (p was 1e-30 or 0.63 for the same data). The lead is now left out, with a warning
  that names both. With a covariate that nearly equals a lead the test could count a direction that the
  solver had cut off (p 0.95 where 1e-72 is right in an example, now NaN with a warning), and with a survey design it could be NaN in
  one unit of the covariate and not in another. The fit now uses an orthonormal basis. If the outcome has
  no noise, the SE of such a lead is recognized as rounding error (NaN, with the usual warning). If leads
  and covariates together are too close to collinear (smallest singular value of the scaled design at most
  1e-7), all leads and the test are NaN, with a warning. The order of the covariates does not matter.
- **`ImputationDiD`: joint pre-trend test in panels whose units and periods are linked weakly**, such as
  rotating panels: a direct solver now removes the unit and period effects in the regression of the leads
  (where it cannot, for example with weights that differ by a factor of 1e9, the iterations remain).
  Before, what the iterations left of a lead that the data do not identify could count as information.
- **`ImputationDiD`: pre-treatment rows and joint test with a covariate that has very large unit levels**:
  removing the unit and period effects rounded the covariate at the size of its levels, and an outcome that
  it explains exactly could then look very significant. Each unit's value closest to zero is now subtracted
  first, where that is possible without rounding. If the residuals are still not larger than the rounding
  error of the covariates times their slopes (for example with a trend of 2**27 a period in an unbalanced
  panel), the inference of all leads and the joint test are NaN, with a warning that names the covariates.
- **`ImputationDiD`: when the covariance of the leads counts as singular** no longer depends on which of the
  tied leads are left out. Single directions with a much smaller variance than the others are now tested.
