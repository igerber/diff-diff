### Behavioral Changes
- **`ChaisemartinDHaultfoeuille` standard errors and intervals allow for few groups** (part of #1155):
  fits without a survey design now use the rule that survey fits already use. Estimates do not
  change; standard errors, p-values and intervals of every effect do (horizons, placebos, `delta`,
  `DID_M`, `DID_+`, `DID_-`, paths, normalized and cumulated effects), and are usually wider.
  - The standard error is corrected for cohort averages taken over few groups, as in R
    `DIDmultiplegtDYN` (`sqrt(n / (n - 1))` for `n` groups): in the binary R comparison panels the gap
    shrinks from 3-14% to 1% or less, except at late horizons with few comparison groups (2-6%).
  - P-values and intervals use the t distribution with the Satterthwaite degrees of freedom of each
    effect (`event_study_df`). With 100 switchers, 3 comparison groups and normal outcomes, 95%
    intervals covered 77% of the time, now 96%. With many switchers and two or three
    comparison groups they are very wide, because only about one or two degrees of freedom are left.
  - Some small panels get no standard error: when groups that are the only one of their cohort (same
    first-period treatment, date and direction of the first change; for example a single never-treated
    group) carry more than 20% of the variance of an effect, its standard error, t-statistic, p-value,
    interval and band are NaN. The estimate is kept. One warning names the effects, why, and what
    helps; `summary()`, `to_dataframe()`, the new field `inference_notes`, `DiagnosticReport` and
    `BusinessReport` give the reason. In `generate_reversible_did_data` panels with 6 periods this
    happens for 47-56% of the event-study effects with 20 groups, 16-27% with 30, 1-14% with 50 and
    1% with 80. A normalized effect is withheld with its horizon and a cumulated effect with any of
    its components; `delta` and the effects by path are judged on their own variance, so `delta` can
    have a standard error although one of its horizons has none (`summary()` says so).
  - With `n_bootstrap > 0` the bootstrap supplies the standard error only: intervals and p-values are
    no longer percentiles of the draws, and the simultaneous bands (also per path) are Bonferroni
    bands (`method` is `"bonferroni"`).
  - The warnings "Few comparison groups" and "cohort recentering removes most of the variance" are
    gone: the cases they described now have wider intervals or no standard error. In survey fits, whose
    numbers do not change except in the two cases below, the warning that inference is withheld now
    starts with "No standard error for" and explains more, and the summary, tables and reports give the
    reason too.
- **`ChaisemartinDHaultfoeuille`: `delta` keeps its standard error next to a horizon that has none at
  all.** When only groups (survey fits: PSUs) alone in their cohort contribute to a horizon, its scores
  vary by zero around the cohort averages. `delta` then had no standard error either, without a reason,
  in survey fits too. Now such a horizon counts in the 20% check of `delta` like any other.
- **`ChaisemartinDHaultfoeuille` with a survey census** (`fpc` equal to the number of PSUs): when the
  analytical standard errors of all horizons are 0, that of `delta` is 0 too; it was NaN without an
  explanation. Its inference stays NaN. With `lonely_psu="adjust"`, a stratum of one PSU can have a
  positive variance even in a census (#1174), so there the standard errors need not be 0.
- **`DiagnosticReport` and `BusinessReport` say why a headline has no standard error**, for every
  estimator that withholds it because a side rests on a single cluster or unit; before, they only said
  that inference is unavailable.
