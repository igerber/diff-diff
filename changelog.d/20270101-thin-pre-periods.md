### Fixed
- **Pre-periods with few units no longer decide the pre-trend verdict of `DiagnosticReport` and
  `BusinessReport`**: event times that rest on one treated or comparison unit (or cluster) are left
  out of the check and named. With 2 to 11 units the check takes the larger of the reported p-value
  and the one of a t distribution with (units - 1) degrees of freedom. From 12 units nothing
  changes. If no event time is left the verdict is `inconclusive`, and so it is when
  the fit withheld a standard error because the survey variance uses no PSU of a side
  (`lonely_psu="remove"`). On survey fits only the PSUs that the variance uses count, and a side
  that the design fixes (a census or certainty PSU) sets no count; the `HonestDiD` warning about
  few units at `M = 0` uses the same counts. On the Castle Doctrine panel,
  `CallawaySantAnna` changes from `inconclusive` to `some_evidence_against` (joint p = 0.08).
  In simulations without a violation the verdict is `clear_violation` in 3.5% of panels on average
  (nominal 5%); a Bonferroni check over the reported p-values of the same event times rejects in 17%. Estimates, standard errors and p-values of the fits do not change, and
  neither do HonestDiD and the power tier. `hc2_bm` fits keep their p-values but lose the event
  times of one unit; `TripleDifference` is not adjusted.

### Added
- **Unit counts in the pre-trend section**: `periods_left_out`, `few_unit_periods`,
  `unit_counts_recorded` and, per event time, `n_smallest_group`, `p_value_few_units` and
  `df_few_units`. `ImputationDiD` and `WooldridgeDiD` fits now record how many units stand behind
  each pre-period. Reports on fits without counts (`ChaisemartinDHaultfoeuille`, `SpilloverDiD`,
  `MultiPeriodDiD`) say that the check is not adjusted.
