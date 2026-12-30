### Behavioral Changes
- **`ImputationDiD`, `TwoStageDiD` and `SpilloverDiD` report no standard error that is only
  rounding residue** (#1080): a positive standard error of at most `1e-12` of the outcome's largest
  magnitude is NaN with its t-statistic, p-value and confidence interval, and one warning names the
  estimates. The estimates are kept. This covers the headline, event times and cohorts of the first
  two, with and without a bootstrap and in `aggregate()`, and the headline, rings and event times of
  `SpilloverDiD`. On an outcome without noise these fits reported
  p-values near 0. On panels where units overlap in a long chain of short histories, the error of the
  first stage can stay above the limit, and inference then stays finite. So can a Conley variance
  whose spatial and serial parts cancel or almost cancel (#1078). `bootstrap_results.bootstrap_distribution` of the first two is None when the
  overall standard error is withheld for this reason.

### Fixed
- **`ImputationDiD`, `TwoStageDiD` and `SpilloverDiD` iterate long enough for outcomes in small
  units** (#1218, #1083): on unbalanced panels, and for `SpilloverDiD` on balanced ones too, the first stage
  stopped too early when the outcome was recorded in small units. With an outcome
  multiplied by `1e-6`, the ATT was off by up to 4e-4 of the outcome's standard deviation and
  p-values by up to 0.08, without a warning. Estimates in ordinary units change by less than 1e-9
  of the outcome's standard deviation; fits on sparse panels can take somewhat longer.
  A first stage that neither solver finishes now always warns; some of these fits were silent,
  and their estimates can be far off. Where survey weights differ by a factor of millions and an
  outcome in small units has a high level, the first stage can still stop early without a warning.
