### Changed
- **`SpilloverDiDResults.summary()` event-study header**: the per-event-time
  block is now titled "Treated-Unit Event Study (k >= 0: total effects on
  treated)" (was "Dynamic Direct Effects by Event Time"). The block lists the
  pre-period coefficients, the reference row and the post-treatment
  coefficients, and only the post-treatment ones are total effects. A line
  under the block now states the event-time clock
  (`k = period - (first_treat - anticipation)`) and, when `horizon_max` is
  set, that the endpoint rows pool all event times beyond the cap; the
  reference row is marked `(ref)`.

### Documentation
- **SpilloverDiD estimand named as in Butts (2023) Section 2**: `tau_total`
  and the post-treatment event-study coefficients (horizons `k >= 0` on the
  anticipation-adjusted clock) are described as total effects on treated
  units - the effect of a unit's own treatment plus the spillovers it receives
  from nearby treated units, relative to no treatment and no exposure - rather
  than "direct effects". Covers the Methodology Registry, the API page, the
  estimator docstrings and messages, the `BusinessReport` / `DiagnosticReport`
  target-parameter definition, `README.md`, the AI-agent guides, Tutorial 23
  and the SpilloverDiD carousel.
- **Registry reference-period correction**: the SpilloverDiD `horizon_max=0`
  note now gives the reference period as `-1` on the anticipation-adjusted
  clock, matching the implementation (it said `-1 - anticipation`).
- **Two current event-study limitations are documented** in the API page,
  the Methodology Registry, the full AI-agent guide and the report
  target-parameter text: `att` is NaN when filtering empties a
  post-treatment horizon, and leads overlap the spillover rings for future
  adopters already exposed to an earlier cohort.
- **The autonomous AI-agent guide no longer says every estimator assumes
  SUTVA**: `SpilloverDiD` is named as the exception.
- **Tutorial 23 and the spillover carousel state the spillover bias
  correctly**: the tutorial's TVA opening now matches Butts (2023) (nearby
  counties' agricultural employment fell, so naive DiD understates the size of
  the treated-county effect), its bias formula is scoped to the single-ring
  example, and the carousel says standard DiD recovers `tau_total` only when
  the average spillover on controls is zero.
