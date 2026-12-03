# ChainedDiD review remediation

Current policy (1 December 2026): the [proposal](chained-did-proposal.md) and
[pseudocode](chained-did-pseudocode.md) supersede the two-unit/warning-only rule
and unresolved maintainer decisions described in this historical record.
Historical results and source hashes below remain unchanged.


The estimator remains experimental and statistically unqualified. This revision
addresses sparse-pair catalogue handling, mixed reference rows and reproducible
reference checks. The historical qualification and reference JSON records remain
unchanged; their source hashes identify earlier implementations.

## Pair eligibility and inference limits

A comparison now needs two finite-outcome units in each arm. With a singleton,
the observed within-arm residual is zero regardless of its sampling variance.
Such a comparison must not enter the empirical covariance as if it had measured
that variance. Every excluded candidate retains its cohort, dates, arm counts
and reason in `diagnostics['excluded_links']`. Removing a pair can disconnect a
target, in which case the existing unsupported-target and fail-closed summary
rules apply. Units remain in registry population and cluster accounting.

The replication minimum is a project safeguard, not a theorem establishing
finite-sample validity. Retained comparisons below 20 units per arm or control
effective sample size 20 are flagged as `low_support`. Singleton exclusions or
low retained support trigger one warning per fit. The value 20 is an operational
warning threshold, not a qualification threshold. Identity GMM still ignores
pair precision, so adding a noisy comparison can reduce precision and produce
anti-conservative intervals even after excluding singletons. Precision-aware
weighting remains a separate methodological decision.

## Aggregation and reference checks

On irregular calendars, one cohort's reference can overlap another cohort's
estimated diagnostic horizon. Mixed rows now exclude structural reference zeros
before computing their weights, counts, estimates and covariance. Pure reference
rows remain zero identities. `reference_event_times` retains all cohort bases as
producer provenance, whereas `reference_periods` identifies reference-only rows.
A mixed diagnostic row cannot be selected as a plotting reference.

`aggregation_weights(level)` exposes constituent cohort/date weights, labels and
cell availability for `simple` and `event_study` summaries. Unsupported cells
retain their intended weights; their summary remains unavailable. These weights
are distinct from the simple container's one-row `weight=[1.0]`.

The default test suite compares current fits with the actual frozen public R
outputs. All nine input hashes and each comparison's individual checks are
pinned, including the known incomplete continuous-covariate mismatch. Eight
fixtures still agree; no comparison tolerance was relaxed. These coinciding
fixtures do not exercise singleton exclusions or mixed reference rows, which
have separate deterministic regression tests.

## Sparse-design pilot

`benchmarks/data/chained_did/qualification-sparse.json` records a new 300-replication
pilot per case, seed 20261105, with source hashes and environment versions.
There are 400 units, half never treated and half first treated at date 3.
Every unit has outcomes at dates 2 and 3. At date 1, 19 controls and k treated
units are observed; when k is positive, these extra-date units omit date 4.
Unit intercepts and independent date errors are standard normal, observation
patterns do not depend on outcomes, and ATT(3,3)=1. The grid is
k=0,1,2,5,20,50. All 1,800 fits completed without fit or target-inference failures.

| k | Empirical SD | Mean estimated variance | 95% coverage | Coverage MCSE |
| --- | ---: | ---: | ---: | ---: |
| 0 | 0.1292 | 0.01998 | 0.9667 | 0.0104 |
| 1 | 0.1406 | 0.01997 | 0.9433 | 0.0133 |
| 2 | 0.2883 | 0.05016 | 0.7867 | 0.0237 |
| 5 | 0.2169 | 0.04186 | 0.9100 | 0.0165 |
| 20 | 0.1632 | 0.02846 | 0.9400 | 0.0137 |
| 50 | 0.1735 | 0.02545 | 0.9233 | 0.0154 |

Singleton comparisons were excluded in every k=1 replication. All replications
at k>=2 triggered the retained-support diagnostic, including k=20 and k=50
because only 19 controls were observed at the extra date. The two-unit case
still has severe undercoverage, so the safeguard does not resolve the wider
finite-sample inference problem. This pilot's `core_thresholds_pass` is false;
it neither qualifies the revised estimator nor replaces the historical study.
Cases use independent SeedSequence-derived seeds, so differences between rows
are not paired comparisons. The JSON also reports bias, its Monte Carlo standard
error, RMSE, variance ratios, interval width and rejection rates.

To reproduce into a new file from the repository root:

```bash
PYTHONPATH=. DIFF_DIFF_BACKEND=python OPENBLAS_NUM_THREADS=1 \
  python -m benchmarks.python.validate_chained_did \
  --design sparse --replications 300 --workers 3 --seed 20261105 \
  --output /tmp/chained-did-sparse-pilot.json
```

The runner refuses existing output files and the five frozen historical evidence
paths. Exit zero means completion, not statistical acceptance. A larger
prespecified qualification study, hosted CI and a maintainer decision on the
inference policy remain open before merge.

The [oracle covariance diagnostic](chained-did-oracle-diagnostic.md) subsequently
compares known covariance and fixed design precision weighting on 20,000 fresh
native fits. It isolates two failure mechanisms without changing the agreed
production contract or replacing these historical pilot results.

## Prepared-branch review (2 November 2026)

A subsequent user-supplied read-only review examined the prepared contribution
on upstream base `c5280ae5`. It reported 111 passing chained tests with the
pure-Python backend, reproduced the mixed-reference correction, checked all nine
frozen R outputs, and confirmed exposed summary weights and removal of local
process files. It also reported approximately 93% coverage after singleton
exclusion, 78% with two sparse treated units and 91% with five. These are the
reviewer's results, consistent with the recorded pilot, not new runs by the
contribution preparer. The review did not repeat the full suite, wheel,
documentation builds, hosted CI or live R validation.

This review covers the post-initial-review changes to pair eligibility,
support warnings, mixed-reference aggregation and exposed weights. The separate
submission packaging review did not assess numerical methodology. The review
found the contribution suitable for upstream review after correcting the PR
text, but not ready to merge or statistically qualified.

Before merge, maintainers must decide whether to accept experimental identity
GMM with the documented undercoverage, or require precision-aware weighting or
another inference policy with further validation. In the larger recorded
diagnostic, coverage with two fixed sparse treated units is 0.8005 at n=400 and
0.7260 at n=4,000; increasing the main panel does not increase rare-pair support.
Maintainers must also decide whether to accept the native observed-pair logit
criterion despite the known continuous-covariate R difference, or require the
cohort-response-calibrated criterion and its corresponding derivation and
validation. The [validation follow-up](chained-did-validation-followup.md)
describes that criterion difference. Hosted CI remains outstanding, and neither
decision is settled by the packaging checks or experimental label.

## Maintainer target revision: 1 December 2026

The fixed [maintainer target](https://github.com/igerber/diff-diff/pull/887#issuecomment-7175894148)
accepts identity GMM, per-pair propensity estimation and restricted experimental
scope, with a coverage bar of about 0.94. The proposed estimator in the
[formal paper review](https://github.com/igerber/diff-diff/blob/ebe064b41e83d0d95a924c1e7dd0db8ebfc7a433/docs/methodology/papers/bellego-2025-review.md)
uses optimal weighting. Reference periods/free pre-period parameters, the general
identity sandwich, clustering and thin-pair safeguards are documented library
choices. The pseudocode resolves the fourteen printed inconsistencies without
implementing the excluded bootstrap, selection-correction or not-yet-treated paths.

The revision excludes pairs below 20 units in either arm or control ESS below 20.
Failed pair logits retain their error and exclude that pair, while other supported
paths continue. Low EPV warns under the shared helper's definition; it does not
exclude an otherwise successful pair. Per-cell EPV summaries include only
contributing pairs, and per-pair records retain failed or excluded attempts.

All five requested API changes are implemented: plain-dict cells; `effect` and
`skip_reason` in per-cell tables; `get_aggregation_weights_df(level)`; exposed
`epv_threshold` and `epv_diagnostics`; and group/time/observation/cluster metadata.
There is no compatibility alias for the unreleased object-cell or weights-method
API. The tutorial uses the new API and sufficient pair counts without renumbering.
The plotter and methodology-document consolidation remain with the maintainer.

### cdid 1.4.0.0 comparison

`benchmarks/data/chained_did/reference-validation-1.4.0.0.json` records nine
comparisons against cdid 1.4.0.0 at commit
`5f554b848038c9613208164032794ae19e7e5d04`, R 4.5.2, did 2.5.1 and DRDID 1.4.0.
The image ID, full package inventory, source and input hashes, settings and
unmodified numerical tolerances are retained. The four small unconditional
fixtures now have 20 units per arm instead of four, so they remain eligible.
Historical 1.1.0.0 output records remain unchanged and retain their original inputs.

Eight fixtures pass every comparison: rotating, earlier bridge, non-adjacent,
balanced binary covariates, intermittent shared clusters, two-date,
registry-only units and balanced continuous covariates. Their maximum absolute
covariance discrepancy is below 7e-15 after the declared CR1 reconciliation.
The incomplete continuous-covariate comparison remains a recorded mismatch,
with maximum covariance discrepancy about 0.000872. The public callback probe
confirms R's response-calibrated pair weights, and the independent calibrated-score
point diagnostic reproduces its points. This preserves the accepted propensity
criterion difference; it is not blanket R parity or coverage evidence.

### Sparse-policy rerun

`benchmarks/data/chained_did/sparse-policy-20-20261201.json` retains the existing
ten-case Gaussian grid with 2,000 replications per case, seed 20261106 and the
recorded SeedSequence derivation. ATT(3,3)=1; the observation patterns are fixed
independently of outcomes. Every replication replays the native estimator against
an independent linear-map calculation. No fits fail; point/variance discrepancies
are below 7e-15 and 1e-16 respectively. Historical oracle/precision-weighted
variants remain benchmark-only. The sixteen-design result in the maintainer's
comment is separately attributed evidence; the six additional designs were not
available for this rerun.

| n | Sparse treated | Sparse controls | Native coverage | Coverage MCSE | Empirical SD |
| --- | --- | --- | --- | --- | --- |
| 400 | 0 | 19 | 0.9495 | 0.00490 | 0.14099 |
| 400 | 1 | 19 | 0.9470 | 0.00501 | 0.14361 |
| 400 | 2 | 19 | 0.9510 | 0.00483 | 0.14123 |
| 400 | 5 | 19 | 0.9430 | 0.00518 | 0.14662 |
| 400 | 20 | 19 | 0.9520 | 0.00478 | 0.14164 |
| 400 | 50 | 19 | 0.9395 | 0.00533 | 0.14457 |
| 4000 | 2 | 19 | 0.9585 | 0.00446 | 0.04342 |
| 4000 | 5 | 19 | 0.9575 | 0.00451 | 0.04351 |
| 4000 | 20 | 190 | 0.9345 | 0.00553 | 0.09403 |
| 4000 | 50 | 190 | 0.9560 | 0.00459 | 0.06669 |

Two cases fall below the encoded 0.94 threshold, so the recorded native acceptance
flag is false. The lowest estimate is about one Monte Carlo standard error below
0.94; this run neither passes a literal 0.94 gate nor establishes a clear departure
from the maintainer's approximate criterion. No threshold or seed was changed in
response. This is a review finding, not grounds for silently changing the agreed
estimator or claiming general qualification.

The precision cost also remains visible. In the retained 20/190 case at n=4,000,
empirical SD is 0.0940, compared with about 0.0434 to 0.0435 in the fixed-thin-pair
cases where the extra pairs are excluded. The maintainer separately reports
0.069 to 0.092 for retained pairs with 20 to 50 treated units, against about 0.045
when dropped. These are bounded simulation comparisons; precision-aware weighting
remains follow-up work.

### Independent review corrections

An independent review of this revision found one defect in a required API change
and three smaller ones. All four are corrected. The estimates, standard errors,
covariances and statistical findings reported above are unchanged.

- Table `skip_reason`. pandas 3 infers a column that mixes strings and `None` as
  a string column and stores `None` as NaN. `to_dataframe()` and
  `get_aggregation_weights_df()` now build that column with object dtype. An
  estimable cell therefore holds `None` on pandas 2 and 3, and `to_dict()` agrees
  with the cell dictionaries. A test runs both string-inference modes.
- Failure classification. Only a failure of the pair's propensity model excludes
  that pair. Outcome moments that overflow now stop the fit with or without
  covariates; the covariate path previously recorded them as
  `propensity_fit_failed`.
- Warning categories. Only the logit helper's own warning category marks a failed
  fit. Other categories pass to the caller, so a warning filter cannot change
  which pairs are retained.
- Registry. The per-pair propensity fit is now recorded under the recognised
  labels as a deviation from the paper and from R.

Four further changes follow the review's optional points. A fit issues one EPV
warning that counts retained low-EPV pairs and names the weakest. The exclusion
warning counts reasons and quotes the most frequent propensity failure. `n_obs`
counts observed outcomes, so absent-row and explicit-NaN layouts agree. The
reference environment manifest again records the R session.

Both reports were regenerated, because their source hashes bind the edited
modules. The cdid 1.4.0.0 comparison is unchanged: eight fixtures pass and the
incomplete continuous-covariate mismatch remains. Native estimates, standard
errors and covariances are bit-identical to the previous run; only the reported
`n_obs` differs. Every sparse-policy statistic is identical in every case and
variant, so the two coverage estimates below 0.94 stand and the recorded
acceptance flag remains false.

The corrected revision was checked with the tool versions that CI pins or
resolves. ruff 0.17.1, black 26.10.1 and mypy 2.4.0 pass. The chained tests pass
on pandas 3.0.3 with NumPy 2.4.5 and SciPy 1.17.1, and on pandas 2.3.3. In a trial
clone, upstream main at `7723c6de` merges into the PR head without conflict; the
chained tests pass there and the documentation builds with warnings as errors.
Hosted CI, the complete suite, the Python version matrix and a clean rebuild of
the reference image remain outstanding.

A second independent review found no blocking defect. One of its two minor
findings is corrected here: `to_dict()` now returns copies of its diagnostics, so
changing the returned structure leaves the fitted results unchanged. The other
finding is not adopted. The review suggested refusing boolean outcomes, but the
project's input contract (clause IC-01) lists them as accepted and converted to
`float64` exactly, which is what the estimator does. Both reports were
regenerated once more after this change, again with identical statistics.
