# Clustered-variance conventions: measured inventory

> **Repo-internal methodology document** (excluded from the published docs
> build). This is the map behind the 3.9 variance-consolidation program. The
> table below is **generated** from the expected literals in
> tests/test_variance_conventions.py — run
> python -m tests.test_variance_conventions and paste the output here after
> any change that legitimately moves a cell. The parametrized tests assert
> those literals against live instrumentation (fast subset in the default
> suite, full sweep under -m slow), so a stale table fails CI on the
> expected-literal side, not silently.

## The measured matrix

Shared DGP: numpy.default_rng(7), 60 units x periods 1..6,
first_treat = [0, 3, 4, 5][unit % 4], treated = 1{ft > 0 and t >= ft},
grp = unit % 2 (time-invariant), post = 1{t >= 4},
y = N(0,1) + 0.3 unit + 0.2 t + 2 treated; n = 360, G = 60 under
cluster="unit". Each row's exact fit kwargs are in the test file — the
k values and SEs in any claim below come from the SAME fit (mixing panels
produced wrong figures three separate times while this inventory was drafted).
The two SpilloverDiD rows fit the same panel with a deterministic coordinate
overlay (`_with_coords`): ever-treated units at lat = 0.001 x unit, lon = 0 (a
~7 km cluster), never-treated units alternately at lat 0.5 (~55 km, inside the
100 km ring) and lat 3.0 (~330 km, the far-away Omega_0 controls);
rings=[0, 100].

| surface | CR1 `k` (multiset) | tail df (multiset) | status | reason |
|---|---|---|---|---|
| `did_absorb_hc1_cluster_unit` | 7 | 294 | **legitimate** | K_reference (D2 fixed): k = 2 visible + rank(time given unit) = 5; matches reghdfe/fixest ssc(K.fixef='nested') Explicit df_convention='residual' since the 4.0 default is G-1 (see the _default_df twin). |
| `did_fixed_effects_hc1_cluster_unit` | 7 | 294 | **legitimate** | K_reference (D1 fixed): 66 visible minus the 59 cluster-nested unit dummies -> identical SE to did_absorb (documented deviation from a literal explicit-dummy R comparison, which counts all 66) Explicit df_convention='residual' since the 4.0 default is G-1 (see the _default_df twin). |
| `did_plain_hc1_cluster_unit` | 4 | 356 | **legitimate** | no absorbed FE: visible k is the whole design; nothing is omitted. Explicit df_convention='residual' since the 4.0 default is G-1 (see the _default_df twin). |
| `twfe_hc1_cluster_unit_time_post` | 3 | 298 | **legitimate** | K_reference (D2 fixed): 2 visible + rank(post given unit) = 1; matches fixest cluster arm at rel 0 (committed golden) Explicit df_convention='residual' since the 4.0 default is G-1 (see the _default_df twin). |
| `wooldridge_hc1_within` | 15 | 286, 286, 286, 286, 286, 286, 286, 286, 286, 286, 286 | **legitimate** | CR1 k = K_reference (D2 fixed: 9 cells + T = 15, no intercept col -> +1 term; jwdid arms at ratio 1.0); tail df converged in 3.9 (M-127): the default-hc1 arms use t(residual df = n - k_kept - absorbed rank) via the df_convention knob (was silent normal theory); G-1 under 'cluster', z under 'normal' Explicit df_convention='residual' since the 4.0 default is G-1 (see the _default_df twin). |
| `sun_abraham_hc1` | 21 | 280, 280, 280, 280, 280, 280, 280, 280, 280, 280, 280, 280, 280, 280, 280, 280, 280, 280, 280, 280, 280, 280, 280, 280, 280, 280, 280, 280 | **legitimate** | CR1 k = K_reference (D2 fixed: 15 cells + 6, no intercept col; fixest sunab parity ~5e-15); D4 fixed in 3.9 (M-127): cells AND aggregates share the saturated fit's residual df under the df_convention knob (aggregates previously dropped to normal theory inside the same fit) Explicit df_convention='residual' since the 4.0 default is G-1 (see the _default_df twin). |
| `stacked_did_hc1` | 6 | 309, 309, 309 | **legitimate** | L1: k_total is clubSandwich CR1S by construction (stacked_did.py pins vcovCR(type='CR1S') at atol=1e-10); tail df converged in 3.9 (M-127): t(pooled residual df n_eff - k_kept) via the df_convention knob (was silent normal theory; stacked rows make the residual df large, so z -> t is a convention alignment) Explicit df_convention='residual' since the 4.0 default is G-1 (see the _default_df twin). |
| `lpdid_pre2_post2` | 4, 4, 5, 5, 5, 6 | 59, 59, 59, 59, 59, 59 | **legitimate** | L2: G-1 tail df (Stata/fixest convention) — since 3.9 the df_convention='cluster' DEFAULT on LPDiD (bit-identical; adopted at 3.9, the library-wide default since the 4.0 flip) |
| `twfe_es_within_hc1_cluster_unit` | 11 | 290, 290, 290, 290, 290 | **legitimate** | TWFE event-study, within spec (4.0 cut, PR 4c-i): K_reference = 6 visible (intercept + 5 interactions) + rank(time given the absorbed, cluster-nested unit FE) = 5, i.e. 11; the full-dummy form would read 70 visible minus the 59 cluster-nested unit dummies = 11 Explicit df_convention='residual' since the 4.0 default is G-1 (see the _default_df twin). |
| `twfe_es_pooled_hc1_cluster_time` | 7 | 348, 348, 348, 348, 348, None, None, None, None, None | **legitimate** | TWFE event-study, pooled spec (4.0 cut, PR 4c-i): the NESTED orientation of the built-in period dummies under a time cluster - 12 visible minus their rank 5 = 7 (under-subtraction is caught here; the unit-cluster within row catches over-) Explicit df_convention='residual' since the 4.0 default is G-1 (see the _default_df twin). |
| `lpdid_absorb_nested_cluster_grp` | 4, 4, 5, 5, 5, 6 | 1, 1, 1, 1, 1, 1, None, None | **legitimate** | LPDiD absorb dummies nested in the cluster subtract their rank (adj -1 per horizon: region == grp here); _event_time stays counted (unit-level cluster does not nest time); G-1 tail df (L2) |
| `imputation_default` | — | None | **legitimate** | L3: BJS imputation variance, not the shared CR1 sandwich |
| `imputation_pretrends_event_study` | unpinned | 157, 157, 157, None, None, None, None, None | **legitimate** | pretrends lead regression: CR1 k = K_reference (D2 fixed); tail df converged in 3.9 (M-127): leads use t(residual df) via the df_convention knob (was silent normal theory); the None calls are the knob-independent BJS aggregates (L3) |
| `two_stage_default` | — | None | **legitimate** | L3: Gardner two-stage variance, not the shared CR1 sandwich |
| `callaway_santanna_default` | — | None, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None | **legitimate** | L3: influence-function variance anchored to Stata csdid |
| `dml_did` | — | None, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None | **legitimate** | L3: Chang (2020) Thm 2 augmented-score plug-in variance (per-unit influence function; normal-theory safe_inference on no-design fits; survey_design=/cluster= fits use the design-based CR1/weighted-IF per-cell variance — replicate designs the IF-reweighting per-cell variance — with df=df_survey t-inference outside the shared CR1 sandwich) |
| `dml_did_bad_control` | — | None, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None | **legitimate** | L3: Caetano et al. (2026) Eq. 11 augmented-score plug-in variance (same psi_bar - D*theta/pi centering as Chang Thm 2; per-unit influence function; normal-theory safe_inference on no-design fits; cluster= fits use the CR1 per-cell variance with df=df_survey t-inference) and the per-cell ATT_X diagnostic tuple sharing the same branch and df (one extra safe_inference call per retained cell) |
| `dml_did_rcs` | — | None, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None | **legitimate** | L3: Chang (2020) Thm 2 lambda-corrected augmented-score plug-in variance (Case 2; per-observation influence function; normal-theory safe_inference on no-design fits; survey_design=/cluster= fits use the design-based CR1/weighted-IF per-cell variance — replicate designs the IF-reweighting per-cell variance — with df=df_survey t-inference outside the shared CR1 sandwich) |
| `duration_did` | — | None, None | **legitimate** | L3: Deaner & Ku (2026) whole-individual pooled bootstrap (centered absolute-deviation pointwise and simultaneous bands); no CR1 sandwich, normal-theory safe_inference gate only |
| `forecasted_cross_sectional` | — | None, None, None | **legitimate** | L3: Botosaru, Giacomini & Weidner (2027) Appendix B: the variance of the unit gaps with divisor n, normal critical values |
| `forecasted_placebo_dates` | — | 15, 15 | **legitimate** | L3: placebo-date variance with a t reference, one df per placebo date |
| `spillover_cluster_unit` | — | 358, 358 | **legitimate** | L3: Wave D Gardner-GMM two-stage sandwich with its own CR1 multiplier G/(G-1)*(n-1)/(n-p_2) (two_stage meat, never the shared CR1). Explicit df_convention='residual' since the 4.0 default is G-1 (see the _default_df twin). |
| `did_absorb_hc1_cluster_unit_default_df` | 7 | 59 | **legitimate** | t(G-1): the 4.0 df_convention default (M-004..M-006, M-128..M-131) - same CR1 k as the explicit-'residual' twin, tail df G-1 |
| `twfe_hc1_cluster_unit_default_df` | 3 | 59 | **legitimate** | t(G-1): the 4.0 df_convention default (M-004..M-006, M-128..M-131) - same CR1 k as the explicit-'residual' twin, tail df G-1 |
| `wooldridge_hc1_within_default_df` | 15 | 59, 59, 59, 59, 59, 59, 59, 59, 59, 59, 59 | **legitimate** | t(G-1): the 4.0 df_convention default (M-004..M-006, M-128..M-131) - same CR1 k as the explicit-'residual' twin, tail df G-1 |
| `sun_abraham_hc1_default_df` | 21 | 59, 59, 59, 59, 59, 59, 59, 59, 59, 59, 59, 59, 59, 59, 59, 59, 59, 59, 59, 59, 59, 59, 59, 59, 59, 59, 59, 59 | **legitimate** | t(G-1): the 4.0 df_convention default (M-004..M-006, M-128..M-131) - same CR1 k as the explicit-'residual' twin, tail df G-1 |
| `stacked_did_hc1_default_df` | 6 | 59, 59, 59 | **legitimate** | t(G-1): the 4.0 df_convention default (M-004..M-006, M-128..M-131) - same CR1 k as the explicit-'residual' twin, tail df G-1 |
| `twfe_es_within_hc1_cluster_unit_default_df` | 11 | 59, 59, 59, 59, 59 | **legitimate** | t(G-1): the 4.0 df_convention default (M-004..M-006, M-128..M-131) - same CR1 k as the explicit-'residual' twin, tail df G-1 |
| `twfe_es_pooled_hc1_cluster_time_default_df` | 7 | 5, 5, 5, 5, 5, None, None, None, None, None | **legitimate** | t(G-1): the 4.0 df_convention default (M-004..M-006, M-128..M-131) - same CR1 k as the explicit-'residual' twin, tail df G-1 |
| `imputation_pretrends_event_study_default_df` | unpinned | 59, 59, 59, None, None, None, None, None | **legitimate** | t(G-1): the 4.0 df_convention default (M-004..M-006, M-128..M-131) - same CR1 k as the explicit-'residual' twin, tail df G-1 |
| `spillover_cluster_unit_default_df` | — | 59, 59 | **legitimate** | t(G-1): the 4.0 df_convention default (M-154 - SpilloverDiD gained the knob at the cut) - no shared-CR1 call, as the explicit-'residual' twin; tail df G-1 |

cr1_k is the sorted multiset of K_reference counts reaching the shared
clustered CR1 denominator — visible columns + the signed cluster_k_adjustment
(linalg._compute_robust_vcov_numpy with
vcov_type="hc1"; a clustered call in any other family fails the row, so a
surface cannot silently switch clustered family behind an unchanged design
width); — means the surface's *contract* is that it never calls it. tail_df is the multiset
of df values passed to safe_inference/safe_inference_batch
(None = normal theory). Since 3.9 (M-127) every previously-unpinned row pins
its exact tail_df values — the imputation pretrends contract row included
(its expected_adjustment stays pinned too: +6, the [time, unit] increment
on df_0). Captured under the
canonical Python backend; on adjusted clustered surfaces the Rust lanes apply
the same correction as an exact scalar rescale of the finished vcov
(vcov * (n-k)/(n-k-adj), <= 1 ulp on top of the default lane's <= 8e-15
cross-backend agreement; zero-adjustment surfaces keep bit-identical Rust
output).

## Fixed defects (3.9 consolidation program)

- **D1 — absorb= vs fixed_effects=: 10.35% SE split on the same model.
  FIXED (3.9, K_reference convergence).** Historically: identical ATT, se
  0.2414226781 (k=2) vs 0.2664071714 (k=66), ratio 1.103489 =
  sqrt((360-2)/(360-66)) exactly, in opposite directions from the reference.
  Both idioms now produce the identical K_reference = 7 on the audit panel
  (absorb: 2 + 5; full-dummy: 66 - 59 nested rank) and the identical SE
  0.2414226781 * sqrt((360-2)/(360-7)), pinned by
  test_d1_convergence_is_pinned. The equivalence is rank-based, so it holds
  under collinearity drops and on disconnected panels (kernel k is the design
  RANK; the two-nested-dim discriminator in TestKReferenceConvergence). Above
  the level limit for three or more effects (D3) the two can differ slightly.
  The full-dummy side deviates from a LITERAL explicit-dummy R comparison
  (which counts all 66) — the labeled deviation note in REGISTRY
  "Deviation from R (clustered CR1, full-dummy fixed_effects= path)".
- **D2 — clustered CR1 never counted absorbed FE not nested in the cluster.
  FIXED (3.9, cluster_k_adjustment seam).** Historically anti-conservative:
  SEs understated by 0.10% (n=2500), 1.30% (n=200), 5.51% (n=60). The
  correction
  K_reference = explicit cols + (1 if no intercept col) + rank(non-nested FE | nested)
  (the +1 is the rank of the ABSORBED constant, so it exists only when FE are
  absorbed and X carries no intercept column) is computed by
  utils.absorbed_fe_cr1_k_increment and threaded keyword-only through
  solve_ols / compute_robust_vcov / LinearRegression.fit / wild_bootstrap_se.
  External anchors: Stata reghdfe 3.2.9 (via jwdid) at machine precision on
  all three committed mpdta arms AND at every rung of the committed G≈20..500
  subsample ladder (ratio 1.0, spreads ~1e-15..1e-14 — the ladder also probes
  the accounting itself: reghdfe df_a == increment - 1 per rung); R fixest
  0.14.2 cluster arms tightened to exact/1e-9. The non-nested term is the
  exact RANK given the nested set (an upper bound above the level limit in D3):
  on disconnected designs this deviates by
  one df per extra component from BOTH references (neither implements the
  exact composition — fixest's K.exact composes incoherently with its nested
  drop, reghdfe's pairwise correction skips nested-dropped dims), pinned as an
  exact sqrt((n-10)/(n-11)) SE ratio in the committed
  fixest_cr1_nonnested_golden.json / reghdfe_kref_golden.json arms, while the
  nothing-nested crossed-cluster arms match both references at machine
  precision. Fail-closed: n_eff - k <= 0 (visible saturation), n_eff - k_inf
  <= 0, or k_inf <= 0 each yield the all-NaN vcov on every backend.
- **D3 — absorbed rank assumed independent, connected FE dimensions.**
  sum(levels - 1) over-counted on disconnected panels (true rank
  sum(levels) - C) and on hierarchical specs
  (absorb=["state", "state_year"]: true 29, old count 34). **Fixed** by
  diff_diff.utils.absorbed_fe_rank (this PR): two-way rank from the
  bipartite level graph's connected components. **Three or more effects**
  (#1219) kept sum(levels-1) through 4.3.0 and over-counted whenever one was
  redundant or two overlapped (unit + state + time; unit + state_year +
  industry_year). Contained effects are now dropped and the rank of the rest is
  computed; above 2,000 connected levels outside the largest effect it is a
  bound that can only raise the SE (or withhold it near saturation) (REGISTRY Note on three or more absorbed effects). **External anchor:** the exact rank matches
  ``fixest::ssc(K.exact = TRUE)`` at machine precision on the committed
  hierarchical and three-effect goldens (``benchmarks/data/fixest_kexact_golden.json``); fixest's
  DEFAULT ``K.exact = FALSE`` reproduces the old naive count, so this is a
  documented deviation from the R default (see the REGISTRY absorbed-FE note
  and ``tests/test_variance_conventions.py::TestFixestKExactParity``).
- **D4 — SunAbraham reported two tail-df conventions inside one fit** (residual
  df on per-cell inference, normal theory on aggregates — the old row multiset
  was `(280.0,)*15 + (None,)*8`). **Fixed** in 3.9 (PR C / M-127): aggregates
  resolve through the SAME saturated fit the cells use (`reg.df_` /
  `reg.n_clusters_` via `utils.resolve_tail_df`), so one fit carries one
  convention under every `df_convention` value. The same fix closed the wider
  normal-theory tail-df defect family: Wooldridge default-hc1, StackedDiD, and
  the ImputationDiD pretrends leads all moved z → t(residual df) under the
  new default (see the row reasons in the matrix above; `"normal"` reproduces
  the pre-3.9 numbers).

## Legitimate differences (declared exceptions)

- **L1 — StackedDiD's k_total**: its design genuinely is a Q-weighted
  full-dummy lm; pinned to clubSandwich::vcovCR(type="CR1S") at
  atol=1e-10. CR1S is a real second convention, correct by construction.
- **L2 — LPDiD's G-1 tail df**: the Stata/fixest convention. Since 3.9 it is
  the `df_convention="cluster"` DEFAULT on LPDiD (adopted ahead of the
  library-wide 4.0 flip — bit-identical, no numbers moved there), with
  "residual"/"normal" as opt-ins; the degenerate lanes (unclustered refit,
  RA G<=1, saturated early return) keep literal df=None under every value.
- **L3 — CallawaySantAnna / DMLDiD / TwoStageDiD / SpilloverDiD / ImputationDiD
  (default) / DurationDiD**: different variance theory (influence functions / Chang
  (2020) augmented-score plug-in / two-stage / Gardner two-stage + Wave D GMM
  first-stage correction / BJS imputation / Deaner & Ku (2026) whole-individual
  pooled bootstrap with centered absolute-deviation bands), never the shared CR1
  sandwich. SpilloverDiD's CR1 lane applies its own `G/(G-1) * (n-1)/(n-p_2)`
  multiplier inside `two_stage._compute_gmm_corrected_meat`, outside the shared
  sandwich, and since 4.0 ([M-154]) resolves its tail df through the shared
  `df_convention` knob (its two matrix rows). DurationDiD is bootstrap-only: its single
  `safe_inference` + `safe_inference_batch` gate passes `df=None` and the
  centered-bootstrap p-values/intervals override the normal-theory values. CS is
  anchored to Stata csdid outright; DMLDiD's panel lane to DoubleML at
  machine precision, while its repeated-cross-section lane (panel=False) is
  characterization-anchored only (DoubleML's RCS score differs and omits the
  Chang lambda-correction; equation-level fixtures validate the variance).
  **ImputationDiD is conditional**: its pretrends=True lead regression DOES
  run the shared clustered CR1 — surfaced via results.aggregate('event_study')
  since the M-021 migration (analytic fits recompute it; bootstrapped fits
  relay the surface materialized at fit, 4.0 PR 3c) — and carries the
  K_reference increment there
  (+6, the [time, unit] no-intercept
  increment on df_0 — pinned via expected_adjustment on its matrix row).
- **L4 — hc2/hc2_bm/hc3** (leverage / Satterthwaite DOF — no CR1 factor; hc3 squares the leverage denominator and is one-way only; under `fweight` the leverage is each replicate row's UNWEIGHTED quadratic form against the weighted bread — frequency weights are replicated data, and compressed HC2/HC3 equal literal expansion exactly — while aweight/pweight keep the WLS-hat `w_i x_i'(X'WX)^{-1}x_i` convention),
  **survey TSL** (n_PSU - n_strata over the full design), and **Wooldridge
  cohort_trends full-dummy** (documented opt-in landing on the L1
  convention). **conley** is out of this matrix by decision: the spatial-HAC
  family applies no CR1 finite-sample factor, so it has no cell on the axis this
  matrix measures.
- **WooldridgeDiD with covariates** adds the sampling error of the covariate means to
  the scores in all of these families except classical; the factors above apply to the
  scores (REGISTRY "WooldridgeDiD", note on the covariate means).
- **WooldridgeDiD averages over cells** (overall ATT, `aggregate()`) add the sampling error of
  the cell and cohort sizes in all of these families, with a factor of its own: `G/(G-1)` where
  clusters hold whole units, else `N/(N-1)` by unit. `cohort_shares="fixed"` leaves it out (REGISTRY
  "WooldridgeDiD", note on the cohort shares).

  **Effective-leverage guard:** HC2, HC3, and unweighted one-way HC2-BM return warning + all-NaN covariance/DOF when any positive-weight observation has `h_ii >= 1 - 1e-8` (all rows are effective without weights); identified point estimates remain. Zero-weight rows contribute nothing and cannot trigger the guard, preserving frequency-expansion parity even with zero counts. Weighted/clustered HC2-BM retains CR2, including the all-ones-pweight boundary; its output can differ from unweighted HC2-BM at leverage one. No over-one HC1 fallback is used in the leverage-family branch.

  For clustered HC2-BM, a cluster can have a leverage-one direction even
  when every observation has `h_ii < 1`. CR2 drops that direction. Both
  traces in the Satterthwaite degrees of freedom use the adjusted cluster
  scores, including for contrasts that average across adoption cohorts.

- **L5 - LWDiD `reg` with treatment-covariate interactions**: `hc1`, `hc2`, `hc3` and
  CR1 add the sampling error of the treated covariate mean to the regression sandwich, so
  the standard error is not the one a hand-run regression prints. `classical` and the wild
  cluster bootstrap do not have it: they are conditional on the covariates (REGISTRY
  "LWDiD", deviation note on the treated covariate mean).

## Tail-df landscape (converged, 3.9 / M-127; default flipped at 4.0)

ONE three-value knob (`df_convention ∈ {"residual", "cluster", "normal"}`)
now governs the analytical fallback df on every shared-CR1 surface:
DiD/TWFE/LinearRegression + SunAbraham/WooldridgeDiD-OLS/StackedDiD/
ImputationDiD-pretrends and LPDiD, all at the default "cluster" (the
Stata-anchored t(G−1); LPDiD since 3.9, the rest since the 4.0 cut) - plus,
since the 4.0 cut (item 7c, [M-154]), SpilloverDiD, whose Wave D GMM sandwich
lanes make no shared-CR1 call (`cr1_k=()`) but resolve the same fallback df
through `resolve_tail_df`: G−1 on the unit auto-cluster / an explicit cluster=,
inert on Conley (an explicit product-kernel cluster included) and on
cluster=False - with
"residual" restoring the 3.x residual df. Survey/replicate df and hc2_bm Bell-McCaffrey
DOF keep precedence under every value; "cluster" fails closed warn+NaN at
G<=1 and is inert on unclustered/conley fits; "normal" is deliberate z at
the fallback level everywhere. With one cluster or unit on the treated or comparison
side no family and no df gives a usable SE: DiD, TWFE, StackedDiD, LPDiD, SunAbraham,
WooldridgeDiD, LWDiD (except the classical variance), ImputationDiD, TwoStageDiD,
EfficientDiD, CallawaySantAnna and ChainedDiD withhold it, except with replicate weights, which are not checked, and for a side
that lies in certainty or full-census PSUs only; of the other survey PSUs those that the variance uses count
(REGISTRY "Numerical conventions (all estimators)"). Per-surface residual-df definitions: the
fit's `n_eff − K_full` (visible kept columns + absorbed rank where the
design absorbs FE; positive-weight n_eff on weighted lanes; on the LPDiD RA
path `n_total − k0_kept − 1`, the pooled M-estimator count). The pre-fix
defect magnitude for the record: at |t| = 2 normal theory understated the
t(G−1) p-value by 24.2% at G=20, 13.3% at G=40, 1.2% at G=500 — larger
than the D2 SE gap was before its fix. The 4.0 cut (item 7a, 2026-10-28)
flipped the default "residual" → "cluster" (M-004..M-006 + M-128..M-131,
the locked #663 direction; pinned by `tests/test_v4_inference_defaults.py`),
so the matrix above carries every clustered surface twice: the explicit
`"residual"` arm (the residual-df literals, which pin the K_full accounting)
and its `_default_df` twin at G−1; the resolver is `diff_diff.utils.resolve_tail_df`,
and the out-of-scope roster (IF-based estimators, TripleDifference/TROP,
Wooldridge GLM arms) is enumerated in the REGISTRY TwoWayFixedEffects
deviation note.

## Default clustering roster (decided 2026-10-18, [M-080]; shipped item 7b, 2026-10-29)

Measured by execution at v3.13.0 for the 4.0-cut framing (50 units x 8 periods,
`cluster=` omitted vs `cluster="unit"`). The ledger row M-080 was written on the
premise that static `TwoWayFixedEffects` runs HC-robust by default; it has
auto-clustered at unit since 2026-01, so the row was re-scoped to this roster
(spec `docs/v4-design.md` section 7). Categories: **a** default SE moved at
4.0; **b** unit-level by construction with a `cluster` param; **c1** already
clusters at unit by a regression-level default; **c2** defaults to unit inside
unit-level influence-function machinery; **c3** clusters by construction with a
restricted `cluster` vocabulary; **d** no `cluster` param; **n/a**
cross-sectional or no clustering support. The shared argument contract since 4.0
is `str | None | False` ([M-155], `diff_diff.utils.validate_cluster`): `True` and
non-`str` labels raise one `ValueError` everywhere (StackedDiD keeps its own
vocabulary validator), and `False` is normalized locally so it never reaches a
column lookup.

| Class | `cluster` param? | Default when omitted (v3.13.0 -> 4.0) | `cluster=False` since 4.0 | Category |
|---|---|---|---|---|
| SpilloverDiD | yes | observation-level HC1 -> **CR1 at unit since 4.0** (`"unit"`, G; TWFE's carve-outs mirrored; inference df t(G-1) since 4.0, [M-154]) | plain HC1 SE (= the 3.x default) | **a** - default flipped to unit |
| TwoWayFixedEffects (static) | yes | CR1 at unit (`cluster_name="unit"`; reports `n_clusters` since 4.0 on non-survey analytical fits; the survey-lane auto label is None since 4.0) | plain HC sandwich (absorbed-FE full-K rescale, residual-df t; one-way CR2-BM under `hc2_bm`); rejected under `inference="wild_bootstrap"` | c1 |
| TwoWayFixedEffects (event-study) | yes | CR1 at unit since 3.9 (M-010) | plain HC sandwich (the core's unclustered lanes) | c1 |
| SunAbraham | yes | CR1 at unit (reports `cluster_name="unit"` and the appended `n_clusters` since 4.0) | plain HC sandwich (residual-df t); no unit PSU under `survey_design=`; the pairs bootstrap then draws units (a named `cluster=` draws its clusters); rejected with `hc2_bm` | c1 |
| WooldridgeDiD | yes | CR1 at unit (`"unit"`, G) | plain HC sandwich (OLS within lane carries the absorbed-FE full-K rescale; GLM arms the plain QMLE sandwich); rejected with `n_bootstrap > 0` and with `hc2_bm` | c1 |
| LPDiD | yes | CR1 at unit (`False` was treated as the auto-cluster before 4.0) | plain HC1 per horizon; `if_robust` unclustered IF variance on the RA path; implicit per-observation PSUs under a survey design | c1 |
| ImputationDiD | yes | `cluster_var = unit` inside the unit-level IF variance (`"unit"`, G) | accepted explicit no-op | c2 |
| TwoStageDiD | yes | `cluster_var = unit` inside the unit-level IF variance (`"unit"`, G) | accepted explicit no-op | c2 |
| StackedDiD | yes (`'unit'`/`'unit_subexp'` only) | CR1 at unit (`"unit"`, G) | REJECTED (validator) | c3 |
| CallawaySantAnna | yes | per-unit influence functions (no G/(G-1)); `cluster_name=None`. Under `vcov_type="jackknife"` the default deletes one unit at a time (`df_inference = H - 1`; `cluster_name` / `n_clusters` still `None`) | accepted explicit no-op (unit-level jackknife under `vcov_type="jackknife"`) | b |
| EfficientDiD | yes | per-unit EIF (no G/(G-1)); `cluster_name=None` | accepted explicit no-op | b |
| DMLDiD | yes | per-unit IF (inherits CS); `cluster_name=None` | accepted explicit no-op | b |
| ChaisemartinDHaultfoeuille | yes (any non-None raises) | group-level IF + multiplier bootstrap; no cluster fields | accepted explicit no-op | b |
| TripleDifference (staggered mode) | yes (`cluster=` raises; bootstrap required) | per-unit IF; no cluster fields | accepted explicit no-op | b |
| LWDiD | yes | HC1 on the collapsed unit cross-section (n_obs = n_units); `cluster_name=None` | accepted explicit no-op | b |
| HeterogeneousAdoptionDiD | yes | HC1/CCT on unit-level first differences; `cluster_name=None` | accepted explicit no-op | b |
| ContinuousDiD | no | per-unit IF (with strata, FPC, PSUs or replicate weights a delete-one-PSU jackknife for the overall ATT, the event study and the averages in the dose targets); no cluster fields | - | d |
| DurationDiD | no | unit-history bootstrap; no cluster fields | - | d |
| SyntheticDiD, SyntheticControl, TROP, ChangesInChanges | no | native variance methods | - | d |
| DifferenceInDifferences | yes (`unit` optional) | HC1 (2x2 stays HC-robust by spec) | plain HC (= default) | n/a |
| TripleDifference (2x2x2 mode) | yes (`unit` not accepted) | HC1 | plain HC (= default) | n/a |
| RegressionDiscontinuity, RDPlot, RDDensityTest | no | no clustering support | - | n/a |

**Decision (2026-10-18, user):** categories b and d carry NO auto-cluster
metadata - `cluster_name` stays `None` where the field exists and no field is
added where it does not. Their SE formulas lack the G/(G-1) factor the explicit
`cluster="unit"` path applies (verified: CS and EDiD `se(cluster="unit")^2 /
se(default)^2 = 50/49` on the probe), so labelling them `"unit"` would misstate
the formula. The 4.0 flip SHIPPED as item 7b (2026-10-29): the SpilloverDiD
default, the uniform `cluster=False` off-switch on categories a/b/c1/c2 (an
accepted bit-identical no-op on b/c2 and on the 2x2 surfaces, incl. the CS
RC auto-PSU path, `EfficientDiD.hausman_pretest` and the LWDiD sensitivity
helpers), and the metadata gaps named in the c1 rows; pinned by
`tests/test_v4_cluster_policy.py`. Two c1 lanes reject the off-switch rather
than open an unverified variance: `cluster=False` + `vcov_type="hc2_bm"` on
SunAbraham / WooldridgeDiD (their Bell-McCaffrey DOF helper is cluster-only; the
one-way port is a `TODO.md` row - TWFE's one-way CR2-BM lane already exists), and
the bootstraps that draw AT the analytical cluster (DiD/TWFE wild, WooldridgeDiD
multiplier). SpilloverDiD's default lane moved from residual-df to t(G-1)
inference when [M-154] (item 7c, 2026-10-29) added its `df_convention` knob.
