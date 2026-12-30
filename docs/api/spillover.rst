Spillover-Aware DiD (Butts 2021)
=================================

Ring-indicator spillover-aware Difference-in-Differences estimator.

This module implements the methodology from Butts, K. (2023, originally 2021),
"Difference-in-Differences with Spatial Spillovers" (arXiv:2105.03737v3).
The estimator augments two-stage Gardner (2022) DiD with ring-indicator
covariates that identify, alongside the total effect on treated units
(``tau_total``: the effect of a unit's own treatment plus the spillovers it
receives from nearby treated units, relative to no treatment and no exposure;
Butts Section 2), per-ring spillover effects on near-control units
(``delta_j``).

The standard DiD estimator is biased for ``tau_total`` by
``-tau_spill(0)`` (paper Proposition 2.1 / Equations 1-2); the
ring-augmented regression removes this bias. The "far-away" cutoff
``d_bar`` defines the boundary beyond which spillovers vanish
(Assumption 5).

**When to use SpilloverDiD:**

- Spatial-policy DiD settings where treatment may spill over onto nearby
  control units (border-RD, place-based policy, neighborhood effects,
  geographic policy boundaries)
- When the canonical DiD coefficient is suspected to be attenuated or
  inflated by spillover bias and a far-away control group exists
- As a robustness check on TwoStageDiD / ImputationDiD when the
  treatment has plausibly local geographic externalities

**Standard errors at rounding level.** A positive standard error of at most ``1e-12`` of the
outcome's largest magnitude cannot be told apart from floating-point rounding, as
on simulated data without noise. It is reported as NaN with its t-statistic,
p-value and confidence interval, and one ``RuntimeWarning`` names the affected
estimates. The point estimates are kept. This applies to
the total effect, every ring and every event time.

**Reference:** Butts, K. (2023). Difference-in-Differences with Spatial
Spillovers. *arXiv:2105.03737v3*. Gardner, J. (2022). Two-stage
differences in differences. *arXiv:2207.05943*.

.. module:: diff_diff.spillover

SpilloverDiD
------------

Main estimator class.

.. autoclass:: diff_diff.SpilloverDiD
   :no-index:
   :members:
   :undoc-members:
   :show-inheritance:
   :inherited-members:

   .. rubric:: Methods

   .. autosummary::

      ~SpilloverDiD.fit
      ~SpilloverDiD.get_params
      ~SpilloverDiD.set_params

SpilloverDiDResults
-------------------

Results container with per-ring spillover-effect table.

Inference df: ``df_convention`` echoes the estimator's knob and ``inference_df``
the df the reported t / p / CI used (``G - 1`` on the clustered lanes by
default, the residual df under ``"residual"`` and on ``cluster=False`` /
Conley fits, ``None`` under ``"normal"``; the survey design df takes precedence).

.. autoclass:: diff_diff.SpilloverDiDResults
   :no-index:
   :members:
   :undoc-members:
   :show-inheritance:

   .. rubric:: Methods

   .. autosummary::

      ~SpilloverDiDResults.summary
      ~SpilloverDiDResults.to_dict

Example Usage
-------------

Non-staggered 2-period panel with synthetic spillovers::

    from diff_diff import SpilloverDiD

    est = SpilloverDiD(
        rings=[0, 50, 100, 200],          # 3 rings: [0,50), [50,100), [100,200]
        conley_coords=("lat", "lon"),
        vcov_type="conley",
        conley_cutoff_km=200.0,
        conley_lag_cutoff=0,
    )
    result = est.fit(
        data=df,
        outcome="y",
        unit="unit",
        time="time",
        treatment="D",                    # binary; auto-converts to first_treat
    )
    print(result.summary())
    # Total effect on treated (Butts tau_total):
    print(f"tau_total = {result.att:.4f}")
    # Per-ring spillover-on-control:
    print(result.spillover_effects)

Staggered timing (Gardner-convention first_treat column)::

    result = est.fit(
        data=df,
        outcome="y",
        unit="unit",
        time="time",
        first_treat="first_treat",        # 0 / inf = never-treated
    )

Identification spec
-------------------

The stage-2 regressor for ring j is the time-varying form

.. math::

    (1 - D_{it}) \cdot \mathrm{Ring}_{it,j}

where ``Ring_{it,j}`` is the indicator that unit *i*'s nearest currently-
treated unit is in distance bin *j* at time *t*, and ``D_it`` is the
treatment indicator (1 if unit *i* is treated by time *t*). For
non-staggered timing, all treated units share one onset and ``Ring`` is
unit-static post-treatment / zero pre-treatment. For staggered timing,
``Ring_{it,j}`` is unit-time-varying (a unit's nearest treated neighbor
changes as more cohorts enter treatment).

Stage 1 fits unit + time fixed effects on Butts' subsample
``Omega_0 = {D_it = 0 AND S_it = 0}`` (untreated AND unexposed) — the
clean far-away control group. Reading the literal unit-static
``(1 - D_it) * S_i`` from paper Equation 5 yields a rank-deficient
design under TWFE; the diff-diff implementation uses the time-varying
form (paper page 12's ``S_it`` notation, made explicit in Section 5
Table 2).

Estimator Comparison
--------------------

.. list-table:: SpilloverDiD vs. TwoStageDiD vs. TwoWayFixedEffects
   :header-rows: 1
   :widths: 25 25 25 25

   * - Feature
     - SpilloverDiD
     - TwoStageDiD
     - TwoWayFixedEffects
   * - Spillover handling
     - Identifies per-ring delta_j
     - None (assumes SUTVA)
     - None (assumes SUTVA)
   * - Methodology
     - Two-stage Gardner + ring covariates
     - Two-stage Gardner
     - Single-stage TWFE
   * - Staggered timing
     - Yes
     - Yes
     - Biased under heterogeneity
   * - Stage-1 subsample
     - Butts: ``D=0 AND S=0`` (untreated AND unexposed)
     - ``D=0`` (untreated)
     - N/A (single stage)
   * - Conley spatial-HAC SE
     - Yes (GMM-corrected sandwich)
     - No
     - Yes
   * - Cluster-robust SE
     - Yes (HC1 + CR1, GMM-corrected sandwich)
     - Yes (GMM sandwich + clusters)
     - Yes

Variance estimation
-------------------

Stage-2 standard errors include the Gardner GMM correction for the
uncertainty of the stage-1 fixed-effect estimates. It applies on all three
variance paths (the default CR1 clustered at ``unit`` or at an explicit
``cluster=``, HC1 via ``cluster=False``, and Conley) and in both
``event_study=False`` and ``event_study=True`` modes. The influence function
is ``psi_i = gamma_hat' * X_{10,i} * eps_{10,i} - X_{2,i} * eps_{2,i}`` with
``gamma_hat = (X_10' X_10)^{-1} (X_1' X_2)``. The unscaled meat is
``Psi' K Psi``, where ``K`` is the path-dependent kernel matrix (identity for
HC1, block-indicator for cluster). The Conley meat is
``meat_spatial + meat_serial``: the spatial kernel within each period, plus,
when ``conley_lag_cutoff = L > 0``, within-unit Bartlett terms
``1 - |t-s|/(L+1)`` for ``0 < |t-s| <= L`` (skipped at ``L = 0``), where
``t`` and ``s`` are positions in the sorted list of observed periods, not
raw period labels. The Conley path does not cluster by default; without a
survey design, an explicit ``cluster=`` multiplies the spatial kernel by
``1{cluster_i = cluster_j}``, so only same-cluster pairs within a period
contribute (the serial term is unchanged). Without a
survey design, HC1 scales it by ``n / (n - p_2)`` and CR1 by
``G / (G - 1) * (n - 1) / (n - p_2)`` (``n`` observations, ``p_2`` stage-2
columns, ``G`` clusters); the Conley path applies no finite-sample
multiplier. Without a survey design, a saturated stage-2 design
(``n - p_2 <= 0``, with ``p_2`` the effective rank after all-zero
columns are dropped) gives NaN inference
with a warning. Survey fits use the survey degrees of freedom instead of
``n - p_2``, so a saturated stage-2 design can still report finite
inference there; they get NaN inference when ``df_survey`` is zero. The
survey paths are described under `Survey designs`_. The variance is a
documented synthesis of Butts (2021) Section 3.1, Gardner (2022) Section 3.3
and Conley (1999); no reference software combines all three ingredients.
The correction leaves the point estimates unchanged; it changes the
estimated covariance and every inference quantity derived from it (standard
errors, t-statistics, p-values and confidence intervals).

Event-study mode
----------------

``event_study=True`` runs the per-event-time × ring decomposition (Butts
Section 5 / Table 2). It returns per-event-time coefficients ``tau_k`` for
treated units (the post-treatment horizons ``k >= 0``, on the
anticipation-adjusted clock described below, are total effects on treated
units; leads are pre-period coefficients) and
per-(ring, event-time) spillover effects ``delta_jk`` as an ``att_dynamic``
DataFrame plus a MultiIndex ``spillover_effects``. The
``event_study_effects: Dict[int, Dict]`` alias mirrors ``TwoStageDiD``'s
schema for ``plot_event_study`` (the plotter reads the ``reference_period``
attribute, else the row's ``is_reference`` key; the reference row carries
``is_reference: True`` and no ``n_obs``, and the event-study frames carry a
boolean ``is_reference`` column with NaN ``n_obs`` on that row).
``to_dataframe(level='event_study')`` returns the unified
``EVENT_STUDY_SCHEMA`` table of the treated-unit coefficients (``level='simple'``, the
default, is the one-row headline frame; an aggregate-mode fit raises).

``DiagnosticReport`` supports ``SpilloverDiDResults``: parallel trends (an
event-study test on the treated-unit pre-period coefficients), design effect and
heterogeneity apply. Goodman-Bacon is excluded, because spillover
identifies off far-away controls, not TWFE 2x2 comparisons. Because treated-unit
event time is already measured from ``g - anticipation`` (below), every
estimable lead ``k < 0`` enters the parallel-trends test and only ``k >= 0``
enters heterogeneity, whatever the ``anticipation`` value; the event-study
plot shades the same pre-periods.

Leads (``k < 0``) use only untreated, unexposed rows. A future adopter that
already receives spillover from an earlier cohort enters the ring coefficients
instead, so the average of a ring's coefficients over event time, weighted by
``n_obs`` (by survey-weight totals under ``survey_design=``), equals the ring's
coefficient in the fit with ``event_study=False``. A lead whose rows are all
exposed has no estimate: its row has ``coef = NaN`` and ``n_obs = 0``, the fit
warns, and the parallel-trends check does not cover it. Butts does not discuss
rows that are both a lead and exposed; see the
:doc:`Methodology Registry </methodology/REGISTRY>` for the reasoning.

Treated-unit event time is measured from the anticipation-adjusted onset
``g - anticipation`` (``g`` the first treatment period), and the reference
period is ``-1`` on that clock: calendar period ``g - 1 - anticipation``, the
last period before the anticipation window (the reference row is listed even
when no observation falls in that bin). When ``-1`` does not occur, for example
because periods are two apart, the reference is the last negative event time in
the data (``-2``). ``TwoStageDiD`` measures event time
from ``g``, so for raw (unbinned) treated-unit event times
``K_SpilloverDiD = K_TwoStageDiD + anticipation``. For example, with adoption
at period 4 and ``anticipation = 1``, period 2 is ``-1`` in SpilloverDiD and
``-2`` in ``TwoStageDiD``, and both omit it when no binning applies. Binning
changes this: SpilloverDiD pools endpoints (below), while ``TwoStageDiD``
filters horizons, so the omitted periods can differ. The spillover-ring series
use their own exposure clock.

``horizon_max`` bins event times into endpoint pools instead of dropping
rows, unlike ``TwoStageDiD``'s filtering, so no observations are silently
lost. Event times are clipped to ``[-horizon_max, +horizon_max]`` before the
reference is omitted, so with ``horizon_max = 1`` the omitted reference bin
pools every period at or before calendar ``g - 1 - anticipation`` (periods 0
to 2 on a panel starting at 0, in the example above). In general the
lower endpoint is the omitted bin whenever it is the reference period, for
example with periods two apart, ``horizon_max = 2`` and no anticipation. Under
``event_study=True``, ``horizon_max`` must be ``None`` or ``>= 1``;
``horizon_max=0`` is rejected, because the single bin ``k = 0`` leaves no
event-time pair to anchor the reference period (for a single aggregate
total effect, use ``event_study=False``).

The scalar ``att`` is a share-weighted average of the post-treatment
``tau_k`` (the total effects on treated units), with its SE from linear-combination inference on the
post-treatment block of the variance matrix. The weights are
``a_k = s_k / sum_j s_j``, summing over the post-treatment horizons
included in the fit, where ``s_k`` is the number of stage-2 estimation-sample
observations in the horizon-``k`` treated-unit column. Horizons are the
**binned** treated-unit event times, so with ``horizon_max`` an endpoint bin pools
every event time beyond it. Per-event-time SEs include the GMM first-stage
correction described above. When ``survey_design=`` is supplied, ``s_k`` is
a **survey-weight total** rather than a raw observation count
(``s_k = sum_i w_i * 1{observation i is in the horizon-k treated-unit column}``,
over the same sample), and the same
normalized vector ``a`` enters both the ``att`` point estimate
(``att = a' tau``) and ``Var(att) = a' V_subset a``. Without this, the linear
combination would mix unweighted aggregation shares with weighted WLS
horizon coefficients and target the wrong estimand. The *SpilloverDiD*
section of the :doc:`Methodology Registry </methodology/REGISTRY>` gives
the full survey-aggregation contract.

Sample filtering (a dropped baseline-treated cohort, or a survey subpopulation
that excludes a cohort) can leave an event time with no rows. The fit warns and
leaves it out: its row stays in the output with ``coef = NaN`` and
``n_obs = 0``, and ``att`` averages the post-treatment horizons that have rows.
If the coefficient of a horizon that has rows is not identified, ``att`` is
``NaN`` with a warning.

Survey designs
--------------

``survey_design=`` is supported with HC1, CR1 (``cluster=<col>``) and Conley
variance, for probability weights (``weight_type="pweight"``); ``fweight``
and ``aweight`` designs raise ``ValueError``. Replicate-weight designs are not
supported (see `Limitations`_).

HC1 and CR1 (Binder linearization)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. note::

   This path composes Gerber (2026, arXiv:2605.04124) Proposition 1 -
   Binder Taylor series linearization for influence-function representations
   of smooth functionals, explicitly derived for TwoStageDiD in the paper's
   Appendix - with the GMM first-stage correction (Butts 2021 §3.1 +
   Gardner 2022 §3.3) applied to SpilloverDiD's ring-indicator stage-2 design.
   The composition is mechanical: SpilloverDiD's per-observation influence
   function ``psi_i = gamma_hat' * X_{10,i} * eps_{10,i} - X_{2,i} * eps_{2,i}``
   is aggregated to PSU level and passed to the Binder linearization meat.
   Survey weights ``w_i`` enter three places: the ``gamma_hat`` solve,
   ``gamma_hat = (X_10' W X_10)^{-1} (X_1' W X_2)``; both residual terms of
   ``psi_i`` (``w_i * eps_{10,i}`` and ``w_i * eps_{2,i}``), before PSU
   aggregation; and the bread ``(X_2' W X_2)^{-1}``. Degrees of freedom for
   the t-distribution use ``ResolvedSurveyDesign.df_survey`` (PSU + strata →
   ``n_PSU - n_strata``; PSU only → ``n_PSU - 1``; strata only →
   ``n_obs - n_strata``; neither → ``n_obs - 1``). No reference software
   combines all these ingredients.

Behaviour:

- When every stratum is a singleton and ``lonely_psu="remove"``,
  ``df_survey`` saturates at 0 and the variance cannot be computed: SE,
  t-stat, p-value and CI are all NaN (no silent fallback to HC1).
- ``cluster=<col>`` with a ``survey_design.psu`` that groups observations
  **differently** emits a ``UserWarning`` and uses the PSU as the cluster
  (as ``TwoStageDiD`` does). When the two groupings are identical, no
  warning fires; the PSU still takes precedence, and inference is unchanged
  either way.
- Subpopulation designs and rows dropped with a warning keep the full
  survey design; see `Subpopulations and dropped rows`_.

Conley spatial HAC with a survey design
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``vcov_type="conley"`` with ``survey_design=`` uses a per-stratum Conley
sandwich applied to PSU-aggregated influence functions (which include the
GMM first-stage correction).

.. note::

   This composes Conley (1999) spatial HAC with the Binder linearization of
   Gerber (2026, arXiv:2605.04124) Proposition 1 and the GMM first-stage
   correction (Butts 2021 §3.1 + Gardner 2022 §3.3) on SpilloverDiD's
   ring-indicator stage-2 design. The composition is **panel-aware**: it
   preserves the library's ``conley_lag_cutoff = 0`` meaning ("within-period
   spatial only, exclude cross-period pairs") by looping over periods and
   aggregating Psi to PSU totals WITHIN each period (not over the whole
   panel). For each period ``t``,
   ``S_psu_t[g] = sum_{i in PSU g, time t} psi_i``; per-PSU centroids are
   panel-constant (mean of per-observation ``conley_coords``); for each
   stratum the within-stratum sandwich is
   ``M_h_t = (1 - f_h_t) * n_h_t/(n_h_t-1) * sum_{j,k in PSUs_h}
   K(d(centroid_j, centroid_k) / cutoff) *
   (S_psu_t[j] - S_bar_h_t)(S_psu_t[k] - S_bar_h_t)'``, where ``n_h_t`` is
   the number of PSUs of stratum ``h`` observed in period ``t``,
   ``f_h_t = n_h_t / N_h`` its sampling fraction (zero without an FPC), and
   K is the Bartlett kernel (SpilloverDiD uses the Bartlett kernel only).
   With ``lonely_psu="adjust"``, a singleton stratum contributes its score
   centered at the period mean over all PSUs, with no FPC factor.
   Cross-stratum kernel weights are exactly zero by sampling design (strata
   are exact independence partitions). Total meat is ``sum_t sum_h M_h_t``.
   Cross-period spatial pairs are excluded by construction. No reference
   software combines all three ingredients on a two-stage influence
   function.

Reduction properties:

- Per-period sum: the meat is ``sum_t`` of per-period within-stratum
  stratified-Conley sandwiches on per-period PSU totals.
- Single stratum (H = 1, FPC = inf): reduces to ``sum_t`` of
  ``G_t / (G_t - 1)`` times the Conley sandwich on per-period PSU totals
  centered at their period mean, where ``G_t`` is the number of PSUs in
  period ``t`` (per-period totals, NOT time-collapsed PSU totals - the
  per-period loop preserves the ``conley_lag_cutoff = 0`` meaning).
- All PSUs singleton + ``lonely_psu="remove"``: ``df_survey = 0`` and the
  variance is NaN, as on the HC1 / CR1 path; a ``UserWarning`` reports
  ``df_survey = 0``.

Behaviour:

- ``cluster=<col>`` together with ``survey_design.psu`` is coerced to the
  PSU, by the same warn-and-use-PSU rule as the HC1 / CR1 path; the Conley
  cluster product kernel then has no effect after PSU aggregation.

Conley with serial correlation (``conley_lag_cutoff > 0``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``vcov_type="conley"`` with ``conley_lag_cutoff > 0`` and ``survey_design=``
adds a within-PSU serial Bartlett HAC term to the spatial sandwich above,
**provided the survey design has an effective PSU**: either an explicit
``survey_design.psu`` or a ``cluster=<col>`` argument, which is then used as
the PSU. Survey designs without an effective PSU (weights-only or
strata-only, with no ``cluster=``) raise ``NotImplementedError``; see
`Limitations`_.

.. note::

   The spatial sandwich is combined with within-PSU serial Bartlett HAC over
   time (Newey-West 1987 form, kernel weights ``1 - |t-s|/(L+1)`` for
   ``|t-s| <= L, t != s``). The composition is
   ``meat = meat_spatial + meat_serial`` with disjoint index sets, exactly
   matching the library's no-survey panel-block Conley decomposition
   (Conley 1999 + Newey-West 1987 separable form, NOT Driscoll-Kraay
   2D-HAC). For each stratum ``h``: ``meat_serial_h = FPC_h_panel *
   sum_{g in stratum h} sum_{|t-s| <= L, t != s, both periods present for
   PSU g} K_serial(|t-s|/(L+1)) * S_centered_t[g] @ S_centered_s[g]'``,
   where ``S_centered_t[g] = S_psu_t[g] - S_bar_h(g)_t`` is centered within
   stratum per period (the Binder linearization form, the same centering as
   the spatial term), and ``|t-s|`` uses panel-wide dense time codes (the
   documented R deviation that mirrors R ``conleyreg``). The serial kernel
   is always Bartlett, as in the no-survey panel-block path. The FPC for the
   serial term uses the panel-wide ``n_h_panel = |unique PSUs in stratum h
   across the full design|`` (PSUs with zero scores after a subpopulation
   restriction or dropped rows still count), NOT the per-period ``n_h_t``:
   ``FPC_h_panel = (1 - n_h_panel / N_h) * n_h_panel / (n_h_panel - 1)``,
   with sampling fraction ``n_h_panel / N_h`` set to zero when no FPC is
   supplied. A single-PSU stratum gets no FPC factor: it contributes no
   serial term under ``lonely_psu="remove"`` or ``"certainty"``, and under
   ``"adjust"`` its scores are centered at the panel-wide PSU mean and
   added unscaled. The serial sum is
   a PANEL-level construct (a standalone Newey-West composition on stratified
   clusters, deliberately NOT by analogy to the spatial term's per-period
   FPC). No reference software combines panel-block Conley + Binder
   linearization + the GMM correction on a two-stage influence function.

Reduction properties:

- ``conley_lag_cutoff = 0``: identical (ATT and scalar SE) to
  the spatial-only Conley × survey sandwich above; the serial term is
  skipped when ``L = 0``.
- A single period (``T = 1``): the serial term is zero (no cross-period
  pairs are possible).
- Single stratum (H = 1, FPC = inf) with ``L > 0``: the serial term reduces
  to Newey-West Bartlett HAC on per-period within-stratum-CENTERED per-PSU
  score sequences (NOT raw scores - the Binder centering is kept at H = 1
  because the survey path always subtracts the per-period stratum mean
  before applying the kernel; the panel-wide ``G/(G-1)`` survey factor
  replaces the FPC).
- Bandwidth → 0 with ``L > 0``: when distinct PSUs have distinct centroids,
  the spatial term reduces to a per-period within-stratum HC sandwich; PSUs
  whose centroids coincide keep kernel weight 1 at every bandwidth, so their
  cross-products stay in the sum. The serial term is unchanged (separable
  form).
- All PSUs singleton + ``lonely_psu="remove"`` with ``L > 0``: the variance
  is NaN, with the same ``df_survey = 0`` warning as the spatial-only case.

Centering compared with the no-survey path: the no-survey panel-block Conley
variance uses RAW scores for the serial term (no centering), because it
assumes ``E[scores] = 0`` under correct specification. The survey-weighted
Binder form centers explicitly, as the textbook stratified-cluster sandwich
does: each PSU's period-``t`` total is centered at the mean over the PSUs of
its stratum observed in period ``t``, the same centering as the spatial
term. A stratum-period with fewer than two observed PSUs contributes zero to
the serial sum. A singleton stratum under ``lonely_psu="adjust"`` is
centered instead at the panel-wide mean of all PSU-period totals, with no
FPC factor.

Subpopulations and dropped rows
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Designs derived with ``SurveyDesign.subpopulation()``, and fits that drop
rows with a warning, keep the full-domain survey design: ``n_psu``,
``n_strata``, ``df_survey`` and the per-stratum centering of the Binder
linearization reflect the FULL domain, not the rows left in the fit sample.

.. note::

   This adopts the zero-pad convention of R ``survey::svyrecvar`` applied to
   a ``subset()`` design (Lumley 2010 §2.5 "Domains and subpopulations"),
   which diff-diff also uses for the ImputationDiD pre-trend lead regression
   and dCDH cell variances. Rows with zero survey weight make no direct
   contribution to the weighted stage-1 fit or the influence function. A
   unit with no positive-weight untreated-and-unexposed row has an undefined
   stage-1 residual, and its rows are dropped from stage 2 with a warning; a
   period with no such row makes ``fit()`` raise ``ValueError`` (non-finite
   outcomes are rejected up front). Exposure is still
   computed from every treated unit in the data, including units with zero
   weight, so an excluded treated unit can change which retained rows are
   exposed and therefore which rows identify the fixed effects. The
   influence-function scores are then
   zero-padded back to the full design, so the variance (Binder,
   stratified-Conley or serial Bartlett) sees the full-domain PSU, strata,
   centroid and time layout. The stage-2 regression runs on the active
   sample. No reference software combines all four ingredients (Conley +
   Binder linearization + GMM correction + ``svyrecvar``-style zero-padding)
   on a two-stage influence function.

Reduction properties:

- When no rows are dropped and all weights are ``> 0`` (no zero-padding
  needed): identical to the same fit without the zero-pad step.
- Rows dropped with a warning and rows outside the subpopulation are treated
  identically: both are zero-padded.
- Subpopulation compared with subsetting the data first: ``df_survey``
  is that of the full design (by the usual rules: ``n_psu - n_strata``,
  ``n_psu - 1`` without strata; each observation is its own PSU when there
  is no effective PSU), regardless of how many rows the subpopulation mask
  excludes. The SE may differ from
  ``fit(data[mask], ..., survey_design=plain_design)`` by design: the
  subpopulation keeps the zero-padded PSU layout, while subsetting drops
  PSUs entirely.

Limitations
-----------

Not supported:

- **Replicate-weight variance** (BRR / Fay / JK1 / JKn / SDR) raises
  ``NotImplementedError`` on every variance path, including with
  subpopulations. Per Gerber (2026) Appendix A, the influence-function
  reweighting shortcut does not apply because ``gamma_hat`` is
  weight-sensitive; correct support needs a full re-fit per replicate.
- **``vcov_type="classical"``** raises ``NotImplementedError``. The GMM
  first-stage correction has not been derived for the classical
  homoskedastic variance (its meat is ``sigma_hat^2 * (X_10' X_10)``, not
  the influence-function outer product ``Psi' Psi``). Use
  ``vcov_type="hc1"`` for heteroskedasticity-robust SEs with the GMM
  correction, or combine it with ``cluster=<col>`` for CR1 with the GMM
  correction; both always apply the Butts §3.1 + Gardner §3.3 + Conley 1999
  synthesis.
- **``vcov_type="hc2"`` / ``"hc2_bm"``** (Bell-McCaffrey / CR2) raise
  ``NotImplementedError`` at construction. Stage-2 inference uses one
  fallback df per fit (the ``df_convention``-resolved df: t(G-1) on
  clustered lanes by default, the residual df otherwise), while these
  require per-coefficient BM / CR2 degrees of freedom. ``vcov_type="hc3"``
  is not implemented for the two-stage variance either.
- **``covariates=``** in ``fit()`` raises ``NotImplementedError``. Covariate
  effects would have to be estimated on the untreated-and-unexposed
  subsample at stage 1; adding them only at stage 2 would bias
  ``tau_total`` and ``delta_j``.
- **Conley with ``conley_lag_cutoff > 0`` and a survey design without an
  effective PSU** (weights-only or strata-only, with no ``cluster=``) raises
  ``NotImplementedError``: treating each observation as its own PSU would
  silently zero the serial sum, since each such pseudo-PSU appears in
  exactly one period.
- **Count-of-treated rings.** Only the "nearest-treated ring" specification
  is implemented. The "count" form re-introduces functional-form dependence
  (paper Section 3.2, end).
- **Data-driven d_bar selection.** Butts (2021b) / Butts (2023) JUE Insight
  propose cross-validation under stronger parallel-trends assumptions; it is
  not implemented.
- **Conley × survey outside SpilloverDiD.** The generic
  ``LinearRegression(vcov_type="conley", survey_design=...)`` raises
  ``NotImplementedError``: weighted spatial HAC under probability sampling
  is an open methodological question, with no canonical extension of
  Conley (1999) for the general regression case.

Data requirements
~~~~~~~~~~~~~~~~~

- **Balanced panel required** — every unit must observe every period.
  An unbalanced (unit, time) Ω₀ bipartite graph can produce disconnected
  FE components and unidentified stage-1 residuals on treated rows.
  Validator rejects unbalanced inputs.
- **Omega_0 row-level identification (period strict, unit warn-drop, plus connectivity)** —
  Every period must have at least one Omega_0 row (else time FE for
  that period is structurally unidentified; hard ``ValueError``). Units
  lacking Omega_0 rows (e.g. baseline-treated units with ``D_it = 1`` at
  every observed ``t``) are warned-and-dropped: their unit FE is NaN
  and the downstream finite-mask path excludes them from stage 2.
  Additionally, the supported-units bipartite graph (units linked by
  shared Omega_0 periods) must form a single connected component;
  ``K > 1`` components raise ``ValueError`` because the FE solver would
  return only component-specific constants and residualization would
  silently mix them across components. Mirrors ``TwoStageDiD``'s
  always-treated unit handling on the warn-drop axis.
- **One row per (unit, time) cell required** — duplicate cells silently
  re-weight both stage-1 FE estimation and stage-2 OLS. Validator
  rejects duplicate cells; aggregate to unique cells before fitting.
- **rings[0] must equal 0** — the partition must cover treated
  locations (``d_it = 0`` belongs to Ring 1). Validator rejects rings
  that start at a nonzero inner edge to prevent a silent
  exposed-but-unmodeled population in ``0 <= d_it < rings[0]``.
- **conley_coords must be constant within unit** — ring construction
  uses a single (lat, lon) per unit (units are stationary point
  locations). Validator rejects coordinates that vary across rows of
  the same unit; aggregate to one location per unit (e.g.
  ``df.groupby(unit)[["lat","lon"]].first()``) before fitting if your
  raw data has moving coordinates. This requirement applies on every
  fit path, not just ``vcov_type="conley"``, because the rings
  themselves are always coordinate-derived.
