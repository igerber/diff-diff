.. meta::
   :description: Which Difference-in-Differences method fits your business problem? Match your campaign, product launch, or pricing scenario to the right analysis method in diff-diff.
   :keywords: which DiD method, python marketing campaign analysis, geo experiment method, campaign lift measurement, business causal inference, staggered rollout analysis

Which Analysis Method Fits Your Problem?
========================================

You ran a campaign, launched a product, or changed pricing in some markets. You need
to know whether it worked - and by how much. This guide matches your situation to the
right analysis method. No econometrics background required.

Start Here
----------

Which of these best describes your situation?

1. **My campaign launched in all test markets at the same time**

   Your treatment started on the same date everywhere. Go to
   :ref:`section-simultaneous`.

2. **My campaign rolled out in waves** (some markets in March, more in June, etc.)

   Different markets started at different times. Go to
   :ref:`section-staggered`.

3. **My campaign turned on and off** (always-on with periodic dark periods, seasonal flights, holdout pulses)

   Treatment switches on AND off in the same market over time. Go to
   :ref:`section-reversible`.

4. **I varied spending levels across markets** (e.g., $50K, $100K, $200K)

   You want to know how the effect changes with the amount spent. Go to
   :ref:`section-dose`.

5. **I only have 3-5 test markets**

   Too few treated units for standard methods. Go to
   :ref:`section-few-markets`.

6. **I have survey data** (brand tracking, customer satisfaction, etc.)

   Your outcome comes from a survey with complex sampling. Go to
   :ref:`section-survey`.

7. **All my markets received the campaign at the same time, but spend levels varied** (no untreated control market exists)

   Universal rollout with dose-only variation. Go to
   :ref:`section-no-untreated`.

8. **I launched everywhere on the same date, with no variation at all** (a price change, a new feature)

   No market is untreated and no market got more or less. Go to
   :ref:`section-everywhere`.

.. tip::

   In academic literature, "rolling out in waves" is called *staggered adoption*,
   and markets are called *units*. You will see these terms in the detailed
   documentation, but this guide uses business language throughout.


.. _section-simultaneous:

Campaign Launched Simultaneously
--------------------------------

**Your situation:** You launched the campaign on the same date in all test markets.
You have outcome data (sales, signups, etc.) for both test and control markets, before
and after the launch.

**Recommended method:** :class:`~diff_diff.DifferenceInDifferences`

This is the simplest and most interpretable approach. It compares the before/after
change in your test markets to the before/after change in your control markets.

.. code-block:: python

   from diff_diff import DifferenceInDifferences, generate_did_data

   # 20 markets, 12 months, campaign launches at month 7 in 8 markets
   data = generate_did_data(
       n_units=20, n_periods=12, treatment_effect=5.0,
       treatment_fraction=0.4, treatment_period=7, seed=42,
   )

   did = DifferenceInDifferences()
   results = did.fit(data, outcome="outcome", treatment="treated", post="post")
   print(f"Campaign lift: {results.att:.1f} (p = {results.p_value:.4f})")

.. note::

   **Academic term:** This is the classic *2x2 DiD* design. The estimate is called the
   *ATT* (Average Treatment Effect on the Treated) - it tells you the average lift
   among the markets that received the campaign.

**When to upgrade:**

- If you have many time periods and want unit-level controls:
  :class:`~diff_diff.TwoWayFixedEffects`
- If you want to see how the effect evolves over time (week by week):
  :class:`~diff_diff.TwoWayFixedEffects` with ``event_study=True``


.. _section-staggered:

Staggered Rollout
-----------------

**Your situation:** Your campaign launched in some markets in one month, more markets
a few months later, and so on. Different markets were treated at different times.

**Recommended method:** :class:`~diff_diff.CallawaySantAnna`

.. warning::

   Do **not** use basic DiD or TWFE for staggered rollouts. When markets are treated
   at different times, these methods can compare already-active markets to newly-launched
   ones - giving biased (potentially wrong-sign) results. Callaway-Sant'Anna avoids this
   by comparing each wave only to true control markets.

.. code-block:: python

   from diff_diff import CallawaySantAnna, generate_staggered_data

   # Campaign launches in wave 1 markets at month 4, wave 2 at month 7
   data = generate_staggered_data(
       n_units=20, n_periods=12, cohort_periods=[4, 7],
       never_treated_frac=0.4, treatment_effect=5.0, seed=42,
   )

   cs = CallawaySantAnna()
   results = cs.fit(
       data, outcome="outcome", unit="unit",
       time="period", first_treat="first_treat",
   )
   print(f"Overall campaign lift: {results.att:.1f}")

.. note::

   **Academic term:** This is a *staggered adoption* design with *heterogeneous treatment
   timing*. Callaway & Sant'Anna (2021) is the standard method. The *ATT(g,t)* gives you
   the lift for each rollout wave at each time period, and the *overall ATT* aggregates
   them into a single number.


.. _section-reversible:

Reversible Treatment (On/Off Cycles)
------------------------------------

**Your situation:** Your campaign isn't a one-time launch. It runs in some markets,
then pauses for a few weeks, then resumes. Or you have always-on activity with
periodic "dark periods" where you go quiet in some markets to measure incrementality.
Or you run seasonal flights that go on, off, and back on across the year.

The key feature: **the same market goes from treated to untreated to treated again**.
This breaks every other modern staggered estimator (Callaway-Sant'Anna, Sun-Abraham,
Imputation DiD, Two-Stage DiD, Efficient DiD, ETWFE), which all assume that once a
market is treated it stays treated.

**Recommended method:** :class:`~diff_diff.ChaisemartinDHaultfoeuille` (alias :class:`~diff_diff.DCDH`)

This is the **most general library estimator** for non-absorbing (reversible)
treatments. It compares period-to-period outcome changes in markets that switch
into treatment ("joiners") and markets that switch out ("leavers"), against
simultaneously-stable controls. You get three numbers: the overall lift `DID_M`,
a joiners-only view `DID_+`, and a leavers-only view `DID_-`. (:class:`~diff_diff.LPDiD`
with ``non_absorbing="first_entry"`` / ``"effect_stabilization"`` and
:class:`~diff_diff.TROP` with ``non_absorbing=True`` — under a no-dynamic-effects
assumption — also handle non-absorbing treatment, under stronger assumptions.)

.. code-block:: python

   from diff_diff import ChaisemartinDHaultfoeuille
   from diff_diff.prep import generate_reversible_did_data

   # 80 markets, 6 periods, treatment switches on or off once per market
   data = generate_reversible_did_data(
       n_groups=80, n_periods=6, pattern="single_switch", seed=42,
   )

   est = ChaisemartinDHaultfoeuille()
   results = est.fit(
       data, outcome="outcome", unit="group",
       time="period", treatment="treatment",
   )
   results.print_summary()

   print(f"Overall lift (DID_M): {results.att:.2f}")
   print(f"Joiners only (DID_+): {results.joiners_att:.2f}")
   print(f"Leavers only (DID_-): {results.leavers_att:.2f}")

.. note::

   **Academic term:** This is the de Chaisemartin & D'Haultfœuille (2020) `DID_M`
   estimator; their dynamic companion paper (NBER WP 29873) defines the
   horizon-one effect `DID_1` (``fit(..., L_max=1).event_study_effects[1]``).
   It is the standard method for *non-absorbing* or *reversible* treatments.
   The two use different control markets: `DID_M` compares markets that
   switch on (``0 -> 1``) with markets untreated in both periods, and markets
   that switch off (``1 -> 0``) with markets treated in both periods; `DID_1`
   compares with markets that share the switcher's first-period treatment
   and have not yet switched. `DID_M` also counts every switch, not only each
   market's first, and assumes that a past promotion has no lasting effect. Switches
   in a period without control markets count as zero (with a warning), which
   pulls `DID_M` toward zero, away from the average over the other switches. Use ``L_max=1`` or more when
   either is a concern. The paper authors maintain the R
   reference package `DIDmultiplegtDYN`, whose horizon-one estimate is
   `DID_1`. Its point estimates match Python's `DID_1` when both use the same
   markets, controls and cell weights, as on a balanced panel with one row
   per market-period and no weights.

.. note::

   Markets may switch on and off any number of times. If the treatment is a
   dose rather than on/off, a market's periods are dropped (with a warning)
   from the point where its dose has been both above and below its
   first-period value, as R `DIDmultiplegtDYN` does by default.
   ``drop_larger_lower=False`` turns this off.

.. note::

   Single-lag placebo (``DID_M^pl``) is computed automatically and exposed via
   ``results.placebo_effect``. The placebo inference fields (SE, p-value, CI)
   are intentionally ``NaN`` for the single-lag path and stay ``NaN`` even
   when ``n_bootstrap > 0``. The dynamic companion paper Section 3.7.3 derives
   the cohort-recentered analytical variance for ``DID_l`` only, and no
   influence-function derivation exists for the single-lag placebo. Dynamic placebos (``L_max >= 1``) do have valid analytical SE.

.. tip::

   For a full walkthrough on a marketing-pulse panel - including the TWFE
   decomposition diagnostic, joiners-vs-leavers reading, multi-horizon event
   study with multiplier bootstrap, and a stakeholder communication template,
   see `Tutorial 19: dCDH Marketing Pulse Campaigns
   <tutorials/19_dcdh_marketing_pulse.ipynb>`_.


.. _section-dose:

Varying Spending Levels
-----------------------

**Your situation:** You spent different amounts across markets - $50K in some, $100K in
others, $200K in others. You want to know how the effect changes with spending level.

**Recommended method:** :class:`~diff_diff.ContinuousDiD`

This estimator can show how the average lift varies with spending level, with the
appropriate identification assumptions in place.

.. code-block:: python

   from diff_diff import ContinuousDiD, generate_continuous_did_data

   # Markets with varying spending levels (dose)
   data = generate_continuous_did_data(n_units=100, n_periods=4, seed=42)

   cdid = ContinuousDiD()
   results = cdid.fit(
       data, outcome="outcome", unit="unit",
       time="period", first_treat="first_treat", dose="dose",
   )
   print(f"Average lift across dose levels: {results.att:.1f}")

.. tip::

   When spending takes a **few discrete levels** (e.g. exactly $50K / $100K / $200K)
   rather than a continuum, pass ``ContinuousDiD(treatment_type="discrete")``. This fits
   a *saturated* regression - one effect per spending level (each a 2x2 DiD) plus the
   step-to-step marginal response - instead of a smoothed B-spline curve.

.. warning::

   Dose-response curves *ATT(d)* and *ACRT(d)* require **Strong Parallel Trends (SPT)** -
   no selection into spending level on the basis of treatment effects. Under standard
   parallel trends, only the binarized average effect (*ATT^loc*) is identified. Your
   data must also include an untreated group (markets with zero spend), a balanced panel,
   and time-invariant dose (each market's spending level fixed across periods).

.. note::

   **Academic term:** This is a *continuous treatment* DiD (Callaway, Goodman-Bacon &
   Sant'Anna 2024). The *dose* is the spending level. Under standard parallel trends,
   the method identifies *ATT(d|d)* - the average lift at dose *d* among markets that
   actually received dose *d*. Cross-dose comparisons and the full *ATT(d)* curve
   require Strong Parallel Trends (see warning above).


.. _section-no-untreated:

Universal Rollout (No Untreated Markets)
----------------------------------------

**Your situation:** Every market got the campaign at the same time - there is no
holdout group - but spending levels varied across markets. ``ContinuousDiD``'s
default control groups require an untreated (zero-dose) comparison group; standard
DiD likewise has no control to anchor the contrast. The choice hinges on whether
the lowest spending level forms a genuine group (a mass point, ``>= 2`` markets at
the minimum).

**Recommended method:** :class:`~diff_diff.ContinuousDiD` with
``control_group="lowest_dose"`` **when a lowest-dose group exists** and you want the
per-dose curve relative to that anchor (CGBS Remark 3.1, estimand
``ATT(d) - ATT(d_L)``); otherwise :class:`~diff_diff.HeterogeneousAdoptionDiD` for
the Weighted Average Slope target below.

This estimator implements de Chaisemartin, Ciccia, D'Haultfoeuille and Knau (2026)
and resolves to one of two estimands depending on whether the smallest-dose
markets can serve as a quasi-untreated anchor (Design 1') or whether the
identification rests on stronger structural assumptions (Design 1).

.. code-block:: python

   import numpy as np
   import pandas as pd
   from diff_diff import HeterogeneousAdoptionDiD, did_had_pretest_workflow

   # Universal rollout: every market advertises (no holdout), at varying spend.
   # Spend = 0 in the pre-period (baseline); each market keeps its own distinct
   # spend level in the post-period. Keeping the doses continuous (no ties at
   # the minimum) is what makes the QUG pretest below well-defined.
   rng = np.random.default_rng(42)
   n_markets = 60
   spend = rng.uniform(1.0, 10.0, n_markets)
   base = rng.normal(100, 10, n_markets)
   noise = rng.normal(0, 1.0, n_markets)
   data = pd.DataFrame(
       {
           "unit": np.repeat(np.arange(n_markets), 2),
           "period": np.tile([1, 2], n_markets),
           "dose": np.column_stack([np.zeros(n_markets), spend]).ravel(),
           "outcome": np.column_stack([base, base + 3.0 * spend + noise]).ravel(),
       }
   )

   # Run the pretest battery first - it surfaces violations of the HAD
   # identification assumptions (it does NOT pick the design path; the
   # estimator does that internally from the dose support).
   pretests = did_had_pretest_workflow(
       data, outcome="outcome", unit="unit",
       time="period", dose="dose",
   )
   print(pretests)

   est = HeterogeneousAdoptionDiD()
   results = est.fit(
       data, outcome="outcome", unit="unit",
       time="period", dose="dose",
   )
   print(f"Resolved estimand: {results.target_parameter}")
   print(f"Average lift per unit of dose: {results.att:.2f}")

.. note::

   **Academic term:** The estimator targets the *Weighted Average Slope (WAS)* under
   the QUG / Design 1' case, or *WAS_{d_lower}* under Design 1. Neither identifying
   assumption is testable via pre-trends alone - run
   :func:`~diff_diff.did_had_pretest_workflow` for the recommended battery. See
   :doc:`api/had` for the inference contract (three SE regimes; pointwise CIs;
   sup-t bands only on the weighted event-study path).

.. tip::

   For a full walkthrough including data setup, the design auto-detection
   diagnostic, the multi-week event study, and a stakeholder communication
   template, see `Tutorial 20: HAD Brand Campaign
   <tutorials/20_had_brand_campaign.ipynb>`_. For the
   composite pre-test diagnostic walkthrough on top of HAD, see
   `Tutorial 21: HAD Pre-test Workflow
   <tutorials/21_had_pretest_workflow.ipynb>`_. For a sample with
   weights, strata and PSUs, see
   `Tutorial 22: Survey-Weighted HAD
   <tutorials/22_had_survey_design.ipynb>`_.


.. _section-everywhere:

Launched Everywhere at Once
---------------------------

**Your situation:** A price change or a new feature went live for everyone on the same date.
There is no holdout, and nobody got more of it than anybody else.

**Recommended method:** :class:`~diff_diff.ForecastedTreatmentEffects`. It forecasts each
market from its own past and averages actual minus forecast. To judge how large a miss is
normal, it repeats the calculation at earlier dates when nothing was launched.

.. code-block:: python

   import numpy as np
   import pandas as pd
   from diff_diff import ForecastedTreatmentEffects

   rng = np.random.default_rng(3)
   markets, weeks, launch = 30, 84, 81
   sales = (
       rng.normal(100, 10, (markets, 1))
       + rng.normal(0, 1, (1, weeks))
       + rng.normal(0, 2, (markets, weeks))
   )
   sales[:, launch - 1:] += 4
   data = pd.DataFrame({
       "market": np.repeat(np.arange(markets), weeks),
       "week": np.tile(np.arange(1, weeks + 1), markets),
       "sales": sales.ravel(),
       "launch_week": launch,
   })
   results = ForecastedTreatmentEffects(forecast_window=8).fit(
       data, outcome="sales", unit="market", time="week", first_treat="launch_week"
   )
   print(results.summary())

.. warning::

   Anything else that happened in the same weeks is counted as part of the effect. If you can
   still hold back a few markets, do: a comparison group answers this question far better.

.. _section-few-markets:

Few Test Markets
----------------

**Your situation:** You have only 3-5 test markets and 15-50 controls. Standard methods
struggle because there are too few treated units to estimate reliably.

**Recommended method:** :class:`~diff_diff.SyntheticDiD`

This method constructs a weighted blend of control markets that closely tracks your test
markets before the campaign. The "synthetic control" provides a better counterfactual than
a simple average of all controls.

**Exact-inference alternative:** :class:`~diff_diff.LWDiD` with
``vcov_type='classical'`` gives exact small-sample t inference on the collapsed
cross-sectional regression — valid down to a *single* test market, **provided
the identifying and classical assumptions hold**. The identifying assumptions
(no anticipation, parallel trends — or its heterogeneous-trends variant for
``rolling='detrend'`` — and overlap) are what make the answer *causal*;
without them the exact t-test cleanly measures a biased association. The
classical error assumptions are what make it *exact*. The complete contract —
which fits get the exact t, the covariate-design fallback that keeps a single
test market covariate-compatible, and the large-sample inference used by
staggered aggregates — is on the :doc:`LWDiD API page <api/lwdid>` (Key
Assumptions and Small-Sample Inference). Common-timing
``estimation_method='reg'`` fits also offer post-fit ``randomization_test()``,
which tests Fisher's sharp null and is justified by the treatment-assignment
mechanism rather than the normality assumptions. Prefer LWDiD when the question
is "is this effect statistically real with so few treated units?" rather than
"what is the best counterfactual trajectory?".

.. code-block:: python

   from diff_diff import SyntheticDiD, generate_did_data

   # Only 3 test markets out of 20 (treatment_fraction=0.15)
   data = generate_did_data(
       n_units=20, n_periods=12, treatment_effect=5.0,
       treatment_fraction=0.15, treatment_period=7, seed=42,
   )

   # Pass post_periods explicitly so the analysis window matches the campaign window.
   # (Without this, SyntheticDiD defaults to the last half of periods.)
   post_periods = sorted(data.loc[data["post"] == 1, "period"].unique())

   sdid = SyntheticDiD()
   results = sdid.fit(
       data, outcome="outcome", unit="unit",
       time="period", treatment="treated", post_periods=post_periods,
   )
   print(f"Campaign lift: {results.att:.1f} (SE = {results.se:.2f})")

.. note::

   **Academic term:** *Synthetic Difference-in-Differences* (Arkhangelsky et al. 2021)
   combines the synthetic control method with DiD. It finds unit weights and time weights
   that minimize pre-treatment differences, then estimates the treatment effect using those
   weights.

.. tip::

   For a full walkthrough including diagnostics, inference, and a stakeholder
   communication template, see `Geo-Experiments
   <tutorials/18_geo_experiments.ipynb>`_.


.. _section-survey:

Survey Data
-----------

**Your situation:** Your outcome comes from a survey - brand tracking, customer
satisfaction, NPS, or similar. The survey uses stratified sampling, clustering (e.g.,
by geography), or probability weights.

**Answer:** Use a survey-capable method above, combined with
:class:`~diff_diff.SurveyDesign`. (:class:`~diff_diff.LWDiD` is the
exception: it accepts no ``survey_design`` parameter at all — see the
:ref:`survey-design-support` matrix. :class:`~diff_diff.DMLDiD` supports
pweight full-design TSL, replicate-weight designs (IF-reweighting), and
``cluster=`` on both lanes.)

Ignoring survey weights and clustering makes your confidence intervals too narrow -
you will be overconfident about the result. Passing a ``SurveyDesign`` to ``fit()``
corrects for this automatically.

**If your data is individual-level microdata** (e.g., BRFSS, ACS, CPS, or NHANES
respondent records), use :func:`~diff_diff.aggregate_survey` first to roll it up
to a geographic-period panel with population weights. The returned second-stage
design uses ``weight_type="pweight"`` by default, which works with all
survey-capable estimators including ``CallawaySantAnna``, ``ImputationDiD``,
and other staggered estimators.
See :doc:`practitioner_getting_started` for an end-to-end example.

.. code-block:: python

   import pandas as pd
   from diff_diff import DifferenceInDifferences, SurveyDesign

   # Toy survey panel: 4 markets measured before/after the campaign,
   # with sampling weights, strata, and geographic clusters (PSUs).
   survey = pd.DataFrame(
       {
           "unit": [0, 0, 1, 1, 2, 2, 3, 3],
           "period": [1, 2, 1, 2, 1, 2, 1, 2],
           "treated": [1, 1, 1, 1, 0, 0, 0, 0],
           "post": [0, 1, 0, 1, 0, 1, 0, 1],
           "outcome": [100, 106, 102, 108, 95, 96, 97, 98],
           "sample_weight": [1.2, 1.2, 0.9, 0.9, 1.1, 1.1, 1.0, 1.0],
           "stratum": ["A", "A", "A", "A", "B", "B", "B", "B"],
           "cluster_id": [0, 0, 1, 1, 2, 2, 3, 3],
       }
   )

   # Reference column names in your data; SurveyDesign resolves them at fit time.
   survey_design = SurveyDesign(
       weights="sample_weight",  # observation-level sampling weight
       strata="stratum",         # stratification variable
       psu="cluster_id",         # primary sampling unit (e.g., geography)
   )

   did = DifferenceInDifferences()
   results = did.fit(
       survey, outcome="outcome", treatment="treated",
       post="post", survey_design=survey_design,
   )
   print(results.summary())

.. tip::

   For a full walkthrough with brand funnel metrics and staggered rollouts, see
   `Brand Awareness Surveys
   <tutorials/17_brand_awareness_survey.ipynb>`_. For the survey-design path
   through HAD (universal-rollout, continuous dose, stratified survey weights),
   see `Tutorial 22: Survey-Weighted HAD
   <tutorials/22_had_survey_design.ipynb>`_.


At a Glance
-----------

.. list-table::
   :header-rows: 1
   :widths: 35 30 35

   * - Your Situation
     - Recommended Method
     - Key Benefit
   * - Campaign in some markets, all at once
     - ``DifferenceInDifferences``
     - Simple and interpretable
   * - Staggered rollout (waves)
     - ``CallawaySantAnna``
     - Handles different launch dates correctly
   * - On/off cycles (reversible treatment)
     - ``ChaisemartinDHaultfoeuille``
     - Most general option for non-absorbing treatments (see also LPDiD/TROP ``non_absorbing``)
   * - Varied spending levels
     - ``ContinuousDiD``
     - Dose-response curve
   * - Universal rollout, no untreated markets
     - ``HeterogeneousAdoptionDiD``
     - Targets WAS / WAS_{d_lower} when no holdout exists
   * - Launched everywhere at once, same dose
     - ``ForecastedTreatmentEffects``
     - Needs no comparison group, only a long history (experimental)
   * - Only a few test markets
     - ``SyntheticDiD`` or ``LWDiD``
     - ``SyntheticDiD`` builds a synthetic counterfactual; ``LWDiD`` adds exact small-sample inference (under classical error assumptions — see :ref:`section-few-markets`)
   * - Survey data (any design above)
     - Any survey-capable estimator above (not ``LWDiD``) + ``SurveyDesign``
     - Correct confidence intervals; see the :ref:`survey-design-support` matrix


What About the Other Estimators?
--------------------------------

diff-diff has many more estimators (the full roster is the API catalog) covering advanced scenarios: Sun-Abraham for
interaction-weighted estimation, Imputation DiD and Two-Stage DiD for alternative
staggered approaches, Local Projections DiD, Stacked DiD, Efficient DiD,
Triple Difference, TROP, Changes-in-Changes for distributional/quantile effects, and more.
The scenarios above cover the most common business use cases.

- **Want rolling-transformation approach?** → :class:`~diff_diff.LWDiD` (Lee & Wooldridge 2025, 2026)

  Converts panel data into cross-sectional estimation via unit-specific demeaning
  or detrending of pre-treatment outcomes (``rolling='detrend'`` for
  heterogeneous linear trends). Supports RA (``vcov_type`` in
  ``classical``/``hc1``/``hc2``/``hc3``), IPW, and IPWRA estimators
  (influence-function variance, ``hc1``) with cluster-robust inference
  via ``cluster=`` on those paths; PSM provides point estimates only
  (inference is NaN pending an Abadie-Imbens matching variance, and
  ``cluster=`` is rejected). Works for both common
  timing and staggered adoption designs, and uniquely offers exact
  small-sample inference (``vcov_type='classical'`` exact t with ``n_bootstrap=0``,
  valid down to a single treated unit, where the default ``hc1`` gives none; causal only under the LWDiD identifying
  assumptions — no anticipation, parallel trends or its
  heterogeneous-trends variant for detrending, and overlap — and exact
  only under the classical error assumptions; full contract on the
  :doc:`LWDiD API page <api/lwdid>`) plus post-fit randomization
  inference on common-timing ``reg`` fits. Staggered aggregates other
  than the eligible never-treated composite use large-sample
  influence-function inference, not the exact t. Compare ``rolling='demean'`` vs
  ``rolling='detrend'`` as a built-in specification robustness check.

- **Is the outcome a spell that ends and stays ended (churn, reemployment, discharge)?** → :class:`~diff_diff.DurationDiD` (Deaner & Ku 2026)

  Causal duration DiD for a binary absorbing outcome in a two-group,
  common-timing design. The identifying restriction is on the groups'
  *untreated hazards* (``method="cd"`` additive gap or ``method="ph"``
  ratio), not on outcome levels; the per-date absorption ATT comes with
  whole-individual bootstrap pointwise and simultaneous bands and a
  fixed-anchor pre-treatment specification test (``results.pretest``).
  ``last_pre_period=`` (the last untreated date) is required.

- **Need flexible / high-dimensional covariate adjustment?** → :class:`~diff_diff.DMLDiD` (Chang 2020)

  Double/debiased machine learning DiD: per-(g, t)-cell cross-fitted
  nuisance learners (any sklearn-style object, or the exported
  :class:`~diff_diff.SieveLearner`) with Neyman-orthogonal scores, so the
  ATT is first-order insensitive to ML regularization bias. Covariates are
  REQUIRED (conditional parallel trends); aggregation is post-fit
  (``results.aggregate('event_study')`` feeds HonestDiD/PreTrendsPower);
  set ``seed=`` for reproducible fold draws. Panel data by default;
  ``panel=False`` runs declared repeated cross sections (Chang Case 2,
  λ-corrected variance). Survey/cluster support on both lanes:
  ``survey_design=`` (pweight full-design TSL or replicate weights via
  IF-reweighting — a documented library extension of Chang's i.i.d.
  theory) and coarser-than-unit ``cluster=``. A covariate that treatment
  can affect (a "bad control") goes in ``fit(bad_control=...)`` for the
  Caetano et al. (2026) orthogonal score and the ``ATT_X(g,t)`` pre-test
  (panel only, ``cluster=`` only).

For the full academic decision tree with all estimators, see :doc:`choosing_estimator`.


Next Steps
----------

- :doc:`practitioner_getting_started` - Walk through a complete analysis end-to-end
- `Brand Awareness Surveys <tutorials/17_brand_awareness_survey.ipynb>`_ -
  Full example with survey design, brand funnel metrics, and staggered rollouts
- :doc:`quickstart` - Academic quickstart (if you already know DiD methodology)
- :doc:`api/index` - Full API reference
