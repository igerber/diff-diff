:html_theme.sidebar_secondary.remove:

.. meta::
   :description: diff-diff — Python library for Difference-in-Differences causal inference. Callaway-Sant'Anna, Synthetic DiD, Honest DiD, event studies, parallel trends. sklearn-like API, validated against R.
   :keywords: difference-in-differences, python, causal inference, DiD, econometrics, treatment effects, staggered adoption, event study

Difference-in-Differences in Python
===================================

.. container:: dd-intro

   Measure the impact of policies, product launches and marketing campaigns. diff-diff is a Python
   library for causal inference with 20+ estimators. Core estimators are validated against R.

   .. container:: dd-install

      .. code-block:: bash

         pip install diff-diff

.. raw:: html
   :file: _homepage/chart.html

.. grid:: 1 1 1 3
   :gutter: 0
   :class-container: dd-ways

   .. grid-item-card:: I'm measuring a campaign or launch
      :link: practitioner_getting_started
      :link-type: doc
      :shadow: none

      Go from sales data to a result you can share. No econometrics background needed.

   .. grid-item-card:: I know DiD, show me the estimators
      :link: choosing_estimator
      :link-type: doc
      :shadow: none

      Find the estimator that fits your design, from 2x2 to staggered rollouts.

   .. grid-item-card:: I'm coming from R
      :link: r_comparison
      :link-type: doc
      :shadow: none

      See how did, fixest, synthdid and HonestDiD map to diff-diff.

.. toctree::
   :maxdepth: 2
   :hidden:

   Getting Started <getting_started>
   Practitioner Guide <practitioners>
   Tutorials <tutorials/index>
   User Guide <user_guide>
   API Reference <api/index>

Run a first estimate
--------------------

The example simulates a panel with a true effect of 5.0 and estimates it. Each unit is observed
in 10 periods, so the standard error is clustered by unit.

.. container:: dd-example

   .. code-block:: python

      from diff_diff import DifferenceInDifferences, generate_did_data

      # Simulate a panel: 100 units, 10 periods, true effect of 5.0
      data = generate_did_data(
          n_units=100,
          n_periods=10,
          treatment_effect=5.0,
          treatment_period=5,
          treatment_fraction=0.5,
          seed=42,
      )

      did = DifferenceInDifferences(cluster='unit')
      results = did.fit(
          data, outcome='outcome', treatment='treated', post='post'
      )
      print(results.summary())

   .. code-block:: text

      Parameter           Estimate    Std. Err.     t-stat      P>|t|
      ----------------------------------------------------------------------
      ATT                   5.1216       0.1434     35.716     0.0000   ***
      ----------------------------------------------------------------------

      95% Confidence Interval: [4.8371, 5.4062]

What is in the library
----------------------

Designs
   Staggered rollouts, treatments that switch on and off, continuous doses, designs with no
   untreated group, synthetic control and regression discontinuity.

Standard errors
   Robust and cluster-robust standard errors, wild cluster bootstrap and multiplier bootstrap.
   Each estimator's page lists what it supports.

Checks
   Parallel trends tests, placebo tests, Bacon decomposition, Honest DiD sensitivity analysis
   and power analysis.

Validation
   Core estimators are compared with the R packages ``did``, ``synthdid`` and ``fixest``.
   See the :doc:`benchmarks <benchmarks>`.

API
   Call ``fit()`` as in scikit-learn and read a summary table as in statsmodels. Results can
   also be exported as a dictionary or a data frame.

Dependencies
   Only numpy, pandas and scipy. Released wheels include an optional Rust backend for the
   heavier estimators.

Supported Estimators
--------------------

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Estimator
     - Description
   * - :class:`~diff_diff.DifferenceInDifferences`
     - Basic 2x2 DiD with robust/clustered standard errors
   * - :class:`~diff_diff.TwoWayFixedEffects`
     - Panel data with unit and time fixed effects; event study with period-specific treatment effects via ``event_study=True``
   * - :class:`~diff_diff.CallawaySantAnna`
     - Callaway & Sant'Anna (2021) group-time ATT for staggered adoption
   * - :class:`~diff_diff.ChaisemartinDHaultfoeuille`
     - de Chaisemartin & D'Haultfoeuille (2020/2022) for reversible (non-absorbing) treatments
   * - :class:`~diff_diff.SunAbraham`
     - Sun & Abraham (2021) interaction-weighted estimator
   * - :class:`~diff_diff.ImputationDiD`
     - Borusyak, Jaravel & Spiess (2024) imputation estimator
   * - :class:`~diff_diff.TwoStageDiD`
     - Gardner (2022) two-stage residualized estimator
   * - :class:`~diff_diff.SpilloverDiD`
     - Butts (2021) ring-indicator spillover-aware DiD
   * - :class:`~diff_diff.SyntheticDiD`
     - Synthetic DiD combining DiD and synthetic control
   * - :class:`~diff_diff.SyntheticControl`
     - Abadie, Diamond & Hainmueller (2010) classic synthetic control
   * - :class:`~diff_diff.StackedDiD`
     - Wing, Freedman & Hollingsworth (2024) stacked DiD
   * - :class:`~diff_diff.EfficientDiD`
     - Chen, Sant'Anna & Xie (2025) efficient DiD
   * - :class:`~diff_diff.TripleDifference`
     - Triple difference (DDD) estimator; staggered adoption per Ortiz-Villavicencio & Sant'Anna (2025) via ``first_treat=``
   * - :class:`~diff_diff.ContinuousDiD`
     - Callaway, Goodman-Bacon & Sant'Anna (2024) continuous-treatment dose-response DiD
   * - :class:`~diff_diff.HeterogeneousAdoptionDiD`
     - de Chaisemartin, Ciccia, D'Haultfoeuille & Knau (2026) for designs with no untreated units
   * - :class:`~diff_diff.LPDiD`
     - Dube, Girardi, Jorda & Taylor (2025) local-projections DiD
   * - :class:`~diff_diff.WooldridgeDiD`
     - Wooldridge (2023, 2025) extended TWFE (ETWFE) via saturated OLS or QMLE
   * - :class:`~diff_diff.ChangesInChanges`
     - Athey & Imbens (2006) distributional DiD with quantile treatment effects
   * - :class:`~diff_diff.LWDiD`
     - Lee & Wooldridge (2025, 2026) rolling-transformation DiD; ``rolling='detrend'`` handles heterogeneous linear trends
   * - :class:`~diff_diff.DMLDiD`
     - Chang (2020) double/debiased ML DiD; staggered ATT(g,t) with cross-fitted nuisance learners (panel or declared repeated cross sections; survey/cluster support); Caetano et al. (2026) bad-control score via ``fit(bad_control=)`` (bad-control lane: panel only, ``cluster=`` only)
   * - :class:`~diff_diff.DurationDiD`
     - Deaner & Ku (2026) causal duration DiD for binary absorbing outcomes; untreated-hazard restriction (common dynamics or proportional hazards), whole-individual bootstrap bands
   * - :class:`~diff_diff.ForecastedTreatmentEffects`
     - Botosaru, Giacomini & Weidner (2027) effect of a launch that reached every unit at once, with no untreated group; experimental, interval from placebo launch dates
   * - :class:`~diff_diff.ChainedDiD`
     - Bellégo, Benatia & Dortet-Bernadet (2025) chained IPW for overlapping incomplete panels; experimental, identity GMM and PT-post
   * - :class:`~diff_diff.RegressionDiscontinuity`
     - Calonico, Cattaneo & Titiunik (2014) sharp/fuzzy RD with robust bias-corrected inference
   * - :class:`~diff_diff.TROP`
     - Triply Robust Panel with factor model adjustment (Athey et al. 2025)

Diagnostics & Sensitivity
-------------------------

The diagnostic family assesses a design, an identifying assumption, or the
robustness of an estimate; its members report no treatment-effect inference
row of their own (see the :doc:`API reference <api/index>` Diagnostics
section):

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Diagnostic
     - Description
   * - :class:`~diff_diff.BaconDecomposition`
     - Goodman-Bacon (2021) decomposition of the TWFE estimate into its 2x2 comparisons and weights, for diagnosing TWFE bias in staggered settings
   * - :class:`~diff_diff.RDPlot`
     - Calonico, Cattaneo & Titiunik (2015) optimal data-driven RD plots: all 8 rdrobust ``binselect`` bin selectors, implied-scale/WIMSE-weight reporting, optional matplotlib rendering
   * - :class:`~diff_diff.RDDensityTest`
     - Cattaneo, Jansson & Ma (2020) density-discontinuity (manipulation) test: rddensity 3.0 parity, robust bias-corrected inference, unrestricted/restricted models, mass-point adjustment
   * - :class:`~diff_diff.HonestDiD`
     - Rambachan & Roth (2023) sensitivity analysis: robust CI under parallel-trends violations, breakdown values
   * - :class:`~diff_diff.PreTrendsPower`
     - Roth (2022) minimum detectable violation and power curves for pre-trends tests
   * - :class:`~diff_diff.PowerAnalysis`
     - Analytical and simulation-based MDE, sample size, and power curves for study design
   * - :class:`~diff_diff.DiagnosticReport`
     - Experimental preview: one-call battery of the applicable checks (parallel trends, Bacon read-out, pre-trends power, Honest DiD) for a fitted result, one status row per check in ``summary()``; no pass/fail verdict (see ``docs/methodology/REPORTING.md``)
   * - :func:`~diff_diff.check_parallel_trends`
     - Simple and Wasserstein-robust parallel trends tests, equivalence testing (TOST)
   * - :func:`~diff_diff.run_placebo_test`
     - Placebo timing, group, permutation, and leave-one-out tests
   * - :func:`~diff_diff.diagnose_design`
     - Design diagnosis on your own untreated panel: placebo assignments that follow the planned design, with each candidate estimator's size, power, bias, RMSE, coverage and minimum detectable effect (Bertrand, Duflo & Mullainathan 2004; Blair et al. 2019)
   * - :func:`~diff_diff.attgt_weights` / :func:`~diff_diff.decompose_twfe_weights`
     - Baker et al. (2025) implicit weights a TWFE regression places on each ATT(g,t), against the ATT^O / ATT^simple targets, with the pre-period contribution (ports Callaway's ``twfeweights``)
   * - :func:`~diff_diff.did_had_pretest_workflow`
     - Bundled QUG / Stute / Yatchew pre-test battery for :class:`~diff_diff.HeterogeneousAdoptionDiD`, dispatched from the panel shape

More documentation
------------------

- :doc:`getting_started`
- :doc:`practitioners`
- :doc:`tutorials/index`
- :doc:`user_guide`
- :doc:`api/index`
- :doc:`troubleshooting`
- `GitHub Discussions <https://github.com/igerber/diff-diff/discussions>`_
- :ref:`genindex`
- :ref:`modindex`
