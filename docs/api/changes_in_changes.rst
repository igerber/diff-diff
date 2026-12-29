Changes-in-Changes (CiC) and Quantile DiD
=========================================

Distributional difference-in-differences for the canonical 2x2 design (two
groups, two periods) with continuous outcomes, from Athey & Imbens (2006).
Where standard DiD delivers a mean effect, these estimators recover the entire
counterfactual outcome distribution of the treated group, yielding quantile
treatment effects on the treated alongside the ATT.

``ChangesInChanges`` (alias ``CiC``) builds the counterfactual distribution
``F_10(F_00^{-1}(F_01(y)))``: each treated pre-period outcome is ranked in the
control pre-period distribution and pushed through the control post-period
quantile function. The model is invariant to monotone transformations of the
outcome (levels vs logs give consistent answers - a property the estimator
inherits exactly in unconditional fits; the covariate branch's linear
quantile regressions are not equivariant to nonlinear monotone transforms)
and places no testable restrictions on continuous data.

``QDiD`` (``ChangesInChanges(method="qdid")``) is the quantile-by-quantile DiD
comparison estimator the same paper formalizes: it adds the control group's
over-time quantile change to the
treated pre-period quantile. Athey & Imbens recommend CiC over QDiD - QDiD's
justifying model is not scale-invariant and imposes testable restrictions (in
unconditional fits, a warning fires when they appear violated).

.. note::

   Point estimation matches the R ``qte`` package (v1.3.1) exactly - CiC via
   R type-1 (ceiling-order-statistic) quantiles, the paper's empirical-inverse
   convention, and QDiD via qte's additive type-7 form (see the labeled Note
   in the *ChangesInChanges* section of the :doc:`Methodology Registry </methodology/REGISTRY>` on its
   finite-sample deviation from the paper's transformation form). Inference
   is bootstrap-only (``n_bootstrap=200`` default, seedable): panel mode resamples units with
   both periods together, repeated cross-section mode draws a pooled row
   resample; SEs are replicate SDs with symmetric normal-approximation
   intervals, plus qte's sup-t critical value for uniform bands at a fixed
   95% level (independent of ``alpha``).

   Covariates are supported via qte's ``xformla``-parity route
   (``covariates=[...]`` or trailing formula terms): per-cell linear quantile
   regressions on qte's fixed internal 0.01-0.99 tau grid impute each treated
   pre-period observation's conditional counterfactual (the Melly-Santangelo
   2015 pipeline in qte's simplified form). Covariates must be numeric
   (dummy-encode categoricals), and every bootstrap replicate refits the
   quantile regressions - a covariate fit at the default ``n_bootstrap=200``
   solves ~40k small linear programs (typically tens of seconds; the same cost
   profile as ``qte::CiC``). If the control group of either period does not
   cover the covariates of the treated pre-period observations (for example a
   region without controls), the ATT, the quantile effects and their inference
   are ``NaN`` with a warning, because they would depend on how the covariates
   are written (R's ``qte`` stops with an error). Discrete-outcome bounds, analytical standard
   errors, staggered designs, and the full Melly-Santangelo covariate
   estimator are not implemented; the :doc:`Methodology Registry </methodology/REGISTRY>` documents the scope.

**When to use ChangesInChanges:**

- Exactly two groups and two periods, continuous outcome, and you care about
  effect heterogeneity across the outcome distribution (which quantiles moved,
  not just the mean)
- You want results invariant to monotone rescaling of the outcome
  (unconditional fits; the covariate branch's linear quantile regressions are
  not equivariant to nonlinear monotone transforms)
- CiC quantile effects are point-identified on the interior range where the
  treated pre-period distribution overlaps the control pre-period support;
  effects outside it keep their point estimates but report NaN inference
  (unconditional fits only - with covariates a conditional-envelope support
  diagnostic applies instead and ``q_lower``/``q_upper`` are NaN)

**Reference:** Athey, S., & Imbens, G. W. (2006). Identification and Inference
in Nonlinear Difference-in-Differences Models. *Econometrica*, 74(2), 431-497.

.. module:: diff_diff.changes_in_changes

ChangesInChanges
----------------

Main changes-in-changes estimator class.

.. autoclass:: diff_diff.ChangesInChanges
   :no-index:
   :members:
   :undoc-members:
   :show-inheritance:
   :inherited-members:

   .. rubric:: Methods

   .. autosummary::

      ~ChangesInChanges.fit
      ~ChangesInChanges.get_params
      ~ChangesInChanges.set_params

ChangesInChangesResults
-----------------------

Results container shared by both methods (the ``method`` field records which
produced it).

.. versionchanged:: 4.0
   The ``estimator`` field (now ``method``) and the ``QDiDResults`` alias were
   removed.

.. autoclass:: diff_diff.changes_in_changes_results.ChangesInChangesResults
   :no-index:
   :members:
   :undoc-members:
   :show-inheritance:

   .. rubric:: Methods

   .. autosummary::

      ~ChangesInChangesResults.summary
      ~ChangesInChangesResults.print_summary
      ~ChangesInChangesResults.to_dataframe
      ~ChangesInChangesResults.to_dict
      ~ChangesInChangesResults.uniform_bands

**Standard errors at rounding level.** A positive standard error of at most ``1e-12`` of the
outcome's largest magnitude cannot be told apart from floating-point rounding, as
on simulated data without noise. It is reported as NaN with its t-statistic,
p-value and confidence interval, and one ``RuntimeWarning`` names the affected
estimates. The point estimates are kept. This applies to
the ATT and to every quantile effect; a withheld quantile is left out of the
maximum behind the critical value of ``uniform_bands()``. If the interquartile range
of its draws is 0, the other quantiles are still scaled by their standard deviations.

**Uniform bands.** ``uniform_bands()`` multiplies ``sup_t_crit`` by the scale that critical
value was computed with: the interquartile range of a quantile's bootstrap draws over
that of a standard normal or, when that range is 0 at any quantile, the standard
errors. This is in general not the reported ``se``, so take the band from this method
instead of building it from ``sup_t_crit * se``.

Example Usage
-------------

Estimate quantile treatment effects in a 2x2 design::

    import numpy as np
    import pandas as pd
    from diff_diff import ChangesInChanges

    rng = np.random.default_rng(0)
    n = 400
    treated = np.repeat([1, 0], n // 2)
    u = rng.normal(0, 1, n)
    y_pre = u + rng.normal(0, 0.3, n)
    y_post = u + 0.5 + rng.normal(0, 0.3, n) + treated * (0.8 + 0.4 * (u > 0))
    data = pd.DataFrame({
        "unit": np.tile(np.arange(n), 2),
        "post": np.repeat([0, 1], n),
        "treated": np.tile(treated, 2),
        "y": np.concatenate([y_pre, y_post]),
    })

    cic = ChangesInChanges(n_bootstrap=200, seed=42)
    results = cic.fit(data, outcome="y", treatment="treated", time="post")
    results.print_summary()

    # Quantile effects table and simultaneous bands
    qte = results.to_dataframe("quantiles")
    bands = results.uniform_bands()

Panel mode (same units in both periods) changes only the bootstrap::

    import numpy as np
    import pandas as pd
    from diff_diff import ChangesInChanges

    rng = np.random.default_rng(0)
    n = 400
    treated = np.repeat([1, 0], n // 2)
    u = rng.normal(0, 1, n)
    data = pd.DataFrame({
        "unit": np.tile(np.arange(n), 2),
        "post": np.repeat([0, 1], n),
        "treated": np.tile(treated, 2),
        "y": np.concatenate(
            [u + rng.normal(0, 0.3, n), u + 0.5 + rng.normal(0, 0.3, n) + treated]
        ),
    })

    cic_panel = ChangesInChanges(n_bootstrap=200, seed=42, panel=True)
    results_panel = cic_panel.fit(
        data, outcome="y", treatment="treated", time="post", unit="unit"
    )

QDiD as a comparison estimator (selected with ``method=`` on the merged
class)::

    from diff_diff import ChangesInChanges

    qdid = ChangesInChanges(method="qdid", n_bootstrap=200, seed=42)
    results_qdid = qdid.fit(data, outcome="y", treatment="treated", time="post")

Covariates (conditional CiC via per-cell quantile regression, matching qte's
``xformla``; a small ``n_bootstrap`` keeps the example fast - every replicate
refits the quantile regressions)::

    import numpy as np
    import pandas as pd
    from diff_diff import ChangesInChanges

    rng = np.random.default_rng(1)
    n = 120
    treated = np.repeat([1, 0], n // 2)
    x1 = rng.uniform(0, 2, n) + 0.3 * treated
    y_pre = 0.5 + 0.8 * x1 + rng.normal(0, 0.4, n)
    y_post = 0.8 + 1.1 * x1 + rng.normal(0, 0.4, n) + treated * 0.7
    data = pd.DataFrame({
        "post": np.repeat([0, 1], n),
        "treated": np.tile(treated, 2),
        "x1": np.tile(x1, 2),
        "y": np.concatenate([y_pre, y_post]),
    })

    cic_cov = ChangesInChanges(n_bootstrap=10, seed=42)
    results_cov = cic_cov.fit(
        data, outcome="y", treatment="treated", time="post", covariates=["x1"]
    )
    # Equivalent formula route: "y ~ treated * post + x1"
    print(results_cov.covariates)  # ['x1']

Comparison with related estimators
----------------------------------

.. list-table::
   :header-rows: 1

   * - Estimator
     - Design
     - Output
     - Key assumption
   * - ``DifferenceInDifferences``
     - 2x2
     - Mean ATT
     - Parallel trends (additive, scale-dependent)
   * - ``ChangesInChanges``
     - 2x2
     - ATT + quantile effects
     - ``h(u, t)`` monotone in scalar unobservable; ``U`` time-invariant within groups
   * - ``QDiD`` (``ChangesInChanges(method="qdid")``)
     - 2x2
     - ATT + quantile effects
     - Additive quantile model (scale-dependent, testable restrictions)
   * - ``CallawaySantAnna``
     - Staggered
     - Mean ATT(g, t)
     - Parallel trends conditional on covariates
