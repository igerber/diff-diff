Triply Robust Panel (TROP)
==========================

Triply Robust Panel estimator for panel data with factor confounding.

This module implements the methodology from Athey, Imbens, Qu & Viviano (2025),
which combines three robustness components:

1. **Nuclear norm regularized factor model**: Estimates interactive fixed effects
   via matrix completion with nuclear norm penalty ||L||_*

2. **Exponential distance-based unit weights**: ω_j = exp(-λ_unit × d(j,i))
   where d(j,i) is the pairwise RMSE between units over pre-treatment periods

3. **Exponential time decay weights**: θ_s = exp(-λ_time × :math:`|t-s|`)
   weighting periods by proximity to the specific treatment period t

**When to use TROP:**

- Suspected **factor structure** in the data (e.g., economic cycles, regional shocks)
- **Unobserved time-varying confounders** that affect units differently over time
- Standard parallel trends may be violated due to latent common factors
- Reasonably long pre-treatment period to estimate factors

**Reference:** Athey, S., Imbens, G. W., Qu, Z., & Viviano, D. (2025). Triply Robust
Panel Estimators. *Working Paper*. `arXiv:2508.21536 <https://arxiv.org/abs/2508.21536>`_

TROP
----

Main estimator class for Triply Robust Panel estimation.

.. autoclass:: diff_diff.TROP
   :no-index:
   :members:
   :undoc-members:
   :show-inheritance:
   :inherited-members:

   .. rubric:: Methods

   .. autosummary::

      ~TROP.fit
      ~TROP.get_params
      ~TROP.set_params

TROPResults
-----------

Results container for TROP estimation.

.. autoclass:: diff_diff.TROPResults
   :no-index:
   :members:
   :undoc-members:
   :show-inheritance:

   .. rubric:: Methods

   .. autosummary::

      ~TROPResults.summary
      ~TROPResults.print_summary
      ~TROPResults.to_dict
      ~TROPResults.to_dataframe
      ~TROPResults.get_treatment_effects_df
      ~TROPResults.get_unit_effects_df
      ~TROPResults.get_time_effects_df

Tuning Parameters
-----------------

TROP uses leave-one-out cross-validation (LOOCV) to select three tuning parameters:

.. list-table::
   :header-rows: 1
   :widths: 15 35 50

   * - Parameter
     - Description
     - Effect
   * - ``λ_time``
     - Time weight decay
     - Higher values weight periods closer to treatment more heavily
   * - ``λ_unit``
     - Unit distance decay
     - Higher values weight similar control units more heavily
   * - ``λ_nn``
     - Nuclear norm penalty
     - Higher values encourage lower-rank factor structure

Estimation Methods
------------------

TROP supports two estimation methods via the ``method`` parameter:

**Local Method** (``method='local'``, default)

The default method follows Algorithm 2 from the paper:

1. **Grid search with LOOCV**: For each (λ_time, λ_unit, λ_nn) combination,
   compute cross-validation score by treating control observations as pseudo-treated

2. **Per-observation estimation**: For each treated observation (i, t):

   a. Compute observation-specific weights θ^{i,t} and ω^{i,t}
   b. Fit weighted model: Y = α + β + L + ε with nuclear norm penalty on L
   c. Compute τ̂_{it} = Y_{it} - α̂_i - β̂_t - L̂_{it}

3. **Average**: ATT = mean(τ̂_{it}) over all treated observations

This provides the **triple robustness** property (Theorem 5.1):
the estimator is consistent if any one of the three components
(unit weights, time weights, factor model) is correctly specified.

**Global Method** (``method='global'``)

A computationally efficient adaptation using the ``(1-W)`` masking principle
from Eq. 2. Fits a single global model rather than per-treated-cell models.
For the paper's full per-treated-cell estimator (Algorithm 2), use
``method='local'``.

1. **Compute weights**: Distance-based unit and time weights computed once
   (distance to center of treated block, RMSE to average treated trajectory),
   with ``(1-W)`` masking to zero out treated observations.

2. **Fit control model**: Solve weighted least squares on control data only

   .. math::

      \min_{\mu, \alpha, \beta, L} \sum_{i,t} (1 - W_{it}) \delta_{it} (Y_{it} - \mu - \alpha_i - \beta_t - L_{it})^2 + \lambda_{nn} \|L\|_*

3. **Post-hoc treatment effects**: For each treated observation:

   .. math::

      \hat{\tau}_{it} = Y_{it} - \hat{\mu} - \hat{\alpha}_i - \hat{\beta}_t - \hat{L}_{it}, \quad \text{ATT} = \text{mean}(\hat{\tau}_{it})

The global method is **faster** (single optimization vs N_treated optimizations).
Treatment effects are **heterogeneous** per-observation residuals; ATT is their mean.

.. list-table::
   :header-rows: 1
   :widths: 20 40 40

   * - Feature
     - Local (default)
     - Global
   * - Treatment effect
     - Per-observation τ_{it} (per-obs models)
     - Per-observation τ_{it} (single model)
   * - Fitting
     - N_treated models with tailored weights
     - One model with global weights
   * - Speed
     - Slower (N_treated fits)
     - Faster (single fit)
   * - Weights
     - Observation-specific
     - Global (center of treated block)

Use ``method='local'`` for observation-specific weight optimization.
Use ``method='global'`` for faster estimation with global weights.

**Standard errors at rounding level.** A positive standard error of at most ``1e-12`` of the
outcome's largest magnitude cannot be told apart from floating-point rounding, as
on simulated data without noise. It is reported as NaN with its t-statistic,
p-value and confidence interval, and one ``RuntimeWarning`` names the affected
estimates. The point estimates are kept. The rule does not reliably catch
``method="local"``: on data without noise the solver's own error can be larger than
the limit, for example at the default ``tol=1e-6``. Inference is then finite and
meaningless, without a warning. A smaller ``tol`` (an absolute number in units of the
outcome) reduces that error, but how small it has to be depends on the data, and no
value is guaranteed to be enough.

Non-absorbing (on/off) treatment
--------------------------------

By default TROP requires an **absorbing-state** treatment indicator (once treated,
always treated) and rejects a non-monotonic indicator with a ``ValueError``. This
guards against the common mistake of encoding absorbing treatment as an event-style
spike (a single ``D=1`` period), which would silently bias the ATT.

The paper, however, supports **general assignment patterns** including treatment that
switches on and off (§2.1: "units moving into and out of treatment"; Eq. 12 /
Algorithm 2). Enable this with the opt-in ``non_absorbing=True`` (``method='local'``
only)::

    from diff_diff import TROP

    trop = TROP(method='local', non_absorbing=True)
    results = trop.fit(data, outcome='y', treatment='treated',
                       unit='unit_id', time='period')

Caveats (a ``UserWarning`` is emitted on fit):

- Validity relies on the paper's **no-spillover / no-dynamic-effects (no carryover)**
  assumption.
- The point estimator (Eq. 12) is general, but the formal **triple-robustness
  guarantee (Theorem 5.1) is proven only under block assignment**; the bootstrap is
  offered generally but its validity requires a growing number of treated units, so
  interpret standard errors with care.
- ``non_absorbing=True`` is supported for ``method='local'`` only;
  ``TROP(method='global', non_absorbing=True)`` raises a ``ValueError``.

Example Usage
-------------

Basic usage::

    from diff_diff import TROP

    trop = TROP(
        lambda_time_grid=[0.0, 0.5, 1.0, 2.0],
        lambda_unit_grid=[0.0, 0.5, 1.0, 2.0],
        lambda_nn_grid=[0.0, 0.1, 1.0],
        n_bootstrap=200,
        seed=42
    )

    # Note: TROP infers treatment periods from the treatment indicator column.
    # By default the treatment column must be an absorbing state (D=1 for all
    # periods during and after treatment starts); a non-monotonic indicator
    # raises ValueError. For treatment that genuinely switches on and off,
    # pass non_absorbing=True (method='local' only) -- see "Non-absorbing
    # (on/off) treatment" below.
    results = trop.fit(
        data,
        outcome='y',
        treatment='treated',
        unit='unit_id',
        time='period'
    )
    results.print_summary()

Quick one-call estimation::

    from diff_diff import TROP

    results = TROP(n_bootstrap=200).fit(
        data,
        'y',
        'treated',
        'unit_id',
        'period',
    )

Using the global method for faster estimation::

    from diff_diff import TROP

    # Global method: computationally efficient adaptation using (1-W) masking
    trop_global = TROP(
        method='global',
        lambda_time_grid=[0.0, 0.5, 1.0, 2.0],
        lambda_unit_grid=[0.0, 0.5, 1.0, 2.0],
        lambda_nn_grid=[0.0, 0.1, 1.0],
        n_bootstrap=200,
        seed=42
    )
    results_global = trop_global.fit(data, outcome='y', treatment='treated',
                                      unit='unit_id', time='period')

    # Compare methods
    trop_local = TROP(method='local', ...)  # Default (per-observation)
    results_local = trop_local.fit(data, ...)
    print(f"Local ATT: {results_local.att:.3f}")
    print(f"Global ATT: {results_global.att:.3f}")

Examining factor structure::

    # Get the estimated factor matrix
    L = results.factor_matrix
    print(f"Effective rank: {results.effective_rank:.2f}")

    # Individual treatment effects
    effects_df = results.get_treatment_effects_df()
    print(effects_df)

Comparison with Synthetic DiD
-----------------------------

TROP extends Synthetic DiD by adding factor model adjustment:

.. list-table::
   :header-rows: 1
   :widths: 20 40 40

   * - Feature
     - Synthetic DiD
     - TROP
   * - Unit weights
     - Constrained to sum to 1
     - Exponential distance-based
   * - Time weights
     - Constrained to sum to 1
     - Exponential time decay
   * - Factor adjustment
     - None
     - Nuclear norm regularized L
   * - Robustness
     - Doubly robust
     - Triply robust

Use **SDID** when parallel trends is plausible. Use **TROP** when you suspect
factor confounding (regional shocks, economic cycles, latent factors).
