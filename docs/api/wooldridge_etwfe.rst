Wooldridge Extended Two-Way Fixed Effects (ETWFE)
===================================================

Extended Two-Way Fixed Effects estimator from Wooldridge (2025, 2023),
based on the Stata ``jwdid`` package specification (Friosavila 2021),
with documented SE/aggregation deviations noted in the Methodology Registry.

This module implements ETWFE via a single saturated regression that:

1. **Estimates ATT(g,t)** for each cohort×time treatment cell simultaneously
2. **Supports linear (OLS), Poisson QMLE, and logit** link functions
3. **Uses ASF-based ATT** for nonlinear models: E[f(η₁)] − E[f(η₀)]
4. **Computes delta-method SEs** for all aggregations (event_study, group, calendar, simple)
5. **Supports paper W2025 cohort-share aggregation** via ``aggregate(weights="cohort_share")`` (Eqs. 7.4 + 7.6; the default ``weights="cell"`` uses cell counts, matching Stata ``jwdid_estat``, or survey-weight totals with ``survey_design=``)
6. **Supports paper W2025 Section 8 heterogeneous cohort trends** via ``cohort_trends=True`` (OLS path only; auto-routes to full-dummy mode; requires ``control_group="not_yet_treated"`` — the default — and ``survey_design=None``; the ``never_treated`` and survey paths are fail-closed with ``NotImplementedError`` because the placebo-cell basis remaining collinear with the trend columns through the unit fixed effects / unvalidated survey-TSL composition would make the trend specification unidentified or unverified — see Methodology Registry for the full contract)
7. **Follows the Stata jwdid specification** for OLS defaults and nonlinear paths (see Methodology Registry for documented SE/aggregation deviations)

**Standard errors at rounding level.** An analytical standard error that is
positive but at most ``1e-12`` of the outcome's largest magnitude (an outcome the
model explains exactly, or a variance that is zero by construction) is reported as
NaN with its t-statistic, p-value and confidence interval, and a ``RuntimeWarning``
names the affected estimates. The ATTs are kept. An estimate that has no p-value for
another reason, such as a survey design without degrees of freedom, keeps its standard
error.

**Cohort shares.** The overall ATT and the rows of ``aggregate()`` weigh the cells by
their sizes, which are estimates. Their standard errors include the sampling error of
these sizes (Wooldridge 2025, Section 7). ``cohort_shares="fixed"`` takes the sizes as
known, as R's ``etwfe`` does. When effects differ between cohorts, the two give
different standard errors, and those with ``"fixed"`` are usually too small for the
population effect. The ATTs and the standard errors of the cells are the same.

Versions up to 4.5.0 took the sizes as known, and ``aggregate(weights="cohort_share")``
had no p-values or intervals.

**One cluster or unit on a side.** When the treated or the comparison side of an
estimate is a single cluster or unit, the data do not show how that side varies, and
a standard error would be several times too small. The estimate is kept; its standard
error, t-statistic, p-value and confidence interval are NaN, with a ``UserWarning``,
for every variance option and the bootstrap. Each ATT(g,t), cohort, period, event time
and the overall ATT is judged on its own: the cells of a cohort with one unit are
withheld, the overall ATT is not when other cohorts have several. Under a survey design only the PSUs that the variance uses count.
Those that ``lonely_psu="remove"`` leaves out (alone in their stratum) do not, and neither do
certainty or full-census PSUs, except that a side in such PSUs only is exempt. Two or three clusters on a side are not withheld, and their
standard errors are still too small. With ``cohort_trends=True`` the check does not
look at the trends: when almost all comparison units enter just before treatment, one
that is seen earlier can carry a cohort's trend alone, and the standard error is then too
small without a warning. For one treated unit see
:class:`~diff_diff.SyntheticControl`, :class:`~diff_diff.SyntheticDiD` (placebo
variance) or :class:`~diff_diff.LWDiD` with ``vcov_type="classical"``.

**Standard errors with covariates.** With ``exovar=``, ``xtvar=`` or ``xgvar=`` each
ATT(g,t) is an average over the covariate values of its cell. The standard errors
account for the covariates within each cell being a sample, for every cell and aggregate
and for all three methods. R's ``etwfe`` 0.6.2 takes the covariates as given, and its standard
errors are usually smaller. Five limits:

- Aggregates take the realized cell weights (the sizes of the cells) as given. If the
  effects differ between cohorts and the sizes of the cohorts are themselves random,
  their standard errors are too small for the average effect in the population.
- OLS with ``demean_covariates=False`` evaluates each effect at covariate values of 0. It
  averages over no covariates, so its standard errors have no such part.
- ``vcov_type="classical"`` takes the covariates as fixed and leaves this part out.
- ``vcov_type="hc2"``, ``cluster=False``, ``vcov_type="conley"`` and survey designs without
  a ``psu`` ignore some of the dependence between rows. Their standard errors for averages
  over several cells can still be too small. Clustering by unit (the default) avoids this.
- The average effect of a cell can be identified while its variation with the covariates
  is not, typically with many categories and few units. OLS fits then keep the ATT, its
  inference is NaN, and a ``UserWarning`` names the cells. This does not concern
  ``vcov_type="classical"`` and ``demean_covariates=False``, which do not need that variation. Logit and Poisson fits refuse such cells with a
  ``ValueError``.

**When to use WooldridgeDiD:**

- Staggered adoption design with heterogeneous treatment timing
- Nonlinear outcomes (binary, count, non-negative continuous)
- You want a single-regression approach matching Stata's ``jwdid``
- You need event-study, group, calendar, or simple ATT aggregations
- You need paper W2025 cohort-share aggregation weights as an alternative
  to the default ``weights="cell"``
- You need heterogeneous cohort-specific linear trends when parallel
  trends is violated (paper W2025 Section 8)

**References:**

- Wooldridge, J. M. (2025). Two-way fixed effects, the two-way Mundlak
  regression, and difference-in-differences estimators. *Empirical
  Economics*, 69(5), 2545-2587. DOI 10.1007/s00181-025-02807-z.
- Wooldridge, J. M. (2023). Simple approaches to nonlinear
  difference-in-differences with panel data. *The Econometrics Journal*,
  26(3), C31-C66.
- Friosavila, F. (2021). ``jwdid``: Stata module for ETWFE. SSC s459114.

.. module:: diff_diff.wooldridge

WooldridgeDiD
--------------

Main estimator class for Wooldridge ETWFE.

``unsupported_period_action="drop"`` (default) removes periods lacking the
required comparison support and warns. Use
``WooldridgeDiD(unsupported_period_action="error")`` to raise ``ValueError``
before those periods are removed; the error names the periods and affected
observation count. This applies to all three methods, independently of
``rank_deficient_action``. It does not control unidentified-cohort exclusion
or relax other identification checks.

Support requires a positive-weight never-treated observation for OLS with
``control_group="never_treated"``. All other paths also admit observations
before their cohort's ``g - anticipation`` threshold. Unsupported periods
can therefore occur even when never-treated units exist elsewhere in the panel.
Existing pre-filter configuration, cohort, and survey-design checks retain
precedence. Later checks, including covariate columns, nonlinear outcomes, and
non-Conley explicit cluster columns, are not preflighted: an unsupported-period
refusal can precede those input errors. With ``survey_design``, ``"error"``
raises ``ValueError`` for unsupported periods, while ``"drop"`` retains the
existing ``NotImplementedError`` because survey domain estimation is unsupported.

.. autoclass:: diff_diff.WooldridgeDiD
   :no-index:
   :members:
   :undoc-members:
   :show-inheritance:
   :inherited-members:

   .. rubric:: Methods

   .. autosummary::

      ~WooldridgeDiD.fit
      ~WooldridgeDiD.get_params
      ~WooldridgeDiD.set_params

WooldridgeDiDResults
---------------------

Results container returned by ``WooldridgeDiD.fit()``.

``unsupported_period_action`` records the fit-time policy and is included in
``to_dict()`` and ``summary()``. It remains unchanged by post-fit aggregation
or subsequent estimator reconfiguration.

``cohort_trend_coefs`` (populated under ``cohort_trends=True``, OLS path
only): ``Dict[g → δ_g]`` keyed by treated cohort. The reported slopes
are **relative to the baseline trend** absorbed by the design — the
never-treated cohort's trend (when a never-treated cohort exists) OR
the last cohort's trend (when no never-treated cohort exists, per
paper W2025 Section 5.4's all-eventually-treated drop rule). On
all-treated panels the last cohort is intentionally absent from the
dict; its slope is the baseline (zero in deviation form). A slope is
NaN, with a warning that names the cohort, when the data cannot tell it
apart from the effect of a covariate that has a time trend of its own,
such as age. The ATTs are not affected.

.. note::

   With the default ``unsupported_period_action="drop"``, all-eventually-treated
   panels **estimate**. The paper's Section 5.4
   rule is applied to the cohort × time cells as well as the trend
   columns: periods where no unit is untreated carry no identified
   ATT(g, t), so they are removed from the estimation sample before the
   solve and the last cohort becomes the reference. The reduction is
   always reported — the number of observations and periods dropped, the
   reason, and any cohort left without cells. Stata's ``jwdid`` performs
   the same reduction silently, reporting only a smaller ``N``.

See "Heterogeneous cohort trends" in the *WooldridgeDiD (ETWFE)* section of
the :doc:`Methodology Registry </methodology/REGISTRY>` for the full normalization contract.

.. autoclass:: diff_diff.wooldridge_results.WooldridgeDiDResults
   :no-index:
   :members:
   :undoc-members:
   :show-inheritance:

   .. rubric:: Methods

   .. autosummary::

      ~WooldridgeDiDResults.aggregate
      ~WooldridgeDiDResults.summary

Example Usage
-------------

Basic OLS (follows Stata ``jwdid y, ivar(unit) tvar(time) gvar(cohort)``)::

    import pandas as pd
    from diff_diff import WooldridgeDiD

    df = pd.read_stata("mpdta.dta")
    df['first_treat'] = df['first_treat'].astype(int)

    m = WooldridgeDiD()
    r = m.fit(df, outcome='lemp', unit='countyreal', time='year', first_treat='first_treat')

    r.aggregate('event_study').aggregate('group').aggregate('simple')
    print(r.to_dataframe(level='event_study'))
    print(r.to_dataframe(level='group'))
    print(r.summary())

``to_dataframe(level='event_study')`` is the library-wide unified
event-study table (``event_time, att, se, t_stat, p_value, conf_int_lower,
conf_int_upper, cband_lower, cband_upper, n, df, is_reference, estimand``)
followed by the ``cohort_trends`` and ``aggregation_weights`` configuration
columns; it requires a prior ``aggregate('event_study')`` and raises otherwise.

.. note::

   When ``method="ols"`` is applied to a binary (``{0, 1}``) or non-negative
   integer-count outcome, ``fit()`` emits a ``UserWarning`` noting that a
   matching nonlinear model (``method="logit"`` / ``method="poisson"``) is often
   the *more appropriate* specification for such outcomes — it imposes parallel
   trends on the link/index scale rather than in levels (Wooldridge 2023 notes
   level-PT can be unrealistic for limited outcomes). In that paper's
   simulations where the nonlinear mean holds, the linear model is less precise
   in every design and strongly biased in some of them; in the others it is
   essentially unbiased. It rests on a *different identifying assumption*
   than linear OLS, so treat it as a recommended comparison, not an automatic
   switch. OLS remains a valid QMLE for *any* response (Wooldridge 2023);
   suppress the hint via ``warnings.filterwarnings``. The check is heuristic:
   bounded discrete (binomial-style) outcomes with a known upper bound are not
   separately detected from unbounded counts.

View cohort×time cell estimates (post-treatment)::

    for (g, t), v in sorted(r.group_time_effects.items()):
        if t >= g:
            print(f"g={g} t={t}  ATT={v['att']:.4f}  SE={v['se']:.4f}")

Poisson QMLE for non-negative outcomes
(follows Stata ``jwdid emp, method(poisson)``)::

    import numpy as np
    df['emp'] = np.exp(df['lemp'])

    m_pois = WooldridgeDiD(method='poisson')
    r_pois = m_pois.fit(df, outcome='emp', unit='countyreal',
                        time='year', first_treat='first_treat')
    r_pois.aggregate('event_study').aggregate('group').aggregate('simple')
    print(r_pois.summary())

The Poisson fit raises ``ValueError`` when it does not converge. Groups of observations
with only zero counts can leave some coefficients without a finite estimate. The fit
raises when a cohort-time cell's counterfactual depends on those coefficients, for
example when the never-treated units are the only comparison and have only zero counts. It gives a warning when the
ATTs are identified all the same: a treated cell with no events, or comparison units
with events before treatment and none after, whose counterfactual mean is zero. Close
cases are decided in exact arithmetic, so a covariate value on the edge of the range that
the zero counts cover counts as inside. The fit also raises when rounding could decide which
coefficients the data determine, which can happen when a covariate varies thousands of times
less in the cells that determine its slope than in the cells with only zero counts. Such a
refusal does not mean that the ATT is unidentified. There is one exception to raising: a
value that cannot be told apart from the edge is taken to lie on it when the
estimated rounding error is at most ``1e-10`` (covariates on a common scale). For such a near
tie the reported ATT can be wrong, because the counterfactual mean on either side of the edge
can be finite, zero or unbounded.

Logit for binary outcomes
(follows Stata ``jwdid y, method(logit)``)::

    m_logit = WooldridgeDiD(method='logit')
    r_logit = m_logit.fit(df, outcome='hi_emp', unit='countyreal',
                          time='year', first_treat='first_treat')
    r_logit.aggregate('group').aggregate('simple')
    print(r_logit.to_dataframe(level='group'))

The logit fit makes the same check for groups whose outcomes are all 0 or all 1, and for
groups that a covariate splits into zeros and ones without error. If never-treated units are the only
comparison and have no events, for example, it raises ``ValueError`` and names the cells whose
counterfactual is not identified. With two groups, two periods and no covariates, take comparison
units that have both outcomes before treatment and no events after it. If the treated units have
both outcomes before treatment too, the counterfactual probability is exactly zero, and the fit
reports the ATT with a warning. If all treated units have the event before treatment, the two
groups pull the counterfactual in opposite directions: it is not identified, and the fit raises.
With more periods, other cells can also pull it in opposite directions, so the check looks at the
whole design.

Aggregation Methods
-------------------

Call ``.aggregate(type, weights=...)``, then export with
``.to_dataframe(level=...)`` (``summary()`` prints the headline simple
aggregation; the ``event_study`` level is the library-wide
``EVENT_STUDY_SCHEMA`` plus ``cohort_trends`` / ``aggregation_weights``, and
raises if ``aggregate('event_study')`` has not been called):

.. list-table::
   :header-rows: 1
   :widths: 15 30 25

   * - Type
     - Description
     - Stata equivalent
   * - ``'event_study'``
     - ATT by relative time k = t − g
     - ``estat event``
   * - ``'group'``
     - ATT averaged across post-treatment periods per cohort
     - ``estat group``
   * - ``'calendar'``
     - ATT averaged across cohorts per calendar period
     - ``estat calendar``
   * - ``'simple'``
     - Overall weighted average ATT
     - ``estat simple``

**Weighting schemes** (``weights="cell"`` default, ``weights="cohort_share"``
opt-in):

- ``weights="cell"`` (default) — cell-count ``n_{g,t}`` weighting; matches
  Stata ``jwdid_estat`` on unweighted fits. With ``survey_design=``, each cell
  counts with the total survey weight of its observations instead. Supported
  for all four aggregation types.
- ``weights="cohort_share"`` — paper W2025 Eq. 7.4 (simple) and Eq. 7.6
  (event, restricted to ``k >= 0``) cohort-share weighting. Supported
  only for ``type="simple"`` and ``type="event_study"``; raises on
  ``type ∈ {"group","calendar"}`` (no paper closed-form). Raises on
  ``survey_design is not None`` (design-consistent cohort totals are
  not implemented).

Comparison with Other Staggered Estimators
------------------------------------------

.. list-table::
   :header-rows: 1
   :widths: 20 27 27 26

   * - Feature
     - WooldridgeDiD (ETWFE)
     - CallawaySantAnna
     - ImputationDiD
   * - Approach
     - Single saturated regression
     - Separate 2×2 DiD per cell
     - Impute Y(0) via FE model
   * - Nonlinear outcomes
     - Yes (Poisson, Logit)
     - No
     - No
   * - Covariates
     - Via regression (linear index)
     - OR, IPW, DR
     - Supported
   * - SE for aggregations
     - Delta method
     - Multiplier bootstrap
     - Multiplier bootstrap
   * - Stata equivalent
     - ``jwdid``
     - ``csdid``
     - ``did_imputation``
