Staggered Adoption
==================

Estimators for staggered DiD designs where treatment is adopted at different times.

This module provides three estimators for staggered adoption settings:

1. **Callaway-Sant'Anna (2021)**: Aggregates group-time 2x2 DiD comparisons
2. **Sun-Abraham (2021)**: Interaction-weighted regression approach
3. **Ortiz-Villavicencio & Sant'Anna (2025)**: Staggered triple-difference (DDD) with group-time ATT

Running CS and SA together provides a useful robustness check - when they agree, results are more credible.

.. module:: diff_diff.staggered

CallawaySantAnna
----------------

Callaway & Sant'Anna (2021) estimator for heterogeneous treatment timing.

**Covariates and bad controls.** On the panel lane a covariate is read at
each cell's base period (the observed period preceding the cohort's first
treatment for post-treatment cells), never at :math:`t`. A time-varying
covariate that treatment can affect (a "bad control", Caetano, Callaway,
Payne & Sant'Anna 2026) conditioned this way therefore computes the
paper's Proposition 3 estimand - parallel trends given the PRE-treatment
bad control (Approach 1) - not the biased "include the bad control"
contrast; passing the pre-treatment value is the user's responsibility.
On the repeated-cross-section lane covariates are read on the
observation's own row, so a time-varying bad control there IS
:math:`X_t` and Approach 1 does not apply. For the paper's
covariate-unconfoundedness approach with extra covariates :math:`W`, use
:class:`~diff_diff.DMLDiD` with ``fit(..., bad_control=,
bad_control_covariates=)``.

**Covariates that comparison units do not cover.** A cell has no estimate when
some treated unit has covariate values, or a combination of them, that no
comparison unit helps to predict, for example a region without comparison
units. The number would depend on which region is the omitted one. Such a cell
is ``NaN`` with ``skip_reason="uncovered_covariates"``, a warning names the cells
and covariates, and the overall ATT and all other averages use the remaining
cells. This holds for ``reg``, ``dr`` and ``ipw``;
``rank_deficient_action="error"`` raises instead; a delete-one refit of the
jackknife leaves out the cell. (Repeated cross-sections:
``reg`` and ``dr`` first skip a cell in which a group has fewer rows than
regression parameters, as ``"non_finite_regression"``.) To get an estimate,
merge categories or leave out the covariate.

**Poor overlap.** ``ipw`` and ``dr`` need comparison units that resemble the
treated units. One warning names the cells in which at least half of the treated
units have a covariate value below the smallest or above the largest value among
the comparison units used (with repeated cross-sections within each of the two
periods; with a survey design by weight). The estimate is still reported, but it
extrapolates and may be wrong. Restricting the sample to values that both groups
have gives the effect for those units only. Leaving out the covariate ends the
warning, but not the problem if untreated trends depend on it. A smaller share, or a gap inside the range, gives no warning,
so compare the covariates of the two groups yourself as well.

**Missing covariates.** A cell uses the units that have a value in every
covariate at its base period. A unit without one is left out of that cell, and
out of the whole sample if none of its rows is complete; the other units keep
the covariate adjustment. A value missing in a period that is no base period
changes nothing. With ``panel=False``, and with ``allow_unbalanced_panel=True``
(without a survey design), incomplete rows are left out instead, as in R ``did``.
By default R leaves out a unit with any incomplete row from every cell. With a
survey design the units left out stay in the design with zero weight. One
warning counts them and names the cells in which no treated or no comparison
unit is left; these are ``NaN``. The estimates are then for the treated units
that remain, and the assumptions have to hold among the remaining units:
parallel trends given the covariates, which can fail if units lack a covariate
for reasons related to their outcome trends; overlap; and with repeated
cross-sections a stable mix of cohorts and covariates over time, which can fail
if the share of missing values changes over time in some groups more than in
others.
A covariate measured only once, for example at
baseline, has to be filled into every period of its unit.

**Missing outcomes.** A missing outcome is read as unobserved (input
contract IC-03). Without a survey design, a unit with no observed outcome in
any period (with ``panel=False``, a row whose outcome is missing) leaves the
sample, so the fit equals the fit without those rows when every period keeps
an observed outcome. A period with no observed outcome stays on the time axis
(the fit without those rows would drop it) and the cells that need it are not
estimated; under ``base_period="universal"`` a cohort none of whose units has
an observed outcome at its base period (missing outcomes or absent rows) raises
``ValueError`` (with a survey design only outcomes with a positive weight count;
a jackknife delete-one refit leaves such a cohort out instead). When the
cohort's own units are observed at its base but none of its cells can be
estimated (for example, no comparison unit is observed there), its reference
cell is left out with a warning; a fit with no estimable cell at all still
raises. ``allow_unbalanced_panel=True`` on unbalanced data instead drops
every missing-outcome row, as R ``did`` does. With ``vcov_type="jackknife"``
the standard errors can differ from the fit without those rows when a single
cluster holds every observed outcome of some period (see *Few clusters*).
``n_obs`` counts rows with an observed outcome. With a survey design, units
(rows) with no observed outcome stay in the design with zero weight, outside
the estimation domain: estimates, cohort masses and counts follow the
observed units, while their strata and PSUs stay in the variance.

**Standard errors at rounding level.** When the model explains the outcome
exactly (for example simulated data without noise), a standard error can be pure
floating-point rounding. A positive standard error of at most ``1e-12`` of the
outcome's largest magnitude is therefore reported as NaN, with its t-statistic,
p-value and confidence interval, and one ``RuntimeWarning`` names the affected
estimates. The point estimates are kept. (When inference is
already NaN because the survey degrees of freedom are undefined, the standard
error is left as computed, without this warning.) This applies to ``fit()`` and to
``aggregate()``; a withheld event time also leaves ``vcov`` and the simultaneous
band.

**Few clusters.** With few clusters, and above all few treated clusters, the
default influence-function standard errors and the multiplier bootstrap
reject a true null too often. ``vcov_type="jackknife"`` selects the cluster
jackknife (CV3) of Karim, Nielsen, MacKinnon & Webb (2026): each cluster (the
``cluster=`` column, or the unit when none is given) is deleted in turn, the
estimator is re-run, and the variance is formed from the delete-one estimates
around the full-sample one, with a ``t(H - 1)`` reference for ``H`` clusters.
It applies to the overall ATT, every ATT(g,t) and the ``event_study`` and
``group`` aggregations. ``results.get_loo_effects_df()`` lists the delete-one
overall ATTs, most influential cluster first. The jackknife reduces
over-rejection but does not remove it when very few treated clusters stand
behind a number: the fit and ``aggregate()`` warn when a reported quantity
rests on fewer than three. It cannot be combined with ``n_bootstrap > 0``,
``survey_design=`` or ``allow_unbalanced_panel=True``, and with
``panel=False`` it needs ``cluster=``. A delete-one refit builds its time
grid from its own rows, so deleting the only cluster with rows at some period
measures the cells whose base period it was against an earlier one; the fit
warns when that happens. Measured rejection rates and the
library's rules for deletions that remove cells are in the Methodology
Registry (CallawaySantAnna, "Cluster jackknife").

When the influence function cannot show how one side of a cell varies, the cell keeps
its estimate and gets NaN analytical and multiplier-bootstrap inference, with a warning.

- A single comparison unit, a comparison group in one cluster, or a comparison covariate
  adjustment that absorbs a cluster's level (for example a covariate constant within
  clusters, with two comparison clusters): every aggregate over the cell has NaN inference
  too. The covariate check covers ``ipw`` as well as ``reg`` and ``dr``, where it is a
  conservative proxy for what the propensity correction absorbs. With ``panel=False`` the
  same holds for a comparison wave with a single observation.
- One treated unit, or treated units in a single cluster: the cell has NaN inference. This
  covers a cohort of one unit or cluster, and a cell that attrition leaves with one. An
  aggregate keeps its standard error if at least one of its cells has two or more treated
  clusters (units without clustering); an average over cells with a single one only is NaN. A
  standard error that is kept misses the variance of the single units or clusters, so it is
  usually too small when few other treated clusters remain; the warning says so. For one
  treated unit use :class:`~diff_diff.SyntheticControl`,
  :class:`~diff_diff.SyntheticDiD` with placebo variance or
  ``LWDiD(vcov_type="classical", n_bootstrap=0)``.

A side whose units all lie in strata of zero design variance (certainty or full census) is
exempt; next to sampled PSUs, such PSUs do not count as clusters. PSUs that
``lonely_psu="remove"`` leaves out of the variance (alone in their stratum) do not count as
clusters here; with ``lonely_psu="adjust"`` they do, even if the stratum has only that PSU in
the population (``fpc=1``), because the variance then uses its score. The cluster jackknife is computed from refits and
follows its own rules. With replicate weights, a panel fit keeps the standard errors of a cell
with one treated unit and of the aggregates over it, with a warning that they miss that unit's
variance; with ``panel=False`` they are NaN, as for a lone comparison side.

.. autoclass:: diff_diff.CallawaySantAnna
   :no-index:
   :members:
   :undoc-members:
   :show-inheritance:
   :inherited-members:

   .. rubric:: Methods

   .. autosummary::

      ~CallawaySantAnna.fit
      ~CallawaySantAnna.get_params
      ~CallawaySantAnna.set_params

CallawaySantAnnaResults
-----------------------

Results container for Callaway-Sant'Anna estimation.

.. autoclass:: diff_diff.CallawaySantAnnaResults
   :no-index:
   :members:
   :undoc-members:
   :show-inheritance:

   .. rubric:: Methods

   .. autosummary::

      ~CallawaySantAnnaResults.aggregate
      ~CallawaySantAnnaResults.get_loo_effects_df
      ~CallawaySantAnnaResults.summary
      ~CallawaySantAnnaResults.to_dataframe

   ``aggregate()`` levels: ``'simple'``, ``'event_study'``, ``'group'``, and
   ``'total'`` - the estimator-owned total incremental outcome
   (``C x overall`` over the finite-masked complete-case support; panel
   non-survey fits only, consumed by :mod:`diff_diff.mmm` with no scale).

GroupTimeEffect
---------------

Typed record for one group-time ATT(g,t) effect. Estimator results do not store
this class: ``group_time_effects`` maps each ``(group, time)`` key to a plain
``dict`` with the keys ``effect``, ``se``, ``t_stat``, ``p_value``, ``conf_int``,
``n_treated``, ``n_control`` and ``skip_reason``, read as ``cell["effect"]``.

.. autoclass:: diff_diff.GroupTimeEffect
   :no-index:
   :members:
   :undoc-members:
   :show-inheritance:

.. module:: diff_diff.sun_abraham

SunAbraham
----------

Sun & Abraham (2021) interaction-weighted estimator for staggered DiD.

This estimator provides event-study coefficients using a saturated regression
with cohort-by-relative-time interactions. It uses interaction-weighting to
aggregate cohort-specific effects into event study estimates.

**Key differences from Callaway-Sant'Anna:**

- Uses regression-based approach rather than 2x2 DiD comparisons
- Weights cohort-specific effects by share of each cohort in treated population
- Can be more efficient when treatment effects are homogeneous
- Running both provides a useful robustness check

**Control group.** By default, the controls are the never-treated units. If every unit is
eventually treated, ``control_group="last_cohort"`` uses the last-treated cohort instead (Sun &
Abraham 2021, Equation 27). Only the periods before that cohort's treatment date, less
``anticipation``, are in the fit, so there are no effects for that cohort and none for later
periods. ``results.control_cohort`` names it. Never-treated units, if there are any, are controls
as well. With a survey design, every unit and every sampling unit must have a row in the periods used
(``NotImplementedError`` otherwise).

**Standard errors.** The weights of the averages are estimated cohort shares. The standard
errors of the event-study rows and the overall ATT include their sampling variance.
``cohort_shares="fixed"`` treats the shares as known, as ``fixest::sunab`` does. When
effects differ between cohorts, those standard errors do not describe the uncertainty about the
population effect. They are usually too small: in simulated balanced panels of 240 independent
units with effects of 1 and 3, the 95% interval covered the overall ATT in 73% of the panels,
against 96% by default. They can also be too large, with clusters or missing periods.

**Reference:** Sun, L., & Abraham, S. (2021). Estimating dynamic treatment effects
in event studies with heterogeneous treatment effects. *Journal of Econometrics*, 225(2), 175-199.

**Unbalanced panels:** every cohort observed at ``e = -1 - anticipation``, with
a never-treated unit observed at that calendar period, is normalized there. A
cohort for which that fails is normalized at its latest usable pre-treatment
period instead, with a warning, and
``results.reference_event_times`` lists the distinct bases (pre-trends power
refuses a fit with more than one). A cohort with no pre-treatment observation has
no identified effect and is excluded with a warning (``NotImplementedError``
under ``survey_design=``). A cohort-by-period coefficient that the observed rows
do not identify - no never-treated observation at that calendar period, or a
cohort whose units are observed at disjoint sets of periods - is reported as NaN
with a warning naming the cells, as is every pooled event-study row that
contains one; ``rank_deficient_action="error"`` raises instead.

With analytical inference (``n_bootstrap=0``), a Taylor-linearized design
with zero survey degrees of freedom triggers a warning. The t-statistics,
p-values and confidence intervals for the overall ATT and event-study
effects are NaN. Estimates and available standard errors are unchanged.

.. autoclass:: diff_diff.SunAbraham
   :no-index:
   :members:
   :undoc-members:
   :show-inheritance:
   :inherited-members:

   .. rubric:: Methods

   .. autosummary::

      ~SunAbraham.fit
      ~SunAbraham.get_params
      ~SunAbraham.set_params
      ~SunAbraham.summary
      ~SunAbraham.print_summary

SunAbrahamResults
-----------------

Results container for Sun-Abraham estimation.

.. autoclass:: diff_diff.SunAbrahamResults
   :no-index:
   :members:
   :undoc-members:
   :show-inheritance:

   .. rubric:: Methods

   .. autosummary::

      ~SunAbrahamResults.summary
      ~SunAbrahamResults.print_summary
      ~SunAbrahamResults.to_dataframe

SABootstrapResults
------------------

Bootstrap inference results for Sun-Abraham estimation.

.. autoclass:: diff_diff.SABootstrapResults
   :no-index:
   :members:
   :undoc-members:
   :show-inheritance:

