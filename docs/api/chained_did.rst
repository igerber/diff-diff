Chained Difference-in-Differences
=================================

``ChainedDiD`` reconstructs group-time treatment effects from overlapping
within-unit outcome changes. It implements a restricted native Python version
of Bellégo, Benatia and Dortet-Bernadet's chained difference-in-differences.

.. warning::

   This is an experimental identity-weighting variant. The paper proposes optimal
   weighting and provides no thin-pair rule or interval-coverage evidence.
   The maintainer accepted a minimum of 20 units per arm and control effective
   sample size 20, with an approximate 0.94 coverage bar for the restricted
   scope. Retained thin pairs can still reduce precision. These decisions and
   bounded simulation/reference checks do not establish validity for an arbitrary
   incomplete panel.

Statistical contract
--------------------

Treatment is binary, absorbing and staggered, with zero anticipation and
never-treated controls. ``first_treat`` contains the positive stored treatment
date, or 0 for never-treated units. Every treatment date needs a preceding
stored date. Covariates, when supplied, must be complete and constant within
units. Treatment dates and covariates are not inferred from missing outcomes.

Every supported ordered pair of stored dates contributes a normalised IPW
comparison. The fixed identity-GMM criterion retains the full comparison
catalogue of replicated pairs, including non-adjacent dates. Identity weighting
ignores pair precision, so adding a sparse comparison can reduce precision.
It does not invert or regularise the
moment covariance and makes no optimal-efficiency claim. PT-post applies from
each cohort's reference date onwards; earlier trend differences remain free.
Reported earlier diagnostics are direct reference comparisons, with their own
support, rather than fitted GMM nuisance parameters. A non-zero earlier
difference does not refute maintained PT-post.

A sufficient baseline observation assumption is that observing both endpoints
is independent of the joint distribution of covariates and actual outcome
changes within each cohort. This includes treated changes. Without covariates,
the relevant mean restriction suffices. The estimator fits no observation model,
so treatment IPW does not correct arbitrary selective attrition. Conditional
parallel trends, no anticipation, treatment overlap and correct pair-specific
propensity models still need scientific justification.

Population and missingness
--------------------------

NaN outcomes and absent rows are unobserved endpoints; infinite outcomes and
duplicate unit-date rows are errors. The stored calendar includes dates with
only missing outcomes. Every distinct supplied unit remains in the registry,
including units with zero or one finite outcome. A unit absent from the input
is outside the declared study population. A dated row with a missing outcome
and complete static metadata can retain an otherwise unobserved unit.

``group_time_effects`` and ``to_dataframe()`` expose unavailable targets and
their support reasons. A required unsupported cell makes its overall/event-time
summary unavailable; the estimator does not silently change its population by
dropping that cell. Per-cell treated/control counts describe registry cohort
sizes; observed-pair counts and propensity diagnostics are in ``diagnostics``.

Pair eligibility and sparse support
-----------------------------------

Each pair needs at least 20 observed units in each arm and a control effective
sample size of at least 20. A failed propensity fit excludes that pair with its
error detail, so other supported paths can still identify effects.
``diagnostics['excluded_links']`` records counts and reasons:
``no_treated_observations``, ``no_control_observations``,
``insufficient_pair_count``, ``insufficient_control_ess`` or
``propensity_fit_failed``. Retained pairs are in ``diagnostics['catalogue']`` and
``diagnostics['links']``. Exclusions can change estimates or disconnect targets;
all units remain in registry masses and cluster counts.

A fit warns once about excluded pairs. The warning counts exclusions by reason
and quotes the most frequent propensity failure, so a covariate that is constant
or collinear in every pair is named directly. If every pair fails, the fit still
returns: each estimated target is unavailable and carries its ``skip_reason``.
Only propensity failures are local to a pair. Outcome moments that overflow are
a data error and raise ``ValueError`` with or without covariates. Warnings of
other categories raised inside the logit, such as a dependency deprecation, are
passed to the caller unchanged and never exclude a pair.

``epv_threshold=10`` enables the shared logit's events-per-variable (EPV) check.
Low EPV does not discard a successful fit. A fit issues one EPV warning that
counts the retained low-EPV pairs and names the weakest; excluded attempts are
not counted. ``epv_diagnostics[(g,t)]``
reports the minimum EPV over pairs that contribute to that cell, using the
shared fields ``epv``, ``n_events``, ``k`` and ``is_low``. Its ``pairs`` list
identifies the underlying fits. Per-pair ``epv`` dictionaries remain in link
and exclusion diagnostics, including failed attempts where available. Reference
cells, unsupported cells and unconditional fits have no contributing logit.

Exclusion addresses the reported coverage failure but does not optimise precision.
The maintainer reports that, at n=4,000, retaining pairs with 20 to 50 treated
units gives ATT(3,3) empirical spread 0.069 to 0.092, compared with about 0.045
when those pairs are dropped. This is reported simulation evidence, not a
universal efficiency bound. Precision-aware weighting remains follow-up work.

Results and inference
---------------------

Cells are plain dictionaries: ``res.group_time_effects[(g,t)]["effect"]``.
Their keys are ``effect``, ``se``, ``t_stat``, ``p_value``, ``conf_int``,
``n_treated``, ``n_control`` and ``skip_reason``. ``skip_reason`` is ``None``
for an estimable cell. The per-cell ``to_dataframe()`` table uses ``effect``
and ``skip_reason``; it has no ``att``, ``available`` or ``status`` columns.
In that table and in ``get_aggregation_weights_df()``, ``skip_reason`` has
object dtype, so an estimable cell holds ``None`` on every supported pandas
version and ``to_dict()`` agrees with the cell dictionaries.

Results also expose ``groups`` (treated cohorts), ``time_periods`` (stored
calendar), ``n_obs`` (unit-date rows with an observed outcome),
``cluster_name`` and ``n_clusters``. Rows with a missing outcome do not count
towards ``n_obs``, so a panel gives the same value whether its unobserved
unit-dates are absent or stored as NaN. ``cluster_name`` and ``n_clusters`` are
``None`` without clustering; cluster counts include all registry units.

``att`` averages every scheduled post-treatment cell with weight proportional
to its cohort registry size. ``aggregate('simple')`` relays that headline;
``aggregate('event_study')`` weights eligible cohorts by registry cohort size
at each actual numeric event time. Neither accepts a weighting selector or
``balance_e``. The returned :class:`~diff_diff.EventStudyResults` works with
:func:`~diff_diff.plot_event_study`.

``get_aggregation_weights_df('simple')`` and ``get_aggregation_weights_df('event_study')``
return constituent cohort/date weights and cell ``skip_reason``, including intended
weights for unavailable summaries. The simple container's ``weight=[1.0]``
describes its one summary row. On irregular calendars, mixed diagnostic rows
exclude structural reference identities before computing weights, counts and
covariance. Pure reference rows remain zero; ``reference_event_times`` retains
all cohort bases, whereas ``reference_periods`` identifies reference-only rows.

``vcov`` is the full estimator-scale covariance, with both axes indexed by
``vcov_index``. ``influence_functions`` stores O(1/n) original-unit
contributions. Joint uncertainty includes fitted propensity scores, estimated
cohort-share weights, shared units and shared controls. The retained
``AggregationKit`` needs no outcome panel or estimator reference.

The reference is the stored date immediately before each cohort's treatment.
Keeping earlier profile parameters free and reporting direct pre-reference
comparisons are library choices where the paper leaves the construction open.
The propensity logit is fitted separately on each observed pair. This deviates
from the paper's single all-unit cohort fit and R's response-calibrated pair
criterion; the joint score derivation matches the implemented per-pair fit.

For the general stack, the paper prints variance only under optimal weighting.
The identity-weighting sandwich used here follows the fixed linear recovery map:
if ``L`` maps pair estimates to supported effects and ``Q`` contains their
O(1/n) contributions, covariance is ``L @ Q.T @ Q @ L.T``. Analytical normal
pointwise inference and clustering are library choices, not printed paper rules.

Without ``cluster``, inference uses unit HC0 covariance. With a unit-constant
cluster column, it sums contributions by cluster and applies K/(K-1), using
all study-registry clusters. Intervals are normal, pointwise and computed at
the fit's ``alpha``. Fewer than two clusters or invalid variance yields
unavailable inference while preserving identified estimates. CR1 and normal
intervals do not establish few-cluster validity. Simultaneous bands,
prediction, survey designs, sampling weights, PT-all,
not-yet-treated controls, non-zero anticipation, outcome regression, doubly
robust estimation and conditional missingness corrections are unsupported.

Plotting preserves stored intervals when selecting an existing structural
reference explicitly. Selecting a different reference is unsupported because
chained event studies retain their fitted cohort reference dates.

Implementation and validation
-----------------------------

The methodology is specified in ``docs/methodology/chained-did-pseudocode.md``.
The V01-V16 matrix and its scope are in ``chained-did-proposal.md``. The native
qualification runner is ``benchmarks/python/validate_chained_did.py``; its
manifest records source hashes, settings, analytic targets, failures and Monte
Carlo uncertainty. ``benchmarks/R/benchmark_chained_did.R`` refuses an unmatched
R/package environment and performs no installation. Reference agreement is
not inferred from a missing or refused comparison.

The current cdid 1.4.0.0 comparison passes eight fixtures and retains the known
incomplete continuous-covariate criterion mismatch. A fresh ten-case sparse-grid
rerun (2,000 replications per case) has no fit failures, but coverage 0.9395 and
0.9345 in two cases falls below the encoded 0.94 bar (Monte Carlo SE about 0.005).
The review-remediation record retains these failures and the precision cost;
the revision does not claim that every coverage gate passed.

.. autoclass:: diff_diff.ChainedDiD
   :no-index:
   :members:
   :inherited-members:

.. autoclass:: diff_diff.ChainedDiDResults
   :no-index:
   :members:
   :inherited-members:

Reference
---------

Bellégo, C., Benatia, D., and Dortet-Bernadet, V. (2025).
"The chained difference-in-differences." *Journal of Econometrics*.
https://doi.org/10.1016/j.jeconom.2024.105783

Methodology and validation records
----------------------------------

.. toctree::
   :maxdepth: 1

   ../methodology/chained-did-proposal
   ../methodology/chained-did-pseudocode
   ../methodology/chained-did-validation
   ../methodology/chained-did-validation-followup
   ../methodology/chained-did-review-remediation
   ../methodology/chained-did-oracle-diagnostic

The fixed implementation specification is the `maintainer paper review <https://github.com/igerber/diff-diff/blob/ebe064b41e83d0d95a924c1e7dd0db8ebfc7a433/docs/methodology/papers/bellego-2025-review.md>`_
and the `accepted policy comment <https://github.com/igerber/diff-diff/pull/887#issuecomment-7175894148>`_.
