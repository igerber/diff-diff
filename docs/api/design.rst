Design Diagnosis
================

Check a planned DiD design on your own untreated panel before analysing it.

.. module:: diff_diff.design

Overview
--------

:func:`~diff_diff.diagnose_design` answers two questions about a planned study, for
each candidate estimator, using the panel you will actually analyse:

1. **Size**: when nothing happened, how often does the estimator reject?
2. **Power**: how often does it detect an effect of a given size, and how biased
   and how precise are its estimates?

It takes a panel in which no unit is treated yet, repeatedly assigns placebo
treatments that follow your declared design (how many units, which adoption
periods), optionally adds a known effect to the placebo-treated observations, and
fits every estimator on the same placebo draws. No real treatment effect is
estimated at any point: pass pre-treatment data only, or pass ``first_treat`` so
that every period from the earliest real adoption onward is dropped.

Estimators are reported in the order you pass them and are never ranked. An
estimator fails the size check when its no-effect rejection rate is above
``max(1.5 * alpha, alpha + 1.96 * sqrt(alpha * (1 - alpha) / R))`` - half as much
again as the nominal level, or the nominal level plus a Monte Carlo allowance
for the ``R`` replicates scored where that is larger (below about 290 replicates
at ``alpha = 0.05``) - or when it loses more than 10% of its replicates. Its
power is then not meaningful and no minimum detectable effect is reported for
it. The summary prints a 95% range with each no-effect rate over independent
draws (the no-effect runs, and the random-units check of declared treated
units); the placebo dates of declared units are enumerated, not drawn, and get
none. (When the treated units are declared, ``R`` is replaced by a smaller
effective count: see *Declared treated units* below. There ``alpha`` must be
below 1/3.)

Candidates are estimator instances, so two configurations of one estimator can
be compared. With few units, ``CallawaySantAnna(vcov_type="jackknife")`` (the
cluster jackknife, which deletes one unit at a time here) is a natural candidate
next to the default ``CallawaySantAnna()``: the size check then shows on your own
panel whether the default standard errors over-reject and whether the jackknife
corrects it.

**What it does not test.** Placebo treatment is assigned at random, so these runs
test inference - size and power - on your panel's own error structure. They do
not test parallel trends: a design that passes the size check can still be
biased if treatment goes to units on a different trend.

**Declared treated units (experimental).** When you already know which units
will be treated (the markets of a planned campaign, say), pass them as
``treated_units`` with ``n_pre``, the number of baseline periods the analysis
will use. The declared units are kept, every other unit of the panel is a
control, and a placebo adoption date is moved through the history: each period
with ``n_pre`` earlier periods and as many periods from it onward as your
declared adoption period has is used once, and every estimator is fitted on
that window alone (Doudchenko, Gilinson, Taylor and Wernerfelt 2019 score a
candidate unit this way). ``cohort_periods`` is still a period of the panel, not
the future launch date: pass the period that begins the last stretch of the
panel as long as the campaign. This mode is experimental: its arguments, its
checks and what it reports may change in a later release.
:doc:`/tutorials/38_declared_units` works through a campaign on real weekly data, and
:doc:`/tutorials/40_choosing_markets` shows how to choose the units before that.

One call runs two checks, and an estimator passes the size check only if it
passes both. ``summary()`` prints each rejection rate, each check's bound (the
rate above which it fails; a check also fails when more than 10% of its fits
are lost, or when the bound reaches its ceiling of 0.5 for the placebo dates or
``2 * alpha`` for the random units), and which one failed.

- **The placebo-date check** uses the declared units at every placebo date.
  Because the set is fixed, a rejection under no effect reflects how *this set*
  moved relative to its controls before treatment as well as the estimator's
  standard errors, so it bears on parallel trends in the pre-period, which
  random assignment cannot. It is lenient: placebo dates one period apart reuse
  almost the same data, so the check counts them as the number of dates divided
  by the window length (``n_pre`` plus the post periods) and fails only a
  rejection rate well above ``alpha``. It rules out gross over-rejection, not a
  rejection rate of, say, 12% against a nominal 5%. Too short a history is
  refused: the placebo dates must number at least twice the window length.
- **The random-units check** draws, ``n_simulations`` times, one placebo date
  and as many units as you declared, at random, and fits the same window with
  those units as the placebo-treated ones. Parallel trends holds by
  construction there, so this check is about the standard errors at your number
  of treated units. With very few treated units, standard errors that assume
  many are too small; that is the usual reason an estimator fails here, and it
  then needs inference built for few treated units (the cluster jackknife of
  ``CallawaySantAnna`` is one candidate to diagnose the same way). An estimator
  that clusters on a column other than ``unit`` is refused in this mode: random
  units would not reproduce the clusters your declared units occupy. The random
  units are typical sets of that size, so declared units that differ from the
  others (more variable outcomes, say) can reject more often than either check
  shows, in particular with standard errors that are not robust to such
  differences. ``n_simulations`` must be large enough
  for a test that rejects twice as often as it should to be able to fail: at
  least 81 at ``alpha=0.05``. ``seed`` fixes these draws; the placebo dates are
  enumerated, not drawn.

Two more things differ in what is reported:

- **The minimum detectable effect is the larger of the two directions**: the
  effect that at least ``power`` of the placebo dates detect whichever sign it
  has. A set whose placebo estimates lean one way detects effects of that sign
  more easily and of the other sign less easily; the reported value is the less
  favourable one, and it is reported only after the effect has really been
  injected with each sign. This is a library choice: Doudchenko et al. average
  the two directions.
- ``power_se`` **and** ``power_ci`` **are not reported** (NaN) for the
  placebo-date cells: the dates are enumerated and dependent, so the Monte
  Carlo standard error of a rate over independent draws does not apply.

**The history has to resemble the campaign period.** Both checks and the
minimum detectable effect pool every placebo date. If the outcome has become
more (or less) variable recently, the pooled value can be far from what the
campaign will have. ``summary()`` therefore also shows the minimum detectable
effect read from the more recent half of the scored placebo dates, next to the reported
one. It applies no rule to the gap: a large one says the history may not
resemble the campaign period, and diagnosing only the recent part of the panel
is then the better guide (Doudchenko et al. compare lookback lengths for the
same reason).

**The declared units are taken as given.** If you chose them by comparing
candidate sets on this same history (keeping the set with the smallest minimum
detectable effect, say), the rejection rates and the minimum detectable effect
are in-sample and optimistic, even though both checks pass. Choose the set on
the earlier part of the history and diagnose it on the later part, up to the
launch: pass ``diagnose_design`` only the rows of the periods that the choice
did not use. Chen, Longfils and Remy (2021) also use separate periods for choosing
and evaluating, because "if the pairing data ... is reused for the RMSE evaluation,
RMSE may be under-estimated". The order is this library's advice and differs from
theirs: they pair on the most recent weeks and evaluate on earlier ones. Diagnosing
the later part means that the diagnosis covers the weeks that become the campaign's
baseline.

**How the markets were chosen.** In practice some markets are always in (the
largest ones, say) and others are picked for many reasons. That is workable, with
these points in mind:

- *Markets that must be in* can be used. Naming the two largest markets and drawing
  the rest at random did no visible harm in the real data below. Outcomes in totals
  are a risk with markets of very different size, because a large market's total
  moves more with the season. Outcomes per capita or in logs remove that mismatch
  only if the outcome scales with size, and they change what is estimated: a log
  outcome gives a relative effect.
- *The estimate is the effect in the named markets*, not a national effect. With
  one adoption period each named market counts equally by default; in a rollout the
  default ``CallawaySantAnna`` average gives markets of earlier waves more weight.
- *Recent results are a risky reason.* "Pick the markets that are down" is a common
  rule of thumb. Part of a recent dip or rise usually reverses on its own
  (regression to the mean, see Daw and Hatfield 2018), and the campaign estimate
  includes that reversal. A level over a long period, such as a year, is a safer
  reason. A trend of the markets' own continues, and biases the estimate too.
- *Whole regions* are risky when their markets share shocks: the campaign estimate
  moves with the region, and standard errors clustered on the market do not show it.
  Spread the markets over regions where you can.
- *Searching many sets* for the smallest detectable effect makes the planned power
  optimistic (72% realized against 80% planned in the simulations).
- *Write down why each market was chosen* before the campaign starts.

To see what such rules can cost, the library's benchmarks replay them on two real
weekly panels, pretending that a campaign started at each of hundreds of past dates.
None did, so every effect found is false. Outcomes are in logs, so the average "lift"
is in log points times 100, close to a percentage change of a typical named market (not
of total sales). With 20 of 50 markets named:

.. list-table::
   :header-rows: 1
   :widths: 50 25 25

   * - Markets named
     - Spirits orders, Iowa counties
     - Unemployment claims, U.S. states
   * - at random
     - 0
     - 0
   * - all for weak recent growth
     - about +10
     - about +5
   * - all for strong recent growth
     - about -10
     - about -5

Seasons that differ by market are part of this, but not all: naming the markets that
are weakest against the 12 weeks that end 52 weeks earlier still gives about +8 and
+2. And how often a 5% test calls the false effect real:

.. list-table::
   :header-rows: 1
   :widths: 50 25 25

   * - Markets named
     - Spirits orders, Iowa counties
     - Unemployment claims, U.S. states
   * - at random
     - 5%
     - 5%
   * - the two largest, the rest at random
     - 6%
     - 5%
   * - half for weak recent growth, half at random
     - 20%
     - 17%
   * - all for weak recent growth
     - 46%
     - 33%
   * - all for strong recent growth
     - 49%
     - 38%

Two panels show how a rule can go wrong, not how often it will for you. The replay looks
back: it uses the series as downloaded today, including figures and revisions that were
not available yet at the launch date. **Passing both size checks does not vouch for the campaign.** The checks describe
placebo runs in the history: of the lists named entirely for
weak or strong recent growth, they stopped nearly all in the claims data but passed more
than half in the sales data, and about half of those that passed found a false effect.
Of the half-and-half lists they passed 52% in the claims data and 89% in the sales data.

``diagnose_design`` cannot know why a market was chosen, so it does not judge the
list. It reports ``recent_gap``: the named markets' average minus the others', over the
last ``n_pre`` periods and over the periods before, in the units of the outcome.
``summary()`` and the lock also say how far a plain 2x2 difference-in-differences on
all ``n_pre`` periods would move if the gap went back to its earlier level by itself.
Compare its size with the minimum detectable effect. An estimator with another baseline
can move differently, even the other way: ``CallawaySantAnna`` compares with the last
period before the start.
It is a description, not a test: a small gap is no proof, and a large one does not say
that the markets are wrong. It describes the end of the panel you pass, so pass data up
to the launch. The numbers are in the Methodology Registry, ``Note (recent gap of
declared units)``.

**A rollout in waves.** When the declared units start at different times, pass a
dict from each adoption period to its units, with the same periods in
``cohort_periods``:

.. code-block:: python

   result = diagnose_design(
       panel,
       outcome="sales",
       unit="market",
       time="week",
       estimators=[CallawaySantAnna()],
       cohort_periods=[97, 101],
       treated_units={97: ["A", "B"], 101: ["C", "D", "E"]},
       n_pre=12,
       power=0.8,
       seed=1,
   )

The whole schedule moves through the history: a placebo date is the start of the
first wave, and the other waves follow at their declared distance. ``n_pre``
counts the periods before the first wave, and the window ends as many periods
after it as the panel does, so a rollout needs a longer history than a single
start with the same ``n_pre``. The random-units check draws as many units as you
declared and assigns them to waves of the same sizes. Four things to know:

- The periods must be evenly spaced. Otherwise the distance between waves would
  change from one placebo date to the next; number the periods 1, 2, 3, ...
  (``YYYYMM`` labels that cross a year need this).
- Only the estimators for staggered adoption apply. An estimator whose settings
  leave a wave out is refused, with the setting to change: ``StackedDiD`` when
  its event window does not fit around every wave, and
  ``EfficientDiD`` or ``SunAbraham`` with ``control_group="last_cohort"``, which uses
  the last wave as controls. The same holds for several ``cohort_periods`` with units drawn at random,
  where ``StackedDiD`` is refused when a window runs past the panel. When a window only
  needs a period that the calendar skips, the draws it affects count as lost, and the
  estimator is refused only if none of the first five draws can be scored.
- What counts for the standard errors is the number of treated units in total and
  per wave. A few units spread over two waves are still a few units, and the
  random-units check is there to show it.
- On the result, ``treated_units`` is one list in adoption order and
  ``treated_periods`` holds the adoption period of each entry.

``resample_units=True`` is refused with declared units. Both checks
are shown by ``summary()`` and returned by ``to_dict()["size_checks"]``: per
estimator, each check's rejection rate, scored and lost fits, its ``bound``
and whether it passed. ``bound`` is the rate above which the check fails; it
can also fail on lost fits or a bound at its ceiling, so ``passed`` can be
``False`` with a rate below ``bound``. What each estimator
estimates inside the window is set by its own configuration: for
``StackedDiD``, ``kappa_post`` can be at most the number of periods from the last
adoption period on, minus one; with one adoption period that value covers the
declared post window. With several adoption periods,
``StackedDiD(weighting="population")`` also needs one population per unit for all
periods. The lock does not record these values: use the same ones in the real
analysis.

**Planned pre-trend power.** With ``event_study=True`` the diagnosis also keeps,
for each ``CallawaySantAnna`` and ``StackedDiD`` estimator, a placebo event
study: the mean and the covariance, across the no-effect draws, of the
event-study coefficients of each fit
(``DesignDiagnosisResults.event_study_results``). Pass the diagnosis to
:class:`~diff_diff.PreTrendsPower` and it returns, before any outcome exists,
the smallest trend violation the design's pre-trend test would detect with the
target power; :meth:`~diff_diff.PreTrendsPower.power_by_pre_periods` shows how
that changes with the number of pre-periods tested. These numbers come from
Roth's (2022) formula, which assumes that each coefficient's own test rejects
at its nominal level when nothing is wrong. That assumption is checked against
the placebo draws, none of which contains a violation: for the pre-periods
being planned, ``PreTrendsPower`` counts how often the pre-trend test rejected
in the draws and compares the count with the rate the formula assumes. Planned
power is reported only where the two agree within Monte Carlo error. Where
they do not (typically with few treated units or many pre-periods), ``fit``
raises with both rates and the by-pre-period table leaves the row blank; a
test of fewer pre-periods often still agrees. ``summary()`` shows the
comparison for the test over all pre-periods. Planned power is available for
the default pre-test form (any coefficient individually significant) only.
The surface's ``att`` column is a mean of placebo coefficients, labelled
``estimand="placebo"``, and its ``se`` is the spread of one fit's coefficient,
not inference on an effect; plot it with ``ylabel="Placebo estimate"``.
If you compared several estimators and picked one, its placebo event study
comes from draws that informed the pick. For pre-trend planning the choice did
not see, with random placebo assignment, rerun ``diagnose_design`` with the
chosen estimator alone and a new ``seed``, and use that run for pre-trend
planning only: the lock is still taken from the comparison run. With
``treated_units`` a new seed does not help: the placebo dates repeat, so the
chosen estimator's placebo event study is the one it was chosen on.

**Planned sensitivity analysis.** The same diagnosis keeps the event study of
every no-effect placebo draw, and
:meth:`~diff_diff.HonestDiD.power_by_M` runs a
:class:`~diff_diff.HonestDiD` sensitivity analysis on each of them. It returns,
per restriction parameter ``M``, how often the robust interval excluded zero
with no effect present (``placebo_rejection_rate``), the interval's mean width,
the minimum detectable effect and the power at an effect size you name. The
numbers are counted, not derived from a formula: an effect that is the same
across treated units moves every draw's interval by the size of the effect and
changes nothing else, so the interval at any effect size follows from the
no-effect draw. A row whose interval excludes zero too often (the size rule the
diagnosis applies to its own MDE) shows the rate, has ``size_controlled``
set to ``False`` and leaves ``mde`` and ``power`` blank. ``power`` is the share
of draws whose interval excludes zero, as for the rejection rates of the
diagnosis. On small panels this happens for ``method="smoothness"`` at
``M = 0``, whose interval is built from each fit's own estimated covariance.
These are powers when parallel trends hold. Keeping the draws costs about 3 KB
per replicate on the diagnosis.

**Planning for declared units.** With ``treated_units`` and ``event_study=True``
the placebo event study is recorded from the no-effect fit of the declared
units at every placebo date, laid out like the fit at the declared adoption
period (the random-units draws record none). There is no surface when that fit
fails, when more than 10% of the dates are lost, or when fewer usable dates
are left than twice the window length or the covariance needs. In a rollout
later waves add event times, so the covariance needs more dates the further apart
the waves are. For ``CallawaySantAnna`` the earliest and latest event times then
rest on some of the waves only; test the nearer pre-periods
(``power_by_pre_periods`` or ``pre_periods``) to leave them out. Planned
pre-trend power is then counted over the dates, with no formula: each date's
pre-trend test, as its fit reports it (a pre-period rejects when its pointwise
confidence interval excludes zero, the date when any tested pre-period does),
accepts a trend violation of size ``M`` exactly on an interval of ``M``.
Planned power at ``M`` is the share of dates that reject, in the weaker of the
two directions, and the smallest detectable violation is read exactly from
those intervals. The count uses the test as it will be run and keeps the
declared set's own lean before treatment; it is noisy with few effective dates
(dates sharing data count as dates / window length). ``PreTrendsPower`` must
use the diagnosis ``alpha``, and only the default pre-test form is planned.
``HonestDiD.power_by_M`` scores each date's robust interval, with the
effective number of dates in its size rule; it needs evenly spaced periods, and for
estimators other than ``CallawaySantAnna`` they must be numbered
1, 2, 3, ... Both report nothing, and say why,
when the estimator failed either size check of the diagnosis: with one or a
few treated units, default standard errors over-reject, and a synthetic-control
design is usually the better tool.

**Design lock.** :meth:`~diff_diff.DesignDiagnosisResults.lock` records one
estimator and its configuration as a :class:`~diff_diff.DesignLock`. Comparing
several estimators and then quoting the chosen one's power from the same runs
overstates it, so when more than one estimator was diagnosed, ``lock`` first
reruns the chosen one alone on the same panel with new placebo draws (pass the
panel again as ``data=``) and the lock reports that run. The rerun removes the
part of the overstatement that comes from the draws; the part that comes from
the panel itself remains - about one percentage point of power in the library's
simulations (Methodology Registry, ``Note (lock rerun)``). With one estimator
nothing was chosen and there is no rerun, so a search made of separate
one-estimator calls is not corrected. The lock is plain JSON data: write
``lock.to_json()`` to a file and read it back with
:meth:`~diff_diff.DesignLock.from_json`. ``lock(estimand="...")`` adds one sentence
that says which effect the analysis is to estimate. It is stored and printed as
stated: nothing checks it, and the reconciliation does not compare it.

**Locking declared units.** With ``treated_units`` the rerun can redraw only
the random-units check: the placebo dates are the panel's own history, so the
rerun repeats their rates when the placebo-date fits are reproducible (the
estimator's bootstrap, if any, is seeded), and the minimum detectable effect
read from them when, in addition, both runs report it (the rerun passed); a
warning says so. Because the dates are common to every estimator, choosing on
them overstated the chosen estimator's power only slightly in the library's
simulations; the warning quotes the bound (Methodology Registry, ``Note (lock
rerun with declared units)``). The lock also records the declared units,
``n_pre``, a fingerprint of each diagnosed period, both size checks
(``size_checks``) and ``recent_gap``, so the caveat travels with the plan;
the reconciliation does not compare that last one. :meth:`~diff_diff.DesignLock.fit` then fits the window each
placebo fit used - ``n_pre`` periods before the real adoption and the post
periods from it - and warns when it leaves periods of the data out; the
reconciliation adds the declared units and ``n_pre`` to its checks and compares
the fingerprint on the diagnosed periods the analysis holds. For a rollout the
window is set by the first real wave. ``fit`` refuses data with another number of
waves, a wave that starts after the window ends, an adoption period that is not a
period of the data, and unevenly spaced periods inside the window (a gap in
earlier periods does not matter); other changes to the schedule deviate, periods
another distance apart than the diagnosed ones included.
:meth:`~diff_diff.DesignLock.reconcile` checks the spacing of all periods in the
data you pass. The units are compared wave by wave, so pass ``first_treat=``:
``treatment=`` and ``post=`` cannot show who started when.

**Fit from the lock.** Once the study has run, :meth:`~diff_diff.DesignLock.fit`
builds the locked estimator, fits it on the analysis data with the locked
columns and ``fit()`` keywords, and checks the result against the lock item by
item - estimator class, every constructor parameter, ``fit()`` keywords, column
names, the fingerprint of the diagnosed periods and the realized design. It
returns a :class:`~diff_diff.DesignReconciliationResults` with the status
``match`` or ``deviates`` and the estimate in ``results``. The configuration is
the locked one by construction; what can still deviate is the realized design
(how many units, how many treated, how long the post window is) and the data in
the diagnosed periods. Inside an open :class:`~diff_diff.FitLedger`, or in
a project that records, the call records one entry for the locked estimator (a call started from a debugger may
not be recorded; see the FitLedger page). ``diagnose_design`` and ``lock`` record one
entry each as well, and ``ledger.report(lock=lock)`` says which recorded fit is the
locked analysis and how many others were recorded before the lock and after it
(:doc:`fit_ledger`, "Against a design lock").

**Reconcile.** :meth:`~diff_diff.DesignLock.reconcile` runs the same checks on an
analysis you fitted yourself. It compares what you declare with the lock: fitted
results do not record the parameters or columns that produced them, so a
``fit()`` keyword that was declared but not used cannot be seen. Its result
carries ``declared=True``; :meth:`~diff_diff.DesignLock.to_estimator` builds the
estimator straight from the lock for that path.

Either way, the lock does not record when it was made. ``match`` says the
analysis agrees with the lock on the checks that were run; whether the design
was fixed before the outcomes were seen depends on when you saved or registered
the lock file. A deviation is not graded, and checks whose inputs were not passed
are reported as ``not_checked`` next to the status.

**Reports.** Pass the reconciliation to
:class:`~diff_diff.BusinessReport` or :class:`~diff_diff.DiagnosticReport` as
``design_reconciliation=`` and the report states the status, the deviating items
and the checks not run. It must have been made for the results being reported.

The methodology, its sources and the choices that have no paper source are in
the Methodology Registry under ``DesignDiagnosis``.

Choosing the markets
--------------------

The library takes the list of treated units as given. We compared ways to choose it in a replay on the
claims and spirits data of the overview, with the two largest markets always in and two years of history:

- **The best of 10,000 random lists** reports a minimum detectable effect that is then found
  only 62% to 74% of the time instead of 80%, because the winner of a search is partly the luckiest
  list. Do not use that number.
- **The same search, judged on weeks it did not use,** keeps its promise about 80% of the time. Compared with random
  lists it cut the minimum detectable effect by 17% (claims) and 27% (all Iowa sales) with 5 markets, and by
  17% and 15% with 10.
- **A random draw from the steadier half,** the markets that varied least, needs no search. It cut it by
  16% and 18% with 5 markets, and by 15% and 19% with 10.

With 20 markets neither gained much on both. The Iowa figures moved by several points when one of the 50
counties changed, so they do not rank the last two. Steady markets also have a risk of their own. How
often a 5% test finds an effect that is not there:

.. list-table::
   :header-rows: 1
   :widths: 12 34 18 18 18

   * - Markets
     - Chosen
     - Claims, U.S. states
     - Iowa, all sales
     - Iowa, one category
   * - 5
     - at random
     - 6%
     - 2%
     - 4%
   * - 5
     - by a search, judged on held-back weeks
     - 7%
     - 3%
     - 9%
   * - 5
     - at random from the steadier half
     - 6%
     - 3%
     - 4%
   * - 5
     - only the steadiest
     - 5%
     - 8%
     - 4%
   * - 10
     - at random
     - 5%
     - 4%
     - 4%
   * - 10
     - by a search, judged on held-back weeks
     - 2%
     - 7%
     - 7%
   * - 10
     - at random from the steadier half
     - 6%
     - 5%
     - 7%
   * - 10
     - only the steadiest
     - 6%
     - 5%
     - 12%
   * - 20
     - at random
     - 5%
     - 5%
     - 4%
   * - 20
     - by a search, judged on held-back weeks
     - 2%
     - 5%
     - 6%
   * - 20
     - at random from the steadier half
     - 6%
     - 8%
     - 12%
   * - 20
     - only the steadiest
     - 7%
     - 4%
     - 17%

We then tested the steadier half on data that the first comparison had not used: recent claims, business applications
and grocery sales by state, and recent spirits sales in Iowa. Among lists that pass both size checks, on launch dates
where both draws had such a list, and compared with a draw from all markets, it cut the lift you'd need by 14% on
average with 5 markets and by 13% with 10, and it helped in all four. With 20 it gained nothing on average. Leaving
out launch dates at which some market moved unusually far from the others, as after a hurricane, hardly changed this.
In the recent claims, though, a 5% test found an effect that is not there 9% of the time with 10 markets from the
steadier half, against 5% with a draw from all states. We tested only 5, 10 and 20 markets, and counted every week
before a launch as known, while real figures often arrive later.

So decide first how many markets, and fill the open places at random from all of them. If the test has to stay small, such as
the 5 and 10 markets we tested, settle before seeing results on a random draw from the steadier half, or on a search judged on
held-back weeks. Check the false effects on your own history, and remember that the result then describes
the markets on the list: your must-haves and steadier ones. :doc:`/tutorials/40_choosing_markets`
works through this on real data. The Methodology Registry has the full results of the `first
<../methodology/REGISTRY.html#choosing-declared-units>`__ and the `second comparison
<../methodology/REGISTRY.html#choosing-declared-units-later-data>`__.

diagnose_design
---------------

.. autofunction:: diff_diff.diagnose_design

DesignDiagnosisResults
----------------------

.. autoclass:: diff_diff.DesignDiagnosisResults
   :no-index:
   :members:
   :undoc-members:
   :show-inheritance:

DesignLock
----------

.. autoclass:: diff_diff.DesignLock
   :no-index:
   :members:
   :undoc-members:
   :show-inheritance:

DesignReconciliationResults
---------------------------

.. autoclass:: diff_diff.DesignReconciliationResults
   :no-index:
   :members:
   :undoc-members:
   :show-inheritance:

Example
-------

.. code-block:: python

   from diff_diff import (
       CallawaySantAnna,
       ImputationDiD,
       TwoWayFixedEffects,
       diagnose_design,
   )

   # `panel` holds pre-treatment data only: one row per unit and year.
   result = diagnose_design(
       panel,
       outcome="sales",
       unit="store",
       time="year",
       estimators={
           "twfe": TwoWayFixedEffects(),
           "cs": CallawaySantAnna(),
           "imputation": ImputationDiD(),
       },
       cohort_periods=[2019],        # the planned adoption year
       n_treated=12,                 # the planned number of treated stores
       effect_sizes=[0.02, 0.05],    # effects to inject, on the outcome's scale
       n_simulations=500,
       power=0.80,                   # also search for the minimum detectable effect
       seed=1,
   )

   result.print_summary()
   table = result.to_dataframe()     # one row per estimator and effect size

   # The no-effect run of one estimator: its rejection_rate is the size.
   null_run = result.power_results["cs"][0]
   print(null_run.rejection_rate, result.size_controlled["cs"], result.mde["cs"])

Three estimators were compared, so locking the choice reruns it alone, with new
placebo draws:

.. code-block:: python

   from pathlib import Path

   from diff_diff import DesignLock

   lock = result.lock("cs", data=panel)     # reruns "cs" only, on the same panel
   lock.print_summary()
   Path("design_lock.json").write_text(lock.to_json())

Later, once the study has run:

.. code-block:: python

   from diff_diff import BusinessReport

   lock = DesignLock.from_json(Path("design_lock.json").read_text())
   check = lock.fit(analysis, first_treat="adopted")   # the locked analysis
   print(check.status)                      # "match" or "deviates"
   check.to_dataframe()                     # one row per checked item
   check.results.print_summary()            # the estimate

   report = BusinessReport(check.results, design_reconciliation=check)
   print(report.summary())

An analysis fitted by hand is reconciled by declaring what was used:

.. code-block:: python

   estimator = lock.to_estimator()          # the estimator exactly as locked
   fit = estimator.fit(
       analysis, outcome="sales", unit="store", time="year", first_treat="adopted"
   )
   check = lock.reconcile(
       estimator,
       outcome="sales",
       unit="store",
       time="year",
       first_treat="adopted",
       data=analysis,
       results=fit,
   )
   check.declared                           # True: the configuration was declared

With units drawn at random, a staggered design declares several adoption periods;
each placebo-treated unit draws its period from the list:

.. code-block:: python

   result = diagnose_design(
       panel,
       outcome="sales",
       unit="store",
       time="year",
       estimators=[CallawaySantAnna(), ImputationDiD()],
       cohort_periods=[2018, 2019, 2020],
       treatment_fraction=0.4,
       n_simulations=500,
   )

See Also
--------

- :doc:`power` - Power analysis on synthetic data
- :doc:`diagnostics` - Placebo tests for a fitted estimator
