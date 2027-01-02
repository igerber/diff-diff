# Input contract

This page states which form of input data the estimators guarantee correct results for,
which they refuse, and which carries no guarantee. It is an engineering boundary, decided
once here instead of separately in each estimator. It is not methodology: what an
estimator computes, including numerical conventions, is in
`docs/methodology/REGISTRY.md`.

| Term | Meaning |
|------|---------|
| **Guaranteed** | The estimator returns results that meet its documented methodology. |
| **Refused** | The estimator raises before estimation, naming the column and the problem: `TypeError` for a column dtype, `ValueError` for data values or structure. Never silent, never partial. |
| **Out of contract** | No guarantee of any kind. Behavior may change without notice and is not a defect. |

**Default.** A form of data this page does not name carries no guarantee. Whether a
feature (covariates, weights, survey designs, clustering) is supported is decided by the
API reference and `docs/methodology/REGISTRY.md`, not here.

**Status.** "Holds" means main meets the clause. IC-01 to IC-03, IC-09 to IC-15, IC-19, IC-25,
IC-27 and IC-28 are enforced by one shared entry check, `diff_diff/_input_boundary.py`, which the `fit`
of every exported estimator that takes an outcome column calls before it reads the data;
`tests/test_input_contract.py` runs each clause over all of those estimators, and a new
estimator is enrolled automatically. The same file refits each of those estimators with
shuffled rows (IC-08) and, where the data name units, relabelled units (IC-07). It also
does so for a selection of fits with a survey design, clustering, covariates or a
bootstrap, not for every combination. A clause whose work is open says "Planned" and has a backlog
issue that cites it (or an existing `TODO.md` row); new clauses are added to the same shared
check, not to guards in each estimator.

Clause IDs are permanent: a retired clause keeps its ID, and IDs are never reused. A
clause changes only by editing this page in the PR that changes the behavior.

## Clauses

| ID | Clause | Status |
|----|--------|--------|
| IC-01 | Outcomes of any real numeric dtype are converted to `float64` exactly: integers of any width, floats, `bool` (as 0/1), the pandas nullable, Sparse and Arrow numeric dtypes, and `object` columns that hold only real numbers (including exact rationals such as `fractions.Fraction`). A value that does not survive the round trip to `float64` and back is refused. A run-end- or dictionary-encoded Arrow column is decoded when it encodes a plain numeric type; a nested encoding, or an Arrow extension type (such as `arrow.bool8`) whether encoded or not, is refused with `TypeError`, since a generic cast can change its values. Missing values (`NaN`, `pd.NA`, `None`, `pd.NaT`) become `NaN`, and IC-03 governs them and `+/-inf`, whatever the dtype. A native `float64` column is passed on as it is; every other dtype is converted, including big-endian `float64` and a `longdouble` that is 64-bit (as on Apple silicon), which become native `float64`. | Holds |
| IC-02 | Non-numeric outcomes are refused: string dtypes (digit strings are not coerced), categorical, datetime, timedelta, period, interval, complex, `Decimal`, and `object` columns that hold anything other than real numbers and missing values (IC-03 governs the missing values). A Sparse, nullable or Arrow column is classified by the values it holds, so a Sparse datetime or an Arrow decimal column is refused too. | Holds |
| IC-03 | Non-finite outcomes are refused: missing values (`NaN`, `pd.NA`, `None`, `pd.NaT`) and `+/-inf`. An estimator that documents how it handles missing outcomes in REGISTRY.md may accept missing values: `ChainedDiD`, whose method reads a missing outcome as an unobserved unit-date (see below), and `CallawaySantAnna`, `ChangesInChanges`, `DMLDiD`, `LPDiD`, `RDPlot`, `RegressionDiscontinuity` and `TROP`, which warn whenever a fit uses one. `+/-inf` is refused everywhere. Under a survey design, `ChaisemartinDHaultfoeuille` also accepts a missing outcome on a zero-weight row, which its `SurveyDesign.subpopulation()` contract treats as out of sample. `CallawaySantAnna` and `DMLDiD` keep a survey design's units with no observed outcome in the design with zero weight. `SyntheticControl` accepts a missing outcome on a unit it leaves out (neither the treated unit nor a donor). | Holds |
| IC-04 to IC-06 | Retired here. Units and level of the outcome and rounding-level standard errors are numerical conventions: see REGISTRY.md, "Numerical conventions (all estimators)". | - |
| IC-07 | Unit identifiers are labels only: for a unit column of a single type (integers of any width, floats or strings), results do not depend on their values, dtype or ordering; on the panel paths that take one row per unit and period, a categorical unit column's unused categories are dropped on entry. At entry, the unit column, and the time (or static `post`) column of every fit that groups by it (`DifferenceInDifferences` also its `fixed_effects`, `absorb`, `unit` and Conley `time` columns), are read into storage pandas can group, on panel and repeated cross-section paths alike: `float16` becomes `float64` and the non-native byte order becomes native, with the values unchanged. A unit column stored as a pandas Sparse column is refused with `TypeError` wherever the fit uses the unit column (`DifferenceInDifferences` only with `vcov_type="conley"`): a lookup of units in a Sparse column can return its fill value for a unit the lookup does not hold, which gave one unit another unit's treatment date. Any other Sparse column in these roles is passed on as it is and is not covered by this sentence. `event_study()` converts a Sparse unit column to ordinary storage before it calls the estimator, so this refusal does not apply there. The same conversion is applied to a Sparse time or `first_treat` column. It keeps the column's dtype, so it is exact only when the dtype holds every stored value and the fill value exactly: in a `float16` column, for example, a fill value of `2049` is written as `2048`, which can merge two units or move a cohort's adoption date. Rebuild such a column from the original values before calling `event_study()`. A column that mixes types, such as integers and strings in one `object` column, is not covered. This holds when identifiers are compared in the unit column's own dtype; an argument that names units in a different dtype is not covered. Seeded resampling draws from the same distribution after relabelling, not the same draws. This includes the cross-fitting folds of `DMLDiD`, so its estimates change too. When the donor weights of `SyntheticControl` are not unique (tied donors, or a treated unit that several mixes of donors match exactly), the labels decide which solution is reported (REGISTRY.md). `LWDiD` with `estimation_method="psm"` and `with_replacement=False` matches units in the order of their identifiers, so its ATT depends on their values and on how they sort (REGISTRY.md). | Holds, with the exceptions named |
| IC-08 | Row order is irrelevant (same note on seeded resampling). `DMLDiD` assigns its folds by row order with `panel=False`, and when its cluster or sampling unit is coarser than the unit. The default number of bins of `RDPlot` depends on row order when values of the running variable are tied (#1067). `ChangesInChanges` with covariates can depend on row order when outcomes are tied, where it warns about heavy ties (REGISTRY.md). A result table with one row per observation may follow the input order. | Holds, with the exceptions named |
| IC-09 | Duplicate unit-time rows are refused where the fit's method needs one row per unit and calendar period: a (unit, time) pair on more than one row raises `ValueError`, whether the rows are exact copies or differ. Every row with both keys present is checked, except the units `SyntheticControl` leaves out (neither the treated unit nor a donor); a missing outcome does not exempt a duplicate, and rows an estimator drops later (an earlier cohort in `HeterogeneousAdoptionDiD`, a zero-dose treated unit in `ContinuousDiD`) are checked too. Labels are compared as given: string labels that only collide after an estimator converts them are IC-13's concern. Not covered: fits that take a 0/1 post indicator (`ChangesInChanges`, `DifferenceInDifferences`, static `TwoWayFixedEffects`, the 2x2x2 `TripleDifference`), row-level regressions where several rows per unit and period are legitimate (event-study `TwoWayFixedEffects`), estimators that aggregate several rows per cell (`ChaisemartinDHaultfoeuille`), repeated cross-section modes (`panel=False`), and, until their support for repeated cross-sections with a group-level unit is decided (`TODO.md`), `ImputationDiD`, `SunAbraham`, `TwoStageDiD` and `WooldridgeDiD`. | Holds |
| IC-10 | Integer labels of any width, and floating-point columns holding integers, are accepted. On fit paths that do arithmetic on time or cohort labels, an integer column of any width (signed or unsigned, numpy, nullable, Arrow or Sparse, in either byte order) is converted to `int64` at entry, or to nullable `Int64` when it holds a missing value, and a floating-point column that is not native `float64` (`float16`, `float32`, big-endian, `longdouble`, nullable, Arrow or Sparse) to `float64`. Values never change, and results are those of the same data with `int64` or `float64` labels. Native `float64` labels are passed on as they are. Which values a label may take is in IC-11 to IC-15 and IC-19. | Holds |
| IC-11 | Time labels and treated-cohort labels at or above `2**53` in magnitude, or spanning `2**53` or more together, are refused. The never-treated markers of IC-15 are set aside before this check. | Holds |
| IC-12 | Dates are refused as labels: `datetime64`, `Period` and `timedelta` columns, also as Arrow columns or Python objects. Number the periods first (the year, or `4 * year + quarter`). The exception is the date selectors described below the table. | Holds |
| IC-13 | Every other non-numeric label column is refused: strings (digit strings are not converted), categoricals, booleans, complex numbers and `Decimal`. An `object` column whose non-missing values are all plain integers or floats is read as a numeric column. | Holds |
| IC-14 | Labels are points on a time axis: event-time horizons and `anticipation` are differences between labels. Unevenly spaced periods give a warning. `BaconDecomposition`, which has neither, does not warn, and `LPDiD` refuses periods that are not one apart. `ForecastedTreatmentEffects` refuses them too, up to the last period it uses. What an estimator does with a missing period is methodology (REGISTRY.md). `diagnose_design` with declared treated units in several adoption periods refuses unevenly spaced periods; `DesignLock.fit` on such a lock refuses them inside the locked window, and `reconcile` reports them for the data it is given. | Holds |
| IC-15 | Never-treated units are marked `0` or `+inf` in the cohort column, with the same results (mixing the two in a column that also names the clusters or sampling units is not covered); a missing or `-inf` cohort value is refused. `0` always means never-treated. A cohort of `0` is refused when the time axis has labels below `0`, where it could also be an adoption date: mark never-treated units `+inf` there. Finite cohort labels below `0` are accepted by `BaconDecomposition`, `ChainedDiD`, `ImputationDiD`, `SpilloverDiD`, `StackedDiD` and `TwoStageDiD`, and refused by the other estimators and by the design stage (`diagnose_design`, `DesignLock`); adding a constant to the time labels and the treatment dates removes them. `HeterogeneousAdoptionDiD`, which does no arithmetic on its cohort column, takes only `0` as the never-treated marker. | Holds |
| IC-16 | Objects built by hand, mutated after `fit`, produced by subclasses that override internals, or unpickled from another version are out of contract, except the pickle migrations `docs/migration-4.0.md` documents. | n/a |
| IC-17 | Estimator classes, or subclasses of them, that use a custom metaclass are out of contract with `FitLedger`. In a process that defines one, opening the first ledger and closing the last one, in any thread and for any estimator, carry no guarantee: they scan every estimator class and read, or for a wrapped class assign, its `fit` (and the shared `aggregate` of the staggered results classes), and a metaclass `__setattr__` that waits on another thread (for example on a lock that thread holds while it opens a ledger) can deadlock both. The same holds for an audit hook (`sys.addaudithook`) that opens a ledger, waits on another thread that does, or refuses `sys.monitoring.register_callback`, `sys._getframe` or `sys._current_frames`: the ledger can raise those events while holding its locks. In a project that records (`FitLedger.project_on()`), this applies to every process, from the import of diff-diff on, and so does a `sys.stderr` of your own that can block for good (for example one whose lock a thread held when the process was forked) or that waits on a thread importing diff-diff: the ledger writes its notice there with a fit, and the reason it records nothing while diff-diff is imported. A forked process that uses Python's own `sys.stderr` is covered: the ledger writes to its file directly there, without the stream's lock. | n/a |
| IC-18 | An object whose value changes from one read or conversion to the next (for example a `__float__`, `__array__`, `__iter__` or `__repr__` that counts its calls, anywhere inside a setting, an argument or the data) is out of contract with `FitLedger`. The ledger reads settings and arguments before `fit` does, so such a fit can see a different value than it would without a ledger. For `LinearRegression`, the ledger does not read objects of types that Python, NumPy and pandas do not define, which avoids the common cases; that is a precaution, not a guarantee. In a project that records, this applies to every fit. The same holds for a results object that another thread changes (for example with `WooldridgeDiDResults.aggregate`, which changes the result in place) while the ledger records a fit that takes or returns it: that fit's record, and the entry a later fit names for the object, can describe a different state than the one the fit used. | n/a |
| IC-19 | Time labels are present and finite on every row, and time labels and treated-cohort labels are whole numbers. Half periods and other fractional steps are refused: differences between fractional labels do not give exact horizons in floating point. Renumber them (`0.5` steps as `1, 2, 3, ...`). | Holds |
| IC-20 | Moving, replacing or linking the `.diff-diff` folder of a project, a folder inside it or a folder above it, while a process records to it, is out of contract with the project ledger. The recorder refuses links at and below `.diff-diff` before each write and never writes to a record file it did not create; a folder moved between that check and the write is not guarded against, since a program cannot rule that out on every platform. Renaming a file in `records` is out of contract too: the name carries the run's ID, by which other files refer to it. | n/a |
| IC-21 | A project ledger setting that a team commits to git (`FitLedger.project_on(shared=True)`) turns recording on in every clone, by design: the team's commit is the opt-in, and whoever runs the code in the clone does not confirm it again. The safeguards are that a new setting is not shared, the records stay on the machine and out of git, each recording process says so on stderr, and `DIFF_DIFF_LEDGER=off` turns it off. | Holds |
| IC-22 | Calling `FitLedger.project_on()` or `FitLedger.project_off()` in one thread while other threads of the process fit, start processes or call one of them, or from code that the ledger's notice runs (a `sys.stderr` of your own), is out of contract with the project ledger. Fits and child processes started while such a call runs may record to the project before or after it, or to none. A call refused because the notice is being written leaves the setting as it was. Calls from one thread are covered, unless `DIFF_DIFF_LEDGER=off` keeps the process out: after `project_on()` returns, the process records to that project, and after `project_on(path)` returns, so do the child processes it starts, except workers of a `multiprocessing` forkserver started before the call, which keep the server's environment. Other child processes choose their project as a new process would. A fit run from a callback that other code registered with `os.register_at_fork` is also out of contract: it can run before the ledger has set up the child. | n/a |
| IC-23 | A fit is out of contract, for every estimator, when a nonzero outcome, covariate, dose, weight or survey scale, or a nonzero quantity the method forms from them, is of a magnitude outside the range in REGISTRY.md, "Convention: range of the inputs" (about `1e-150` to `1e150`). The quantities meant are those that convention lists (ratios of weights, replicate estimates and their deviations, point estimates and standard errors) and coefficients, fitted values and counterfactuals, so inputs that are each inside the range can still give a fit outside it, also when the quantity belongs only to a target the method would withhold. What counts is the value the method defines for the data, not the one the code returned: an infinite standard error is a defect when the correct one is inside the range. Not meant: unit, time and cohort labels, which have their own clauses; variances and other second moments, which the range is chosen to keep representable; p-values, which can be far smaller; and values that are zero up to rounding, such as the residuals of an exact fit. Magnitude alone is not a reason for refusal at entry today (whether it should warn or refuse is open, `TODO.md`); the checks on dtype, finiteness and each feature apply as usual. IC-01 and IC-03 say which outcomes a fit takes, not that every finite value can be computed with: a fit outside the range may stop with an error or return a missing or inaccurate result. Where the method allows it, express the outcome and covariates in other units and convert the results back; keep the weights and variance multipliers of a survey design as they are. Where REGISTRY.md documents a wider range for an estimator (`PreTrendsPower`), that range applies. | n/a |
| IC-24 | A record of `FitLedger` that was edited after it was written (a file in `.diff-diff/records`, or an export) is out of contract, with one exception for `FitLedger.report()`. When the edit breaks a check of `verify()`, the section starts by saying that entries can be missing and gives the message of `verify()`; for a project it also names, by file and line, every line that no longer matches its own digest or is no line of a ledger. Nothing more is promised: which entries of such a record are listed, under which heading, and what the section shows for them can be wrong. An edit that also recomputes the digests cannot be detected. A last line that is cut off, as after a crash, is not an edit: the section says that it is incomplete and lists the entries before it, unless a longer copy of the file is there, which is then used. | Holds |
| IC-25 | `ImputationDiD` and `TwoStageDiD` refuse the `unit` or `time` column in `covariates`. Omit these columns because the fixed effects already account for them. A separately named copy is subject to the usual rules for absorbed covariates. | Holds |
| IC-26 | A treated unit whose dose is missing on every row leaves the estimation sample of `ContinuousDiD`, with a warning that counts such units, and the estimates equal those of the same fit with their rows absent. So do the standard errors, except under a survey design (`survey_design=`) without replicate weights: there the units stay in the variance design at weight zero, as sampled units outside the domain. A dose stated on any of the unit's rows is its dose. A never-treated unit needs none. | Holds |
| IC-27 | A covariate whose mean lies more than `1e5` of its standard deviations from zero gives a warning at entry that names it, and is not refused. A call that fits several times, such as `simulate_power`, names each such covariate once. Above that level results carry no guarantee: rounding hides the variation of the covariate, so estimates and standard errors can be wrong, or the fit can stop with an error. Subtract a constant from the covariate before the fit, for example its mean, in a new column, because the original may have another role in the fit, such as survey weight (with `WooldridgeDiD(method="ols", demean_covariates=False)`, whose effects are those at a covariate value of 0, this changes which value that is; if a user-supplied `DMLDiD` learner depends on the actual values of the covariate, for example through a cutoff, adapt it so that it computes the same features as before, or leave the covariate as it is). The mean and the standard deviation are those of the finite values in the rows with an observed outcome (and running variable) and a survey weight other than zero; rows an estimator leaves out for reasons of its own still count. One value far from the others, such as a 0 for a missing one, widens the spread and can keep the warning silent. A column that is constant, also up to rounding, gives no warning. Nor does a column whose spread is mainly between units, periods, cells or cohorts, although a much smaller spread within them can be lost in the same way. The check reads the full sample, not each replicate of a survey design with replicate weights: a covariate that is above the limit only under the weights of some replicates gives no warning, and the replicate standard error can be wrong. Exempt is `SyntheticControl`, which works with differences between the units' predictors. Known limitations below the limit are in REGISTRY.md, "Known limitation: covariates with an extreme level or scale". | Holds |
| IC-28 | Duplicate column names within `covariates` (and within each of `WooldridgeDiD`'s `exovar`, `xtvar` and `xgvar` arguments) are refused with `ValueError` before estimation. Remove repeated names before fitting (for example `list(dict.fromkeys(covariates))`). In `WooldridgeDiD`, naming the same column under two different covariate arguments (`exovar`, `xtvar`, `xgvar`) is accepted and enters once. This covers names given as a list or a tuple. | Holds |

IC-10 to IC-15 and IC-19 apply to fit paths that do arithmetic on time or cohort labels
(`t - g`, event-time horizons, an `anticipation` window). A path that only sorts labels and matches
them against periods the caller names, such as the event-study mode of
`TwoWayFixedEffects`, keeps its existing support for integer, date and string labels.
A temporal time column on such a path is guaranteed when it is a native `datetime64`
column (timezone-naive or timezone-aware) or a `timedelta64` column. Its named periods
(`reference_period`, `post_periods`, `PreTrendsPower` `pre_periods`) are guaranteed
when they are pandas `Timestamp` / `Timedelta` values, Python `datetime` / `timedelta`
values, or (for a timezone-naive `datetime64` or a `timedelta64` column) numpy values at
the column's own resolution (for example from `df[time].unique()`). A temporal selector
that matches no observed period is refused. Out of contract: numpy `datetime64`
selectors for a timezone-aware column (numpy datetimes carry no time zone; pass pandas
`Timestamp` values); an `object` column of Python `datetime` / `timedelta` values or of
values in more than one time zone (convert it first, for example with
`pd.to_datetime(col, utc=True)`); labels outside the pandas `Timestamp` range of the
installed pandas; numpy selectors in other units (a unit multiplier such as `2h`, or a
unit finer than a nanosecond); and dependency combinations pandas itself does not
handle (see `docs/dev-status.md`).

In the event-study mode of `TwoWayFixedEffects`, periods are ordered by value, or by the
declared category order when the time column is an ordered categorical (categories without
rows are left out of the fit; `HonestDiD` refuses periods that are then unevenly spaced
among the categories, see REGISTRY.md). Strings and unordered categoricals therefore sort alphabetically.

`ChaisemartinDHaultfoeuille`, `twowayfeweights`, `SyntheticDiD`, `SyntheticControl`, `TROP`,
`profile_panel`, `balance_panel`, `rank_control_units`, `summarize_did_data` and the placebo and
parallel-trends checks order periods the same way. `check_parallel_trends` fits slopes, so it needs
numeric periods or an ordered categorical, whose declared steps are the time scale.

The three parallel-trends checks (`check_parallel_trends`, `check_parallel_trends_robust`,
`equivalence_test_trends`) are diagnostics with their own rules, not those of the clauses above.
They leave out rows with a missing outcome, group or unit, and average several rows of a unit in
one period, each with a warning. They refuse a group column with values other than 0/1 or
booleans and, with `unit=`, a group that changes within a unit (REGISTRY.md, "Pre-treatment trend
checks").

`LWDiD` documents its own cohort and time-label convention in REGISTRY.md (dates, ordered
categoricals, and a missing cohort as a never-treated marker); IC-12, IC-13 and IC-15 do
not apply to it. Its label columns of a numeric dtype follow IC-11, IC-14 and IC-19; it checks
`object` columns itself.

The event study of `HeterogeneousAdoptionDiD` (more than two periods) also accepts
`datetime64` columns and ordered categoricals as periods and counts positions among them (REGISTRY.md); numeric periods
follow IC-10, IC-11, IC-14 and IC-19. `joint_pretrends_test`, `joint_homogeneity_test` and
`did_had_pretest_workflow` only order the periods. With `trends_lin=True` the fit and these three
do arithmetic on elapsed time, so IC-10 to IC-14 and IC-19 all apply: dates and ordered
categoricals are refused. A two-period fit does no arithmetic on its two labels.

`DurationDiD` reads its time column as the clock of a spell and checks it itself
(REGISTRY.md): an equally spaced numeric grid of any step, fractional steps and integers
above `2**53` included. IC-11 to IC-14 and IC-19 do not apply to it.

`ChainedDiD` reads a missing outcome as an unobserved unit-date: its method is built
for panels in which units are observed at different subsets of dates (REGISTRY.md,
ChainedDiD). This qualifies two clauses for it. Under IC-01, a column that needs
converting may hold missing values (`NaN`, `pd.NA`, `None`, `pd.NaT`), which become
`NaN`; under IC-03, missing outcomes are accepted. Infinite outcomes are refused in
every dtype. Rows are never dropped: the unit keeps its other dates and stays in the
population counts. Since this reading is the method rather than an approximation, it
gives no dedicated IC-03 warning; its own warnings, such as those on pair support,
still apply.

`CallawaySantAnna` and `DMLDiD` read a missing outcome as unobserved. Without a survey
design, a unit with no observed outcome in any period (with `panel=False`, a row whose
outcome is missing) leaves the estimation sample, and the fit equals the same fit with
those rows absent when every period keeps an observed outcome. The time axis is kept:
a period with no observed outcome stays on the grid (the absent-row fit would drop
it), the cells that need it are not estimated, and `DMLDiD`'s cross-fitting folds,
which depend on the calendar, can differ from the absent-row fit's. The exception
is `CallawaySantAnna(allow_unbalanced_panel=True)` when the rows with an observed
outcome form an unbalanced panel: it drops every missing-outcome row, as R does, so
such a period leaves the grid there. Under `base_period="universal"`, a cohort none of
whose units has an observed outcome at its base period (missing outcomes or absent
rows) is refused with `ValueError` (with a survey design, only outcomes with a positive weight count, and a cohort outside the domain is not checked; a `CallawaySantAnna` jackknife delete-one refit leaves such a cohort out instead). When the cohort's own units are observed at its base but none of its cells can be estimated (for example, no comparison unit is observed there), its reference cell is left out with a warning; a fit with no estimable cell at all still raises. A unit observed in some periods keeps its rows and
is left out of each cell that needs a missing outcome. The `CallawaySantAnna`
jackknife standard errors can still differ from the absent-row fit's when a single
cluster holds every observed outcome of some period: deleting that cluster drops the
period from the absent-row refit, which then warns that a base period moved, but not
from this one (`TODO.md`). With a survey design, a unit (row) with no observed outcome
stays in the design with zero weight, outside the estimation domain: estimates, cohort
masses and counts follow the observed units, while its strata and PSUs stay in the
variance, so the estimates and analytical standard errors equal the absent-row fit's
when every PSU, period and cohort keeps an observed unit (for `DMLDiD`, when the
cross-fitting folds and the weight scale its learners see are also unchanged; a seeded
bootstrap draws the same distribution, and the same draws only when the PSU order is
unchanged; see REGISTRY.md).
