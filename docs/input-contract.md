# Input contract

**Status: DRAFT (2026-12-01). Decisions locked with the maintainer on 2026-12-01; most
clauses are not yet enforced in code - see the Status column and the gap table.**

This document states which inputs the estimators guarantee correct results for, which
inputs they refuse, and which are outside any guarantee. It is an engineering contract
about data and objects at the library boundary. It is not methodology: what an estimator
computes, and why, lives in `docs/methodology/REGISTRY.md`.

It exists so that the boundary is decided once, in one place, rather than separately in
each estimator. Three readers use it:

- **Users** learn what data is supported (a user-facing page will be derived from it).
- **Developers** implement it in one shared canonicalize-and-validate step that every
  estimator calls, instead of per-estimator guards.
- **Reviewers** use it to tell an in-contract defect from an out-of-contract input.

## Terms

| Term | Meaning |
|------|---------|
| **Guaranteed** | The estimator returns results that meet its documented methodology. |
| **Refused** | The estimator raises before estimation, naming the column and the problem: `TypeError` for a column dtype, `ValueError` for data values or structure. Refusal is never silent and never partial. |
| **Out of contract** | No guarantee of any kind. Behavior may change without notice and is not a defect. |

Clause status:

| Status | Meaning |
|--------|---------|
| **Enforced** | Holds on main for every estimator probed (see Evidence). |
| **Partial** | Holds for some estimators; the gap table lists the rest. |
| **Intended** | Decided, not yet implemented anywhere. |

Clause IDs are permanent. A clause that is withdrawn keeps its ID and is marked retired;
IDs are never reused or renumbered. Any change to a clause is made by editing this file
in the PR that changes the behavior.

## Outcome column

| ID | Clause | Status |
|----|--------|--------|
| IC-01 | **Numeric dtypes are converted exactly.** An outcome of any real numeric dtype (bool; signed or unsigned integer of any width; `float16`/`float32`/`float64`; `longdouble`; pandas nullable `Int*`/`UInt*`/`Float*`/`boolean`) is converted to `float64` once at entry. The conversion must be exact: if any value changes on a round trip (an integer that `float64` cannot hold, such as `2**53 + 1`, or a `longdouble` carrying extra precision), the input is refused. An integer that `float64` holds exactly, such as `2**53 + 2`, is accepted. | Partial |
| IC-02 | **Non-numeric outcomes are refused.** String, object, categorical, datetime and timedelta outcome columns are refused. Strings that look like numbers are not coerced. | Partial |
| IC-03 | **Non-finite outcomes are refused.** `NaN`, `pd.NA` and `+/-inf` in the outcome are refused with the count of offending rows. Rows are never dropped on the user's behalf: handling missing outcomes is a modelling choice the user makes before calling `fit`. | Partial |
| IC-04 | **Unit equivariance.** For linear estimators, replacing `y` by `c * y` (`c > 0`, with the inputs and the rescaled results all representable in the `float64` normal range) multiplies the point estimates and standard errors by `c` and leaves t-statistics, p-values and numerical diagnostics (convergence, conditioning and fallback warnings) unchanged, up to floating-point rounding. An advisory that depends on the outcome's support, such as a notice that the outcome looks binary, may change. No absolute tolerance or threshold may depend on the outcome's units. The guarantee covers linear estimation paths only. Nonlinear fits (`WooldridgeDiD` with a Poisson or logit link) are outside it, whether or not a particular one happens to be equivariant. | Partial |
| IC-05 | **Level shifts.** For linear estimators, replacing `y` by `y + k` leaves point estimates and standard errors unchanged to the precision `float64` permits. This is guaranteed while `abs(mean(y)) / sd(y) <= 1e9`; beyond that the estimator warns that the outcome's level limits numerical accuracy. The ratio is not evaluated for a constant outcome, identified by `min(y) == max(y)` rather than by a computed standard deviation (which can come out tiny but positive for a nonzero constant): such an outcome, whether all zeros or a nonzero constant, gets no level warning and is handled by IC-06 alone. | Intended |
| IC-06 | **Noiseless outcomes give NaN inference.** When a standard error is indistinguishable from rounding error relative to the outcome's scale (a constant or exactly deterministic outcome), the point estimate is returned and every inference field (SE-derived t-statistic, p-value, confidence interval) is `NaN`, with a warning. The rule is defined once and applied on every inference path: analytical inference through `safe_inference()` and its batch form, and bootstrap inference (percentile intervals, bootstrap p-values and simultaneous confidence bands, which do not pass through `safe_inference()`). A row the rule excludes takes no part in calibrating a simultaneous band, and its own band is `NaN`. It is the same on both backends. Rows that are `NaN` by construction, such as a normalized reference period, are unaffected. | Intended |

## Unit identifiers and rows

| ID | Clause | Status |
|----|--------|--------|
| IC-07 | **Unit identifiers are labels only.** A unit column of a single dtype is accepted (integers of any width and magnitude, floats, strings). Point estimates and analytical inference do not depend on the identifiers' values, dtype or ordering. A seeded resampling procedure (bootstrap, permutation) draws from the same distribution after relabelling, but is not guaranteed to reproduce the same draws. | Enforced |
| IC-08 | **Row order is irrelevant.** Point estimates and analytical inference do not depend on the order of rows in the input. The note on seeded resampling in IC-07 applies. | Enforced |
| IC-09 | **Duplicate unit-time rows are refused** by every fit path whose input grain is one observation per unit and calendar period. Two kinds of fit path are not covered: those that take a 0/1 post indicator instead of a calendar column (`DifferenceInDifferences`, static `TwoWayFixedEffects`), where several rows per unit and indicator value are legitimate; and those that accept several observations per unit-period cell and aggregate them (`ChaisemartinDHaultfoeuille`). | Partial |

## Time and cohort labels

These clauses cover the time column and the cohort column (`first_treat` or equivalent).

**Scope.** IC-10 to IC-14 apply to fit paths that do arithmetic on labels: those that take a
cohort column and form `t - g`, event-time horizons or an `anticipation` window. A fit path
that only sorts the time labels and matches them against periods the caller names
(`post_periods`, `reference_period`), such as the event-study mode of `TwoWayFixedEffects`,
is outside IC-10 to IC-14. It keeps its existing support for integer, `datetime64`, `Period`
and string labels. String labels are sorted lexically on such a path,
an assumption REGISTRY.md documents under `HonestDiD` ("Note (string calendar labels)").

| ID | Clause | Status |
|----|--------|--------|
| IC-10 | **Integer labels of any width.** Integer dtypes of any width and signedness, and `float64` columns holding integer values, are accepted and converted to `int64` at entry. The never-treated marker (IC-15) is identified before this conversion, so `+inf` in a float cohort column survives it. | Partial |
| IC-11 | **Label magnitude and span.** Labels above `2**53` in magnitude are refused, and so is a label set whose span (largest minus smallest, across the time labels and the treated-cohort labels) exceeds `2**53`, so that every label and every difference between two labels is exact. Labels beyond the magnitude bound will be supported once labels are mapped to small integers at entry (a spacing-preserving offset, applied to time and treated-cohort labels together after the never-treated units are identified; see IC-15); until then refusal is the contract. A span beyond `2**53` stays refused, since an offset does not shrink it. The magnitude check, the span check and the offset apply to the time labels and the treated-cohort labels only: both never-treated markers (`0` and `+inf`) are identified and set aside first, so that wherever both markers are accepted a panel is handled the same whichever one it uses. IC-15 decides where `0` is accepted: it is refused on a time axis with labels below `0`. The mapping is internal: period arguments given in label units (`post_periods`, `reference_period`) are mapped the same way, results report the caller's original labels, and horizons and `anticipation` stay in label units. | Intended |
| IC-12 | **Date-typed time columns.** On the fit paths in scope, `datetime64` and `Period` time columns are refused. They will be supported together with IC-11 (mapped to a period index at a declared frequency); until then refusal is the contract. | Partial |
| IC-13 | **String time labels are refused** on the fit paths in scope. Differences between strings are undefined (see IC-14). | Partial |
| IC-14 | **Labels are points on a time axis.** The difference between two labels is elapsed time in label units. Event-time horizons and `anticipation` are expressed in label units. When the observed periods are not evenly spaced, the estimator warns that horizons and anticipation are label differences and that encoded labels (`YYYYQ`, `YYYYMM`) must be recoded to an index at their own frequency that keeps real gaps (for quarters, `4 * year + quarter`). Recoding to consecutive integers is not the remedy: it erases a genuinely missing period and changes horizons and anticipation eligibility. Even spacing with a step other than 1 (biennial data) does not warn. Which periods a particular estimator needs in order to estimate, and what it does when one is missing, is methodology: it is defined per estimator in `docs/methodology/REGISTRY.md`, not here, and this contract does not change it. | Partial |
| IC-15 | **Never-treated marker.** In an integer or float cohort column, never-treated units are marked with `0` or `+inf`. A missing cohort value (`NaN`, `pd.NA`) is refused, with a message stating how many units are affected and how to mark them never-treated: a missing value may mean the treatment date is unknown, and such units must not enter the comparison group by default. `0` is reserved: a cohort value of `0` always means never-treated, so an adoption at label `0` cannot be expressed. When the time axis has labels below `0`, a cohort value of `0` could be a real mid-panel adoption and is refused as ambiguous, with a message to shift the axis to positive labels and to mark never-treated units `+inf`. A panel whose first label is `0` is accepted; a unit that adopts in that first period must not be coded `0`. Finite cohort labels below `0` are refused, with the same message, until the label mapping of IC-11 lands. That mapping identifies the never-treated units first and then applies one gap-preserving offset to the time labels and the treated-cohort labels together, so that every treated cohort keeps its exposure and its pre-treatment periods; from then on negative cohort labels are supported. `0` stays reserved after the mapping lands. The marker for date-typed cohort columns is decided when IC-12 support lands. | Partial |

## Objects

| ID | Clause | Status |
|----|--------|--------|
| IC-16 | **Object integrity is out of contract.** Results and estimator objects that were constructed by hand, mutated after `fit`, produced by subclasses that override internals, or unpickled from a different library version are out of contract. The exception is a pickle migration the library documents: `docs/migration-4.0.md` states which 3.x results pickles load under 4.x and which do not. | n/a |

## Not yet covered

No clause exists yet for the following; they are neither guaranteed nor refused by this
document until one is added:

- Parameter bounds (`alpha`, power targets, bootstrap draw counts).
- Covariate columns, weights and survey-design columns, cluster identifiers.
- Missing unit identifiers or time labels; a cohort value that varies within a unit.
- Unit columns that mix types (integers and strings): `EfficientDiD`, `ImputationDiD` and
  `SunAbraham` raise an unrelated `TypeError` today.
- `LWDiD`, which documents its own cohort and time-label convention in REGISTRY.md (the
  `LWDiD` section, "Note (cohort encodings ...)": datetime and `Period` scales;
  `NaN`/`NaT` as never-treated). It has not been probed,
  and reconciling it with IC-12 and IC-15 is open.
- Treatment-indicator and post-indicator columns (`DifferenceInDifferences`,
  `TwoWayFixedEffects`).
- Non-integer numeric time labels.
- The 19 estimators that have not been probed (see Evidence).

## Gaps on main

Behavior on main that does not yet meet a clause. "Silent" means no error and no warning
that describes the problem. All of these are scheduled to be closed by the shared
boundary rather than by per-estimator guards.

| Clause | Estimator(s) | Behavior today | Silent |
|--------|--------------|----------------|--------|
| IC-01 | `CallawaySantAnna` | Unsigned outcomes give a wrong ATT (`uint8`: relative difference 2 from the `float64` result) | Yes |
| IC-01 | `CallawaySantAnna` | Nullable `Int64`/`Float64` and `bool` outcomes raise an unrelated `TypeError`; `float16` differs by 2e-4 | No / Yes |
| IC-01 | all | No exactness check on conversion | Yes |
| IC-02 | `DifferenceInDifferences`, `TwoWayFixedEffects`, `SunAbraham`, `StackedDiD`, `WooldridgeDiD` | Digit strings and object columns are coerced and fitted | Yes |
| IC-03 | `CallawaySantAnna` | Has no dedicated upfront check for non-finite outcomes, so they are not refused and the result depends on the estimation route and on the data. In one probe on the default panel path, an isolated `NaN` and an isolated `inf` in the same cell both raised the unbalanced-panel warning and then entered the comparison differently: with `NaN` the affected unit was excluded and the cohort-time estimate stayed finite; with `inf` the affected `ATT(g,t)` was `NaN`, with a skipped-cell warning, and the overall ATT was computed from the remaining cells. The overall ATT was 1.811 with `NaN` and 1.859 with `inf`. Refusing instead is a user-visible change and needs a deprecation path | Varies by route and data |
| IC-03 | `ImputationDiD`, `TwoStageDiD` | `NaN`: all-NaN result after a solver non-convergence warning. `inf`: finite estimates with only a numpy warning | Yes (`inf`) |
| IC-04 | `ImputationDiD`, `TwoStageDiD` | Absolute solver tolerance: ATT off by 6e-6 at `y * 1e-6` and by 28% at `y * 1e-12` | Yes |
| IC-04 | `EfficientDiD` | Falls back to uniform weights at `y * 1e-6` and `y * 1e12`: ATT moves 2%, SE 21% | Warned |
| IC-04 | `TwoWayFixedEffects`, `SunAbraham`, `WooldridgeDiD` | The shared demeaning routine uses an absolute tolerance (`1e-08`): at `y * 1e12` it warns that it did not converge, although the results are unchanged | No (spurious warning) |
| IC-05 | all | No warning at any level; relative error reaches 1e-3 (`DifferenceInDifferences`) at `y + 1e12` | Yes |
| IC-06 | `ImputationDiD`, `TwoStageDiD` | Exact null with no noise: p = 7.5e-7 and p = 0 | Yes |
| IC-06 | `DifferenceInDifferences`, `StackedDiD` | Constant outcome: p = 1e-33 on the Rust backend against 0.075 on Python (`DifferenceInDifferences`); p = 0.03 (`StackedDiD`) | Yes |
| IC-06 | `TwoWayFixedEffects` | Exact null with no noise: p = 0.71 on Rust against 0.28 on Python | Yes |
| IC-06 | bootstrap inference | The bootstrap path guards an exactly constant draw distribution only; draws that differ at rounding level give a finite interval and p-value | Yes |
| IC-09 | `SunAbraham`, `ImputationDiD`, `TwoStageDiD`, `WooldridgeDiD` | Duplicate unit-time rows are fitted | Yes |
| IC-09 | `CallawaySantAnna` | Raises, but with a raw pandas reshape error | No |
| IC-10 | `SunAbraham`, `StackedDiD` | `uint8` time labels raise misleading errors | No |
| IC-11 | `EfficientDiD` | Labels near `2**62`: ATT 1.58 instead of 2.05 | Yes |
| IC-11 | `SunAbraham`, `StackedDiD` | Labels above `2**53`: `NaN` result with a warning; unrelated `ValueError` | No |
| IC-11 | `SunAbraham` | Horizons beyond `2**53` (time labels near `-2**53` with cohort `2`): adjacent horizons are not separable and a column is dropped as rank-deficient | Warned |
| IC-11 | the other 4 cohort-based estimators probed | Labels above `2**53` are fitted correctly today; refusal is a temporary tightening until label mapping lands | - |
| IC-12 | `ImputationDiD`, `TwoStageDiD` | `datetime64` time with `NaT` never-treated units: those units are read as always-treated and a different estimate is returned | Warned, misleadingly |
| IC-13 | 6 of the 7 cohort-based estimators probed | String years are accepted and fitted (`WooldridgeDiD` raises a `TypeError`) | Yes |
| IC-14 | the 7 cohort-based estimators probed, under default settings | No general warning on uneven spacing was seen in any of the default fits. Because labels are treated as elapsed time, encoded labels such as `YYYYQ` yield horizons and anticipation windows that are not in periods; that is a consequence of the label-difference behavior observed in the focused probes (see Evidence), not a separately probed result. (estimator-specific handling of missing periods, such as the complete-window rule of `StackedDiD`, is separate and documented in REGISTRY.md) | Yes |
| IC-15 | `ImputationDiD`, `TwoStageDiD` | `NaN` cohort is read as never-treated | Yes |
| IC-15 | `WooldridgeDiD` | `NaN` cohort is filled with 0 | Warned |
| IC-15 | `CallawaySantAnna`, `SunAbraham`, `ImputationDiD`, `EfficientDiD` (the 4 checked) | A cohort that adopts at label `0` is read as never-treated, including when the never-treated units are marked `+inf`: 20 treated units joined the comparison group and the ATT changed | Yes |
| IC-15 | `CallawaySantAnna`, `SunAbraham`, `EfficientDiD`, `WooldridgeDiD` | A cohort with a negative label (periods `-3` to `3`, cohorts `-1`, `1` and `+inf`) is dropped or misread: ATT 5.48 against 3.98 after shifting time and treated-cohort labels by `+4` (`CallawaySantAnna`). `ImputationDiD` and `TwoStageDiD` give the same ATT either way | Yes |
| IC-15 | `CallawaySantAnna` | Warns when the documented `+inf` marker is used (it recodes it to `0`) | No (spurious warning) |

## Evidence

The statuses and the gap table come from a probe matrix run on main at `73395a85`
(diff-diff 4.1.0, numpy 2.5.5, pandas 3.1.2, scipy 1.18.1) on both backends: 46 input
variations of one seeded balanced staggered panel, each compared with the `float64`
baseline, for `DifferenceInDifferences`, `TwoWayFixedEffects`, `CallawaySantAnna`,
`SunAbraham`, `ImputationDiD`, `TwoStageDiD`, `StackedDiD`, `EfficientDiD` and
`WooldridgeDiD`.

`DifferenceInDifferences` and `TwoWayFixedEffects` were fitted on their static post-indicator
path, which does not read the time column, so the time-label and cohort-label probes say
nothing about them; their event-study mode was not probed. The label results therefore
rest on the 7 cohort-based estimators.

Limits of that matrix: one data-generating process, default estimator settings, the
headline ATT, SE and p-value only, no covariates, survey designs or bootstrap, and 9 of
the 28 estimator classes.

Focused probes outside the matrix, each on a subset of those estimators:

- event-study horizons under biennial labels and with a missing year (`SunAbraham`,
  `WooldridgeDiD`), and `anticipation` of 0, 1 and 2 under annual and biennial labels
  (`CallawaySantAnna`, `ImputationDiD`): horizons and anticipation were label differences
  in each;
- `SunAbraham` with horizons beyond `2**53`; `WooldridgeDiD` on a binary outcome and on
  twice that outcome;
- an adoption at label `0`, and a cohort with a negative label, each compared with the
  same panel after a common shift of time and treated-cohort labels;
- unit identifiers of mixed type;
- a seeded bootstrap in `CallawaySantAnna` (199 draws) before and after
  relabelling the units;
- the shared bootstrap statistics helper on draws that differ only at rounding level
  (SE 2.2e-16, a finite interval and p = 0.005, with no warning).

"Enforced" therefore means "held for the 9 estimators probed". The metamorphic test suite that accompanies the shared boundary replaces these probes as
the standing evidence and extends them to every estimator.
