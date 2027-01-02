"""
Design diagnosis on the user's own data.

Before analysing a difference-in-differences study, :func:`diagnose_design`
takes an *untreated* panel, repeatedly assigns placebo treatments that follow a
declared design (how many units, which adoption periods), optionally adds a
known effect to the placebo-treated observations, fits each candidate
estimator, and reports per estimator how often it rejects when nothing
happened (size), how often it rejects an injected effect (power), and the
bias, RMSE and coverage of its estimates.

The run is outcome-blind: no real treatment effect is ever estimated. When a
real treatment column is supplied, every period from the earliest real
adoption onward is dropped before anything else happens.

Placebo treatment is assigned at random, so the diagnosis tests inference
(size, power) on the panel's own error structure. It does not test parallel
trends.

When the treated units are declared (``treated_units``), the units are fixed
and a placebo adoption date is moved through the history instead, following
Doudchenko, Gilinson, Taylor and Wernerfelt (2019). Those runs test how the
declared set behaved before treatment together with inference; placebo dates
that share data are dependent, so their size check rules out gross
over-rejection only. A second check therefore assigns the same number of units
at random, which tests the standard errors at that number of treated units,
and an estimator has to pass both. A rollout in waves is declared with one
list of units per adoption period; the whole schedule then moves through the
history with the gaps between its waves unchanged. This mode is experimental.

:meth:`DesignDiagnosisResults.lock` records one estimator and its
configuration as a :class:`DesignLock`. When several estimators were compared
it first reruns the chosen one alone and reports that run: with new placebo
draws, or with declared treated units on the same placebo dates and a new
random-units check (the dates are the panel's own history).
:meth:`DesignLock.reconcile` checks the analysis that was finally run against
the lock.

With a :class:`~diff_diff.FitLedger` recording, both steps leave an entry, and
``FitLedger.report(lock=...)`` says which recorded fit is the locked analysis.

References
----------
Bertrand, M., Duflo, E., & Mullainathan, S. (2004). "How Much Should We Trust
    Differences-in-Differences Estimates?" Quarterly Journal of Economics,
    119(1), 249-275.

Blair, G., Cooper, J., Coppock, A., & Humphreys, M. (2019). "Declaring and
    Diagnosing Research Designs." American Political Science Review, 113(3),
    838-859.

Coglianese, J., & Fang, J. A. (2026). "An Evaluation of Difference-in-Differences
    Methods Using Placebo Event Studies." Finance and Economics Discussion Series
    2026-045, Board of Governors of the Federal Reserve System.

Mizushima, Y., & Powell, D. (2025). "Inference with Modern
    Difference-in-Differences Methods." SSRN working paper 5221387.
"""

import copy
import dataclasses
import hashlib
import inspect
import json
import math
import textwrap
import warnings
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import (
    Any,
    Callable,
    Dict,
    FrozenSet,
    List,
    Mapping,
    Optional,
    Sequence,
    Set,
    Tuple,
    Union,
)

import numpy as np
import pandas as pd

from diff_diff import _input_boundary, _ledger_report
from diff_diff._input_boundary import _decode_encoded_arrow, _outcome_to_float64
from diff_diff._treated_support import ESTIMATED_COHORTS_ATTR
from diff_diff.fit_ledger import _user_helper
from diff_diff.power import (
    SimulationMDEResults,
    SimulationPowerResults,
    simulate_mde,
    simulate_power,
)
from diff_diff.results_base import Diagnostic, EventStudyResults
from diff_diff.utils import rounding_screen_off, safe_inference, stacklevel_outside_package

__all__ = [
    "diagnose_design",
    "DesignDiagnosisResults",
    "DesignLock",
    "DesignReconciliationResults",
    "DESIGN_LOCK_SCHEMA_VERSION",
]

DESIGN_LOCK_SCHEMA_VERSION = "1.4"

# Estimators that need one common post indicator (common timing only).
_COMMON_TIMING_ESTIMATORS = ("DifferenceInDifferences", "TwoWayFixedEffects")
# Estimators driven by a first-treatment-period column (common or staggered).
_STAGGERED_ESTIMATORS = (
    "CallawaySantAnna",
    "SunAbraham",
    "ImputationDiD",
    "TwoStageDiD",
    "StackedDiD",
    "EfficientDiD",
)
_SUPPORTED_ESTIMATORS = _COMMON_TIMING_ESTIMATORS + _STAGGERED_ESTIMATORS

# Input contract IC-11: labels are below this in magnitude.
_LABEL_LIMIT = 2**53

_FIRST_TREAT_COLUMN = "_placebo_first_treat"
_TREATED_COLUMN = "_placebo_treated"
_POST_COLUMN = "_placebo_post"
_PLACEBO_COLUMNS = (_FIRST_TREAT_COLUMN, _TREATED_COLUMN, _POST_COLUMN)

# fit() keywords a caller may not pass: each would bypass or contradict the
# placebo columns this module supplies.
_REFUSED_FIT_KEYS = (
    "data",
    "outcome",
    "unit",
    "time",
    "first_treat",
    "treatment",
    "post",
    "formula",
    "post_periods",
    "survey_design",
)

# The exception classes simulate_power treats as data-dependent replicate
# failures (diff_diff/power.py). Anything else is a programming error and
# propagates.
_DATA_DEPENDENT_ERRORS = (
    ValueError,
    np.linalg.LinAlgError,
    KeyError,
    RuntimeError,
    ZeroDivisionError,
)

_PREFLIGHT_ATTEMPTS = 5
_MAX_LOST_SHARE = 0.10
_MIN_PRE_PERIODS = 2
_MAX_ERROR_MESSAGES = 5

# Candidates whose placebo event study is recorded under event_study=True: the
# classes whose aggregate("event_study") container PreTrendsPower admits.
_EVENT_STUDY_ESTIMATORS = ("CallawaySantAnna", "StackedDiD")
# Attribute of a placebo event study that holds, per placebo draw, each
# pre-period coefficient over its own reported standard error (absolute
# value). PreTrendsPower counts the pre-trend test's rejections from it for
# whichever pre-periods it is asked to plan (see _placebo_pretest_rate).
_PRETEST_RECORD = "_placebo_pretest"
# Attribute of a placebo event study that holds the event-study container of
# every placebo draw behind it, and how many no-effect replicates never became
# one. HonestDiD.power_by_M runs on those containers (see _placebo_draw_record).
_PLACEBO_DRAWS = "_placebo_draws"
# The placebo covariance is not reported when its smallest eigenvalue is at or
# below this multiple of its largest (the near-singularity threshold
# results_base._validate_vcov_subblock applies when allow_singular=False).
_RANK_TOLERANCE = 1e-10
# The estimand label of a placebo event-study surface (EventStudyResults.estimand).
_PLACEBO_ESTIMAND = "placebo"
# Attribute of a placebo event study of declared treated units (placebo dates)
# that holds the window of each fit (n_pre + n_post periods). Its presence
# marks a dates surface: consumers count planned power over the dates and use
# the effective number of dates (see _effective_dates).
_PLACEBO_WINDOW = "_placebo_window"
# Attribute of a dates surface that holds the estimator's label, the verdict
# of its two size checks and, when one failed, why. Planned power is withheld
# for a declared set whose size check failed (see _size_withheld_message).
_PLACEBO_SIZE = "_placebo_size"

# Printed by both summaries: what a placebo diagnosis does and does not test.
_SCOPE_LINES = (
    "Placebo treatment is assigned at random, so these runs test inference",
    "(size, power) on this panel's error structure, not parallel trends.",
)

# Printed instead when the treated units were declared (placebo dates).
_DATES_SCOPE_LINES = (
    "The treated units are fixed and the placebo date moves through the history,",
    "so the placebo-date check reflects how this set behaved before treatment as",
    "well as inference; dates that share data are not independent, so it rules",
    "out gross over-rejection only. The random-units check assigns the same",
    "number of units at random and tests the standard errors at that count.",
    "'Size OK' needs both. Random units are typical sets: declared units that",
    "differ from the others (more variable outcomes, say) can reject more often",
    "than either check shows. If this set was chosen by comparing sets on this",
    "same history, the rates and the MDE are in-sample and optimistic: choose on",
    "the earlier part of the history and diagnose on the later part, up to the",
    "launch. 'Size OK' describes these placebo runs and does not vouch for the",
    "campaign: a set chosen for its recent results can pass both checks and still",
    "find effects that are not there far too often (see 'Recent gap' above).",
    "Experimental: this mode may change in a later release.",
)

# Declared treated units: a size check whose bound reaches this rate cannot
# rule out a gross failure, so the check fails (and too short a history is
# refused before any fit).
_MAX_DATES_BOUND = 0.5
# Declared treated units: the bound of the random-units check must lie below
# this multiple of alpha, so that a test rejecting that many times as often as
# it should is able to fail.
_UNITS_BOUND_FACTOR = 2.0
# Declared treated units: how much choosing among several estimators on the
# same placebo dates can overstate the chosen one's realized power, in
# percentage points: the largest upper 95% bound across the cells of
# benchmarks/python/placebo_dates_lock.py (one adoption period, 2 points) and
# benchmarks/python/placebo_dates_rollout.py (two, 6 points). The lock's rerun
# cannot redraw the dates, so its warning quotes this figure.
_DATES_SELECTION_PP = 6
# DesignLock fields that only a lock of declared treated units has. They are
# None otherwise, and left out of the lock's JSON and digest when None, so a
# lock of random assignment keeps the schema-1.0 keys.
_DECLARED_LOCK_FIELDS = ("treated_units", "n_pre", "period_sha256", "size_checks")
# Further DesignLock fields that are left out when None, each with its own rule.
_OPTIONAL_LOCK_FIELDS = ("treated_periods", "recent_gap", "estimand")
# The effect injected to check a minimum detectable effect lies this far (in
# relative terms) above the value read from the no-effect intervals, past the
# interval endpoint that sits exactly on zero at that value.
_MDE_CHECK_MARGIN = 1e-6


# ---------------------------------------------------------------------------
# Results container
# ---------------------------------------------------------------------------


@dataclass
class DesignDiagnosisResults(Diagnostic):
    """
    Results of :func:`diagnose_design`.

    Attributes
    ----------
    power_results : dict
        Label -> list of :class:`~diff_diff.SimulationPowerResults`, one per
        entry of ``effect_sizes``. The first entry is the no-effect run, so
        its ``rejection_rate`` is the estimator's size on this design.
    mde_results : dict
        Label -> :class:`~diff_diff.SimulationMDEResults` for every estimator
        whose minimum-detectable-effect search ran. Empty when
        ``treated_units`` was given: the minimum detectable effect is then
        read from the no-effect intervals and no search runs.
    estimators : dict
        Label -> an unfitted copy of the estimator as configured.
    size_controlled : dict
        Label -> whether the estimator passed the size check at effect 0: at
        most 10% of the replicates lost, and a no-effect rejection rate of at
        most ``1.5 * alpha``, or ``alpha`` plus 1.96 Monte Carlo standard
        errors where that is higher (with few replicates scored). When
        ``treated_units`` was given, whether it passed both the placebo-date
        check and the random-units check (``summary()`` shows each).
    n_nan_inference : dict
        Label -> list aligned with ``effect_sizes``: replicates excluded
        because the fit returned non-finite inference.
    mde : dict
        Label -> minimum detectable effect, NaN when not reported.
    effect_sizes : list of float
        The effects actually run: 0 first, then the requested non-zero values.
    alpha : float
        Significance level of the tests.
    target_power : float or None
        Target power of the minimum-detectable-effect search.
    outcome, unit, time : str
        Column names used.
    first_treat : str or None
        Real first-treatment column used to truncate the panel. ``None`` means
        the caller declared the panel untreated; that was not verified.
    treatment_fraction : float or None
        Declared share of treated units, when given.
    n_treated : int
        Number of placebo-treated units per replicate (the number of declared
        units when ``treated_units`` was given).
    cohort_periods : list
        Declared adoption periods (values of the ``time`` column).
    resample_units : bool
        Whether units were resampled with replacement in each replicate.
        Always False when ``treated_units`` was given.
    estimator_kwargs : dict
        Extra ``fit()`` keywords applied to every estimator.
    seed : int
        Seed of the placebo draws (resolved to a concrete value). When
        ``treated_units`` was given it seeds the draws of the random-units
        check; the placebo dates are enumerated, not drawn.
    treated_units : list or None
        The declared treated units, when the diagnosis moved a placebo date
        through the history of a fixed set; ``None`` when placebo-treated
        units were drawn at random. A plain list also when the units were
        declared per adoption period: it is then ordered by period.
    treated_periods : list or None
        The adoption period of each entry of ``treated_units``, when several
        adoption periods were declared; ``None`` otherwise.
    n_pre : int or None
        Periods before the placebo date in each fit, when ``treated_units``
        was given. With several adoption periods, before the first one.
    recent_gap : dict or None
        The declared units' average outcome minus the other units' average:
        ``"recent"`` over the last ``n_pre`` periods of the panel and
        ``"earlier"`` over the periods before them (all adoption periods
        together); ``None`` when placebo-treated units were drawn at random
        or a gap is too large for a floating-point number. If the gap went
        back to its earlier level by itself, a plain 2x2 DiD on all ``n_pre``
        pre-periods would move by about ``earlier - recent`` without any
        effect; an estimator with another baseline can move differently. A
        description of the panel, not a test.
    n_units, n_periods, n_obs : int
        Shape of the panel actually used.
    n_dropped : int
        Rows removed by truncating at the earliest real adoption.
    data_sha256 : str
        Fingerprint of the panel actually used.
    data_columns : list of str
        Columns the fingerprint covers.
    time_periods : list
        Period values of the panel actually used.
    event_study : bool
        Whether placebo event studies were requested.
    event_study_results : dict
        Label -> :class:`~diff_diff.EventStudyResults`, the placebo event
        study of each ``CallawaySantAnna`` or ``StackedDiD`` estimator for
        which one could be recorded; empty when ``event_study`` is False.
        Its ``att`` column is the mean of the no-effect replicates'
        event-study coefficients, ``vcov`` their sample covariance across the
        replicates, and ``se`` the square root of its diagonal: the spread of
        one fit's coefficient, which is what a single fit's standard error
        should equal. ``t_stat``, ``p_value`` and the interval compare that
        mean with that spread; they are not inference on an effect, and the
        error bars of a plot of the surface show the spread. The surface
        carries ``estimand="placebo"``. Pass this object (or one entry) to
        :class:`~diff_diff.PreTrendsPower` for planned pre-trend power.
    """

    power_results: Dict[str, List[SimulationPowerResults]]
    mde_results: Dict[str, SimulationMDEResults]
    estimators: Dict[str, Any]
    size_controlled: Dict[str, bool]
    n_nan_inference: Dict[str, List[int]]
    mde: Dict[str, float]
    effect_sizes: List[float]
    alpha: float
    target_power: Optional[float]
    outcome: str
    unit: str
    time: str
    first_treat: Optional[str]
    treatment_fraction: Optional[float]
    n_treated: int
    cohort_periods: List[Any]
    resample_units: bool
    estimator_kwargs: Dict[str, Any]
    seed: int
    n_units: int
    n_periods: int
    n_obs: int
    n_dropped: int
    data_sha256: str
    data_columns: List[str]
    time_periods: List[Any]
    event_study: bool = False
    # Excluded from ==: the surfaces hold arrays, on which dataclass equality
    # raises.
    event_study_results: Dict[str, EventStudyResults] = field(default_factory=dict, compare=False)
    treated_units: Optional[List[Any]] = None
    n_pre: Optional[int] = None
    treated_periods: Optional[List[Any]] = None
    recent_gap: Optional[Dict[str, Any]] = None
    # The configuration as diagnosed (lock() refuses one that was changed
    # afterwards) and the labels lock() has rerun.
    _classes: Dict[str, type] = field(default_factory=dict, repr=False, compare=False)
    _params: Dict[str, Dict[str, Any]] = field(default_factory=dict, repr=False, compare=False)
    _fit_keywords: Optional[Dict[str, Any]] = field(default=None, repr=False, compare=False)
    _rerun_labels: List[str] = field(default_factory=list, repr=False, compare=False)
    # Per label, how its placebo event study was reduced: draws used, draws
    # excluded, the reported-SE ratio per pre-period, and how often a
    # pre-trend test over all pre-periods rejected in the no-effect draws
    # against the rate the power formula assumes.
    _event_study_checks: Dict[str, Dict[str, Any]] = field(
        default_factory=dict, repr=False, compare=False
    )
    # Declared treated units only. Per label, the effective number of placebo
    # dates behind the size check: the dates scored over the window length.
    _n_effective: Dict[str, float] = field(default_factory=dict, repr=False, compare=False)
    # Declared treated units only. Per label, the no-effect cell of the
    # random-units check, and whether each of the two checks behind
    # ``size_controlled`` passed ({"dates": bool, "units": bool}).
    _units_cells: Dict[str, Any] = field(default_factory=dict, repr=False, compare=False)
    _size_checks: Dict[str, Dict[str, bool]] = field(
        default_factory=dict, repr=False, compare=False
    )
    # Per label, the limit each size check used (``_size_bound`` when the
    # diagnosis ran): {"no_effect": float} under random assignment, {"dates":
    # float, "units": float} with declared treated units; NaN when nothing was
    # scored. Empty on a diagnosis pickled by an earlier version, whose
    # verdicts were made under the rule of that version: the limits are then
    # not shown rather than recomputed under today's rule.
    _size_bounds: Dict[str, Dict[str, float]] = field(
        default_factory=dict, repr=False, compare=False
    )
    # Declared treated units only. Per label with a reported MDE, the same
    # value read from the more recent half of the scored placebo dates.
    _recent_mde: Dict[str, float] = field(default_factory=dict, repr=False, compare=False)
    # Declared treated units only. One fingerprint per entry of
    # ``time_periods``: the rows of that period, over ``data_columns``. A lock
    # records them so that reconcile() can check an analysis frame holding
    # only some of the diagnosed periods (the locked window).
    _period_sha256: List[str] = field(default_factory=list, repr=False, compare=False)

    def __setstate__(self, state: Dict[str, Any]) -> None:
        """Restore a pickled object, filling fields added after it was pickled."""
        self.__dict__.update(state)
        # Fields with a default_factory have no class-level fallback.
        self.__dict__.setdefault("event_study", False)
        self.__dict__.setdefault("event_study_results", {})
        self.__dict__.setdefault("_event_study_checks", {})
        self.__dict__.setdefault("treated_units", None)
        self.__dict__.setdefault("n_pre", None)
        self.__dict__.setdefault("treated_periods", None)
        self.__dict__.setdefault("recent_gap", None)
        self.__dict__.setdefault("_n_effective", {})
        self.__dict__.setdefault("_units_cells", {})
        self.__dict__.setdefault("_size_checks", {})
        self.__dict__.setdefault("_size_bounds", {})
        self.__dict__.setdefault("_recent_mde", {})
        self.__dict__.setdefault("_period_sha256", [])

    def __repr__(self) -> str:
        """Concise string representation."""
        n_ok = sum(1 for ok in self.size_controlled.values() if ok)
        return (
            f"DesignDiagnosisResults(estimators={len(self.estimators)}, "
            f"size_controlled={n_ok}, effect_sizes={self.effect_sizes})"
        )

    def to_dataframe(self) -> pd.DataFrame:
        """
        One row per estimator and effect size, in input order.

        Returns
        -------
        pd.DataFrame
            Column ``label`` first, then the columns of
            ``SimulationPowerResults.to_dict()``, then ``size_controlled``,
            ``n_nan_inference`` and ``mde``.
        """
        rows: List[Dict[str, Any]] = []
        for label, cells in self.power_results.items():
            rows.extend(
                _records(
                    label,
                    cells,
                    self.size_controlled[label],
                    self.n_nan_inference[label],
                    self.mde[label],
                )
            )
        return pd.DataFrame(rows)

    def to_dict(self) -> Dict[str, Any]:
        """
        Convert results to a dictionary.

        Returns
        -------
        Dict[str, Any]
            The declared design, the estimators (class name and parameters),
            and the per-estimator, per-effect rows. With ``treated_units``,
            ``"size_checks"`` maps each label to its two checks:
            ``{"placebo_dates": {...}, "random_units": {...}}``, each with
            ``rejection_rate``, ``n_scored``, ``n_lost``, ``bound`` and
            ``passed``. ``bound`` is the rejection rate above which the check
            fails; a check also fails when more than 10% of its fits are lost
            or when the bound reaches its ceiling (0.5 for the placebo dates,
            ``2 * alpha`` for the random units), so ``passed`` can be
            ``False`` with a rate below ``bound``. The placebo-date
            check also has ``n_effective``. A value that does not exist (no
            draw scored) is ``None``. ``"size_checks"`` is ``None`` when
            placebo-treated units were drawn at random, and so is
            ``"recent_gap"`` (see the class attributes).
        """
        return {
            "estimators": {
                label: {
                    "estimator_name": type(est).__name__,
                    "params": dict(est.get_params()),
                }
                for label, est in self.estimators.items()
            },
            "effect_sizes": list(self.effect_sizes),
            "alpha": self.alpha,
            "target_power": self.target_power,
            "outcome": self.outcome,
            "unit": self.unit,
            "time": self.time,
            "first_treat": self.first_treat,
            "treatment_fraction": self.treatment_fraction,
            "n_treated": self.n_treated,
            "cohort_periods": list(self.cohort_periods),
            "resample_units": self.resample_units,
            "estimator_kwargs": dict(self.estimator_kwargs),
            "seed": self.seed,
            "event_study": self.event_study,
            "treated_units": None if self.treated_units is None else list(self.treated_units),
            "treated_periods": (
                None if self.treated_periods is None else list(self.treated_periods)
            ),
            "n_pre": self.n_pre,
            "recent_gap": copy.deepcopy(self.recent_gap),
            "n_units": self.n_units,
            "n_periods": self.n_periods,
            "n_obs": self.n_obs,
            "n_dropped": self.n_dropped,
            "data_sha256": self.data_sha256,
            "data_columns": list(self.data_columns),
            "time_periods": list(self.time_periods),
            "size_controlled": dict(self.size_controlled),
            "mde": dict(self.mde),
            "size_checks": self._size_check_records(),
            "power_results": self.to_dataframe().to_dict("records"),
        }

    def _size_check_records(self) -> Optional[Dict[str, Dict[str, Any]]]:
        """Each estimator's two size checks; None unless treated units were declared."""
        if self.treated_units is None:
            return None
        records: Dict[str, Dict[str, Any]] = {}
        for label, cells in self.power_results.items():
            units_cell = self._units_cells.get(label)
            checks = self._size_checks.get(label)
            if units_cell is None or checks is None:
                continue
            records[label] = _json_value(
                _size_check_record(
                    cells[0],
                    units_cell,
                    self._n_effective.get(label, float("nan")),
                    checks,
                    self.alpha,
                    bounds=self._size_bounds.get(label, {}),
                ),
                f"size_checks[{label!r}]",
                "none",
            )
        return records

    def summary(self) -> str:
        """
        Generate a formatted summary of the design diagnosis.

        Returns
        -------
        str
            Formatted summary. Estimators appear in input order; nothing is
            ranked.
        """
        width = 78
        timing = "common" if len(self.cohort_periods) == 1 else "staggered"
        untreated = (
            f"truncated at earliest real adoption ({self.n_dropped} rows dropped)"
            if self.first_treat is not None
            else "declared by caller (no first_treat column given; not verified)"
        )
        dates = self.treated_units is not None
        if dates:
            n_post = _count_post(self.time_periods, min(self.cohort_periods))
            title = "Design Diagnosis (declared treated units; experimental)"
            design = [
                f"{'Declared treated units:':<32} {self.n_treated}",
                *_schedule_lines(self.cohort_periods, self.treated_periods, width),
                f"{'Periods per fit (pre + post):':<32} {self.n_pre} + {n_post}",
                f"{'Significance level (alpha):':<32} {self.alpha:.3f}",
                f"{'Seed (random-units draws):':<32} {self.seed}",
            ]
        else:
            title = "Design Diagnosis (placebo assignments on the supplied panel)"
            design = [
                f"{'Placebo-treated units:':<32} {self.n_treated}",
                f"{'Adoption periods (' + timing + '):':<32} {list(self.cohort_periods)}",
                f"{'Units resampled:':<32} {self.resample_units}",
                f"{'Significance level (alpha):':<32} {self.alpha:.3f}",
                f"{'Seed:':<32} {self.seed}",
            ]
        lines = [
            "=" * width,
            title.center(width),
            "=" * width,
            "",
            f"{'Units x periods:':<32} {self.n_units} x {self.n_periods}",
            f"{'Untreated status:':<32} {untreated}",
            *design,
            "",
            "-" * width,
            "No-effect runs (size)".center(width),
            "-" * width,
            f"{'Estimator':<26}{'Size':>8}{'Scored':>8}{'Lost':>7}{'Coverage':>10}"
            f"{'Size OK':>9}{'MDE':>10}",
        ]
        for label, cells in self.power_results.items():
            null = cells[0]
            mde = self.mde[label]
            mde_text = f"{mde:.4g}" if np.isfinite(mde) else "-"
            lines.append(
                f"{label[:25]:<26}{_fmt_rate(null.rejection_rate):>8}"
                f"{null.n_simulations:>8}{null.n_simulation_failures:>7}"
                f"{_fmt_rate(null.coverage):>10}"
                f"{('yes' if self.size_controlled[label] else 'NO'):>9}{mde_text:>10}"
            )
        if not dates:
            lines.extend(["", "No-effect rate with its 95% range (independent draws):"])
            for label, cells in self.power_results.items():
                null = cells[0]
                lines.append(
                    _range_line(
                        label,
                        float(null.rejection_rate),
                        int(null.n_simulations),
                        self._size_bounds.get(label, {}).get("no_effect", float("nan")),
                    )
                )
        if len(self.effect_sizes) > 1:
            lines.extend(["", "-" * width, "Injected effects".center(width), "-" * width])
            lines.append(
                f"{'Estimator':<26}{'Effect':>10}{'Power':>8}{'Bias':>11}{'RMSE':>11}"
                f"{'Coverage':>10}"
            )
            for label, cells in self.power_results.items():
                for cell in cells[1:]:
                    lines.append(
                        f"{label[:25]:<26}{cell.true_effect:>10.4g}"
                        f"{_fmt_rate(cell.power):>8}{_fmt_num(cell.bias):>11}"
                        f"{_fmt_num(cell.rmse):>11}{_fmt_rate(cell.coverage):>10}"
                    )
        if self.event_study:
            lines.extend(_event_study_lines(self, width))
        if dates:
            lines.extend(_size_check_lines(self, width))
            lines.extend(_recent_gap_lines(self.recent_gap, self.time_periods, self.n_pre))
        lines.extend(
            [
                "",
                "Estimators are listed in input order and are not ranked. 'Size OK' is",
                "a check on the no-effect runs only; power for an estimator that fails",
                "it is not meaningful.",
            ]
        )
        if self._size_bounds or not self.size_controlled:
            lines.extend(_size_rule_lines(self.alpha, dates, width))
        else:
            # The verdicts came from an earlier rule; stating today's would
            # contradict them.
            lines.extend(
                textwrap.wrap(
                    "Size verdicts were made by an earlier diff-diff version; the rule "
                    "and limits they used are not shown.",
                    width,
                )
            )
        lines.extend([*(_DATES_SCOPE_LINES if dates else _SCOPE_LINES), "=" * width])
        return "\n".join(lines)

    def print_summary(self) -> None:
        """Print the summary to stdout."""
        print(self.summary())

    def lock(
        self,
        label: Optional[str] = None,
        data: Optional[pd.DataFrame] = None,
        progress: bool = True,
        *,
        estimand: Optional[str] = None,
    ) -> "DesignLock":
        """
        Record one estimator and its configuration as a :class:`DesignLock`.

        When several estimators were diagnosed, the chosen one alone is rerun
        on the same panel with new placebo draws, and the lock reports that
        run. The rerun's draws were not used to choose, which removes the
        part of the overstatement of the chosen estimator's power that comes
        from the draws. The part that comes from the panel itself remains
        (about one percentage point in the library's simulations; see the
        methodology registry). When one estimator was diagnosed nothing was
        chosen, so there is no rerun and the lock reports the diagnosis.

        With declared treated units (``treated_units=``) the rerun redraws
        only the random-units check. The placebo dates are the panel's own
        history, so their rates repeat the ones the estimator was chosen on
        when the placebo-date fits are reproducible (the estimator's bootstrap,
        if any, is seeded); the minimum detectable effect repeats when, in
        addition, both runs report it (the rerun passed). A
        warning says so with the overstatement the library's simulations
        found. The lock also records the declared units, ``n_pre``, one
        fingerprint per diagnosed period, the two size checks
        (``size_checks``) and ``recent_gap``.

        Parameters
        ----------
        label : str, optional
            Key of the chosen entry of ``estimators``. May be omitted only
            when one estimator was diagnosed.
        data : pd.DataFrame, optional
            The panel that was passed to :func:`diagnose_design`. Required
            when several estimators were diagnosed (the results do not keep
            the panel), and for a diagnosis of declared treated units made
            before per-period fingerprints were recorded. Its periods and
            fingerprint must match the diagnosed panel (``time_periods``,
            ``data_sha256``).
        progress : bool, default=True
            Print one line per effect of the rerun.
        estimand : str, optional
            The effect the study is to estimate, in one sentence. It is stored
            in the lock and printed, and nothing checks it. Line breaks become
            spaces.

        Returns
        -------
        DesignLock
            The recorded design. Write ``lock.to_json()`` to a file to keep
            it; :meth:`DesignLock.reconcile` checks an analysis against it.
            The lock does not record when it was made. With a
            :class:`FitLedger` recording, this call leaves an entry, and
            ``FitLedger.report(lock=...)`` shows which fits were recorded
            before and after it.

        Notes
        -----
        The rerun uses a seed derived from the recorded one, so it cannot be
        re-rolled. A rerun for a second label emits a warning: the two runs
        would amount to a second comparison.

        The lock's ``size_controlled`` is the rerun's verdict. If it differs
        from the comparison's verdict a warning states both (with declared
        treated units, the facts of the check whose verdict changed).

        A search made of separate :func:`diagnose_design` calls with one
        estimator each is not visible here: each of those locks reports its
        own diagnosis, with no rerun.
        """
        # One entry in an open FitLedger, linked to the diagnosis's (no-op otherwise).
        with _user_helper(
            "DesignDiagnosisResults.lock",
            {"diagnosis": self, "label": label, "estimand": estimand},
            class_name="DesignLock",
            tables_by_type=True,
        ) as record:
            return record.returned(_lock(self, label, data, progress, estimand))


def _records(
    label: str,
    cells: Sequence[Any],
    size_controlled: bool,
    n_nan_inference: Sequence[int],
    mde: float,
) -> List[Dict[str, Any]]:
    """One row per effect size for one estimator (the ``to_dataframe`` rows)."""
    rows: List[Dict[str, Any]] = []
    for i, cell in enumerate(cells):
        row: Dict[str, Any] = {"label": label}
        row.update(cell.to_dict())
        row["size_controlled"] = size_controlled
        row["n_nan_inference"] = n_nan_inference[i]
        row["mde"] = mde
        rows.append(row)
    return rows


def _fmt_rate(value: float) -> str:
    return f"{value:.1%}" if np.isfinite(value) else "-"


def _fmt_num(value: float) -> str:
    return f"{value:.4g}" if np.isfinite(value) else "-"


def _fmt_bound(bound: float, ceiling: float) -> str:
    """A size check's bound: "-" when it does not exist, "any" at its ceiling."""
    if not np.isfinite(bound):
        return "-"
    return "any" if bound >= ceiling else f"{bound:.1%}"


def _fmt_passed(checks: Optional[Dict[str, bool]], key: str) -> str:
    if checks is None or key not in checks:
        return "-"
    return "yes" if checks[key] else "NO"


def _against(bound: float) -> str:
    """ " against a bound of X%" in a cause, or nothing when the bound is unknown."""
    return f" against a bound of {bound:.1%}" if np.isfinite(bound) else ""


_UNSTORED_CAUSE = (
    "its rate was {rate}; the diagnosis was made by an earlier diff-diff "
    "version, which did not store the limit, so the cause is not shown."
)


def _waves_text(wave_sizes: Sequence[int]) -> str:
    """The sizes of several waves for a message; empty with one."""
    if len(wave_sizes) < 2:
        return ""
    return f" (in waves of {' + '.join(str(size) for size in wave_sizes)})"


def _units_check_cause(
    n_treated: int,
    rate: float,
    scored: int,
    lost: int,
    alpha: float,
    bound: Optional[float] = None,
    wave_sizes: Sequence[int] = (),
) -> Tuple[str, bool]:
    """Why the random-units check of declared treated units failed.

    Returns the explanation and whether the cause is a rejection rate above
    the bound (rather than lost or too few draws). ``bound`` is the limit the
    verdict was made with; None computes it now. NaN (a diagnosis from an
    earlier version, which did not store it) leaves the cause out: with the
    losses within the tolerance, the rate and the limit decide between too
    many rejections and a limit at its ceiling, and the limit is unknown.
    """
    if scored <= 0:
        return "none of its random-units draws could be fitted.", False
    if lost / (scored + lost) > _MAX_LOST_SHARE:
        return (
            f"more than {_MAX_LOST_SHARE:.0%} of its random-units draws were lost "
            f"({lost} of {scored + lost}).",
            False,
        )
    if bound is None:
        bound = _size_bound(alpha, scored)
    if np.isnan(bound):
        return _UNSTORED_CAUSE.format(rate=_fmt_rate(rate)), False
    if bound >= _UNITS_BOUND_FACTOR * alpha:
        return (
            f"too few random-units draws were scored ({scored}) for the check to "
            f"fail a test that rejects twice as often as it should.",
            False,
        )
    return (
        f"it rejects too often when {n_treated} units{_waves_text(wave_sizes)} are treated at "
        f"random ({_fmt_rate(rate)}{_against(bound)}). Standard errors that are too small for this number "
        f"of treated units are the usual cause; consider inference built for "
        f"few treated units, for example "
        f"CallawaySantAnna(vcov_type='jackknife'), and diagnose it the same "
        f"way.",
        True,
    )


def _dates_check_cause(
    rate: float,
    scored: int,
    lost: int,
    effective: float,
    alpha: float,
    bound: Optional[float] = None,
) -> Tuple[str, bool]:
    """Why the placebo-date check of declared treated units failed.

    Returns the explanation and whether the cause is a rejection rate above
    the bound. ``bound`` is as in ``_units_check_cause``.
    """
    if scored <= 0:
        return "none of its placebo dates could be fitted.", False
    if lost / (scored + lost) > _MAX_LOST_SHARE:
        return (
            f"more than {_MAX_LOST_SHARE:.0%} of its placebo dates were lost "
            f"({lost} of {scored + lost}).",
            False,
        )
    if bound is None:
        bound = _size_bound(alpha, effective)
    if np.isnan(bound):
        return _UNSTORED_CAUSE.format(rate=_fmt_rate(rate)), False
    if bound >= _MAX_DATES_BOUND:
        return (
            f"the history holds too few effective placebo dates ({effective:.4g}) "
            f"for the check to rule out a rejection rate of {_MAX_DATES_BOUND:.0%}.",
            False,
        )
    return (
        f"the declared units reject too often at the placebo dates "
        f"({_fmt_rate(rate)}{_against(bound)}). Either they trended "
        f"differently from the other units before treatment, or the standard "
        f"errors are too small for this set.",
        True,
    )


def _is_dates_surface(surface: Any) -> bool:
    """Whether ``surface`` is a placebo event study of declared treated units."""
    return getattr(surface, _PLACEBO_WINDOW, None) is not None


def _size_withheld_message(surface: Any, what: str) -> Optional[str]:
    """Why planned ``what`` power is withheld for a dates surface, else None.

    Planned power is not reported for a declared set whose estimator failed a
    size check of the diagnosis: its no-effect tests reject too often, so
    power counted from them describes no valid test.
    """
    if not _is_dates_surface(surface):
        return None
    record = getattr(surface, _PLACEBO_SIZE, None)
    if record is None:
        raise ValueError(
            "This placebo event study of declared treated units does not carry "
            "its size checks. Pass the object diagnose_design(..., "
            "event_study=True) returned, not a rebuilt copy."
        )
    failed = [name for name in ("units", "dates") if not record[name]]
    if not failed:
        return None
    which = " and ".join("random-units" if name == "units" else "placebo-date" for name in failed)
    message = (
        f"Planned {what} power is not reported for '{record['label']}': its {which} "
        f"check{'s' if len(failed) > 1 else ''} failed: {record['cause']}"
    )
    if record.get("over_rejects"):
        message += (
            " A fit with CallawaySantAnna(vcov_type='jackknife') records no "
            "placebo event study, so planned power is not available with it; for "
            "one or a few treated units, consider a synthetic-control design."
        )
    return message


def _check_bounds(alpha: float, n_effective: float, n_scored: int) -> Dict[str, float]:
    """The limits of the two checks of declared treated units (NaN if unscored)."""
    nan = float("nan")
    return {
        "dates": _size_bound(alpha, n_effective) if n_effective > 0 else nan,
        "units": _size_bound(alpha, n_scored) if n_scored > 0 else nan,
    }


def _rate_range(rate: float, n: int) -> Optional[Tuple[float, float]]:
    """The 95% Wilson score interval of a rate over ``n`` independent draws.

    None when nothing was scored or the rate is NaN. Printed next to the
    no-effect rates of independent draws only (random assignment, and the
    random-units check of declared treated units): the placebo dates are
    enumerated and dependent, so no interval of this kind applies to them.
    """
    if n <= 0 or not np.isfinite(rate):
        return None
    z = 1.96
    denominator = 1.0 + z**2 / n
    centre = (rate + z**2 / (2 * n)) / denominator
    half = z * math.sqrt(rate * (1.0 - rate) / n + z**2 / (4 * n**2)) / denominator
    return max(0.0, centre - half), min(1.0, centre + half)


def _fmt_range(rate: float, n: int) -> str:
    """``_rate_range`` as "lo-hi%" with one decimal, or "-"."""
    bounds = _rate_range(rate, n)
    if bounds is None:
        return "-"
    return f"{100 * bounds[0]:.1f}-{100 * bounds[1]:.1f}%"


def _stored_rate(value: Any) -> float:
    """A rate read from a lock record: None (not scored) becomes NaN."""
    return float("nan") if value is None else float(value)


def _range_line(
    label: str, rate: float, n: int, bound: Optional[float], ceiling: float = np.inf
) -> str:
    """One line of the 95% ranges printed under a table of the summary."""
    if _rate_range(rate, n) is None:
        return f"  {label[:25]:<26}-"
    limit = "-" if bound is None else _fmt_bound(bound, ceiling)
    return (
        f"  {label[:25]:<26}{_fmt_rate(rate)} (95% range {_fmt_range(rate, n)}), " f"limit {limit}"
    )


def _size_check_record(
    null_cell: Any,
    units_cell: Any,
    n_effective: float,
    checks: Mapping[str, bool],
    alpha: float,
    bounds: Optional[Mapping[str, float]] = None,
) -> Dict[str, Dict[str, Any]]:
    """The two checks behind ``size_controlled`` of one estimator, as data.

    ``null_cell`` is the no-effect cell of the placebo dates, ``units_cell``
    that of the random-units check and ``checks`` their verdicts
    (``{"dates": bool, "units": bool}``). ``bounds`` holds the limits the
    verdicts were made with (``_size_bounds`` of the diagnosis; a missing one
    is NaN); None computes them now, for checks that were just run. A bound
    is NaN when nothing was scored. ``to_dict()`` and the design lock read
    this record.
    """
    nan = float("nan")
    scored = int(units_cell.n_simulations)
    effective = float(n_effective)
    if bounds is None:
        bounds = _check_bounds(alpha, effective, scored)
    return {
        "placebo_dates": {
            "rejection_rate": float(null_cell.rejection_rate),
            "n_scored": int(null_cell.n_simulations),
            "n_lost": int(null_cell.n_simulation_failures),
            "n_effective": effective,
            "bound": float(bounds.get("dates", nan)),
            "passed": bool(checks["dates"]),
        },
        "random_units": {
            "rejection_rate": float(units_cell.rejection_rate),
            "n_scored": scored,
            "n_lost": int(units_cell.n_simulation_failures),
            "bound": float(bounds.get("units", nan)),
            "passed": bool(checks["units"]),
        },
    }


def _size_rule_lines(alpha: float, dates: bool, width: int) -> List[str]:
    """The rule behind 'Size OK', stated with the diagnosis's own ``alpha``."""
    text = (
        f"'Size OK': the no-effect rate is at most {1.5 * alpha:.1%} (1.5 x alpha), "
        f"or alpha plus 1.96 Monte Carlo standard errors where that is higher "
        f"(with few scored runs), and at most 10% of runs were lost."
    )
    if dates:
        text += (
            " With declared treated units both checks behind it (listed above) must "
            "pass, each under that rule and its ceiling (shown as 'any' in the "
            "Bound column)."
        )
    return textwrap.wrap(text, width, break_on_hyphens=False)


# Printed under the size checks: ``bound`` is not the only way a check fails.
_BOUND_FOOTNOTE = (
    "Bound: the rejection rate above which the check fails. A check also fails "
    "when more than 10% of its fits are lost; 'any' means the bound reached its "
    "ceiling, so every rate fails."
)


def _schedule_lines(
    cohort_periods: Sequence[Any], treated_periods: Optional[Sequence[Any]], width: int
) -> List[str]:
    """The declared adoption period, or each wave with its number of units."""
    if treated_periods is None:
        return [f"{'Declared adoption period:':<32} {cohort_periods[0]}"]
    waves = ", ".join(
        f"{period} ({size} unit{'' if size == 1 else 's'})"
        for period, size in _wave_sizes(treated_periods).items()
    )
    return textwrap.wrap(
        waves,
        width,
        initial_indent=f"{'Declared adoption periods:':<32} ",
        subsequent_indent=" " * 33,
    )


def _size_check_lines(diagnosis: "DesignDiagnosisResults", width: int) -> List[str]:
    """The two checks behind ``size_controlled`` for declared treated units."""
    nan = float("nan")
    alpha = diagnosis.alpha
    ceiling = _UNITS_BOUND_FACTOR * alpha
    wave_sizes = list(_wave_sizes(diagnosis.treated_periods or []).values())
    if len(wave_sizes) > 1:
        units_title = textwrap.wrap(
            f"Random-units check ({diagnosis.n_treated} units in waves of "
            f"{' + '.join(str(size) for size in wave_sizes)}, drawn at random, at a placebo "
            f"date drawn at random)",
            width,
        )
    else:
        units_title = [
            f"Random-units check ({diagnosis.n_treated} units drawn at random, at a placebo date",
            "drawn at random)",
        ]
    lines = [
        "",
        "-" * width,
        "Checks behind 'Size OK'".center(width),
        "-" * width,
        "Placebo-date check (the declared units at every placebo date)",
        f"{'Estimator':<26}{'Rate':>8}{'Dates':>7}{'Effective':>11}" f"{'Bound':>13}{'Passed':>8}",
    ]
    dates_causes: List[str] = []
    for label, cells in diagnosis.power_results.items():
        null = cells[0]
        effective = diagnosis._n_effective.get(label, nan)
        bound = diagnosis._size_bounds.get(label, {}).get("dates", nan)
        lines.append(
            f"{label[:25]:<26}{_fmt_rate(null.rejection_rate):>8}{null.n_simulations:>7}"
            f"{_fmt_num(effective):>11}{_fmt_bound(bound, _MAX_DATES_BOUND):>13}"
            f"{_fmt_passed(diagnosis._size_checks.get(label), 'dates'):>8}"
        )
        checks = diagnosis._size_checks.get(label)
        if checks is not None and not checks.get("dates", True):
            dates_causes.append(
                f"{label} fails the placebo-date check: "
                + _dates_check_cause(
                    float(null.rejection_rate),
                    int(null.n_simulations),
                    int(null.n_simulation_failures),
                    effective,
                    alpha,
                    bound=bound,
                )[0]
            )
    for text in dates_causes:
        lines.append("")
        lines.extend(textwrap.wrap(text, width, break_on_hyphens=False))
    lines.extend(
        [
            "",
            *units_title,
            f"{'Estimator':<26}{'Rate':>8}{'Scored':>8}{'Lost':>7}{'Bound':>13}{'Passed':>8}",
        ]
    )
    causes: List[str] = []
    ranges: List[str] = []
    for label in diagnosis.power_results:
        cell = diagnosis._units_cells.get(label)
        checks = diagnosis._size_checks.get(label)
        if cell is None:
            lines.append(f"{label[:25]:<26}{'-':>8}{'-':>8}{'-':>7}{'-':>13}{'-':>8}")
            continue
        scored = int(cell.n_simulations)
        lost = int(cell.n_simulation_failures)
        bound = diagnosis._size_bounds.get(label, {}).get("units", nan)
        lines.append(
            f"{label[:25]:<26}{_fmt_rate(cell.rejection_rate):>8}{scored:>8}{lost:>7}"
            f"{_fmt_bound(bound, ceiling):>13}{_fmt_passed(checks, 'units'):>8}"
        )
        ranges.append(_range_line(label, float(cell.rejection_rate), scored, bound, ceiling))
        if checks is None or checks.get("units", True):
            continue
        cause, _ = _units_check_cause(
            diagnosis.n_treated,
            float(cell.rejection_rate),
            scored,
            lost,
            alpha,
            bound=bound,
            wave_sizes=wave_sizes,
        )
        causes.append(f"{label} fails the random-units check: {cause}")
    if ranges:
        lines.extend(["", "Random-units rate with its 95% range (independent draws):", *ranges])
    for text in causes:
        lines.append("")
        lines.extend(textwrap.wrap(text, width, break_on_hyphens=False))
    lines.append("")
    lines.extend(textwrap.wrap(_BOUND_FOOTNOTE, width, break_on_hyphens=False))
    recent = {
        label: value
        for label, value in diagnosis._recent_mde.items()
        if np.isfinite(diagnosis.mde.get(label, nan))
    }
    if recent:
        lines.extend(
            [
                "",
                "-" * width,
                "Does the history resemble the campaign period?".center(width),
                "-" * width,
                "The MDE pools every placebo date, so it assumes the outcome behaves in the",
                "campaign as it did over the whole history. The same value read from the",
                "more recent half of the scored dates (not checked by injection) is shown",
                "next to it; a large gap says the history may not resemble the campaign",
                "period.",
                f"{'Estimator':<26}{'MDE (all dates)':>18}{'Recent half':>14}{'Ratio':>8}",
            ]
        )
        for label, value in recent.items():
            reported = diagnosis.mde[label]
            lines.append(
                f"{label[:25]:<26}{_fmt_num(reported):>18}{_fmt_num(value):>14}"
                f"{_fmt_num(value / reported):>8}"
            )
    return lines


# ---------------------------------------------------------------------------
# Warning capture
# ---------------------------------------------------------------------------


class _WarningCapture:
    """Record every warning raised in a block, regardless of caller filters.

    If the block raises, the IC-27 warning for covariates very far from zero is given
    at once, since it can explain the error; the other warnings are dropped.
    """

    def __init__(self, label: str) -> None:
        self.label = label
        self.records: List[warnings.WarningMessage] = []
        self._ctx: Optional[warnings.catch_warnings] = None

    def __enter__(self) -> "_WarningCapture":
        self._ctx = warnings.catch_warnings(record=True)
        captured = self._ctx.__enter__()
        warnings.simplefilter("always")
        assert captured is not None
        self.records = captured
        return self

    def __exit__(self, *exc_info: Any) -> None:
        assert self._ctx is not None
        self._ctx.__exit__(*exc_info)
        level = _input_boundary.level_warning_of(self.records) if exc_info[0] else None
        if level is not None:
            warnings.warn(
                f"[{self.label}] {level}", UserWarning, stacklevel=stacklevel_outside_package()
            )


def _reemit(label: str, records: Sequence[warnings.WarningMessage], stacklevel: int = 3) -> None:
    """Re-emit captured warnings once per (category, source), labelled.

    Estimator warnings embed per-replicate values, so they are aggregated by
    where they were raised, not by message text. Re-emission goes through the
    caller's own warning filters.
    """
    level = _input_boundary.level_warning_of(records)  # names each covariate once (IC-27)
    if level is not None:
        warnings.warn(f"[{label}] {level}", UserWarning, stacklevel=stacklevel)
    grouped: Dict[Tuple[Any, str, int], Tuple[str, int]] = {}
    for record in records:
        if isinstance(record.message, _input_boundary.CovariateLevelWarning):
            continue
        key = (record.category, record.filename, record.lineno)
        first, count = grouped.get(key, (str(record.message), 0))
        grouped[key] = (first, count + 1)
    for (category, _filename, _lineno), (message, count) in grouped.items():
        suffix = f" (raised {count} times; first message shown)" if count > 1 else ""
        warnings.warn(f"[{label}] {message}{suffix}", category, stacklevel=stacklevel)


# ---------------------------------------------------------------------------
# Fit adapter
# ---------------------------------------------------------------------------


def _has_scalar_inference(result: Any) -> bool:
    """Whether a fit result exposes scalar att / se / p_value and a 2-interval."""
    for name in ("att", "se", "p_value", "conf_int"):
        if not hasattr(result, name):
            return False
    for name in ("att", "se", "p_value"):
        if np.ndim(getattr(result, name)) != 0:
            return False
    conf_int = result.conf_int
    try:
        return len(conf_int) == 2 and all(np.ndim(bound) == 0 for bound in conf_int)
    except TypeError:
        return False


def _has_finite_inference(result: Any) -> bool:
    """Whether att, se, p_value and both interval bounds are finite."""
    values = [result.att, result.se, result.p_value, result.conf_int[0], result.conf_int[1]]
    try:
        return bool(np.all(np.isfinite(np.asarray(values, dtype=float))))
    except (TypeError, ValueError):
        return False


def _waves_in_estimate(result: Any) -> Set[Any]:
    """The adoption periods with a weight in a staggered fit's estimate.

    Read from what each result records per adoption period: post-treatment
    group-time effects (``CallawaySantAnna``, ``EfficientDiD``) or cohort
    effects (``SunAbraham``) that are finite, or the adoption periods of the
    treated rows with a weight, which ``ImputationDiD``, ``TwoStageDiD`` and
    ``StackedDiD`` store at the fit. ``results.groups`` alone can list an adoption period
    that contributes nothing.
    """
    by_period = getattr(result, "group_time_effects", None)
    if by_period:
        return {g for (g, t), cell in by_period.items() if t >= g and np.isfinite(cell["effect"])}
    by_event_time = getattr(result, "cohort_effects", None)
    if by_event_time:
        return {
            g
            for (g, e), cell in by_event_time.items()
            if e >= 0 and np.isfinite(cell["effect"]) and cell["weight"] > 0
        }
    recorded = getattr(result, ESTIMATED_COHORTS_ATTR, None)
    if recorded is not None:
        return set(recorded)
    return set(getattr(result, "groups", None) or [])


def _lost_waves(window: pd.DataFrame, result: Any) -> List[Any]:
    """Waves of the units treated in ``window`` that a placebo fit leaves out.

    [] when the design has one adoption period.
    """
    if not window.attrs.get(_ROLLOUT_KEY, False):
        return []
    codes = window[_FIRST_TREAT_COLUMN]
    return sorted(set(codes[codes > 0].tolist()) - _waves_in_estimate(result))


class _PlaceboFit:
    """Wrap one estimator copy for one cell and count the replicates it loses.

    ``simulate_power`` counts a NaN p-value as a non-rejection; raising here
    instead excludes such a replicate from every rate. Only the exception
    classes ``simulate_power`` already treats as data-dependent are counted;
    anything else propagates.
    """

    def __init__(
        self,
        estimator: Any,
        capture: Optional[List[Any]] = None,
        intervals: bool = False,
    ) -> None:
        self._estimator = estimator
        # None, or the list that receives one event-study record per scored
        # replicate (see _event_study_record).
        self._capture = capture
        # Whether the records also keep each row's reported interval (dates
        # mode: planned pre-trend power is counted from them).
        self._intervals = intervals
        self.n_fits = 0
        self.n_nan = 0
        self.n_raised = 0
        self.n_noiseless = 0
        self.errors: Dict[str, int] = {}
        #: Why the estimator withheld inference, for those of ``n_nan`` where it says so.
        self.withheld: Dict[str, int] = {}

    @property
    def n_lost(self) -> int:
        return self.n_nan + self.n_raised

    def fit(self, data: pd.DataFrame, **kwargs: Any) -> Any:
        self.n_fits += 1
        try:
            with rounding_screen_off():  # _rounding_problem judges the computed SE
                result = self._estimator.fit(data, **kwargs)
            if _has_scalar_inference(result) and _has_finite_inference(result):
                problem = _rounding_problem(data, result, self._estimator, kwargs)
                if problem is not None:
                    self.n_noiseless += 1
                    raise ValueError(problem)
                if _lost_waves(data, result):
                    raise ValueError("the estimate leaves out a wave of the declared rollout")
        except _DATA_DEPENDENT_ERRORS as exc:
            self.n_raised += 1
            message = f"{type(exc).__name__}: {exc}"
            if message in self.errors or len(self.errors) < _MAX_ERROR_MESSAGES:
                self.errors[message] = self.errors.get(message, 0) + 1
            raise
        if not _has_scalar_inference(result) or not _has_finite_inference(result):
            message = _no_inference_message(result)
            self.n_nan += 1
            if getattr(result, "_inference_withheld_reason", None) is not None:
                self.withheld[message] = self.withheld.get(message, 0) + 1
            raise ValueError(message)
        if self._capture is not None:
            self._capture.append(_event_study_record(result, intervals=self._intervals))
        return result


def _no_inference_message(result: Any) -> str:
    """What to report for a fit without a finite SE, p-value or interval."""
    reason = getattr(result, "_inference_withheld_reason", None)
    return "non-finite inference" if reason is None else f"inference withheld: {reason}"


def _clone(estimator: Any) -> Any:
    """An unfitted copy with the same constructor parameters."""
    return type(estimator)(**estimator.get_params())


# ---------------------------------------------------------------------------
# Placebo event study
# ---------------------------------------------------------------------------


def _event_study_skip_reason(estimator: Any) -> Optional[str]:
    """Why no placebo event study is recorded for this estimator, else None."""
    name = type(estimator).__name__
    if name not in _EVENT_STUDY_ESTIMATORS:
        return (
            f"{name} event studies are not an input PreTrendsPower accepts from "
            f"diagnose_design (recorded for: {', '.join(_EVENT_STUDY_ESTIMATORS)})"
        )
    if estimator.get_params().get("vcov_type") == "jackknife":
        return (
            "the pre-trend check of a cluster-jackknife fit compares each "
            "coefficient with a t(H-1) reference under a Bonferroni correction, "
            "which is not the test PreTrendsPower models (reports skip pre-trends "
            "power for such fits too)"
        )
    return None


def _plain(value: Any) -> Any:
    """A numpy scalar as the Python scalar it wraps; anything else unchanged."""
    return value.item() if isinstance(value, np.generic) else value


def _event_study_record(result: Any, intervals: bool = False) -> Optional[Tuple[Any, ...]]:
    """One replicate's event study: layout, coefficient and SE vectors, container.

    The layout is the rows that are a reference row or carry a finite estimate
    and a finite positive standard error, together with the provenance the
    consumers read. Two replicates are averaged only if their layouts are
    equal, so a surface's provenance is that of every draw behind it. ``None``
    when the aggregation fails on this draw.

    With ``intervals`` (placebo dates of declared treated units) the record
    also holds the reported pointwise interval bounds of the same rows, at
    positions 4 and 5, and is ``None`` when the interval of an estimated
    pre-period row is not finite: planned power counts each date's test from
    those intervals, so such a date cannot be counted.
    """
    try:
        surface = result.aggregate("event_study")
    except _DATA_DEPENDENT_ERRORS:
        return None
    event_time = [_plain(v) for v in surface.event_time.tolist()]
    is_reference = np.asarray(surface.is_reference, dtype=bool)
    att = np.asarray(surface.att, dtype=float)
    se = np.asarray(surface.se, dtype=float)
    estimated = ~is_reference & np.isfinite(att) & np.isfinite(se) & (se > 0)
    keep = is_reference | estimated
    rows = tuple((event_time[i], bool(is_reference[i])) for i in range(len(event_time)) if keep[i])
    reference_event_times = surface.reference_event_times
    provenance = (
        surface.source,
        surface.base_period,
        (
            None
            if reference_event_times is None
            else tuple(_plain(v) for v in reference_event_times)
        ),
        surface.event_time_convention,
    )
    record: Tuple[Any, ...] = ((rows, provenance), att[estimated], se[estimated], surface)
    if intervals:
        lower = np.asarray(surface.conf_int_lower, dtype=float)[estimated]
        upper = np.asarray(surface.conf_int_upper, dtype=float)[estimated]
        times = [event_time[i] for i in range(len(event_time)) if estimated[i]]
        pre = np.asarray([time < 0 for time in times], dtype=bool)
        if not (np.all(np.isfinite(lower[pre])) and np.all(np.isfinite(upper[pre]))):
            return None
        record = record + (lower, upper)
    return record


def _placebo_event_study(
    estimator: Any,
    records: Sequence[Optional[Tuple[Any, ...]]],
    alpha: float,
    n_lost: int = 0,
    window: Optional[int] = None,
    n_waves: int = 1,
) -> Tuple[Optional[EventStudyResults], Optional[Dict[str, Any]], Optional[str]]:
    """Reduce one estimator's no-effect event studies to one planned surface.

    Returns ``(surface, checks, None)`` when a surface is reported and
    ``(None, None, reason)`` when it is not.

    The coefficients are the means over the draws and the covariance is the
    sample covariance of the coefficient vectors across the draws. The other
    inference columns follow from those two; they describe how one draw varies
    around the mean of the draws, not an estimated effect.

    A record is ``(layout, coefficients, standard errors)`` followed, when the
    replicate's event-study container was kept, by that container. ``n_lost``
    is the number of no-effect replicates that produced no record at all (the
    fit raised or its inference was not finite); it is carried on the surface
    with the draws so that a consumer can count every lost replicate.

    ``window`` (the number of periods in each fit) marks placebo dates of
    declared treated units. Then ``records`` holds one entry per placebo date,
    most recent first, ``None`` for a date that produced no usable event
    study; the retained layout is that of the declared adoption period
    (entry 0), the minimum count is also twice the window, and the record
    keeps each date's reported intervals of the pre-periods, from which
    planned pre-trend power is counted. ``n_waves`` is the number of declared
    adoption periods; it changes the messages only.
    """
    dates = window is not None
    n_captured = len(records)
    usable = [record for record in records if record is not None]
    if not usable:
        what = "placebo date" if dates else "no-effect replicate"
        return None, None, f"no {what} produced an event study"
    if dates:
        first = records[0]
        if first is None:
            return (
                None,
                None,
                "the event study at the declared adoption "
                + ("schedule" if n_waves > 1 else "period")
                + " could not be computed",
            )
        layout = first[0]
    else:
        counts: Dict[Any, int] = {}
        for record in usable:
            counts[record[0]] = counts.get(record[0], 0) + 1
        # Most frequent layout; ties to the one with more rows, then to a fixed
        # order, so the choice never depends on iteration order.
        layout = min(counts, key=lambda key: (-counts[key], -len(key[0]), repr(key)))
    rows, provenance = layout
    used = [record for record in usable if record[0] == layout]
    n_used = len(used)
    n_excluded = n_captured - n_used
    if n_excluded / n_captured > _MAX_LOST_SHARE:
        what = "placebo dates" if dates else "no-effect replicates"
        return (
            None,
            None,
            f"{n_excluded} of {n_captured} {what} had a different "
            f"event-study layout or no event study (more than {_MAX_LOST_SHARE:.0%})",
        )
    labels = [label for label, is_ref in rows if not is_ref]
    k = len(labels)
    pre = [position for position, label in enumerate(labels) if label < 0]
    if not pre:
        name = type(estimator).__name__
        hint = (
            " (StackedDiD estimates no pre-period at kappa_pre=1; set kappa_pre >= 2)"
            if name == "StackedDiD"
            else ""
        )
        return None, None, f"the event study has no estimated pre-treatment period{hint}"
    if dates:
        assert window is not None
        need = max(2 * k + 1, 2 * window)
        if n_used < need:
            return (
                None,
                None,
                f"{n_used} placebo dates are too few for the covariance of {k} "
                f"coefficients (at least {need} needed); use a longer panel"
                + (
                    ", a smaller n_pre or a shorter gap between waves"
                    if n_waves > 1
                    else " or a smaller n_pre"
                ),
            )
    elif n_used < 2 * k + 1:
        return (
            None,
            None,
            f"{n_used} replicates are too few for the covariance of {k} "
            f"coefficients (the library requires at least {2 * k + 1}); raise n_simulations",
        )
    draws = np.vstack([record[1] for record in used])
    vcov = np.atleast_2d(np.cov(draws, rowvar=False, ddof=1))
    singular = "the placebo covariance of the event-study coefficients is "
    if not np.all(np.isfinite(vcov)):
        return None, None, singular + "not finite"
    eigenvalues = np.linalg.eigvalsh((vcov + vcov.T) / 2.0)
    if eigenvalues[-1] <= 0.0 or eigenvalues[0] <= _RANK_TOLERANCE * eigenvalues[-1]:
        if dates:
            return (
                None,
                None,
                singular + f"rank-deficient across the {n_used} placebo dates (the "
                "coefficients move together; use a longer panel or a smaller n_pre)",
            )
        return (
            None,
            None,
            singular + "rank-deficient (the replicates contain too few distinct "
            "placebo assignments; this happens on a small panel with "
            "resample_units=False)",
        )
    means = draws.mean(axis=0)
    spread = np.sqrt(np.diag(vcov))
    n_rows = len(rows)
    att = np.zeros(n_rows)
    columns = {
        name: np.full(n_rows, np.nan)
        for name in ("se", "t_stat", "p_value", "conf_int_lower", "conf_int_upper")
    }
    position = 0
    for i, (_label, is_ref) in enumerate(rows):
        if is_ref:
            continue
        t_stat, p_value, conf_int = safe_inference(
            float(means[position]), float(spread[position]), alpha=alpha
        )
        att[i] = means[position]
        columns["se"][i] = spread[position]
        columns["t_stat"][i] = t_stat
        columns["p_value"][i] = p_value
        columns["conf_int_lower"][i] = conf_int[0]
        columns["conf_int_upper"][i] = conf_int[1]
        position += 1
    source, base_period, reference_event_times, convention = provenance
    surface = EventStudyResults(
        event_time=np.asarray([label for label, _ in rows]),
        att=att,
        se=columns["se"],
        t_stat=columns["t_stat"],
        p_value=columns["p_value"],
        conf_int_lower=columns["conf_int_lower"],
        conf_int_upper=columns["conf_int_upper"],
        is_reference=np.asarray([is_ref for _, is_ref in rows], dtype=bool),
        n=np.full(n_rows, np.nan),
        n_kind=None,
        time_scale="relative",
        event_time_convention=convention,
        vcov=vcov,
        vcov_index=np.asarray(labels),
        alpha=alpha,
        source=source,
        base_period=base_period,
        anticipation=0,
        reference_event_times=reference_event_times,
        estimand=_PLACEBO_ESTIMAND,
    )
    reported = np.vstack([record[2] for record in used])
    mean_reported = reported.mean(axis=0)
    pre_labels = [labels[i] for i in pre]
    # Kept on the surface so that the check below can be repeated for any
    # subset of the pre-periods (PreTrendsPower does, for the set it plans).
    pretest: Dict[str, Any] = {
        "labels": pre_labels,
        "abs_t": np.abs(draws[:, pre] / reported[:, pre]),
    }
    if dates:
        pretest["ci_lower"] = np.vstack([record[4] for record in used])[:, pre]
        pretest["ci_upper"] = np.vstack([record[5] for record in used])[:, pre]
        setattr(surface, _PLACEBO_WINDOW, int(window))
    setattr(surface, _PRETEST_RECORD, pretest)
    # The draws' own containers, for consumers that run a fitted-model analysis
    # on every draw. Kept only when every averaged draw has one.
    containers = [record[3] if len(record) > 3 else None for record in used]
    if all(container is not None for container in containers):
        setattr(
            surface,
            _PLACEBO_DRAWS,
            {"draws": containers, "n_lost": int(n_lost) + n_excluded},
        )
    counted, _ = _placebo_pretest_rate(surface, pre_labels, alpha)
    if dates:
        assert window is not None
        lean = float(np.max(np.abs(means[pre]) / spread[pre]))
        return (
            surface,
            {
                "n_draws": n_used,
                "n_excluded": n_excluded,
                "n_pre": len(pre),
                "n_post": k - len(pre),
                "se_ratio": {labels[i]: float(mean_reported[i] / spread[i]) for i in pre},
                "pretest_rejection_rate": counted,
                "n_effective": _effective_dates(n_used, window),
                "window": int(window),
                "lean": lean,
            },
            None,
        )
    expected = _formula_pretest_rate(vcov[np.ix_(pre, pre)], alpha)
    checks = {
        "n_draws": n_used,
        "n_excluded": n_excluded,
        "n_pre": len(pre),
        "n_post": k - len(pre),
        "se_ratio": {labels[i]: float(mean_reported[i] / spread[i]) for i in pre},
        "pretest_rejection_rate": counted,
        "pretest_expected_rate": expected,
        "pretest_agrees": _pretest_size_ok(counted, expected, n_used),
    }
    return surface, checks, None


def _placebo_draw_record(surface: Any) -> Tuple[List[Any], int]:
    """The event-study containers of the placebo draws behind ``surface``.

    Returns the containers of the draws the placebo event study averaged, in
    order, and the number of no-effect replicates that are not among them (the
    fit raised, its inference was not finite, its event study could not be
    aggregated, or its layout differed from the retained one). Each container
    is what ``aggregate("event_study")`` returned for that placebo fit, so a
    fitted-model analysis can be run on every draw.

    Raises ``ValueError`` when the surface does not carry them (it was rebuilt
    or copied field by field, or was pickled by a version that did not keep
    them).
    """
    record = getattr(surface, _PLACEBO_DRAWS, None)
    if record is None:
        raise ValueError(
            "This placebo event study does not carry its placebo draws. Pass "
            "the object diagnose_design(..., event_study=True) returned (its "
            "event_study_results entry), not a rebuilt copy; a diagnosis "
            "pickled by an earlier version has to be run again."
        )
    return list(record["draws"]), int(record["n_lost"])


def _resolve_event_study(results: Any) -> Tuple[Any, Optional["DesignDiagnosisResults"], Any]:
    """Unwrap a ``DesignDiagnosisResults`` to the placebo event study it holds.

    Returns ``(surface, diagnosis, label)``. Any other input is returned
    unchanged as ``(results, None, None)``. Raises ``ValueError`` when the
    diagnosis was run without ``event_study=True``, recorded no placebo event
    study, or recorded several (one has to be named).
    """
    if not isinstance(results, DesignDiagnosisResults):
        return results, None, None
    if not results.event_study:
        raise ValueError(
            "This design diagnosis holds no placebo event study. Run "
            "diagnose_design(..., event_study=True) to record one."
        )
    surfaces = results.event_study_results
    if not surfaces:
        raise ValueError(
            "This design diagnosis recorded no placebo event study for any of "
            f"its estimators ({', '.join(results.estimators)}). One is recorded "
            "for CallawaySantAnna and StackedDiD estimators; see the warnings "
            "diagnose_design issued."
        )
    if len(surfaces) > 1:
        raise ValueError(
            "This design diagnosis holds placebo event studies for several "
            f"estimators ({', '.join(surfaces)}). Pass one of them: "
            "diagnosis.event_study_results[label]."
        )
    ((label, surface),) = surfaces.items()
    return surface, results, label


def _placebo_pretest_rate(surface: Any, tested: Sequence[Any], alpha: float) -> Tuple[float, int]:
    """How often the pre-trend test rejected in the placebo draws, for ``tested``.

    The test is the one PreTrendsPower models by default: reject when any of
    the tested pre-period coefficients is individually significant at
    ``alpha`` (normal critical value), with each draw's own reported standard
    errors, as a fitted model would run it. No violation is present in any
    draw, so this is the test's false-alarm rate on this panel.

    On a placebo-date surface of declared treated units the test is counted
    from each date's own reported pointwise intervals instead (a period
    rejects when its interval excludes zero), so each fit's own reference
    distribution is used; those intervals were built at the diagnosis
    ``alpha``.

    Returns the rate and the number of draws. Raises ``ValueError`` when the
    surface does not carry its per-draw record (it was rebuilt or copied
    field by field) or ``tested`` names a period that is not in it.
    """
    record = getattr(surface, _PRETEST_RECORD, None)
    if record is None:
        raise ValueError(
            "This placebo event study carries no per-draw record, so the "
            "pre-trend test's rejection rate in the placebo draws cannot be "
            "counted. Pass the object diagnose_design(..., event_study=True) "
            "returned (its event_study_results entry), not a rebuilt copy."
        )
    position = {label: i for i, label in enumerate(record["labels"])}
    missing = [label for label in tested if label not in position]
    if missing:
        raise ValueError(
            f"Pre-periods {missing} are not in this placebo event study's "
            f"per-draw record (recorded: {record['labels']})."
        )
    columns = [position[label] for label in tested]
    if "ci_lower" in record:
        lower = record["ci_lower"][:, columns]
        upper = record["ci_upper"][:, columns]
        excluded = np.any((lower > 0.0) | (upper < 0.0), axis=1)
        return float(excluded.mean()), int(lower.shape[0])
    from diff_diff.pretrends import _two_sided_z

    critical = _two_sided_z(alpha)
    abs_t = record["abs_t"]
    rejected = np.any(abs_t[:, columns] > critical, axis=1)
    return float(rejected.mean()), int(abs_t.shape[0])


def _formula_pretest_rate(vcov: np.ndarray, alpha: float) -> float:
    """Rejection rate of the any-coefficient pre-test with no violation.

    The rate Roth's (2022) formula implies: the coefficients are normal with
    covariance ``vcov`` and each is compared with the normal critical value
    times its own standard deviation. This is PreTrendsPower's NIS power at a
    violation of zero.
    """
    from diff_diff.pretrends import _compute_nis_acceptance_prob, _two_sided_z

    critical = _two_sided_z(alpha)
    accept = _compute_nis_acceptance_prob(0.0, np.zeros(vcov.shape[0]), vcov, critical)
    return float(1.0 - accept)


def _pretest_size_ok(counted: float, expected: float, n_draws: int) -> bool:
    """Whether the counted no-violation rejection rate agrees with the expected one.

    True when the two differ by at most 1.96 Monte Carlo standard errors of a
    rate estimated from ``n_draws`` replicates at the expected rate, in both
    directions: a pre-test that rejects less often than the formula assumes
    makes the planned power too high, one that rejects more often makes it
    meaningless. Unlike ``_size_bound`` there is no floor: the check compares
    the counted rate with a computed one, not with a nominal level.
    """
    if n_draws <= 0 or not np.isfinite(counted) or not np.isfinite(expected):
        return False
    tolerance = 1.96 * math.sqrt(expected * (1.0 - expected) / n_draws)
    return bool(abs(counted - expected) <= tolerance)


def _event_study_lines(diagnosis: "DesignDiagnosisResults", width: int) -> List[str]:
    """The placebo event-study block of ``DesignDiagnosisResults.summary()``."""
    lines = ["", "-" * width, "Placebo event studies (no-effect runs)".center(width), "-" * width]
    if not diagnosis._event_study_checks:
        lines.append("None recorded.")
        return lines
    dates = diagnosis.treated_units is not None
    lines.append(f"{'':<22}{'':>6}{'':>6}{'':>5}{'':>14}{'All pre-periods test':>25}")
    lines.append(
        f"{'Estimator':<22}{('Dates' if dates else 'Draws'):>6}{'Excl.':>6}{'Pre':>5}"
        f"{'SE ratio':>14}{'counted':>9}{'assumed':>9}{'Agree':>7}"
    )
    for label, checks in diagnosis._event_study_checks.items():
        ratios = list(checks["se_ratio"].values())
        if dates:
            assumed, agree = "-", "-"
        else:
            assumed = _fmt_rate(checks["pretest_expected_rate"])
            agree = "yes" if checks["pretest_agrees"] else "NO"
        lines.append(
            f"{label[:21]:<22}{checks['n_draws']:>6}{checks['n_excluded']:>6}"
            f"{checks['n_pre']:>5}{f'{min(ratios):.2f} to {max(ratios):.2f}':>14}"
            f"{_fmt_rate(checks['pretest_rejection_rate']):>9}"
            f"{assumed:>9}{agree:>7}"
        )
        if dates:
            lines.append(
                f"  {label[:21]}: {_fmt_num(checks['n_effective'])} effective dates "
                f"(window {checks['window']}); largest lean "
                f"{checks['lean']:.2f} spreads"
            )
    if dates:
        lines.extend(
            [
                "",
                "'All pre-periods test': how often the pre-trend test over every",
                "pre-period, as each fit reports it, rejected over the placebo dates.",
                "PreTrendsPower counts planned power over the same dates (no formula);",
                "it is withheld when a size check failed. 'Lean': the largest mean",
                "placebo pre-period coefficient over its spread across the dates.",
                "'SE ratio': mean reported standard error of a pre-period coefficient",
                "over its spread across the dates.",
            ]
        )
        return lines
    lines.extend(
        [
            "",
            "'All pre-periods test': how often a pre-trend test over every pre-period",
            "(any coefficient individually significant) rejected in the no-effect",
            "draws, and how often the power formula assumes it does. PreTrendsPower",
            "repeats this comparison for the pre-periods it is asked to plan and",
            "reports planned power only where the two agree;",
            "PreTrendsPower().power_by_pre_periods(...) shows it by number tested.",
            "'SE ratio': mean reported standard error of a pre-period coefficient",
            "over its spread across the draws.",
        ]
    )
    return lines


# ---------------------------------------------------------------------------
# Size check
# ---------------------------------------------------------------------------


def _size_bound(alpha: float, n: float) -> float:
    """The largest no-effect rejection rate that passes the size check.

    ``1.5 * alpha``, or ``alpha`` plus 1.96 standard errors of a rate of
    ``alpha`` over ``n`` draws where that is higher. The second term shrinks
    toward ``alpha`` as ``n`` grows, so on its own it would fail a candidate
    whose true size is a little above ``alpha`` more often the more draws were
    run. The floor of ``1.5 * alpha`` stops that: at ``alpha = 0.05`` it binds
    from 292 draws up, and below that the Monte Carlo term is the larger.
    """
    return float(max(1.5 * alpha, alpha + 1.96 * np.sqrt(alpha * (1.0 - alpha) / n)))


def _size_controlled(
    rejection_rate: float,
    n_scored: int,
    n_lost: int,
    alpha: float,
    n_effective: Optional[float] = None,
    max_bound: Optional[float] = None,
) -> bool:
    """Whether a no-effect run is consistent with the nominal level.

    False when nothing was scored, or when more than 10% of the replicates
    were lost (an estimator that fails on hard draws would otherwise look
    better than it is). Otherwise true exactly when the rejection rate is at
    most ``_size_bound``: ``1.5 * alpha``, or ``alpha`` plus 1.96 Monte Carlo
    standard errors at ``alpha`` where that is higher.

    ``n_effective`` replaces the scored count in that bound when the scored
    replicates are dependent (placebo dates of declared treated units); the
    lost share is still taken over the scored count.

    ``max_bound`` is a ceiling on the bound itself: the check fails when the
    bound reaches it, so that a pass always rules out a rejection rate that
    high. With ``n_effective`` given it defaults to ``_MAX_DATES_BOUND``.
    """
    if n_scored <= 0:
        return False
    if n_lost / (n_scored + n_lost) > _MAX_LOST_SHARE:
        return False
    bound = _size_bound(alpha, n_scored if n_effective is None else n_effective)
    if max_bound is None and n_effective is not None:
        max_bound = _MAX_DATES_BOUND
    if max_bound is not None and (bound >= max_bound or rejection_rate >= max_bound):
        return False
    # "At most": a rate equal to the limit passes even where rounding leaves
    # the computed limit a hair below it (1.5 * 0.15 is 0.22499999999999998).
    return bool(
        rejection_rate <= bound or math.isclose(rejection_rate, bound, rel_tol=1e-12, abs_tol=0.0)
    )


def _effective_dates(n_scored: int, window: int) -> float:
    """Effective number of placebo dates of declared treated units.

    Dates whose windows (``window`` periods each) share data are dependent.
    Grouping the dates by position modulo ``window`` gives groups of windows
    that share no period, and the standard deviation of the rate over all
    dates is at most the weighted sum of the groups' standard deviations,
    which is at most that of ``n_scored / window`` independent draws. Never
    below one; NaN when nothing was scored.
    """
    if n_scored <= 0:
        return float("nan")
    return max(1.0, n_scored / window)


def _planned_mde(ci_lb: np.ndarray, ci_ub: np.ndarray, power: float) -> float:
    """Minimum detectable effect from no-effect intervals, larger direction.

    An effect ``theta`` that shifts every interval by ``theta`` puts the
    interval on the effect's side of zero when ``ci_lb + theta > 0`` (positive
    effect) or ``ci_ub - theta < 0`` (negative effect). Returns the smallest
    magnitude from which the share of intervals on the effect's side is at
    least ``power`` in both directions: the larger of the two one-sided
    values, never below zero. At the returned value itself one endpoint sits
    on zero, which is not an exclusion; the target holds above it.
    """
    a = np.asarray(ci_lb, dtype=float)
    b = np.asarray(ci_ub, dtype=float)
    k = max(int(np.ceil(power * a.size - 1e-9)), 1)
    positive = float(np.sort(-a)[k - 1])
    negative = float(np.sort(b)[k - 1])
    return max(positive, negative, 0.0)


def _count_post(time_periods: Sequence[Any], adoption_period: Any) -> int:
    """Number of panel periods from the adoption period onward."""
    return int(sum(1 for period in time_periods if period >= adoption_period))


# ---------------------------------------------------------------------------
# Data fingerprint
# ---------------------------------------------------------------------------


def _is_missing(value: Any) -> bool:
    if value is None or value is pd.NaT:
        return True
    if value is getattr(pd, "NA", None):
        return True
    return isinstance(value, (float, np.floating)) and bool(np.isnan(value))


def _encode_cell(value: Any) -> List[str]:
    """Tagged text for one cell, so distinct values never encode alike.

    Numbers are encoded by value, not by storage type: ``1`` and ``1.0`` are
    the same cell. pandas stores an integer column as float as soon as any
    row is missing, so a type tag would make the digest of some rows depend
    on rows outside them.
    """
    if _is_missing(value):
        return ["n", ""]
    if isinstance(value, (bool, np.bool_)):
        return ["b", "True" if bool(value) else "False"]
    if isinstance(value, (int, np.integer)):
        return ["i", str(int(value))]
    if isinstance(value, (float, np.floating)):
        number = float(value)
        if number.is_integer():
            return ["i", str(int(number))]
        return ["f", format(number, ".17g")]
    if isinstance(value, np.datetime64):
        return ["t", pd.Timestamp(value).isoformat()]
    if isinstance(value, (datetime, date)):
        return ["t", value.isoformat()]
    if isinstance(value, str):
        return ["s", value]
    return ["o:" + type(value).__name__, repr(value)]


def _data_fingerprint(panel: pd.DataFrame, unit: str, time: str) -> Tuple[str, List[str]]:
    """SHA-256 of a canonical text of the panel, and the columns it covers.

    Rows are sorted by (unit, time) and columns by name, so the digest does
    not depend on row or column order. The text is built by hand (one JSON
    line of type-tagged cells per row) so that it does not depend on the
    pandas version.
    """
    by_name = {str(c): c for c in panel.columns}
    if len(by_name) != len(panel.columns):
        raise ValueError(
            "data has column labels that are equal as strings (for example 1 and "
            "'1'); the data fingerprint needs distinct column names. Rename them."
        )
    columns = sorted(by_name)
    ordered = panel.sort_values([unit, time], kind="mergesort")
    digest = hashlib.sha256()
    digest.update(json.dumps(columns, ensure_ascii=True, separators=(",", ":")).encode("utf-8"))
    column_values = [ordered[by_name[name]].tolist() for name in columns]
    for row in zip(*column_values):
        line = json.dumps(
            [_encode_cell(value) for value in row], ensure_ascii=True, separators=(",", ":")
        )
        digest.update(b"\n")
        digest.update(line.encode("utf-8"))
    return digest.hexdigest(), columns


def _period_digests(panel: pd.DataFrame, unit: str, time: str, periods: Sequence[Any]) -> List[str]:
    """One ``_data_fingerprint`` per period: the rows of that period, all columns.

    The rows are grouped by period once (in their order in ``panel``), so the
    cost does not grow with the square of the number of periods. A period
    with no rows hashes the empty frame.
    """
    groups = panel.groupby(time, sort=False, dropna=False, observed=True).indices
    empty = np.array([], dtype=np.intp)
    return [
        _data_fingerprint(panel.iloc[groups.get(period, empty)], unit, time)[0]
        for period in periods
    ]


def _concatenated_digest(digests: Sequence[str]) -> str:
    """SHA-256 of per-period digests in order (one line each)."""
    return hashlib.sha256("\n".join(digests).encode("ascii")).hexdigest()


def _unit_code(value: Any) -> List[str]:
    """A unit identifier as JSON data that compares exactly: ``[type tag, text]``.

    The encoding of the data fingerprint, after the identifier normalization
    of ``treated_units``; a timezone-aware timestamp is taken in UTC, so the
    same instant always encodes alike.
    """
    key = _identifier_key(value)
    if isinstance(key, pd.Timestamp) and key.tzinfo is not None:
        key = key.tz_convert("UTC")
    return _encode_cell(key)


# ---------------------------------------------------------------------------
# JSON values of a design lock
# ---------------------------------------------------------------------------


def _json_value(value: Any, path: str, nonfinite: str = "raise") -> Any:
    """``value`` as plain JSON data, or ``ValueError`` naming ``path``.

    Strict on purpose: a lock must rebuild the estimator exactly, so anything
    that is not a JSON scalar, list or string-keyed mapping is refused instead
    of being passed through. ``nonfinite="none"`` maps NaN and infinities to
    ``None`` (result records); ``"raise"`` refuses them (configuration).
    """
    if value is None or isinstance(value, str):
        return value
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        number = float(value)
        if math.isfinite(number):
            return number
        if nonfinite == "none":
            return None
        raise ValueError(f"{path} is a non-finite number ({number!r})")
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if isinstance(value, (list, tuple)):
        return [_json_value(item, f"{path}[{i}]", nonfinite) for i, item in enumerate(value)]
    if isinstance(value, Mapping):
        converted: Dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise ValueError(f"{path} has a key that is not a string ({key!r})")
            converted[key] = _json_value(item, f"{path}.{key}", nonfinite)
        return converted
    raise ValueError(f"{path} holds a {type(value).__name__}, which cannot be written as JSON")


def _snapshot(values: Mapping[str, Any]) -> Dict[str, Any]:
    """Each value as JSON data, or a marker when it has no JSON form.

    Taken at diagnosis time and compared again in ``lock()``: the stored
    estimators and ``fit()`` keywords are live objects, and a lock must record
    the configuration that produced the numbers it reports.
    """
    snapshot: Dict[str, Any] = {}
    for name, value in values.items():
        try:
            snapshot[str(name)] = _json_value(value, str(name))
        except ValueError:
            snapshot[str(name)] = ["<not lockable>", repr(value)]
    return snapshot


def _unlockable(estimator: Any, estimator_kwargs: Dict[str, Any]) -> List[str]:
    """Why ``lock()`` would refuse this configuration (empty when it would not)."""
    problems: List[str] = []
    for group, values in (
        ("params", estimator.get_params()),
        ("estimator_kwargs", estimator_kwargs),
    ):
        for name, value in values.items():
            try:
                _json_value(value, f"{group}.{name}")
            except ValueError as exc:
                problems.append(str(exc))
    return problems


def _lock_digest(payload: Mapping[str, Any]) -> str:
    """SHA-256 of the canonical JSON of a lock's fields (without ``sha256``)."""
    text = json.dumps(
        payload, sort_keys=True, ensure_ascii=True, separators=(",", ":"), allow_nan=False
    )
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


def _resolve_estimators(
    estimators: Union[Sequence[Any], Mapping[str, Any]],
) -> Dict[str, Any]:
    """Label -> estimator, in input order."""
    if isinstance(estimators, Mapping):
        resolved = {str(label): est for label, est in estimators.items()}
        if len(resolved) != len(estimators):
            raise ValueError("estimators has labels that are equal as strings.")
    else:
        if isinstance(estimators, (str, bytes)) or not isinstance(estimators, Sequence):
            raise TypeError(
                "estimators must be a list of estimator instances or a mapping "
                "from label to estimator instance."
            )
        resolved = {}
        for est in estimators:
            label = type(est).__name__
            if label in resolved:
                raise ValueError(
                    f"estimators contains more than one {label}. Pass a mapping "
                    f"from label to estimator to compare variants of one class, "
                    f"e.g. {{'did': {label}(), 'did_clustered': {label}(cluster=...)}}."
                )
            resolved[label] = est
    if not resolved:
        raise ValueError("estimators is empty.")
    return resolved


def _validate_estimators(
    resolved: Dict[str, Any],
    alpha: float,
    staggered: bool,
    unit: str,
    resample_units: bool,
    declared_units: bool = False,
) -> None:
    for label, est in resolved.items():
        name = type(est).__name__
        if name not in _SUPPORTED_ESTIMATORS:
            raise ValueError(
                f"Estimator '{label}' is a {name}, which diagnose_design does not "
                f"support. Supported: {', '.join(_SUPPORTED_ESTIMATORS)}."
            )
        params = est.get_params()
        est_alpha = params.get("alpha", alpha)
        if float(est_alpha) != float(alpha):
            raise ValueError(
                f"Estimator '{label}' has alpha={est_alpha} but diagnose_design was "
                f"called with alpha={alpha}. Coverage is computed from each fit's "
                f"own confidence interval, so the two must be equal exactly."
            )
        anticipation = params.get("anticipation", 0)
        if anticipation != 0:
            raise ValueError(
                f"Estimator '{label}' has anticipation={anticipation}. Its aggregate "
                f"then averages periods before adoption, where no effect is "
                f"injected, so bias and coverage would be scored against the wrong "
                f"target. diagnose_design supports anticipation=0 only."
            )
        if params.get("vcov_type") == "conley":
            raise ValueError(
                f"Estimator '{label}' uses vcov_type='conley', which diagnose_design "
                f"does not support: resampled copies of a unit would share one location, "
                f"and the static two-period estimators are not given the calendar "
                f"column that their Conley fit needs as time=."
            )
        cluster = params.get("cluster")
        # StackedDiD's ``cluster`` is a mode ("unit" / "unit_subexp"), not a column.
        if resample_units and name != "StackedDiD" and isinstance(cluster, str) and cluster != unit:
            raise ValueError(
                f"Estimator '{label}' clusters on column '{cluster}', but with "
                f"resample_units=True a unit drawn twice gets a fresh id in "
                f"'{unit}' only, so its copies would share one '{cluster}' cluster. "
                f"Cluster on '{unit}', or pass resample_units=False to keep the "
                f"panel, and its clusters, as observed."
            )
        if declared_units and name != "StackedDiD" and isinstance(cluster, str) and cluster != unit:
            raise ValueError(
                f"Estimator '{label}' clusters on column '{cluster}', which is not "
                f"supported with treated_units: the random-units check assigns "
                f"placebo treatment unit by unit, so it would not reproduce the "
                f"number of treated '{cluster}' clusters of the declared units and "
                f"could pass inference that fails for them. Cluster on '{unit}'."
            )
        if staggered and name in _COMMON_TIMING_ESTIMATORS:
            raise ValueError(
                f"Estimator '{label}' ({name}) needs one common adoption period, but "
                f"cohort_periods declares a staggered design. Pass a single adoption "
                f"period, or drop this estimator."
            )


def _validate_estimator_kwargs(resolved: Dict[str, Any], estimator_kwargs: Dict[str, Any]) -> None:
    refused = [key for key in estimator_kwargs if key in _REFUSED_FIT_KEYS]
    if refused:
        raise ValueError(
            f"estimator_kwargs may not contain {sorted(refused)}: diagnose_design "
            f"supplies the outcome and the placebo treatment columns itself."
        )
    for label, est in resolved.items():
        parameters = inspect.signature(est.fit).parameters
        if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in parameters.values()):
            continue
        unknown = [key for key in estimator_kwargs if key not in parameters]
        if unknown:
            raise ValueError(
                f"estimator_kwargs key(s) {sorted(unknown)} are not accepted by "
                f"{type(est).__name__}.fit (estimator '{label}'). estimator_kwargs "
                f"is applied to every estimator."
            )


def _with_exact_keys(data: pd.DataFrame, unit: str, time: str) -> pd.DataFrame:
    """The panel with unit and period labels in a form every fit can use.

    Half-precision unit labels are widened to ``float64`` (pandas cannot index
    or group them), and unsigned integer periods are held as ``int64`` (an
    estimator that subtracts an adoption period would wrap on event times
    before it; input contract IC-07, IC-10). Both conversions are exact; an
    unsigned period beyond ``int64`` is refused.
    """
    if not (isinstance(data.get(unit), pd.Series) and isinstance(data.get(time), pd.Series)):
        return data  # a missing or duplicated label is reported by the caller
    changes: Dict[str, Any] = {}
    if data[unit].dtype == np.float16:
        changes[unit] = data[unit].astype(np.float64)
    if pd.api.types.is_unsigned_integer_dtype(data[time].dtype):
        periods = data[time].to_numpy(dtype=np.uint64)
        if periods.size and periods.max() > np.iinfo(np.int64).max:
            raise ValueError(f"'{time}' has unsigned periods beyond the int64 range; shift them.")
        changes[time] = periods.astype(np.int64)
    return data.assign(**changes) if changes else data


def _is_run_end_encoded(dtype: Any) -> bool:
    """A run-end-encoded Arrow dtype (pandas cannot take rows of it)."""
    arrow_dtype = getattr(pd, "ArrowDtype", None)
    if arrow_dtype is None or not isinstance(dtype, arrow_dtype):
        return False
    import pyarrow as pa  # present whenever an ArrowDtype column exists

    is_ree = getattr(pa.types, "is_run_end_encoded", None)
    return bool(is_ree is not None and is_ree(dtype.pyarrow_dtype))


def _selectable_columns(
    frame: pd.DataFrame,
    outcome: Optional[str] = None,
    owner: str = "DesignLock",
    strict: bool = True,
    decode: Optional[Sequence[Any]] = None,
) -> pd.DataFrame:
    """``frame`` in a form pandas can take rows of.

    Every column of non-native byte order is converted to native (a
    big-endian ``float64`` outcome, which IC-01 covers, raises on row
    selection on a little-endian machine); the conversion is exact. A
    run-end-encoded Arrow outcome (also covered by IC-01; Arrow has no
    ``take`` for it) is decoded to its plain Arrow type, without converting
    its values: the caller checks exactness and finiteness on the rows it
    keeps, so a value outside them does not matter. Every other run-end-encoded
    column (a covariate, a calendar, an identifier) is decoded as well,
    whatever its value type and without converting a value
    (``_run_end_decoded``), so that windowing and the fingerprint can take its
    rows; one Arrow
    cannot decode (a nested encoding, or a value type the installed pyarrow
    has no decoding kernel for) is left as it is. ``decode`` limits that to
    the columns its names select, by pandas' lookup or by string name (and
    the outcome), for a caller that reads only those (``reconcile``), so an
    unused column is not expanded.

    With ``strict`` a run-end-encoded outcome that cannot be decoded (a
    nested encoding, a non-numeric value type) raises ``TypeError``;
    otherwise it is left as it is, so the call never raises. A frame with
    repeated column labels is returned as it is (the caller reports those).
    """
    if not isinstance(frame, pd.DataFrame) or not frame.columns.is_unique:
        return frame
    changes = {
        label: dtype.newbyteorder("=")
        for label, dtype in frame.dtypes.items()
        if isinstance(dtype, np.dtype) and not dtype.isnative
    }
    if changes:
        frame = frame.astype(changes)
    if not any(_is_run_end_encoded(dtype) for dtype in frame.dtypes):
        return frame
    matches = (
        []
        if outcome is None
        else [i for i, c in enumerate(frame.columns) if str(c) == str(outcome)]
    )
    target = matches[0] if len(matches) == 1 else None
    # Positions either lookup can select for a listed name: pandas' own (a
    # column labelled 2 for 2.0) and the unique string name.
    wanted: Optional[set] = None
    if decode is not None:
        strings = _string_positions(frame)  # once: a wide frame has many names
        wanted = {
            i
            for name in decode
            if name is not None
            for i in _column_positions(frame, name, strings)
        }
    decoded: Dict[Any, pd.Series] = {}
    for position, dtype in enumerate(frame.dtypes):
        if not _is_run_end_encoded(dtype):
            continue
        label = frame.columns[position]
        if position == target:
            try:
                decoded[label] = _decode_encoded_arrow(frame[label], owner=owner, name=label)
            except TypeError:
                if strict:
                    raise
            continue
        if wanted is not None and position not in wanted:
            continue
        values = _run_end_decoded(frame[label])
        if values is not None:
            decoded[label] = values
    if not decoded:
        return frame
    # A shallow copy: the columns left as they are are not copied, and
    # replacing a column of the copy leaves the caller's frame unchanged.
    frame = frame.copy(deep=False)
    for label, values in decoded.items():
        frame[label] = values
    return frame


def _run_end_decoded(column: pd.Series) -> Optional[pd.Series]:
    """A run-end-encoded column decoded, or None when Arrow cannot decode it.

    A column of floats becomes the NumPy column of the same type, a missing
    value becoming NaN (which the fingerprint and the estimators read as
    missing, as they read Arrow's null); a column of integers or booleans
    with no missing value becomes the NumPy column of the same type. So an
    encoded covariate reaches the estimator as the dense column would. Any
    other column keeps its plain Arrow type. No value is converted. None when
    Arrow cannot decode it (a nested encoding, or a value type the installed
    pyarrow has no decoding kernel for).
    """
    import pyarrow as pa
    import pyarrow.compute as pc

    value_type = column.dtype.pyarrow_dtype.value_type
    data = column.array.__arrow_array__()
    if not isinstance(data, pa.ChunkedArray):
        data = pa.chunked_array([data])
    try:
        chunks = [pc.run_end_decode(chunk) for chunk in data.chunks]
        decoded = pa.chunked_array(chunks, type=value_type)
    except (pa.ArrowNotImplementedError, pa.ArrowInvalid, pa.ArrowTypeError):
        return None
    exact = pa.types.is_integer(value_type) or pa.types.is_boolean(value_type)
    if pa.types.is_floating(value_type) or (exact and decoded.null_count == 0):
        # Arrow and NumPy hold these types identically: the values are kept.
        return pd.Series(
            decoded.to_numpy(zero_copy_only=False), index=column.index, name=column.name
        )
    return pd.Series(pd.arrays.ArrowExtensionArray(decoded), index=column.index, name=column.name)


def _untreated_rows(
    data: pd.DataFrame,
    outcome: str,
    unit: str,
    time: str,
    first_treat: Optional[str],
    owner: str = "diagnose_design",
) -> Tuple[pd.DataFrame, int]:
    """Drop every row from the earliest real adoption on.

    Reads the ``unit``, ``time`` and ``first_treat`` columns to choose the
    rows; a run-end-encoded outcome is decoded first so its rows can be taken
    (its values are checked later, on the rows kept). The time and cohort
    columns pass the input contract's label clauses (IC-10 to IC-13, IC-15,
    IC-19; ``_input_boundary.check_inputs``) and are read as converted from
    then on: an ``object`` column of whole numbers becomes ``int64``. IC-14
    (unevenly spaced periods) is left to each candidate's own fit: one that
    does arithmetic on the calendar labels warns about it.
    """
    if not isinstance(data, pd.DataFrame):
        raise TypeError("data must be a pandas DataFrame.")
    data = _selectable_columns(data, outcome, owner=owner)
    needed = [outcome, unit, time] + ([first_treat] if first_treat is not None else [])
    missing = [col for col in needed if col not in data.columns]
    if missing:
        raise ValueError(f"Column(s) {missing} not found in data.")
    present = [col for col in _PLACEBO_COLUMNS if col in data.columns]
    if present:
        raise ValueError(
            f"data already has column(s) {present}; {owner} reserves the "
            f"'_placebo_' prefix. Rename them."
        )
    labels = [time] + ([first_treat] if first_treat is not None else [])
    for column in labels:
        # The shared check skips a repeated column name, so refuse it here.
        problem = _column_problem(data, column)
        if problem is not None:
            raise ValueError(f"{owner}: {problem}.")
    data = _input_boundary.check_inputs(
        data, owner=owner, labels=tuple(labels), label_exempt=("IC-14",)
    )
    if data[unit].isna().any():
        raise ValueError(f"'{unit}' must not contain missing values.")
    data = _with_exact_keys(data, unit, time)

    n_dropped = 0
    panel = data
    if first_treat is not None:
        if (data.groupby(unit, observed=True)[first_treat].nunique(dropna=False) > 1).any():
            raise ValueError(f"'{first_treat}' must be constant within each unit.")
        values = data[first_treat].to_numpy(dtype=float)
        adopted = np.isfinite(values) & (values > 0)
        if adopted.any():
            first_period = data[time].min()
            always = sorted(data.loc[adopted & (values <= first_period), unit].unique().tolist())
            if always:
                shown = ", ".join(repr(u) for u in always[:5])
                more = f" and {len(always) - 5} more" if len(always) > 5 else ""
                raise ValueError(
                    f"{len(always)} unit(s) are treated from the first period on "
                    f"({shown}{more}), so no untreated period exists for them. "
                    f"Drop always-treated units before calling diagnose_design."
                )
            earliest = float(values[adopted].min())
            keep = _period_values(data[time]).astype(float) < earliest
            n_dropped = int((~keep).sum())
            panel = data.loc[keep]

    if len(panel) == 0:
        raise ValueError("No untreated rows remain after truncation.")
    return panel, n_dropped


# An injected effect must reach the outcome to this relative precision.
_INJECTION_RTOL = 1e-6


# Two rules, applied to each fitted result, keep fits whose inference is
# float64 rounding residue out of every rate (see _rounding_problem). (1) A
# fit whose standard error is at most _ROUNDING_SE_RTOL of the window's
# largest outcome magnitude cannot be told apart from rounding residue: fits
# made exact by their own regressors measured at most 1e-14. (2) On a window
# whose outcome departs from unit plus period effects by at most
# _NOISELESS_RTOL of that magnitude (exactly additive windows measure a few
# times 1e-15, noise with a standard deviation of 1e-8 on a level of 20 about
# 1e-9), rounding can exceed rule 1's threshold, so the fit is repeated with a
# constant added to the outcome and lost if its standard error moves by more
# than _SHIFT_SE_RTOL.
_NOISELESS_RTOL = 1e-12
_ROUNDING_SE_RTOL = 1e-12
_SHIFT_SE_RTOL = 1e-6
# Frame attribute set by the placebo generators (see _Untreated).
_UNTREATED_KEY = "_placebo_untreated_outcome"
# ``DataFrame.attrs`` key: the frame is a placebo run of a rollout in waves, every
# one of which must have a weight in the estimate.
_ROLLOUT_KEY = "_diff_diff_design_rollout"
_NOISELESS_MESSAGE = (
    "the outcome in this placebo window has no variation beyond unit and period "
    "effects, so its standard errors are rounding residue and size and power are "
    "undefined"
)
_ROUNDING_SE_MESSAGE = (
    "the fit's standard error is at the rounding level of the outcome (at most "
    "1e-12 of its magnitude), so its inference is rounding residue"
)


def _noiseless_refusal(where: str) -> str:
    return (
        f"Every fit's standard error in {where} is at the rounding level of the "
        f"outcome (the outcome has no variation beyond what the estimator's model "
        f"explains exactly, or too little to tell apart from float64 rounding), so "
        f"size and power are undefined on this data. diagnose_design needs an "
        f"outcome with noise; an outcome far from zero can be recentred first."
    )


class _Untreated:
    """What the rounding rules need from a placebo window, computed from its
    outcome before any injected effect and carried in the frame's ``attrs``.
    Compared by identity and not copied when pandas copies ``attrs``."""

    __slots__ = ("noiseless", "magnitude")

    def __init__(self, values: np.ndarray, n_units: int) -> None:
        self.noiseless = _is_noiseless(values, n_units)
        self.magnitude = float(np.max(np.abs(values))) if values.size else 0.0

    def __deepcopy__(self, memo: Dict[int, Any]) -> "_Untreated":
        return self


def _is_noiseless(values: np.ndarray, n_units: int) -> bool:
    """Whether a unit-major, balanced window is exactly unit effects plus
    period effects (rule 1 above)."""
    grid = np.asarray(values, dtype=np.float64).reshape(n_units, -1)
    residual = grid - grid.mean(axis=1, keepdims=True) - grid.mean(axis=0) + grid.mean()
    return bool(np.max(np.abs(residual)) <= _NOISELESS_RTOL * np.max(np.abs(grid)))


def _is_noiseless_window(data: pd.DataFrame) -> bool:
    untreated = data.attrs.get(_UNTREATED_KEY)
    return isinstance(untreated, _Untreated) and untreated.noiseless


def _rounding_problem(
    data: pd.DataFrame, result: Any, estimator: Any, fit_kwargs: Dict[str, Any]
) -> Optional[str]:
    """Why a fit on this placebo window is rounding residue, else None. Frames
    that are not placebo windows are never flagged.

    Rule 2: a standard error at most _ROUNDING_SE_RTOL of the outcome's
    magnitude. Rule 1: on a window whose outcome is exactly unit plus period
    effects, whether the inference is degenerate depends on the candidate's
    model (a DiD without unit effects has genuine variance there), so the fit
    is repeated with a constant added to the outcome: a genuine standard error
    does not move, rounding residue does.
    """
    untreated = data.attrs.get(_UNTREATED_KEY)
    if not isinstance(untreated, _Untreated):
        return None
    se = abs(float(result.se))
    if se <= _ROUNDING_SE_RTOL * untreated.magnitude:
        return _ROUNDING_SE_MESSAGE
    if not untreated.noiseless:
        return None
    outcome = fit_kwargs.get("outcome")
    # A power of two at the window's own magnitude: the check does not depend
    # on the outcome's units (magnitude > 0 here, else rule 1 has applied).
    shift = 2.0 ** math.ceil(math.log2(untreated.magnitude))
    shifted = data.copy()
    shifted[outcome] = shifted[outcome].to_numpy(dtype=np.float64) + shift
    try:
        with rounding_screen_off():
            repeat = _clone(estimator).fit(shifted, **fit_kwargs)
        repeat_se = abs(float(repeat.se))
    except _DATA_DEPENDENT_ERRORS:
        return _NOISELESS_MESSAGE
    if not np.isfinite(repeat_se) or abs(repeat_se - se) > _SHIFT_SE_RTOL * se:
        return _NOISELESS_MESSAGE
    return None


class _InexactEffect(ValueError):
    """An effect that float64 addition would round away or change."""


def _inject(values: np.ndarray, rows: np.ndarray, effect: float, name: str) -> np.ndarray:
    """Add ``effect`` to ``values`` on ``rows``, refusing a sum that loses it.

    Far above the effect's own size, ``float64`` addition rounds the effect
    away or to another amount, and the fits would be scored against an effect
    that was never applied. The realized increments are checked directly.
    """
    before = values[rows]
    after = before + effect
    if after.size and np.max(np.abs((after - before) - effect)) > _INJECTION_RTOL * abs(effect):
        raise _InexactEffect(
            f"An effect of {effect:g} cannot be added to '{name}' exactly: the "
            f"outcome's level (up to {np.max(np.abs(before)):g}) is too large for an "
            f"effect of that size in float64. Recentre the outcome (subtract its "
            f"mean) before diagnosing."
        )
    values[rows] = after
    return values


def _outcome_as_float(column: pd.Series, name: str) -> np.ndarray:
    """The outcome as ``float64``, converted once and exactly by the library's
    outcome rule (input contract IC-01, IC-02, IC-03).

    The diagnosis has no conversion of its own: ``_outcome_to_float64`` reads
    every form estimators accept (a ``bool`` as 0/1, Sparse values and fill
    value each by their own type, Arrow encodings, ``object`` columns of real
    numbers) and refuses the rest. Every placebo fit, with or without an
    injected effect, sees these values, so no fit depends on the column's own
    dtype (an estimator that subtracts unsigned integers would wrap on a
    decline). A missing, inexact or non-finite value is refused.
    """
    try:
        values = _outcome_to_float64(column, owner="diagnose_design", name=name)
    except TypeError as exc:
        raise ValueError(f"'{name}' must be numeric: {exc}") from None
    except ValueError as exc:
        # The converter raises ValueError only for a value float64 cannot hold.
        raise ValueError(
            f"'{name}' has values float64 cannot hold exactly; diagnose_design fits "
            f"the outcome as float64. Rescale or recentre it. ({exc})"
        ) from None
    if np.isnan(values).any():
        raise ValueError(f"'{name}' has missing values; diagnose_design needs a complete panel.")
    if not np.all(np.isfinite(values)):
        raise ValueError(f"'{name}' has non-finite values; diagnose_design needs finite outcomes.")
    return values


def _check_panel(panel: pd.DataFrame, outcome: str, unit: str, time: str) -> pd.DataFrame:
    """Validate outcomes and balance; return the panel sorted by (unit, time)."""
    # One outcome rule (IC-01, IC-02): the diagnosis accepts and refuses what
    # estimators do (see _outcome_as_float).
    panel = panel.assign(**{outcome: _outcome_as_float(panel[outcome], outcome)})
    if panel[unit].dtype == np.float16:
        # pandas cannot index or group half-precision labels; widening is exact.
        panel = panel.assign(**{unit: panel[unit].astype(np.float64)})
    if panel.duplicated([unit, time]).any():
        raise ValueError(f"data has more than one row per ({unit}, {time}).")
    n_units = panel[unit].nunique()
    n_periods = panel[time].nunique()
    if len(panel) != n_units * n_periods:
        raise ValueError(
            "diagnose_design needs a balanced panel (every unit observed in "
            f"every period); found {len(panel)} rows for {n_units} units x "
            f"{n_periods} periods."
        )
    return panel.sort_values([unit, time], kind="mergesort").reset_index(drop=True)


def _select_columns(frame: pd.DataFrame, data_columns: Sequence[str]) -> pd.DataFrame:
    """The columns a fingerprint covers, found by their names as strings."""
    by_name = {str(c): c for c in frame.columns}
    if len(by_name) != len(frame.columns):
        # Otherwise a diagnosed column could be swapped for a same-named one.
        raise ValueError(
            "data has column labels that are equal as strings (for example 1 and "
            "'1'), so the diagnosed columns cannot be identified. Rename them."
        )
    missing = [name for name in data_columns if name not in by_name]
    if missing:
        raise ValueError(f"Column(s) {missing} of the diagnosed panel are not in data.")
    return frame[[by_name[name] for name in data_columns]]


def _as_fitted_outcome(rows: pd.DataFrame, outcome: str) -> pd.DataFrame:
    """``rows`` with the outcome converted to ``float64`` as estimators read it.

    The diagnosed panel is fingerprinted after that conversion, so rows to be
    compared with it are converted the same way, by the library's outcome rule
    (input contract IC-01 to IC-03): an outcome an estimator fits identically
    (integers, ``bool``, Sparse or nullable dtypes, exact ``Fraction`` values)
    fingerprints alike, and one an estimator refuses (numeric strings,
    ``Decimal``, a value ``float64`` cannot hold, a non-finite value) raises
    ``ValueError``.
    """
    matches = [label for label in rows.columns if str(label) == str(outcome)]
    if len(matches) != 1 or not len(rows):
        return rows
    try:
        values = _outcome_to_float64(rows[matches[0]], owner="DesignLock", name=matches[0])
    except TypeError as exc:
        raise ValueError(str(exc)) from exc
    if not np.all(np.isfinite(values)):
        raise ValueError(f"'{outcome}' has missing or non-finite values in the diagnosed periods.")
    converted = rows.copy()
    converted[matches[0]] = values
    return converted


def _validate_cohort_periods(cohort_periods: Any, periods: np.ndarray) -> List[Any]:
    if isinstance(cohort_periods, (str, bytes)) or not isinstance(
        cohort_periods, (list, tuple, np.ndarray)
    ):
        raise TypeError("cohort_periods must be a list of adoption periods (values of time).")
    declared = list(cohort_periods)
    if not declared:
        raise ValueError("cohort_periods is empty; declare at least one adoption period.")
    if len(set(declared)) != len(declared):
        raise ValueError("cohort_periods contains duplicates.")
    for period in declared:
        if period not in periods:
            raise ValueError(
                f"Adoption period {period!r} is not a period of the untreated panel "
                f"(periods run from {periods[0]!r} to {periods[-1]!r})."
            )
        if not period > 0:
            raise ValueError(
                f"Adoption period {period!r} is not positive; 0 marks never-treated "
                f"units. Shift the period values."
            )
        n_before = int(np.sum(periods < period))
        if n_before < _MIN_PRE_PERIODS:
            raise ValueError(
                f"Too few periods: adoption period {period!r} has {n_before} earlier "
                f"period(s) in the untreated panel; at least {_MIN_PRE_PERIODS} are "
                f"needed."
            )
    return declared


def _period_values(column: pd.Series) -> np.ndarray:
    """The calendar column as a plain numpy array (handles nullable dtypes)."""
    if pd.api.types.is_integer_dtype(column):
        return column.to_numpy(dtype=np.int64)
    return column.to_numpy(dtype=float)


def _resolve_n_treated(
    treatment_fraction: Optional[float], n_treated: Optional[int], n_units: int
) -> int:
    if (treatment_fraction is None) == (n_treated is None):
        raise ValueError("Pass exactly one of treatment_fraction, n_treated and treated_units.")
    if treatment_fraction is not None:
        if not 0.0 < treatment_fraction < 1.0:
            raise ValueError(f"treatment_fraction must be in (0, 1), got {treatment_fraction}.")
        count = int(n_units * treatment_fraction)
    else:
        if isinstance(n_treated, bool) or not isinstance(n_treated, (int, np.integer)):
            raise ValueError(f"n_treated must be an integer, got {n_treated!r}.")
        count = int(n_treated)
    if not 1 <= count <= n_units - 1:
        raise ValueError(
            f"The design gives {count} treated unit(s) out of {n_units}; it must "
            f"leave at least one treated and one untreated unit."
        )
    return count


def _resolve_effect_sizes(effect_sizes: Optional[List[float]]) -> List[float]:
    """The effects actually run: 0 first, then the non-zero values, deduplicated."""
    resolved: List[float] = [0.0]
    for effect in effect_sizes or []:
        value = float(effect)
        if not np.isfinite(value):
            raise ValueError(f"effect_sizes must be finite, got {effect!r}.")
        if value not in resolved:
            resolved.append(value)
    return resolved


def _uses_unseeded_bootstrap(estimator: Any) -> bool:
    params = estimator.get_params()
    if "seed" not in params or params["seed"] is not None:
        return False
    if type(estimator).__name__ in _COMMON_TIMING_ESTIMATORS:
        return params.get("inference") == "wild_bootstrap"
    return bool(params.get("n_bootstrap", 0))


# ---------------------------------------------------------------------------
# Placebo generator
# ---------------------------------------------------------------------------


def _labels_from_zero(
    panel: pd.DataFrame, time: str, labels: Sequence[Any]
) -> Tuple[pd.DataFrame, np.ndarray]:
    """``panel`` and calendar ``labels`` shifted so that the first period is ``0``.

    Placebo frames mark never-treated units ``0``, which the estimators refuse on a
    calendar with periods below ``0`` (input contract IC-15). Estimates depend on
    differences between labels only. Other calendars are returned unchanged.
    """
    values = np.asarray(labels)
    if not panel[time].min() < 0:
        return panel, values
    # At full width first: the shift can leave the range of a narrow dtype.
    wide = "int64" if pd.api.types.is_integer_dtype(panel[time].dtype) else "float64"
    calendar = panel[time].astype(wide)
    first = calendar.min()
    if int(calendar.max()) - int(first) >= 2**53:
        raise ValueError(
            f"The periods in '{time}' span 2**53 or more. Number the periods 1, 2, 3, ... "
            "(input contract IC-11)."
        )
    return panel.assign(**{time: calendar - first}), values.astype(wide) - first


def _make_placebo_generator(
    panel: pd.DataFrame,
    outcome: str,
    unit: str,
    time: str,
    n_treated: int,
    cohort_periods: List[Any],
    resample_units: bool,
) -> Callable[..., pd.DataFrame]:
    """A ``data_generator`` for ``simulate_power`` that draws placebo designs.

    ``panel`` is balanced and sorted by (unit, time). The returned callable
    uses only ``treatment_effect`` and ``seed``; the remaining keywords
    ``simulate_power`` passes describe a synthetic design and are ignored.
    """
    panel, cohorts = _labels_from_zero(panel, time, cohort_periods)
    n_periods = panel[time].nunique()
    n_units = len(panel) // n_periods
    period_values = _period_values(panel[time])[:n_periods]
    time_tiled = np.tile(period_values, n_units)
    offsets = np.arange(n_periods)
    outcome_position = panel.columns.get_loc(outcome)
    common = len(cohorts) == 1
    first_treat_dtype = np.result_type(cohorts.dtype, np.int64)

    def data_generator(
        treatment_effect: float = 0.0, seed: Optional[int] = None, **ignored: Any
    ) -> pd.DataFrame:
        rng = np.random.default_rng(seed)
        if resample_units:
            drawn = rng.integers(0, n_units, size=n_units)
            rows = (drawn[:, None] * n_periods + offsets[None, :]).ravel()
            frame = panel.iloc[rows].reset_index(drop=True)
            # Fresh ids: a unit drawn twice becomes two distinct units.
            frame[unit] = np.repeat(np.arange(n_units), n_periods)
        else:
            frame = panel.copy()
        treated_units = rng.choice(n_units, size=n_treated, replace=False)
        first_treat_by_unit = np.zeros(n_units, dtype=first_treat_dtype)
        if common:
            first_treat_by_unit[treated_units] = cohorts[0]
        else:
            first_treat_by_unit[treated_units] = rng.choice(cohorts, size=n_treated)
        first_treat_rows = np.repeat(first_treat_by_unit, n_periods)
        ever_treated = first_treat_rows > 0
        active = ever_treated & (time_tiled >= first_treat_rows)
        values = frame.iloc[:, outcome_position].to_numpy(dtype=float, copy=True)
        untreated = _Untreated(values, n_units)
        if treatment_effect != 0.0:
            frame[outcome] = _inject(values, active, treatment_effect, outcome)
        frame.attrs[_UNTREATED_KEY] = untreated
        frame[_FIRST_TREAT_COLUMN] = first_treat_rows
        frame[_TREATED_COLUMN] = ever_treated.astype(int)
        frame.attrs[_ROLLOUT_KEY] = not common
        if common:
            frame[_POST_COLUMN] = (time_tiled >= cohorts[0]).astype(int)
        return frame

    return data_generator


def _fit_kwargs(
    estimator: Any,
    outcome: str,
    unit: str,
    time: str,
    estimator_kwargs: Dict[str, Any],
    treatment: str = _TREATED_COLUMN,
    post: str = _POST_COLUMN,
    first_treat: str = _FIRST_TREAT_COLUMN,
) -> Dict[str, Any]:
    """
    The complete ``fit()`` keywords for one estimator.

    The treatment columns default to the placebo frame's; ``DesignLock.fit``
    passes the analysis frame's.
    """
    return _fit_kwargs_for(
        type(estimator).__name__,
        outcome,
        unit,
        time,
        estimator_kwargs,
        treatment,
        post,
        first_treat,
    )


def _fit_kwargs_for(
    estimator_name: str,
    outcome: str,
    unit: str,
    time: str,
    estimator_kwargs: Dict[str, Any],
    treatment: str = _TREATED_COLUMN,
    post: str = _POST_COLUMN,
    first_treat: str = _FIRST_TREAT_COLUMN,
) -> Dict[str, Any]:
    """:func:`_fit_kwargs` for an estimator class given by name."""
    if estimator_name in _COMMON_TIMING_ESTIMATORS:
        columns: Dict[str, Any] = {
            "outcome": outcome,
            "treatment": treatment,
            "post": post,
            "unit": unit,
        }
    else:
        columns = {
            "outcome": outcome,
            "unit": unit,
            "time": time,
            "first_treat": first_treat,
        }
    columns.update(estimator_kwargs)
    return columns


# ---------------------------------------------------------------------------
# Runners
# ---------------------------------------------------------------------------


def _replicate_seeds(seed: int, count: int) -> List[int]:
    """The first ``count`` per-replicate seeds ``simulate_power`` will draw."""
    rng = np.random.default_rng(seed)
    return [int(rng.integers(0, 2**31)) for _ in range(count)]


def _wave_codes(panel: pd.DataFrame, time: str, declared: Sequence[Any]) -> Dict[Any, Any]:
    """The declared adoption period behind each label that the placebo frames use."""
    return dict(zip(_labels_from_zero(panel, time, declared)[1].tolist(), declared))


def _absent_window_periods(estimator: Any, code: Any, calendar: pd.Series) -> List[int]:
    """Periods of the ``StackedDiD`` event window around ``code`` that no unit has."""
    first = int(code) - estimator.kappa_pre - estimator.anticipation
    return sorted(set(range(first, int(code) + estimator.kappa_post + 1)) - set(calendar))


def _refuse_settings_that_lose_a_wave(
    label: str, estimator: Any, frame: pd.DataFrame, waves: Dict[Any, Any], time: str
) -> None:
    """Refuse an estimator whose settings leave one of several declared waves out.

    Read from the settings and not from the placebo fits: a random draw can miss the wave.
    A window that needs a period the calendar skips is left to the fits (REGISTRY.md,
    DesignDiagnosis, "calendar gaps"): the draws it affects are lost.
    """
    name = type(estimator).__name__
    lost: List[Any] = []
    if name == "StackedDiD":
        first, last = int(frame[time].min()), int(frame[time].max())
        lost = [code for code in waves if not estimator._window_fits(int(code), first, last)]
    elif name == "EfficientDiD" and estimator.control_group == "last_cohort":
        lost = [max(waves)]
    if lost:
        raise ValueError(_lost_wave_refusal(label, estimator, frame, lost, waves, time)[0])


def _preflight(
    label: str,
    estimator: Any,
    data_generator: Callable[..., pd.DataFrame],
    fit_kwargs: Dict[str, Any],
    seed: int,
    waves: Dict[Any, Any],
) -> None:
    """Refuse an estimator that cannot fit any of the first placebo replicates.

    ``waves`` maps the label of each wave in the frames to its declared period. A fit that
    leaves out a wave of its draw does not count, as in the simulation.
    """
    lost_wave: Optional[str] = None
    first_error: Optional[str] = None
    name = type(estimator).__name__
    n_noiseless = 0
    for replicate_seed in _replicate_seeds(seed, _PREFLIGHT_ATTEMPTS):
        frame = data_generator(treatment_effect=0.0, seed=replicate_seed)
        if len(waves) > 1:
            _refuse_settings_that_lose_a_wave(label, estimator, frame, waves, fit_kwargs["time"])
        try:
            with rounding_screen_off():
                result = _clone(estimator).fit(frame, **fit_kwargs)
        except _DATA_DEPENDENT_ERRORS as exc:
            if first_error is None:
                first_error = f"{type(exc).__name__}: {exc}"
            continue
        if not _has_scalar_inference(result):
            raise ValueError(
                f"Estimator '{label}' ({name}) is misconfigured for diagnose_design: "
                f"its fit returned a {type(result).__name__} without scalar att, se, "
                f"p_value and a two-element conf_int."
            )
        if _has_finite_inference(result):
            if _rounding_problem(frame, result, estimator, fit_kwargs) is None:
                lost_codes = _lost_waves(frame, result)
                if not lost_codes:
                    return
                if lost_wave is None:
                    lost_wave, _ = _lost_wave_refusal(
                        label, estimator, frame, lost_codes, waves, fit_kwargs["time"]
                    )
                continue
            n_noiseless += 1
            continue
        told = getattr(result, "_inference_withheld_reason", None) is not None
        if not told and _is_noiseless_window(frame):
            n_noiseless += 1  # zero variance: NaN inference on a window with no noise
            continue
        if first_error is None:
            first_error = _no_inference_message(result)
    if lost_wave is not None:
        raise ValueError(lost_wave)
    if n_noiseless == _PREFLIGHT_ATTEMPTS:
        raise ValueError(_noiseless_refusal(f"the first {_PREFLIGHT_ATTEMPTS} placebo replicates"))
    raise ValueError(
        f"Estimator '{label}' ({name}) could not be fitted on any of the first "
        f"{_PREFLIGHT_ATTEMPTS} placebo replicates of this design. First problem: "
        f"{first_error}. Fix its configuration or drop it from estimators."
    )


def _failed_cell(effect: float, alpha: float, name: str, n_simulations: int) -> Any:
    nan = float("nan")
    return SimulationPowerResults(
        power=nan,
        power_se=nan,
        power_ci=(nan, nan),
        rejection_rate=nan,
        mean_estimate=nan,
        std_estimate=nan,
        mean_se=nan,
        coverage=nan,
        n_simulations=0,
        effect_sizes=[effect],
        powers=[nan],
        true_effect=effect,
        alpha=alpha,
        estimator_name=name,
        n_simulation_failures=n_simulations,
    )


def _warn_noiseless(adapter: _PlaceboFit, stacklevel: int) -> None:
    """Name the windows lost for having no noise (re-emitted with the label)."""
    if adapter.n_noiseless:
        warnings.warn(
            f"{adapter.n_noiseless} of {adapter.n_fits} fits had a standard error at "
            f"the rounding level of the outcome (the window has no noise the model "
            f"does not explain exactly, or too little to tell apart from float64 "
            f"rounding); they are counted as lost.",
            UserWarning,
            stacklevel=stacklevel,
        )


def _run_cell(
    estimator: Any,
    effect: float,
    data_generator: Callable[..., pd.DataFrame],
    fit_kwargs: Dict[str, Any],
    n_units: int,
    n_periods: int,
    n_simulations: int,
    alpha: float,
    seed: int,
    capture: Optional[List[Any]] = None,
) -> Tuple[Any, _PlaceboFit]:
    """One estimator at one effect size, through ``simulate_power``."""
    name = type(estimator).__name__
    adapter = _PlaceboFit(_clone(estimator), capture)
    try:
        cell = simulate_power(
            adapter,
            n_units=n_units,
            n_periods=n_periods,
            treatment_effect=effect,
            n_simulations=n_simulations,
            alpha=alpha,
            seed=seed,
            data_generator=data_generator,
            estimator_kwargs=fit_kwargs,
            progress=False,
        )
    except RuntimeError as exc:
        if "All simulations failed" not in str(exc):
            raise
        _warn_noiseless(adapter, stacklevel=3)
        return _failed_cell(effect, alpha, name, n_simulations), adapter
    _warn_noiseless(adapter, stacklevel=3)
    return dataclasses.replace(cell, estimator_name=name), adapter


def _lost_message(adapter: _PlaceboFit) -> str:
    parts = [f"{adapter.n_lost} of {adapter.n_fits} fits lost"]
    if adapter.n_nan:
        why = ", ".join(f"{count} x {message}" for message, count in adapter.withheld.items())
        parts.append(f"{adapter.n_nan} with non-finite inference" + (f" ({why})" if why else ""))
    for message, count in adapter.errors.items():
        parts.append(f"{count} x {message}")
    return "; ".join(parts)


def _run_mde(
    estimator: Any,
    null_cell: Any,
    data_generator: Callable[..., pd.DataFrame],
    fit_kwargs: Dict[str, Any],
    n_units: int,
    n_periods: int,
    n_simulations: int,
    alpha: float,
    power: float,
    seed: int,
) -> Tuple[Optional[Any], float]:
    """Minimum detectable effect by ``simulate_mde``; NaN when not reportable.

    Runs inside the caller's warning capture, which adds the estimator label
    on re-emission, so the warnings raised here carry none.
    """
    nan = float("nan")
    scale = float(null_cell.std_estimate)
    if not np.isfinite(scale) or scale <= 0.0:
        warnings.warn(
            f"MDE not reported: the spread of the no-effect estimates is "
            f"{scale}, so the search cannot be scaled.",
            UserWarning,
            stacklevel=3,
        )
        return None, nan
    name = type(estimator).__name__
    adapter = _PlaceboFit(_clone(estimator))
    try:
        found = simulate_mde(
            adapter,
            n_units=n_units,
            n_periods=n_periods,
            sigma=scale,
            n_simulations=n_simulations,
            power=power,
            alpha=alpha,
            seed=seed,
            data_generator=data_generator,
            estimator_kwargs=fit_kwargs,
            progress=False,
        )
    except _InexactEffect as exc:
        _warn_noiseless(adapter, stacklevel=3)
        warnings.warn(
            f"MDE not reported: the search reached an effect too small for the outcome ({exc})",
            UserWarning,
            stacklevel=3,
        )
        return None, nan
    except RuntimeError as exc:
        if "All simulations failed" not in str(exc):
            raise
        _warn_noiseless(adapter, stacklevel=3)
        warnings.warn(
            f"MDE not reported: a search step lost every replicate " f"({_lost_message(adapter)}).",
            UserWarning,
            stacklevel=3,
        )
        return None, nan
    found = dataclasses.replace(found, estimator_name=name)
    _warn_noiseless(adapter, stacklevel=3)
    if adapter.n_fits and adapter.n_lost / adapter.n_fits > _MAX_LOST_SHARE:
        warnings.warn(
            f"MDE not reported: more than {_MAX_LOST_SHARE:.0%} of the "
            f"fits in the search were lost ({_lost_message(adapter)}).",
            UserWarning,
            stacklevel=3,
        )
        return found, nan
    if not found.power_at_mde >= power or not found.mde > 0.0:
        # simulate_mde has already warned (not bracketed, or power at effect 0
        # already at the target); the caller re-emits that warning labelled.
        return found, nan
    return found, float(found.mde)


def _run_estimator(
    caller: str,
    label: str,
    estimator: Any,
    effects: Sequence[float],
    data_generator: Callable[..., pd.DataFrame],
    fit_kwargs: Dict[str, Any],
    n_units: int,
    n_periods: int,
    n_simulations: int,
    alpha: float,
    power: Optional[float],
    seed: int,
    progress: bool,
    stacklevel: int = 4,
    event_study: bool = False,
) -> Tuple[List[Any], List[int], bool, Optional[Any], float, Optional[List[Any]]]:
    """Every effect size, the size check and the MDE search for one estimator.

    Returns the cells, the non-finite-inference counts, whether the size
    check passed, the MDE search result (``None`` when it did not run), the
    reported MDE (NaN when not reported), and the event-study records of the
    no-effect cell (``None`` unless ``event_study`` is set and the estimator
    records a placebo event study). Warnings are re-emitted with the label.

    Only the no-effect cell captures event studies: the other effect cells and
    the MDE search build their adapters without a capture list.
    """
    cells: List[Any] = []
    nan_counts: List[int] = []
    null_adapter: Optional[_PlaceboFit] = None
    captured: Optional[List[Any]] = None
    if event_study and _event_study_skip_reason(estimator) is None:
        captured = []
    for position, effect in enumerate(effects):
        with _WarningCapture(label) as capture:
            cell, adapter = _run_cell(
                estimator,
                effect,
                data_generator,
                fit_kwargs,
                n_units,
                n_periods,
                n_simulations,
                alpha,
                seed,
                capture=captured if position == 0 else None,
            )
        _reemit(label, capture.records, stacklevel)
        cells.append(cell)
        nan_counts.append(adapter.n_nan)
        if null_adapter is None:
            null_adapter = adapter
        if progress:
            print(
                f"  {caller}: {label}, effect={effect:g}: "
                f"rejection rate {_fmt_rate(cell.power)} "
                f"({cell.n_simulations} scored, {adapter.n_lost} lost)"
            )
    assert null_adapter is not None
    null_cell = cells[0]
    size_ok = _size_controlled(
        float(null_cell.rejection_rate),
        int(null_cell.n_simulations),
        null_adapter.n_lost,
        alpha,
    )
    found: Optional[Any] = None
    value = float("nan")
    if power is not None and size_ok:
        with _WarningCapture(label) as capture:
            found, value = _run_mde(
                estimator,
                null_cell,
                data_generator,
                fit_kwargs,
                n_units,
                n_periods,
                n_simulations,
                alpha,
                power,
                seed,
            )
        _reemit(label, capture.records, stacklevel)
        if progress:
            print(f"  {caller}: {label}, MDE search: {_fmt_num(value)}")
    return cells, nan_counts, size_ok, found, value, captured


# ---------------------------------------------------------------------------
# Declared treated units: placebo dates
# ---------------------------------------------------------------------------


def _units_draws_suffice(alpha: float, n_simulations: int) -> bool:
    """Whether the random-units check can fail a test that rejects twice as often.

    True when the bound of the check lies below ``_UNITS_BOUND_FACTOR * alpha``
    on the draws that remain when as many are lost as the 10% rule tolerates.
    """
    n = int(n_simulations)
    scored = n - n // 10
    return scored >= 1 and _size_bound(alpha, scored) < _UNITS_BOUND_FACTOR * alpha


def _min_units_draws(alpha: float) -> int:
    """Fewest draws for which ``_units_draws_suffice`` holds (for the message)."""
    factor = _UNITS_BOUND_FACTOR - 1.0
    scored = int(np.floor(1.96**2 * (1.0 - alpha) / (alpha * factor**2))) + 1
    need = max(1, (10 * scored) // 9 - 2)  # a little below the answer
    # A bounded walk to the first count that suffices.
    for _ in range(8):
        if not _units_draws_suffice(alpha, need):
            need += 1
    return need


def _declared_alpha_problem(alpha: float) -> Optional[str]:
    """Why ``alpha`` is too large for declared treated units, or None.

    The placebo-date check fails whenever its bound reaches
    ``_MAX_DATES_BOUND``, and the bound is never below ``1.5 * alpha``
    (``_size_bound``). From ``alpha = 1/3`` every placebo-date check would
    fail, whatever the history, so such an alpha is refused.
    """
    if _size_bound(alpha, np.inf) >= _MAX_DATES_BOUND:
        return (
            "the size check of the placebo dates fails every rate once its bound "
            f"(at least 1.5 x alpha) reaches {_MAX_DATES_BOUND:g}"
        )
    return None


def _check_dates_arguments(
    n_pre: Any, resample_units: Any, alpha: float, n_simulations: int
) -> None:
    """Refuse arguments that have no meaning when the treated units are declared."""
    if n_pre is None:
        raise ValueError(
            "treated_units needs n_pre: the number of periods before the placebo "
            "date in each fit."
        )
    if resample_units:
        raise ValueError(
            "resample_units=True cannot be combined with treated_units: the declared "
            "units and their controls are used as observed. Leave resample_units "
            "unset."
        )
    problem = _declared_alpha_problem(alpha)
    if problem is not None:
        raise ValueError(f"alpha must be below 1/3 with treated_units, got {alpha}: {problem}.")
    if not _units_draws_suffice(alpha, n_simulations):
        need = _min_units_draws(alpha)
        raise ValueError(
            f"n_simulations must be at least {need} with treated_units at "
            f"alpha={alpha:g}, got {n_simulations}: the random-units check needs that "
            f"many draws for a test that rejects twice as often as it should to be "
            f"able to fail."
        )


def _identifier_key(value: Any) -> Any:
    """A unit identifier as a hashable key that compares exactly.

    NumPy scalars become Python scalars and NumPy datetimes become pandas
    ones, so that an identifier is found whether it comes from the panel's
    column, a list or an array. Python compares integers and floats exactly,
    so no two distinct identifiers share a key.
    """
    if isinstance(value, np.datetime64):
        return pd.Timestamp(value)
    if isinstance(value, np.timedelta64):
        return pd.Timedelta(value)
    if isinstance(value, np.generic):
        return value.item()
    return value


def _resolve_treated_units(
    treated_units: Any, unit_values: np.ndarray
) -> Tuple[List[Any], np.ndarray]:
    """The declared treated units and their positions among the panel's units.

    ``unit_values`` holds one identifier per unit, in the panel's order. Each
    declared identifier is looked up on its own, by exact equality, so that
    the lookup never coerces the declared values to a common type (which
    could turn one identifier into another).
    """
    if isinstance(treated_units, (str, bytes)) or not isinstance(
        treated_units, (list, tuple, np.ndarray)
    ):
        raise TypeError(
            "treated_units must be a list, tuple or array of unit identifiers (values "
            "of the unit column); wrap any other container in list(...)."
        )
    if len(treated_units) == 0:
        raise ValueError("treated_units is empty; declare at least one treated unit.")
    known = pd.Index(unit_values)
    lookup = {_identifier_key(value): position for position, value in enumerate(known)}
    positions: List[int] = []
    unknown: List[Any] = []
    for value in treated_units:
        try:
            position = lookup.get(_identifier_key(value))
        except TypeError:
            position = None  # an unhashable value is not a unit identifier
        if position is None:
            unknown.append(value)
        else:
            positions.append(position)
    if unknown:
        shown = ", ".join(repr(_identifier_key(value)) for value in unknown[:5])
        more = f" and {len(unknown) - 5} more" if len(unknown) > 5 else ""
        raise ValueError(
            f"treated_units contains value(s) that are not units of the untreated "
            f"panel: {shown}{more}."
        )
    if len(set(positions)) != len(positions):
        raise ValueError("treated_units contains duplicates.")
    if len(positions) >= len(known):
        raise ValueError(
            f"treated_units declares {len(positions)} of the panel's {len(known)} units; "
            f"at least one unit must stay untreated."
        )
    resolved = np.asarray(positions, dtype=int)
    return known[resolved].tolist(), resolved


def _resolve_declared_units(
    treated_units: Any, declared: Sequence[Any], unit_values: np.ndarray
) -> Tuple[List[Any], np.ndarray, List[Any]]:
    """The declared units, their panel positions and each one's adoption period.

    ``treated_units`` is a list of units (one adoption period) or a mapping
    from each period of ``declared`` to its units. Units come back wave by
    wave, in the order of the periods, and as declared within a wave.
    """
    schedule = sorted(declared)
    if not isinstance(treated_units, Mapping):
        if len(schedule) > 1:
            raise ValueError(
                f"cohort_periods declares {len(schedule)} adoption periods, so "
                f"treated_units must say which units adopt when: pass a dict from each "
                f"adoption period to its list of units, for example "
                f"treated_units={{{schedule[0]!s}: [...], {schedule[1]!s}: [...]}}."
            )
        units, positions = _resolve_treated_units(treated_units, unit_values)
        return units, positions, [schedule[0]] * len(units)
    waves = {_identifier_key(period): units for period, units in treated_units.items()}
    missing = [period for period in schedule if period not in waves]
    extra = [period for period in waves if period not in schedule]
    if missing or extra:
        problems = []
        if missing:
            problems.append(f"no units for adoption period(s) {_shown(missing)}")
        if extra:
            problems.append(f"period(s) {_shown(extra)} that cohort_periods does not declare")
        raise ValueError(
            f"The keys of treated_units must be the periods in cohort_periods; it has "
            f"{' and '.join(problems)}."
        )
    flat: List[Any] = []
    treated_periods: List[Any] = []
    wave_of: Dict[Any, Any] = {}
    for period in schedule:
        members = waves[period]
        if isinstance(members, (str, bytes)) or not isinstance(members, (list, tuple, np.ndarray)):
            raise TypeError(
                f"treated_units[{period!s}] must be a list, tuple or array of unit "
                f"identifiers (values of the unit column)."
            )
        if len(members) == 0:
            raise ValueError(
                f"treated_units[{period!s}] is empty; declare at least one treated unit "
                f"for each adoption period."
            )
        for value in members:
            key = _identifier_key(value)
            try:
                earlier = wave_of.setdefault(key, period)
            except TypeError:
                earlier = period  # unhashable: refused below as an unknown unit
            if earlier != period:
                raise ValueError(
                    f"treated_units declares unit {key!r} under two adoption periods "
                    f"({earlier!s} and {period!s}); a unit adopts once."
                )
        flat.extend(members)
        treated_periods.extend([period] * len(members))
    units, positions = _resolve_treated_units(flat, unit_values)
    return units, positions, treated_periods


def _shown(values: Sequence[Any]) -> str:
    """Up to five values for a message, without NumPy type names."""
    text = ", ".join(str(value) for value in values[:5])
    return text + (f" and {len(values) - 5} more" if len(values) > 5 else "")


def _wave_offsets(periods: np.ndarray, treated_periods: Sequence[Any]) -> np.ndarray:
    """How many panel periods after the first wave each declared unit adopts."""
    adoption = np.searchsorted(periods, np.asarray(treated_periods))
    return np.asarray(adoption - adoption.min(), dtype=int)


def _wave_sizes(treated_periods: Sequence[Any]) -> Dict[Any, int]:
    """Adoption period -> number of units, in the order of the periods."""
    sizes: Dict[Any, int] = {}
    for period in sorted(treated_periods):
        sizes[period] = sizes.get(period, 0) + 1
    return sizes


def _uneven_periods_problem(periods: Any) -> Optional[str]:
    """Why sorted period labels are not evenly spaced, or None.

    With several adoption periods the label gap between two waves must be the
    same at every placebo date. Otherwise different waves stand behind one
    event time at different dates, and an average over the dates mixes them.
    """
    steps = np.diff(np.asarray(periods).astype("int64"))
    if len(steps) == 0 or np.all(steps == steps[0]):
        return None
    odd = int(np.flatnonzero(steps != steps[0])[0])
    return (
        f"the periods are not evenly spaced ({periods[0]!s} to {periods[1]!s}, but "
        f"{periods[odd]!s} to {periods[odd + 1]!s})"
    )


def _dates_suffice(alpha: float, n_dates: int, window: int) -> bool:
    """Whether the placebo-date check can rule out a gross failure.

    At least two windows' worth of dates, and a bound of the size check at the
    effective count (dates over the window length) below ``_MAX_DATES_BOUND``.
    """
    return n_dates >= 2 * window and _size_bound(alpha, n_dates / window) < _MAX_DATES_BOUND


def _min_dates(alpha: float, window: int) -> int:
    """Fewest placebo dates for which ``_dates_suffice`` holds (for the message)."""
    ratio = alpha * (1.0 - alpha) * (1.96 / (_MAX_DATES_BOUND - alpha)) ** 2
    need = max(2 * window, int(np.floor(window * ratio)) + 1)
    # Rounding in the closed form can leave the count one or two off.
    for _ in range(4):
        if not _dates_suffice(alpha, need, window):
            need += 1
    return need


def _placebo_date_positions(
    periods: np.ndarray, adoption_period: Any, n_pre: Any, alpha: float, n_waves: int = 1
) -> np.ndarray:
    """Positions in ``periods`` of the placebo dates, most recent first.

    A placebo date is a period with ``n_pre`` earlier periods and as many
    periods from it onward as the declared adoption period has. The last one
    is the declared adoption period itself. Every one is used. With several
    adoption periods, ``adoption_period`` is the first one and a placebo date
    is a date for the first wave.
    """
    first = "first " if n_waves > 1 else ""
    if isinstance(n_pre, bool) or not isinstance(n_pre, (int, np.integer)):
        raise ValueError(f"n_pre must be an integer, got {n_pre!r}.")
    n_pre = int(n_pre)
    if n_pre < _MIN_PRE_PERIODS:
        raise ValueError(f"n_pre must be at least {_MIN_PRE_PERIODS}, got {n_pre}.")
    position = int(np.searchsorted(periods, adoption_period))
    n_post = len(periods) - position
    window = n_pre + n_post
    available = position - n_pre + 1
    if available < 1:
        raise ValueError(
            f"n_pre={n_pre} leaves no placebo date: {first}adoption period "
            f"{adoption_period!r} has {position} earlier period(s) in the untreated "
            f"panel."
        )
    if not _dates_suffice(alpha, available, window):
        need = _min_dates(alpha, window)
        raise ValueError(
            f"Too few periods: with n_pre={n_pre} and {n_post} period(s) from the "
            f"{first}adoption period onward, the untreated panel holds {available} placebo "
            f"date(s); at least {need} are needed for a size check (a panel of "
            f"{need + window - 1} periods)."
        )
    # A placebo date has earlier periods, so it is positive in the frames, whose
    # calendars start at 0 or above (_labels_from_zero).
    return np.arange(position, position - available, -1)


def _make_date_frames(
    panel: pd.DataFrame,
    outcome: str,
    declared_positions: np.ndarray,
    offsets: np.ndarray,
    periods: np.ndarray,
    n_pre: int,
    n_post: int,
) -> Callable[..., pd.DataFrame]:
    """A builder of the placebo frame for one placebo date.

    ``panel`` is balanced and sorted by (unit, time), and
    ``declared_positions`` are the positions of the declared units among its
    units. ``frame(position)`` returns the rows of the ``n_pre`` periods
    before ``periods[position]`` and the ``n_post`` periods from it onward,
    for every unit. A declared unit adopts ``offsets`` periods after
    ``periods[position]`` (0 for the first wave, so for every unit when there
    is one adoption period): the schedule moves as a whole. ``adoption``, one
    offset per unit in the panel's order and -1 for an untreated unit,
    replaces the declared units (the random-units check).
    """
    n_periods = len(periods)
    n_units = len(panel) // n_periods
    window = n_pre + n_post
    staggered = bool(np.any(offsets != 0))
    declared_adoption = np.full(n_units, -1, dtype=int)
    declared_adoption[declared_positions] = offsets
    unit_offsets = np.arange(n_units)[:, None] * n_periods
    outcome_position = panel.columns.get_loc(outcome)
    first_treat_dtype = np.result_type(periods.dtype, np.int64)

    def frame(
        position: int, treatment_effect: float = 0.0, adoption: Optional[np.ndarray] = None
    ) -> pd.DataFrame:
        adoption_rows = np.repeat(declared_adoption if adoption is None else adoption, window)
        treated_rows = adoption_rows >= 0
        columns = np.arange(position - n_pre, position + n_post)
        out = panel.iloc[(unit_offsets + columns[None, :]).ravel()].reset_index(drop=True)
        # Periods since the placebo date; a unit is treated from its own offset on.
        since = np.tile(columns - position, n_units)
        values = out.iloc[:, outcome_position].to_numpy(dtype=float, copy=True)
        untreated = _Untreated(values, n_units)
        if treatment_effect != 0.0:
            exposed = treated_rows & (since >= adoption_rows)
            out[outcome] = _inject(values, exposed, treatment_effect, outcome)
        out.attrs[_UNTREATED_KEY] = untreated
        # Untreated units keep the never-treated code 0.
        first_treat_rows = np.zeros(len(out), dtype=first_treat_dtype)
        first_treat_rows[treated_rows] = periods[position + adoption_rows[treated_rows]]
        out[_FIRST_TREAT_COLUMN] = first_treat_rows
        out[_TREATED_COLUMN] = treated_rows.astype(int)
        out.attrs[_ROLLOUT_KEY] = staggered
        if not staggered:
            # One post indicator exists with one adoption period only.
            out[_POST_COLUMN] = (since >= 0).astype(int)
        return out

    return frame


def _make_units_generator(
    frame: Callable[..., pd.DataFrame], positions: np.ndarray, n_units: int, offsets: np.ndarray
) -> Callable[..., pd.DataFrame]:
    """A ``data_generator`` for ``simulate_power``: the random-units check.

    Each draw takes one placebo date, uniformly among those used, and as many
    units as were declared, uniformly without replacement, as the
    placebo-treated ones. The date is drawn first. The ``j``-th drawn unit
    adopts when the ``j``-th declared unit does, so the waves keep their
    sizes. The remaining keywords ``simulate_power`` passes describe a
    synthetic design and are ignored.
    """

    def data_generator(
        treatment_effect: float = 0.0, seed: Optional[int] = None, **ignored: Any
    ) -> pd.DataFrame:
        rng = np.random.default_rng(seed)
        position = int(positions[rng.integers(len(positions))])
        chosen = rng.choice(n_units, size=len(offsets), replace=False)
        adoption = np.full(n_units, -1, dtype=int)
        adoption[chosen] = offsets
        return frame(position, treatment_effect, adoption=adoption)

    return data_generator


def _date_machinery(
    panel: pd.DataFrame,
    outcome: str,
    time: str,
    declared_positions: np.ndarray,
    treated_periods: Sequence[Any],
    periods: np.ndarray,
    positions: np.ndarray,
    n_pre: int,
) -> Tuple[Callable[..., pd.DataFrame], Callable[..., pd.DataFrame], int]:
    """The placebo-date frame builder, the random-units generator and the window.

    ``positions`` are the placebo dates, most recent (the first declared
    adoption period) first; ``n_post`` is the number of periods from that one
    on. ``treated_periods`` holds each declared unit's adoption period.
    """
    offsets = _wave_offsets(periods, treated_periods)
    n_post = len(periods) - int(positions[0])
    n_units = len(panel) // len(periods)
    panel, periods = _labels_from_zero(panel, time, periods)
    frame = _make_date_frames(panel, outcome, declared_positions, offsets, periods, n_pre, n_post)
    units_generator = _make_units_generator(frame, positions, n_units, offsets)
    return frame, units_generator, n_pre + n_post


def _dates_inputs(
    panel: pd.DataFrame,
    outcome: str,
    unit: str,
    time: str,
    treated_units: Sequence[Any],
    treated_periods: Sequence[Any],
    periods: np.ndarray,
    n_pre: int,
    alpha: float,
) -> Tuple[np.ndarray, Callable[..., pd.DataFrame], Callable[..., pd.DataFrame], int]:
    """Rebuild the placebo-date inputs of a diagnosis from its panel (lock rerun).

    Returns the placebo dates, the frame builder, the random-units generator
    and the window length, as ``diagnose_design`` built them.
    """
    _, declared_positions = _resolve_treated_units(
        list(treated_units), panel[unit].to_numpy()[:: len(periods)]
    )
    positions = _placebo_date_positions(
        periods, min(treated_periods), n_pre, alpha, n_waves=len(set(treated_periods))
    )
    frame, units_generator, window = _date_machinery(
        panel, outcome, time, declared_positions, treated_periods, periods, positions, n_pre
    )
    return positions, frame, units_generator, window


def _check_rollout_population(
    label: str,
    estimator: Any,
    panel: pd.DataFrame,
    fit_kwargs: Dict[str, Any],
    treated_periods: Sequence[Any],
) -> None:
    """Refuse a population that changes over time for a rollout in waves.

    ``StackedDiD(weighting="population")`` weights each wave by its population
    in the fitted window. If that changes through the history, the placebo
    dates estimate different averages of the waves, and no single minimum
    detectable effect describes them.
    """
    column = fit_kwargs.get("population")
    if (
        len(set(treated_periods)) == 1
        or getattr(estimator, "weighting", None) != "population"
        or column not in panel.columns
    ):
        return
    values = panel.groupby(fit_kwargs["unit"], observed=True)[column].nunique(dropna=False)
    changing = values.index[values > 1].tolist()
    if changing:
        raise ValueError(
            f"Estimator '{label}' ({type(estimator).__name__}) weights the waves by "
            f"population, but column '{column}' changes over time for {len(changing)} "
            f"unit(s), e.g. {_shown(changing[:3])}. The placebo dates would then weight "
            f"the waves differently and not estimate one effect. Give each unit one "
            f"population for all periods: the one the real analysis will use."
        )


def _lost_wave_refusal(
    label: str,
    estimator: Any,
    window: pd.DataFrame,
    lost_codes: Sequence[Any],
    waves: Dict[Any, Any],
    time: str,
) -> Tuple[str, bool]:
    """Why an estimator that leaves a declared wave out is refused.

    ``waves`` maps the label of each declared wave in ``window`` to its declared period.
    The second value is whether its settings alone decide that, so that no
    other date can be different.
    """
    lost = [waves[code] for code in lost_codes]
    name = type(estimator).__name__
    by_settings = True
    # Event windows are distances between period labels.
    first, last = int(window[time].min()), int(window[time].max())
    if name == "StackedDiD" and not all(
        estimator._window_fits(int(code), first, last) for code in lost_codes
    ):
        before = int(min(waves)) - first - estimator.anticipation
        after = last - int(max(waves))
        advice = (
            f"Its event window (kappa_pre before each adoption, kappa_post after) must fit "
            f"around every wave: here kappa_pre can be at most {before} and kappa_post can be "
            f"at most {after}, the time after the last adoption period."
        )
    elif name == "EfficientDiD" and getattr(estimator, "control_group", None) == "last_cohort":
        advice = (
            "control_group='last_cohort' uses the last wave as controls, so it cannot "
            "estimate this rollout; use another control_group."
        )
    elif name == "StackedDiD" and (
        absent := {
            t + int(waves[code]) - int(code)
            for code in lost_codes
            for t in _absent_window_periods(estimator, code, window[time])
        }
    ):
        advice = (
            f"Its event window needs period(s) {_shown(sorted(absent))}, which the data do not "
            f"have. Shorten kappa_pre or kappa_post, or number the periods 1, 2, 3, ..."
        )
    else:
        by_settings = False
        advice = (
            "Check its configuration, and any weights or populations of those units, or "
            "drop it from estimators."
        )
    message = (
        f"Estimator '{label}' ({name}) leaves out the units adopting at "
        f"{_shown(lost)}, so it would not estimate the declared rollout. {advice}"
    )
    return message, by_settings


def _preflight_dates(
    label: str,
    estimator: Any,
    frame: Callable[..., pd.DataFrame],
    positions: np.ndarray,
    fit_kwargs: Dict[str, Any],
    treated_periods: Sequence[Any],
    periods: Sequence[Any],
) -> None:
    """Refuse an estimator that cannot be fitted on any placebo date.

    Tries the dates from the most recent backwards and stops at the first fit
    with finite inference that uses every declared wave. A date on which a
    wave is missing is counted as lost later, like any other failed fit.
    """
    lost_wave: Optional[str] = None
    first_error: Optional[str] = None
    name = type(estimator).__name__
    n_noiseless = 0
    for position in positions:
        window = frame(int(position))
        try:
            with rounding_screen_off():
                result = _clone(estimator).fit(window, **fit_kwargs)
        except _DATA_DEPENDENT_ERRORS as exc:
            if first_error is None:
                first_error = f"{type(exc).__name__}: {exc}"
            continue
        if not _has_scalar_inference(result):
            raise ValueError(
                f"Estimator '{label}' ({name}) is misconfigured for diagnose_design: "
                f"its fit returned a {type(result).__name__} without scalar att, se, "
                f"p_value and a two-element conf_int."
            )
        if _has_finite_inference(result):
            if _rounding_problem(window, result, estimator, fit_kwargs) is None:
                lost_codes = _lost_waves(window, result)
                if lost_codes:
                    if lost_wave is None:
                        codes = window[_FIRST_TREAT_COLUMN]
                        schedule = sorted(set(treated_periods))
                        lost_wave, by_settings = _lost_wave_refusal(
                            label,
                            estimator,
                            window,
                            lost_codes,
                            dict(zip(np.unique(codes[codes > 0]).tolist(), schedule)),
                            fit_kwargs["time"],
                        )
                        if by_settings:
                            break
                    continue
                return
            n_noiseless += 1
            continue
        told = getattr(result, "_inference_withheld_reason", None) is not None
        if not told and _is_noiseless_window(window):
            n_noiseless += 1  # zero variance: NaN inference on a window with no noise
            continue
        if first_error is None:
            first_error = _no_inference_message(result)
    if lost_wave is not None:
        raise ValueError(lost_wave)
    if n_noiseless == len(positions):
        raise ValueError(_noiseless_refusal(f"all {len(positions)} placebo dates"))
    raise ValueError(
        f"Estimator '{label}' ({name}) could not be fitted on any of the "
        f"{len(positions)} placebo dates of this design. First problem: "
        f"{first_error}. Fix its configuration or drop it from estimators."
    )


def _run_dates_cell(
    estimator: Any,
    effect: float,
    frame: Callable[..., pd.DataFrame],
    positions: np.ndarray,
    fit_kwargs: Dict[str, Any],
    alpha: float,
    capture: Optional[List[Any]] = None,
) -> Tuple[Any, _PlaceboFit, np.ndarray, np.ndarray]:
    """One estimator at one effect size, fitted once per placebo date.

    Returns the cell, the adapter that counted the lost dates, and the lower
    and upper interval bounds of the scored fits. The cell has the fields
    ``simulate_power`` fills, except that ``power_se`` and ``power_ci`` are
    NaN: the dates are enumerated and dependent, so the Monte Carlo standard
    error of a rate over independent draws does not apply.

    ``capture``, when given, receives one event-study record per placebo
    date in the order of ``positions`` (with the reported intervals), or
    ``None`` for a date whose fit was lost or whose event study could not be
    used, so that entry ``i`` always belongs to ``positions[i]``.
    """
    name = type(estimator).__name__
    own: Optional[List[Any]] = [] if capture is not None else None
    adapter = _PlaceboFit(_clone(estimator), capture=own, intervals=capture is not None)
    estimates: List[float] = []
    ses: List[float] = []
    p_values: List[float] = []
    lower: List[float] = []
    upper: List[float] = []
    for position in positions:
        try:
            data = frame(int(position), effect)
        except _InexactEffect:
            _warn_noiseless(adapter, stacklevel=3)  # losses so far, before the abort
            raise
        before = len(own) if own is not None else 0
        try:
            result = adapter.fit(data, **fit_kwargs)
        except _DATA_DEPENDENT_ERRORS:
            if capture is not None:
                capture.append(None)
            continue
        if capture is not None:
            assert own is not None
            capture.append(own[-1] if len(own) > before else None)
        estimates.append(float(result.att))
        ses.append(float(result.se))
        p_values.append(float(result.p_value))
        lower.append(float(result.conf_int[0]))
        upper.append(float(result.conf_int[1]))
    n_attempted = len(positions)
    n_scored = len(estimates)
    n_lost = n_attempted - n_scored
    _warn_noiseless(adapter, stacklevel=3)
    if n_attempted and n_lost / n_attempted > _MAX_LOST_SHARE:
        warnings.warn(
            f"{n_lost}/{n_attempted} placebo dates ({n_lost / n_attempted:.1%}) failed "
            f"for effect_size={effect:g}. Check the estimator's configuration.",
            UserWarning,
            stacklevel=2,
        )
    lo = np.asarray(lower, dtype=float)
    hi = np.asarray(upper, dtype=float)
    if n_scored == 0:
        return _failed_cell(effect, alpha, name, n_attempted), adapter, lo, hi
    rejected = [bool(p < alpha) for p in p_values]
    rate = float(np.mean(rejected))
    nan = float("nan")
    cell = SimulationPowerResults(
        power=rate,
        power_se=nan,
        power_ci=(nan, nan),
        rejection_rate=rate,
        mean_estimate=float(np.mean(estimates)),
        std_estimate=float(np.std(estimates, ddof=1)) if n_scored > 1 else nan,
        mean_se=float(np.mean(ses)),
        coverage=float(np.mean((lo <= effect) & (effect <= hi))),
        n_simulations=n_scored,
        effect_sizes=[effect],
        powers=[rate],
        true_effect=effect,
        alpha=alpha,
        estimator_name=name,
        simulation_results=[
            {"estimate": e, "se": se, "p_value": pv, "rejected": r}
            for e, se, pv, r in zip(estimates, ses, p_values, rejected)
        ],
        n_simulation_failures=n_lost,
    )
    return cell, adapter, lo, hi


def _run_dates_mde(
    estimator: Any,
    lower: np.ndarray,
    upper: np.ndarray,
    frame: Callable[..., pd.DataFrame],
    positions: np.ndarray,
    fit_kwargs: Dict[str, Any],
    alpha: float,
    power: float,
) -> float:
    """Minimum detectable effect of declared treated units; NaN when not reportable.

    The value is read from the no-effect intervals (the larger of the two
    directions, see ``_planned_mde``), which assumes that an injected effect
    shifts each interval by the effect and that an interval excludes zero
    exactly when the p-value rejects. The value just above it is then really
    injected with each sign, and reported only if at least ``power`` of the
    scored dates reject on the injected side in both runs and neither run
    loses more than 10% of its dates.

    Runs inside the caller's warning capture, which adds the estimator label
    on re-emission, so the warnings raised here carry none.
    """
    nan = float("nan")
    candidate = _planned_mde(lower, upper, power)
    if not candidate > 0.0:
        warnings.warn(
            "MDE not reported: the no-effect intervals already reach the target "
            "power at an effect of zero.",
            UserWarning,
            stacklevel=3,
        )
        return nan
    checked = candidate * (1.0 + _MDE_CHECK_MARGIN)
    shares: List[float] = []
    notes: List[str] = []
    passed = True
    for sign, side in ((1.0, "positive"), (-1.0, "negative")):
        try:
            cell, adapter, _lo, _hi = _run_dates_cell(
                estimator, sign * checked, frame, positions, fit_kwargs, alpha
            )
        except _InexactEffect as exc:
            warnings.warn(
                f"MDE not reported: the effect to be checked cannot be injected ({exc})",
                UserWarning,
                stacklevel=3,
            )
            return nan
        if cell.n_simulations == 0:
            share = nan
        else:
            share = float(
                np.mean(
                    [
                        bool(row["rejected"]) and sign * row["estimate"] > 0.0
                        for row in cell.simulation_results
                    ]
                )
            )
        lost_share = adapter.n_lost / adapter.n_fits if adapter.n_fits else 1.0
        shares.append(share)
        notes.append(f"{_fmt_rate(share)} for a {side} effect ({_lost_message(adapter)})")
        if not (np.isfinite(share) and share >= power - 1e-12 and lost_share <= _MAX_LOST_SHARE):
            passed = False
    if not passed:
        warnings.warn(
            f"MDE not reported: when an effect of {checked:.6g} was injected, the "
            f"share of scored placebo dates rejecting on the injected side was "
            f"{notes[0]} and {notes[1]}, against a target of {power:.1%} with at "
            f"most {_MAX_LOST_SHARE:.0%} of the dates lost.",
            UserWarning,
            stacklevel=3,
        )
        return nan
    return float(checked)


def _run_dates_estimator(
    caller: str,
    label: str,
    estimator: Any,
    effects: Sequence[float],
    frame: Callable[..., pd.DataFrame],
    positions: np.ndarray,
    units_generator: Callable[..., pd.DataFrame],
    fit_kwargs: Dict[str, Any],
    n_units: int,
    alpha: float,
    power: Optional[float],
    window: int,
    n_simulations: int,
    seed: int,
    progress: bool,
    stacklevel: int = 5,
    record_event_study: bool = False,
) -> Tuple[
    List[Any], List[int], bool, float, float, Any, Dict[str, bool], float, Optional[List[Any]]
]:
    """Every effect size, the two size checks and the MDE for declared treated units.

    Returns the cells of the placebo dates, their non-finite-inference counts,
    whether both size checks passed, the reported MDE (NaN when not reported),
    the effective number of placebo dates, the no-effect cell of the
    random-units check, the verdict of each check, the MDE read from the
    more recent half of the scored placebo dates (NaN when no MDE is
    reported), and the event-study records of the no-effect placebo dates
    (one entry per date, see ``_run_dates_cell``; ``None`` unless
    ``record_event_study``). Warnings are re-emitted with the label.

    Only the no-effect cell of the placebo dates captures event studies: the
    other effect cells, the random-units check and the MDE check do not.
    """
    cells: List[Any] = []
    nan_counts: List[int] = []
    null_adapter: Optional[_PlaceboFit] = None
    null_lower = np.empty(0)
    null_upper = np.empty(0)
    captured: Optional[List[Any]] = [] if record_event_study else None
    for index, effect in enumerate(effects):
        with _WarningCapture(label) as capture:
            cell, adapter, lower, upper = _run_dates_cell(
                estimator,
                effect,
                frame,
                positions,
                fit_kwargs,
                alpha,
                capture=captured if index == 0 else None,
            )
        _reemit(label, capture.records, stacklevel)
        cells.append(cell)
        nan_counts.append(adapter.n_nan)
        if index == 0:
            null_adapter, null_lower, null_upper = adapter, lower, upper
        if progress:
            print(
                f"  {caller}: {label}, effect={effect:g}: "
                f"rejection rate {_fmt_rate(cell.power)} "
                f"({cell.n_simulations} dates scored, {adapter.n_lost} lost)"
            )
    assert null_adapter is not None
    null_cell = cells[0]
    n_scored = int(null_cell.n_simulations)
    effective = _effective_dates(n_scored, window)
    dates_ok = _size_controlled(
        float(null_cell.rejection_rate),
        n_scored,
        null_adapter.n_lost,
        alpha,
        n_effective=effective,
    )
    with _WarningCapture(label) as capture:
        units_cell, units_adapter = _run_cell(
            estimator,
            0.0,
            units_generator,
            fit_kwargs,
            n_units,
            window,
            n_simulations,
            alpha,
            seed,
        )
    _reemit(label, capture.records, stacklevel)
    if progress:
        print(
            f"  {caller}: {label}, random units: "
            f"rejection rate {_fmt_rate(units_cell.power)} "
            f"({units_cell.n_simulations} draws scored, {units_adapter.n_lost} lost)"
        )
    units_ok = _size_controlled(
        float(units_cell.rejection_rate),
        int(units_cell.n_simulations),
        units_adapter.n_lost,
        alpha,
        max_bound=_UNITS_BOUND_FACTOR * alpha,
    )
    size_ok = dates_ok and units_ok
    value = float("nan")
    if power is not None and size_ok:
        with _WarningCapture(label) as capture:
            value = _run_dates_mde(
                estimator, null_lower, null_upper, frame, positions, fit_kwargs, alpha, power
            )
        _reemit(label, capture.records, stacklevel)
        if progress:
            print(f"  {caller}: {label}, MDE: {_fmt_num(value)}")
    recent = float("nan")
    if np.isfinite(value):
        # The dates are in order, most recent first; the scored ones keep it.
        half = int(np.ceil(null_lower.size / 2))
        recent = _planned_mde(null_lower[:half], null_upper[:half], power or 0.0) * (
            1.0 + _MDE_CHECK_MARGIN
        )
    checks = {"dates": dates_ok, "units": units_ok}
    return cells, nan_counts, size_ok, value, effective, units_cell, checks, recent, captured


def _recent_gap(values: np.ndarray, named_positions: Any, n_pre: int) -> Optional[Dict[str, float]]:
    """The declared units' average minus the others', recently and before.

    ``values`` is periods by units, in time order. None when a gap, or the
    difference between the two, is outside the range of floating-point numbers.
    """
    named = np.zeros(values.shape[1], dtype=bool)
    named[named_positions] = True
    # Scaled first, so that the averages of very large outcomes do not overflow.
    scale = float(np.abs(values).max()) or 1.0
    scaled = values / scale
    gap = scaled[:, named].mean(axis=1) - scaled[:, ~named].mean(axis=1)
    recent = float(gap[-n_pre:].mean()) * scale
    earlier = float(gap[:-n_pre].mean()) * scale
    if not math.isfinite(earlier - recent):
        return None
    return {"recent": recent, "earlier": earlier}


def _recent_gap_lines(
    record: Optional[Mapping[str, Any]], periods: Sequence[Any], n_pre: Optional[int]
) -> List[str]:
    """The recent gap of declared units, for the summaries."""
    if record is None or n_pre is None:
        return ["", f"{'Recent gap:':<32} not recorded (earlier version, or too large)"]
    recent, earlier = record["recent"], record["earlier"]
    return [
        "",
        "Recent gap (declared minus other units, average outcome):",
        f"  {f'periods {periods[-n_pre]!s} to {periods[-1]!s}':<40} {recent:>12.4g}",
        f"  {f'periods {periods[0]!s} to {periods[-n_pre - 1]!s}':<40} {earlier:>12.4g}",
        "  If the gap went back to its earlier level by itself, a plain 2x2 DiD on",
        f"  all {n_pre} pre-periods would move by about {earlier - recent:+.4g} without any effect. An",
        "  estimator with another baseline (the last pre-period, say) can move",
        "  differently, even the other way. Compare the size of this with the MDE,",
        "  above all if the units were chosen for recent results. It describes the",
        "  panel; it is not a test and does not say what will happen.",
    ]


def _diagnose_dates(
    resolved: Dict[str, Any],
    effects: List[float],
    panel: pd.DataFrame,
    outcome: str,
    time: str,
    treated_units: List[Any],
    declared_positions: np.ndarray,
    treated_periods: List[Any],
    periods: np.ndarray,
    positions: np.ndarray,
    n_pre: int,
    fit_kwargs: Dict[str, Dict[str, Any]],
    alpha: float,
    power: Optional[float],
    n_simulations: int,
    seed: int,
    progress: bool,
    shared: Dict[str, Any],
) -> "DesignDiagnosisResults":
    """The diagnosis of declared treated units.

    One fit per placebo date for the declared units, and ``n_simulations``
    fits of the same number of units drawn at random (the same draws for every
    estimator).
    """
    n_units = len(panel) // len(periods)
    sizes = _wave_sizes(treated_periods)
    frame, units_generator, window = _date_machinery(
        panel, outcome, time, declared_positions, treated_periods, periods, positions, n_pre
    )
    level_warned: List[Any] = []  # IC-27: one call names each covariate once
    for label, est in resolved.items():
        _check_rollout_population(label, est, panel, fit_kwargs[label], treated_periods)
        with _WarningCapture(label) as capture:
            with _input_boundary.covariate_level_once(level_warned):
                _preflight_dates(
                    label, est, frame, positions, fit_kwargs[label], treated_periods, periods
                )
        _reemit(label, capture.records, stacklevel=4)

    recent_gap = _recent_gap(
        panel[outcome].to_numpy(dtype=np.float64).reshape(n_units, len(periods)).T,
        declared_positions,
        n_pre,
    )

    results: Dict[str, List[SimulationPowerResults]] = {}
    n_nan_inference: Dict[str, List[int]] = {}
    size_controlled: Dict[str, bool] = {}
    mde: Dict[str, float] = {}
    n_effective: Dict[str, float] = {}
    units_cells: Dict[str, Any] = {}
    size_checks: Dict[str, Dict[str, bool]] = {}
    size_bounds: Dict[str, Dict[str, float]] = {}
    recent_mde: Dict[str, float] = {}
    event_study_results: Dict[str, EventStudyResults] = {}
    event_study_checks: Dict[str, Dict[str, Any]] = {}
    for label, est in resolved.items():
        with _input_boundary.covariate_level_once(level_warned):
            (
                cells,
                nan_counts,
                size_ok,
                value,
                effective,
                units_cell,
                checks,
                recent,
                captured,
            ) = _run_dates_estimator(
                "diagnose_design",
                label,
                est,
                effects,
                frame,
                positions,
                units_generator,
                fit_kwargs[label],
                n_units,
                alpha,
                power,
                window,
                n_simulations,
                seed,
                progress,
                record_event_study=bool(shared["event_study"])
                and _event_study_skip_reason(est) is None,
            )
        results[label] = cells
        n_nan_inference[label] = nan_counts
        size_controlled[label] = size_ok
        mde[label] = value
        n_effective[label] = effective
        units_cells[label] = units_cell
        size_checks[label] = checks
        size_bounds[label] = _check_bounds(alpha, effective, int(units_cell.n_simulations))
        if np.isfinite(recent):
            recent_mde[label] = recent
        if captured is None:
            continue
        surface, es_checks, reason = _placebo_event_study(
            est, captured, alpha, n_lost=0, window=window, n_waves=len(sizes)
        )
        if surface is None or es_checks is None:
            warnings.warn(
                f"[{label}] no placebo event study is recorded: {reason}.",
                UserWarning,
                stacklevel=3,
            )
            continue
        causes: List[str] = []
        over_rejects = False
        if not checks["units"]:
            text, flag = _units_check_cause(
                len(treated_units),
                float(units_cell.rejection_rate),
                int(units_cell.n_simulations),
                int(units_cell.n_simulation_failures),
                alpha,
                wave_sizes=list(sizes.values()),
            )
            causes.append(text)
            over_rejects = over_rejects or flag
        if not checks["dates"]:
            null = cells[0]
            text, flag = _dates_check_cause(
                float(null.rejection_rate),
                int(null.n_simulations),
                int(null.n_simulation_failures),
                effective,
                alpha,
            )
            causes.append(text)
            over_rejects = over_rejects or flag
        setattr(
            surface,
            _PLACEBO_SIZE,
            {
                "label": label,
                "units": bool(checks["units"]),
                "dates": bool(checks["dates"]),
                "cause": " ".join(causes) if causes else None,
                "over_rejects": over_rejects,
            },
        )
        event_study_results[label] = surface
        event_study_checks[label] = es_checks
        if not size_ok:
            warnings.warn(
                f"[{label}] did not pass the size check, so planned pre-trend and "
                f"sensitivity power will be withheld for it.",
                UserWarning,
                stacklevel=3,
            )
    return DesignDiagnosisResults(
        power_results=results,
        mde_results={},
        size_controlled=size_controlled,
        n_nan_inference=n_nan_inference,
        mde=mde,
        treated_units=list(treated_units),
        treated_periods=list(treated_periods) if len(sizes) > 1 else None,
        n_pre=n_pre,
        recent_gap=recent_gap,
        _n_effective=n_effective,
        _units_cells=units_cells,
        _size_checks=size_checks,
        _size_bounds=size_bounds,
        _recent_mde=recent_mde,
        event_study_results=event_study_results,
        _event_study_checks=event_study_checks,
        **shared,
    )


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def diagnose_design(
    data: pd.DataFrame,
    outcome: str,
    unit: str,
    time: str,
    estimators: Union[Sequence[Any], Mapping[str, Any]],
    cohort_periods: List[Any],
    treatment_fraction: Optional[float] = None,
    n_treated: Optional[int] = None,
    effect_sizes: Optional[List[float]] = None,
    n_simulations: int = 500,
    alpha: float = 0.05,
    power: Optional[float] = None,
    first_treat: Optional[str] = None,
    resample_units: Optional[bool] = None,
    estimator_kwargs: Optional[Dict[str, Any]] = None,
    seed: Optional[int] = None,
    progress: bool = True,
    event_study: bool = False,
    treated_units: Optional[
        Union[List[Any], Tuple[Any, ...], np.ndarray, Mapping[Any, Sequence[Any]]]
    ] = None,
    n_pre: Optional[int] = None,
) -> DesignDiagnosisResults:
    """
    Diagnose a planned DiD design on your own untreated panel.

    Repeatedly assigns placebo treatments that follow the declared design,
    optionally adds a known effect to the placebo-treated observations, fits
    every estimator on the same placebo draws, and reports each estimator's
    rejection rate under no effect (size), its power, bias, RMSE and coverage
    at each injected effect, and optionally a minimum detectable effect.

    Placebo-treated units are drawn at random (``treatment_fraction`` or
    ``n_treated``), or declared (``treated_units``). With declared units a
    placebo adoption date is moved through the history instead: see
    ``treated_units`` and the Notes.

    No real treatment effect is estimated at any point.

    Parameters
    ----------
    data : pd.DataFrame
        A balanced panel with no missing outcomes. It must be untreated: pass
        only pre-treatment data, or pass ``first_treat`` so that every period
        from the earliest real adoption onward is dropped.
    outcome : str
        Name of the outcome column.
    unit : str
        Name of the unit identifier column.
    time : str
        Name of the calendar period column: whole numbers below ``2**53`` in
        magnitude, with no missing or infinite value (input contract IC-10
        to IC-13, IC-19; an ``object`` column of whole numbers is read as
        numbers). A non-numeric column raises ``TypeError``.
    estimators : list or dict
        Estimator instances to compare. A list is labelled by class name; pass
        a dict ``{label: estimator}`` to compare variants of one class.
        Supported: DifferenceInDifferences, TwoWayFixedEffects,
        CallawaySantAnna, SunAbraham, ImputationDiD, TwoStageDiD, StackedDiD,
        EfficientDiD.
    cohort_periods : list
        The planned adoption periods, as values of ``time``. One value
        declares a common adoption date; two or more declare a staggered
        design in which each placebo-treated unit draws its period uniformly
        from the list (with ``treated_units``, the units you declare for each
        period keep it). Each needs at least two earlier periods. A period of
        the panel, not a future date: for a campaign that has not started,
        pass the period that begins the last stretch of the panel as long as
        the campaign (the periods from it onward are the post window). Each
        must be positive, since 0 marks never-treated units (input contract
        IC-15); with ``treated_units`` the earlier placebo dates may be at or
        below 0.
    treatment_fraction : float, optional
        Share of units treated; the count is ``int(n_units * treatment_fraction)``.
        Pass exactly one of ``treatment_fraction``, ``n_treated`` and
        ``treated_units``.
    n_treated : int, optional
        Number of units treated.
    effect_sizes : list of float, optional
        Effects to inject, on the outcome's scale, added to every treated
        observation from adoption onward. Effect 0 is always run first.
    n_simulations : int, default=500
        Placebo replicates per estimator and effect. With ``treated_units``,
        the number of draws of the random-units check (every placebo date is
        always used). That check needs enough draws to be able to fail a test
        that rejects twice as often as it should: at least 81 at
        ``alpha=0.05``, more at a smaller ``alpha``; fewer are refused.
    alpha : float, default=0.05
        Significance level. Must equal each estimator's own ``alpha``. With
        ``treated_units`` it must be below 1/3: the placebo-date check's
        bound is never below ``1.5 * alpha`` and fails every rate at 0.5.
    power : float, optional
        Target power for a minimum-detectable-effect search, run only for
        estimators that pass the size check. ``None`` skips the search.
    first_treat : str, optional
        Column with each unit's real first treatment period (0 or inf for
        never-treated). When given, the panel is truncated just before the
        earliest real adoption. Read through the input contract's label
        clauses, as the estimators read it: a missing, ``-inf`` or negative
        code, a fractional code, one at or above ``2**53`` and a ``bool``
        column are refused (IC-11 to IC-13, IC-15); an ``object`` column of
        whole numbers is read as numbers.
    resample_units : bool, optional
        Draw units with replacement in every replicate before assigning the
        placebo. With ``False`` the panel is used as observed and the expected
        rejection rate of a correctly sized test is not known exactly. With
        ``True``, an estimator may cluster only on the ``unit`` column: copies
        of a resampled unit are distinct units there and nowhere else. The
        default ``None`` means ``True`` when units are drawn at random and
        ``False`` with ``treated_units``, where ``True`` is refused.
    estimator_kwargs : dict, optional
        Extra ``fit()`` keywords applied to every estimator (for example
        ``covariates``). Column-role keywords are refused.
    seed : int, optional
        Seed of the placebo draws. ``None`` draws one and records it. With
        ``treated_units`` it seeds the draws of the random-units check; the
        placebo dates are enumerated, not drawn.
    progress : bool, default=True
        Print one line per estimator and effect.
    event_study : bool, default=False
        Also record a placebo event study for each ``CallawaySantAnna`` and
        ``StackedDiD`` estimator (not for one with ``vcov_type="jackknife"``):
        the mean and the covariance, across the no-effect replicates, of the
        event-study coefficients of each fit. The result is stored in
        ``event_study_results`` and is what
        :class:`~diff_diff.PreTrendsPower` reads to plan pre-trend power
        before any outcome exists. The record also keeps, per replicate,
        each pre-period coefficient over its own reported standard error, so
        that the pre-trend test's rejection rate with no violation can be
        counted for any set of pre-periods; ``PreTrendsPower`` reports
        planned power for a set only where that count agrees with the rate
        its formula assumes. ``summary()`` shows the comparison for the test
        over all pre-periods, and a warning is issued when it disagrees.
        The event-study container of every no-effect replicate is kept with
        the placebo event study as well (about 3 KB each);
        :meth:`~diff_diff.HonestDiD.power_by_M` runs a sensitivity analysis
        on each of them to plan its power.
        Unrelated to a ``fit()`` keyword of the same name passed through
        ``estimator_kwargs``. With ``treated_units`` the event study is
        recorded from the no-effect fit at every placebo date (the
        random-units draws record none), with the declared window's layout;
        no surface is kept when the fit at the declared adoption period
        fails, when more than 10% of the dates are lost, or when fewer than
        ``max(2k + 1, 2 * window)`` dates are left for ``k`` coefficients
        (later waves of a rollout add event times, so ``k`` grows with the
        gap between waves).
        ``PreTrendsPower`` then counts planned power over those dates (no
        formula) and ``HonestDiD.power_by_M`` scores each date's robust
        interval; both report nothing, with the reason, when the estimator
        failed either size check.
    treated_units : list, tuple, array or dict, optional
        Experimental: the arguments, the checks and what is reported for
        declared units may change in a later release. The units that will be
        treated, as values of ``unit``. Every other unit of ``data`` is a
        control, so drop the units you do not want as controls first. The
        placebo is then a date, not an assignment: each period with ``n_pre``
        earlier periods and as many periods from it onward as
        the declared adoption period has is used once as a placebo adoption
        date, and each estimator is fitted on that window alone. A second
        check assigns the same number of units at random; an estimator passes
        the size check only if it passes both (see the Notes). Needs
        ``n_pre``.

        For a rollout in waves pass a dict from each period in
        ``cohort_periods`` to its units, for example
        ``{101: ["A", "B"], 105: ["C"]}``. The placebo date is then that of
        the first wave, and the other waves follow at their declared
        distance. The periods must be evenly spaced.
    n_pre : int, optional
        Periods before the placebo date in each fit: the baseline length of
        the planned analysis. With several adoption periods, the periods
        before the first one. Required with ``treated_units``, refused
        otherwise.

    Returns
    -------
    DesignDiagnosisResults
        One :class:`~diff_diff.SimulationPowerResults` per estimator and
        effect, the size check, the minimum detectable effects, and the
        placebo event studies when requested.

    Notes
    -----
    Estimators are returned in input order and are never ranked. An estimator
    that cannot fit any of the first five placebo replicates is refused with
    its error before the run starts. After that, a replicate whose fit raises
    a data-dependent error or returns non-finite inference is excluded from
    every rate and counted; an estimator that loses more than 10% of its
    no-effect replicates fails the size check.

    A placebo event study is computed on the same draws as the comparison of
    estimators. If you compared several estimators and picked one, its placebo
    event study comes from draws that informed the pick. For pre-trend
    planning that the choice did not see, with random placebo assignment,
    rerun ``diagnose_design`` with the chosen estimator alone and a new
    ``seed``, and use that run for pre-trend planning only: the lock is still
    taken from the comparison run, because a lock made from a single-estimator
    run records no comparison and no rerun. With ``treated_units`` a new seed
    does not help: the placebo dates repeat, so the chosen estimator's placebo
    event study is the one it was chosen on.

    With ``treated_units`` (experimental) the placebo dates follow
    Doudchenko, Gilinson, Taylor and Wernerfelt (2019), who move a simulated
    launch date through the history of a candidate unit. Two checks then
    stand behind ``size_controlled``, and both must pass:

    - The placebo-date check uses the declared units at every placebo date.
      Because the set is fixed, a rejection under no effect reflects how this
      set moved relative to its controls before treatment as well as the
      estimator's standard errors. Placebo dates one period apart reuse
      almost the same data, so they are far fewer independent checks than
      dates: the check counts them as the number of dates over the window
      length (``n_pre`` plus the post periods), fails only a rejection rate
      well above ``alpha``, and so rules out gross over-rejection only.
    - The random-units check draws, ``n_simulations`` times, one placebo date
      and as many units as were declared, at random, and fits the same window
      with those units as the placebo-treated ones. Parallel trends holds by
      construction there, so the check is about the standard errors at this
      number of treated units, which the first check is too coarse to judge:
      with very few treated units, standard errors that assume many are too
      small, and that is the usual reason an estimator fails it (on observed
      outcomes the rate can differ from nominal for other reasons too). Such
      an estimator needs inference built for few treated units. An estimator
      that clusters on a column other than ``unit`` is refused, because
      random units would not reproduce the declared units' clusters. The
      random units are typical sets of that size: declared units that differ
      from the others, for example in how variable their outcomes are, can
      reject more often than either check shows, in particular with standard
      errors that are not robust to such differences.

    ``summary()`` prints both rejection rates, each check's bound (the rate
    above which it fails; a check also fails when more than 10% of its fits
    are lost or its bound reaches its ceiling), and which one failed, with a
    95% range for the random-units rate (its draws are independent; the
    placebo dates are not). ``power_se`` and ``power_ci`` are NaN for the
    placebo-date cells.

    The minimum detectable effect is then the larger of the two directions:
    the effect that at least ``power`` of the placebo dates detect whichever
    sign it has. A set whose placebo estimates lean one way detects effects
    of that sign more easily and of the other sign less easily; the reported
    value is the less favourable one. It is read from the no-effect intervals
    and reported only after really injecting it with each sign.

    Both checks and the minimum detectable effect pool every placebo date, so
    they assume that the outcome behaves in the campaign as it did over the
    whole history. If its variability has changed recently, the pooled value
    can be far from what the campaign will have. ``summary()`` therefore also
    shows the value read from the more recent half of the scored placebo dates; a
    large gap says the history may not resemble the campaign period, and
    passing only the recent part of the panel is then the better diagnosis.

    The declared units are taken as given. If they were chosen by comparing
    candidate sets on the same history (keeping the set with the smallest
    minimum detectable effect, say), the rejection rates and the minimum
    detectable effect are in-sample and optimistic, although both checks and
    the injected check pass. Choose on the earlier part of the history and
    diagnose the chosen set on the later part, up to the launch: pass
    ``diagnose_design`` only the rows of those later periods.

    Units chosen for their recent results are a separate problem: part of a
    recent dip or rise often reverses on its own, both checks can pass, and
    the campaign estimate then includes the reversal. No check on the panel
    can tell why the units were chosen. ``recent_gap`` therefore only shows
    how far the declared units' average was from the others' in the last
    ``n_pre`` periods and before, in outcome units, to be read beside the
    minimum detectable effect. It changes no other number. Whole regions
    whose units share shocks are risky too: standard errors clustered on the
    unit are then too small, and random units do not show it.

    With several adoption periods the schedule moves as a whole. The window
    is ``n_pre`` periods before the first wave and every period from it on, so
    a rollout needs a longer history than one adoption period with the same
    ``n_pre``. The random-units check assigns random units to waves of the
    declared sizes. An estimator whose settings leave a wave out is refused.
    In an event study, the earliest and latest event times of an estimator
    that uses every available period rest on some of the waves only.

    What each estimator estimates inside the window is set by its own
    configuration, as under random assignment. For ``StackedDiD``,
    ``kappa_post`` can be at most the number of periods from the last
    adoption period on, minus one; with one adoption period that value covers
    the declared post window.

    The methodology, its sources and the choices that have no paper source
    are documented in ``docs/methodology/REGISTRY.md`` ``## DesignDiagnosis``.

    Examples
    --------
    >>> from diff_diff import CallawaySantAnna, ImputationDiD, diagnose_design
    >>> result = diagnose_design(
    ...     panel, outcome="y", unit="id", time="year",
    ...     estimators=[CallawaySantAnna(), ImputationDiD()],
    ...     cohort_periods=[2019], treatment_fraction=0.2,
    ...     effect_sizes=[0.05], n_simulations=200, seed=1,
    ... )  # doctest: +SKIP
    >>> result.to_dataframe()  # doctest: +SKIP

    A planned four-week campaign in five named markets, analysed with twelve
    baseline weeks, on a panel that ends at week 104:

    >>> result = diagnose_design(
    ...     panel, outcome="sales", unit="market", time="week",
    ...     estimators=[CallawaySantAnna()],
    ...     cohort_periods=[101], treated_units=["A", "B", "C", "D", "E"],
    ...     n_pre=12, power=0.8, seed=1,
    ... )  # doctest: +SKIP
    >>> result.print_summary()  # doctest: +SKIP

    The same campaign as a rollout: two markets start in week 97, three in
    week 101:

    >>> result = diagnose_design(
    ...     panel, outcome="sales", unit="market", time="week",
    ...     estimators=[CallawaySantAnna()],
    ...     cohort_periods=[97, 101],
    ...     treated_units={97: ["A", "B"], 101: ["C", "D", "E"]},
    ...     n_pre=12, power=0.8, seed=1,
    ... )  # doctest: +SKIP
    """
    # One entry in an open FitLedger (no-op otherwise). The data is not recorded:
    # rows from the first real adoption on are never read here.
    with _user_helper(
        "diagnose_design",
        locals(),
        class_name="DesignDiagnosis",
        skip=("data", "progress"),
        tables_by_type=True,
    ) as record:
        if isinstance(n_simulations, bool) or not isinstance(n_simulations, (int, np.integer)):
            raise ValueError(f"n_simulations must be a positive integer, got {n_simulations!r}.")
        if n_simulations < 1:
            raise ValueError(f"n_simulations must be a positive integer, got {n_simulations}.")
        if not 0.0 < alpha < 1.0:
            raise ValueError(f"alpha must be in (0, 1), got {alpha}.")
        if power is not None and not alpha < power < 1.0:
            raise ValueError(f"power must satisfy alpha < power < 1, got {power}.")
        if not isinstance(event_study, (bool, np.bool_)):
            raise ValueError(f"event_study must be True or False, got {event_study!r}.")
        event_study = bool(event_study)
        given = [
            name
            for name, value in (
                ("treatment_fraction", treatment_fraction),
                ("n_treated", n_treated),
                ("treated_units", treated_units),
            )
            if value is not None
        ]
        if len(given) != 1:
            raise ValueError(
                "Pass exactly one of treatment_fraction, n_treated and treated_units"
                + (f" (got {', '.join(given)})." if given else ".")
            )
        dates = treated_units is not None
        if dates:
            _check_dates_arguments(n_pre, resample_units, alpha, int(n_simulations))
            resample = False
        else:
            if n_pre is not None:
                raise ValueError(
                    "n_pre applies only with treated_units; when placebo-treated units "
                    "are drawn at random, every period before the adoption period is used."
                )
            resample = True if resample_units is None else bool(resample_units)

        resolved = _resolve_estimators(estimators)
        # A private copy: the caller's dict and the lists in it stay theirs.
        fit_extras = copy.deepcopy(dict(estimator_kwargs or {}))
        effects = _resolve_effect_sizes(effect_sizes)

        untreated, n_dropped = _untreated_rows(data, outcome, unit, time, first_treat)
        # The fingerprint keys every column by its string name and the candidates
        # read theirs through pandas: a name the two resolve differently would let
        # the lock record one column while the fits use another.
        aliased = _aliased_column(
            untreated,
            (outcome, unit, time, first_treat) + tuple(str(c) for c in untreated.columns),
        )
        if aliased is not None:
            raise ValueError(f"diagnose_design: {aliased}.")
        all_periods = np.unique(_period_values(untreated[time]))
        if len(all_periods) < _MIN_PRE_PERIODS + 1:
            raise ValueError(
                f"Too few periods: the untreated panel has {len(all_periods)} period(s); at "
                f"least {_MIN_PRE_PERIODS + 1} are needed."
            )
        declared = [
            _identifier_key(period)
            for period in _validate_cohort_periods(cohort_periods, all_periods)
        ]
        periods = all_periods
        panel = _check_panel(untreated, outcome, unit, time)
        n_periods = len(periods)
        n_units = panel[unit].nunique()
        positions: Optional[np.ndarray] = None
        declared_units: Optional[List[Any]] = None
        declared_positions: Optional[np.ndarray] = None
        treated_periods: List[Any] = []
        if dates:
            declared_units, declared_positions, treated_periods = _resolve_declared_units(
                treated_units, declared, panel[unit].to_numpy()[::n_periods]
            )
            if len(declared) > 1:
                uneven = _uneven_periods_problem(periods)
                if uneven is not None:
                    raise ValueError(
                        f"With several adoption periods, treated_units needs evenly spaced "
                        f"periods: {uneven}. Number the periods of '{time}' 1, 2, 3, ... and "
                        f"declare the adoption periods in those numbers."
                    )
            positions = _placebo_date_positions(
                periods, min(declared), n_pre, alpha, n_waves=len(declared)
            )
            count = len(declared_units)
        else:
            count = _resolve_n_treated(treatment_fraction, n_treated, n_units)
        _validate_estimators(
            resolved,
            alpha,
            staggered=len(declared) > 1,
            unit=unit,
            resample_units=resample,
            declared_units=dates,
        )
        _validate_estimator_kwargs(resolved, fit_extras)

        if seed is None:
            resolved_seed = int(np.random.SeedSequence().generate_state(1)[0])
        else:
            resolved_seed = int(seed)

        for label, est in resolved.items():
            if _uses_unseeded_bootstrap(est):
                if dates:
                    message = (
                        f"[{label}] uses bootstrap inference with seed=None, so its "
                        f"results are not reproducible; the seed of diagnose_design fixes "
                        f"the random-units draws only, and the check of the minimum "
                        f"detectable effect may withhold it. Set the estimator's own seed."
                    )
                else:
                    message = (
                        f"[{label}] uses bootstrap inference with seed=None, so its results "
                        f"are not reproducible; the seed of diagnose_design fixes the "
                        f"placebo draws only. Set the estimator's own seed."
                    )
                warnings.warn(message, UserWarning, stacklevel=2)
            problems = _unlockable(est, fit_extras)
            if problems:
                warnings.warn(
                    f"[{label}] cannot be recorded in a design lock: {'; '.join(problems)}. "
                    f"The diagnosis runs, but lock() will refuse this estimator.",
                    UserWarning,
                    stacklevel=2,
                )
            if event_study:
                reason = _event_study_skip_reason(est)
                if reason is not None:
                    warnings.warn(
                        f"[{label}] no placebo event study is recorded: {reason}.",
                        UserWarning,
                        stacklevel=2,
                    )

        data_sha256, data_columns = _data_fingerprint(panel, unit, time)
        fit_kwargs = {
            label: _fit_kwargs(est, outcome, unit, time, fit_extras)
            for label, est in resolved.items()
        }
        # Everything of the result that does not depend on how placebos are made.
        shared: Dict[str, Any] = {
            "estimators": {label: _clone(est) for label, est in resolved.items()},
            "effect_sizes": effects,
            "alpha": alpha,
            "target_power": power,
            "outcome": outcome,
            "unit": unit,
            "time": time,
            "first_treat": first_treat,
            "treatment_fraction": treatment_fraction,
            "n_treated": count,
            "cohort_periods": declared,
            "resample_units": resample,
            "estimator_kwargs": fit_extras,
            "seed": resolved_seed,
            "n_units": n_units,
            "n_periods": n_periods,
            "n_obs": len(panel),
            "n_dropped": n_dropped,
            "data_sha256": data_sha256,
            "data_columns": data_columns,
            "time_periods": periods.tolist(),
            "event_study": event_study,
            "_classes": {label: type(est) for label, est in resolved.items()},
            "_params": {label: _snapshot(est.get_params()) for label, est in resolved.items()},
            "_fit_keywords": _snapshot(fit_extras),
            "_period_sha256": (
                _period_digests(panel, unit, time, periods.tolist()) if dates else []
            ),
        }
        if positions is not None:
            assert declared_units is not None and declared_positions is not None
            assert n_pre is not None
            return record.returned(
                _diagnose_dates(
                    resolved,
                    effects,
                    panel,
                    outcome,
                    time,
                    declared_units,
                    declared_positions,
                    treated_periods,
                    periods,
                    positions,
                    int(n_pre),
                    fit_kwargs,
                    alpha,
                    power,
                    int(n_simulations),
                    resolved_seed,
                    progress,
                    shared,
                )
            )
        data_generator = _make_placebo_generator(
            panel, outcome, unit, time, count, declared, resample
        )
        waves = _wave_codes(panel, time, declared)

        level_warned: List[Any] = []  # IC-27: one call names each covariate once
        for label, est in resolved.items():
            with _WarningCapture(label) as capture:
                with _input_boundary.covariate_level_once(level_warned):
                    _preflight(label, est, data_generator, fit_kwargs[label], resolved_seed, waves)
            _reemit(label, capture.records)

        results: Dict[str, List[SimulationPowerResults]] = {}
        n_nan_inference: Dict[str, List[int]] = {}
        size_controlled: Dict[str, bool] = {}
        mde_results: Dict[str, SimulationMDEResults] = {}
        mde: Dict[str, float] = {}
        event_study_results: Dict[str, EventStudyResults] = {}
        event_study_checks: Dict[str, Dict[str, Any]] = {}
        size_bounds: Dict[str, Dict[str, float]] = {}

        for label, est in resolved.items():
            with _input_boundary.covariate_level_once(level_warned):
                cells, nan_counts, size_ok, found, value, captured = _run_estimator(
                    "diagnose_design",
                    label,
                    est,
                    effects,
                    data_generator,
                    fit_kwargs[label],
                    n_units,
                    n_periods,
                    int(n_simulations),
                    alpha,
                    power,
                    resolved_seed,
                    progress,
                    event_study=event_study,
                )
            results[label] = cells
            n_nan_inference[label] = nan_counts
            size_controlled[label] = size_ok
            scored = int(cells[0].n_simulations)
            size_bounds[label] = {
                "no_effect": _size_bound(alpha, scored) if scored > 0 else float("nan")
            }
            if found is not None:
                mde_results[label] = found
            mde[label] = value
            if captured is not None:
                surface, checks, reason = _placebo_event_study(
                    est, captured, alpha, n_lost=int(cells[0].n_simulation_failures)
                )
                if surface is None or checks is None:
                    warnings.warn(
                        f"[{label}] no placebo event study is recorded: {reason}.",
                        UserWarning,
                        stacklevel=2,
                    )
                    continue
                event_study_results[label] = surface
                event_study_checks[label] = checks
                if not checks["pretest_agrees"]:
                    warnings.warn(
                        f"[{label}] a pre-trend test over all {checks['n_pre']} "
                        f"pre-periods (any coefficient individually significant at "
                        f"{alpha:g}) rejected {checks['pretest_rejection_rate']:.1%} of "
                        f"the {checks['n_draws']} no-effect replicates, against "
                        f"{checks['pretest_expected_rate']:.1%} assumed by the "
                        f"pre-trend power formula. PreTrendsPower repeats this "
                        f"comparison for the pre-periods it plans and reports planned "
                        f"power only where the two agree; a test of fewer pre-periods "
                        f"may still agree (see PreTrendsPower.power_by_pre_periods).",
                        UserWarning,
                        stacklevel=2,
                    )
                if not size_ok:
                    warnings.warn(
                        f"[{label}] did not pass the size check, so pre-trend power "
                        f"planned from its placebo event study may be overstated.",
                        UserWarning,
                        stacklevel=2,
                    )

        return record.returned(
            DesignDiagnosisResults(
                power_results=results,
                mde_results=mde_results,
                size_controlled=size_controlled,
                n_nan_inference=n_nan_inference,
                mde=mde,
                event_study_results=event_study_results,
                _event_study_checks=event_study_checks,
                _size_bounds=size_bounds,
                **shared,
            )
        )


# ---------------------------------------------------------------------------
# Design lock
# ---------------------------------------------------------------------------

_ABSENT = "<absent>"
_MATCH = "match"
_DEVIATES = "deviates"
_NOT_CHECKED = "not_checked"
# Lock fields whose NaN entries (a cell that could not be scored, an MDE that
# was not reported) are stored as None.
_RECORD_FIELDS = ("comparison_results", "rerun_results", "mde", "size_checks", "recent_gap")


def _size_facts(run: str, null: Any, verdict: bool) -> str:
    """One run's no-effect facts, for the warning about differing verdicts."""
    return (
        f"{run}: no-effect rejection rate {_fmt_rate(null.rejection_rate)}, "
        f"{int(null.n_simulations)} scored, {int(null.n_simulation_failures)} lost, "
        f"{'passed' if verdict else 'failed'}"
    )


def _lock(
    diagnosis: DesignDiagnosisResults,
    label: Optional[str],
    data: Optional[pd.DataFrame],
    progress: bool,
    estimand: Optional[str],
) -> "DesignLock":
    """Implementation of :meth:`DesignDiagnosisResults.lock`."""
    level_warned: List[Any] = []  # IC-27: one call names each covariate once
    if estimand is not None:
        if not isinstance(estimand, str) or not estimand.strip():
            raise ValueError("estimand must be a sentence, as text.")
        estimand = " ".join(estimand.splitlines()).strip()
    declared = diagnosis.treated_units is not None
    labels = list(diagnosis.estimators)
    if label is None:
        if len(labels) != 1:
            raise ValueError(
                f"Several estimators were diagnosed; pass the label of the one to "
                f"lock. Labels: {labels}."
            )
        label = labels[0]
    if label not in diagnosis.estimators:
        raise ValueError(f"Unknown label {label!r}. Labels: {labels}.")
    chosen = diagnosis.estimators[label]

    diagnosed_class = diagnosis._classes.get(label)
    if diagnosed_class is not None and type(chosen) is not diagnosed_class:
        raise ValueError(
            f"The estimator stored under '{label}' was changed after the diagnosis "
            f"(it is a {type(chosen).__name__}; a {diagnosed_class.__name__} was "
            f"diagnosed). Run diagnose_design again with the estimator you want to "
            f"lock."
        )
    snapshot = diagnosis._params.get(label)
    if snapshot is not None and _snapshot(chosen.get_params()) != snapshot:
        raise ValueError(
            f"The estimator stored under '{label}' was changed after the diagnosis "
            f"(its parameters no longer match the ones that were diagnosed). Run "
            f"diagnose_design again with the configuration you want to lock."
        )
    if (
        diagnosis._fit_keywords is not None
        and _snapshot(diagnosis.estimator_kwargs) != diagnosis._fit_keywords
    ):
        raise ValueError(
            "estimator_kwargs was changed after the diagnosis (it no longer matches "
            "the fit() keywords that were diagnosed). Run diagnose_design again with "
            "the configuration you want to lock."
        )
    problems = _unlockable(chosen, diagnosis.estimator_kwargs)
    if problems:
        raise ValueError(
            f"Estimator '{label}' cannot be locked: {'; '.join(problems)}. A lock "
            f"must be able to rebuild the estimator exactly."
        )

    outcome, unit, time = diagnosis.outcome, diagnosis.unit, diagnosis.time
    # Several estimators were compared, so one was chosen: rerun it alone on
    # draws the choice did not see. With one estimator nothing was chosen.
    rerun = len(labels) > 1
    if rerun and data is None:
        how = (
            "alone (a new random-units check; the placebo dates are the panel's own " "and repeat)"
            if declared
            else "alone with new placebo draws"
        )
        raise ValueError(
            f"{len(labels)} estimators were diagnosed, so lock() reruns '{label}' "
            f"{how} and needs the panel: pass data= (the frame given to "
            f"diagnose_design)."
        )

    time_periods = list(diagnosis.time_periods)
    compared_ok = diagnosis.size_controlled[label]
    size_ok = compared_ok
    mde = diagnosis.mde[label]
    rerun_records: List[Dict[str, Any]] = []
    rerun_null: Any = None
    rerun_units: Any = None
    rerun_checks: Optional[Dict[str, bool]] = None
    rerun_effective = float("nan")
    period_digests = list(diagnosis._period_sha256)
    if declared and not period_digests and data is None:
        raise ValueError(
            "This diagnosis of declared treated units does not hold per-period "
            "fingerprints (it was made by an earlier version of the library): pass "
            "data= (the diagnosed panel) so the lock can record them."
        )

    if data is not None:
        aliased = _aliased_column(
            data, (outcome, unit, time, diagnosis.first_treat) + tuple(diagnosis.data_columns)
        )
        if aliased is not None:
            raise ValueError(f"DesignDiagnosisResults.lock: {aliased}.")
        untreated, _ = _untreated_rows(
            data, outcome, unit, time, diagnosis.first_treat, owner="DesignDiagnosisResults.lock"
        )
        untreated = _select_columns(untreated, diagnosis.data_columns)
        found_periods = np.unique(_period_values(untreated[time])).tolist()
        if found_periods != time_periods:
            missing = [period for period in time_periods if period not in found_periods]
            other = [period for period in found_periods if period not in time_periods]
            raise ValueError(
                f"data does not have the periods of the diagnosed panel. Diagnosed "
                f"periods missing: {missing}; other periods found: {other}."
            )
        untreated = _as_fitted_outcome(untreated, outcome)
        digest, _ = _data_fingerprint(untreated, unit, time)
        if digest != diagnosis.data_sha256:
            raise ValueError(
                "data is not the panel that was diagnosed: its fingerprint differs "
                "from data_sha256."
            )
        if declared and not period_digests:
            period_digests = _period_digests(untreated, unit, time, time_periods)

        if rerun:
            # A diagnosis of an earlier version may hold an alpha that
            # diagnose_design now refuses with treated_units; its rerun could
            # not pass the placebo-date check at any history length.
            alpha_problem = _declared_alpha_problem(diagnosis.alpha) if declared else None
            if alpha_problem is not None:
                raise ValueError(
                    f"DesignDiagnosisResults.lock: this diagnosis used alpha="
                    f"{diagnosis.alpha:g}, and a rerun with treated_units needs alpha "
                    f"below 1/3: {alpha_problem}. Diagnose again with a smaller alpha."
                )
            if diagnosis._rerun_labels and label not in diagnosis._rerun_labels:
                warnings.warn(
                    f"A rerun was already made for {diagnosis._rerun_labels}. A rerun "
                    f"for '{label}' as well makes the two runs a second comparison: "
                    f"do not use them to choose between estimators.",
                    UserWarning,
                    stacklevel=3,
                )
            panel = _check_panel(untreated, outcome, unit, time)
            fit_kwargs = _fit_kwargs(chosen, outcome, unit, time, dict(diagnosis.estimator_kwargs))
            # Derived, not an argument: the rerun cannot be re-rolled.
            lock_seed = int(np.random.SeedSequence([int(diagnosis.seed), 1]).generate_state(1)[0])
            if declared:
                assert diagnosis.treated_units is not None and diagnosis.n_pre is not None
                periods = np.unique(_period_values(panel[time]))
                treated_periods = diagnosis.treated_periods or (
                    [diagnosis.cohort_periods[0]] * len(diagnosis.treated_units)
                )
                positions, frame, units_generator, window = _dates_inputs(
                    panel,
                    outcome,
                    unit,
                    time,
                    diagnosis.treated_units,
                    treated_periods,
                    periods,
                    int(diagnosis.n_pre),
                    diagnosis.alpha,
                )
                compared_units = diagnosis._units_cells[label]
                n_draws = int(compared_units.n_simulations) + int(
                    compared_units.n_simulation_failures
                )
                _check_rollout_population(label, chosen, panel, fit_kwargs, treated_periods)
                with _WarningCapture(label) as capture:
                    with _input_boundary.covariate_level_once(level_warned):
                        _preflight_dates(
                            label, chosen, frame, positions, fit_kwargs, treated_periods, periods
                        )
                _reemit(label, capture.records, stacklevel=4)
                with _input_boundary.covariate_level_once(level_warned):
                    (
                        cells,
                        nan_counts,
                        size_ok,
                        mde,
                        rerun_effective,
                        rerun_units,
                        rerun_checks,
                        _recent,
                        _captured,
                    ) = _run_dates_estimator(
                        "lock",
                        label,
                        chosen,
                        diagnosis.effect_sizes,
                        frame,
                        positions,
                        units_generator,
                        fit_kwargs,
                        diagnosis.n_units,
                        diagnosis.alpha,
                        diagnosis.target_power,
                        window,
                        n_draws,
                        lock_seed,
                        progress,
                        stacklevel=5,
                    )
                rerun_records = _records(label, cells, size_ok, nan_counts, mde)
                rerun_null = cells[0]
                if label not in diagnosis._rerun_labels:
                    diagnosis._rerun_labels.append(label)
                _warn_dates_rerun(diagnosis, label, chosen, cells[0], mde)
            else:
                generator = _make_placebo_generator(
                    panel,
                    outcome,
                    unit,
                    time,
                    diagnosis.n_treated,
                    list(diagnosis.cohort_periods),
                    diagnosis.resample_units,
                )
                null = diagnosis.power_results[label][0]
                n_simulations = int(null.n_simulations) + int(null.n_simulation_failures)
                waves = _wave_codes(panel, time, list(diagnosis.cohort_periods))
                with _WarningCapture(label) as capture:
                    with _input_boundary.covariate_level_once(level_warned):
                        _preflight(label, chosen, generator, fit_kwargs, lock_seed, waves)
                _reemit(label, capture.records, stacklevel=4)
                with _input_boundary.covariate_level_once(level_warned):
                    cells, nan_counts, size_ok, _found, mde, _captured = _run_estimator(
                        "lock",
                        label,
                        chosen,
                        diagnosis.effect_sizes,
                        generator,
                        fit_kwargs,
                        diagnosis.n_units,
                        diagnosis.n_periods,
                        n_simulations,
                        diagnosis.alpha,
                        diagnosis.target_power,
                        lock_seed,
                        progress,
                        stacklevel=5,
                    )
                rerun_records = _records(label, cells, size_ok, nan_counts, mde)
                rerun_null = cells[0]
                if label not in diagnosis._rerun_labels:
                    diagnosis._rerun_labels.append(label)

    if rerun_null is not None and size_ok != compared_ok and declared:
        # The facts of the check (or checks) whose verdict changed: the
        # placebo dates repeat unless the estimator's bootstrap is unseeded.
        assert rerun_checks is not None and rerun_units is not None
        compared_checks = diagnosis._size_checks[label]
        facts = []
        for key, name, compared_cell, rerun_cell in (
            ("dates", "placebo-date", diagnosis.power_results[label][0], rerun_null),
            ("units", "random-units", diagnosis._units_cells[label], rerun_units),
        ):
            if compared_checks[key] != rerun_checks[key]:
                facts.append(
                    f"{name} check: "
                    f"{_size_facts('comparison', compared_cell, compared_checks[key])}; "
                    f"{_size_facts('rerun', rerun_cell, rerun_checks[key])}"
                )
        meaning = "" if size_ok else " Its power is not meaningful."
        warnings.warn(
            f"The size check gives different verdicts for '{label}'. "
            f"{'. '.join(facts)}. The lock records the rerun's verdict, "
            f"size_controlled={size_ok}.{meaning}",
            UserWarning,
            stacklevel=3,
        )
    elif rerun_null is not None and size_ok != compared_ok:
        # Both runs' facts and no conclusion about the cause: the size check
        # can fail on lost replicates as well as on the rejection rate.
        meaning = "" if size_ok else " Its power is not meaningful."
        warnings.warn(
            f"The size check gives different verdicts for '{label}'. "
            f"{_size_facts('Comparison', diagnosis.power_results[label][0], compared_ok)}; "
            f"{_size_facts('rerun', rerun_null, size_ok)}. The lock records the "
            f"rerun's verdict, size_controlled={size_ok}.{meaning}",
            UserWarning,
            stacklevel=3,
        )
    elif not size_ok:
        warnings.warn(
            f"'{label}' did not pass the size check on the no-effect runs the lock "
            f"reports, so its power is not meaningful. The lock records "
            f"size_controlled=False.",
            UserWarning,
            stacklevel=3,
        )

    from diff_diff import __version__

    payload: Dict[str, Any] = {
        "schema_version": DESIGN_LOCK_SCHEMA_VERSION,
        "diff_diff_version": __version__,
        "label": label,
        "estimator_name": type(chosen).__name__,
        "params": chosen.get_params(),
        "estimator_kwargs": diagnosis.estimator_kwargs,
        "outcome": outcome,
        "unit": unit,
        "time": time,
        "first_treat": diagnosis.first_treat,
        "alpha": diagnosis.alpha,
        "target_power": diagnosis.target_power,
        "effect_sizes": diagnosis.effect_sizes,
        "n_treated": diagnosis.n_treated,
        "treatment_fraction": diagnosis.treatment_fraction,
        "cohort_periods": diagnosis.cohort_periods,
        "resample_units": diagnosis.resample_units,
        "seed": diagnosis.seed,
        "n_units": diagnosis.n_units,
        "n_periods": diagnosis.n_periods,
        "n_obs": diagnosis.n_obs,
        "time_periods": time_periods,
        "data_sha256": diagnosis.data_sha256,
        "data_columns": diagnosis.data_columns,
        "comparison_results": diagnosis.to_dataframe().to_dict("records"),
        "rerun_results": rerun_records,
        "size_controlled": size_ok,
        "mde": mde,
    }
    if declared:
        assert diagnosis.treated_units is not None and diagnosis.n_pre is not None
        if rerun_checks is not None:
            size_checks: Any = _size_check_record(
                rerun_null, rerun_units, rerun_effective, rerun_checks, diagnosis.alpha
            )
        else:
            records = diagnosis._size_check_records() or {}
            size_checks = records.get(label)
        payload.update(
            {
                "treated_units": [_unit_code(value) for value in diagnosis.treated_units],
                "n_pre": int(diagnosis.n_pre),
                "period_sha256": period_digests,
                "size_checks": size_checks,
            }
        )
        if diagnosis.treated_periods is not None:
            payload["treated_periods"] = diagnosis.treated_periods
        if diagnosis.recent_gap is not None:
            payload["recent_gap"] = diagnosis.recent_gap
    if estimand is not None:
        payload["estimand"] = estimand
    converted = {
        key: _json_value(value, key, "none" if key in _RECORD_FIELDS else "raise")
        for key, value in payload.items()
    }
    return DesignLock(**converted, sha256=_lock_digest(converted))


def _warn_dates_rerun(
    diagnosis: DesignDiagnosisResults, label: str, chosen: Any, rerun_null: Any, mde: float
) -> None:
    """Say what a lock rerun of declared treated units can and cannot redraw."""
    compared_null = diagnosis.power_results[label][0]
    repeated = _same_cell(compared_null, rerun_null)
    if repeated:
        compared_mde = diagnosis.mde.get(label, float("nan"))
        reported = bool(np.isfinite(mde) and np.isfinite(compared_mde) and mde == compared_mde)
        what = "rates and the minimum detectable effect are" if reported else "rates are"
        middle = (
            f"The placebo dates are the panel's own history, so the placebo-date "
            f"{what} the ones '{label}' was chosen on."
        )
    else:
        cause = (
            " because the estimator's bootstrap is not seeded"
            if _uses_unseeded_bootstrap(chosen)
            else ""
        )
        middle = (
            f"The placebo dates are the panel's own history and are not redrawn; "
            f"the placebo-date results of '{label}' still differ between the runs{cause}."
        )
    warnings.warn(
        f"With declared treated units the rerun redraws only the random-units "
        f"check. {middle} In the library's simulations, choosing among estimators "
        f"on the same placebo dates overstated the chosen one's realized power by "
        f"{_DATES_SELECTION_PP} percentage points or less on average across the "
        f"simulated designs (see the methodology registry).",
        UserWarning,
        stacklevel=4,
    )


# The fields of a no-effect cell that a lock rerun of declared treated units
# reproduces (the placebo dates are enumerated, not drawn).
_CELL_FIELDS = (
    "power",
    "rejection_rate",
    "mean_estimate",
    "std_estimate",
    "mean_se",
    "coverage",
    "n_simulations",
    "n_simulation_failures",
)


def _same_cell(left: Any, right: Any) -> bool:
    """Whether two no-effect cells agree on ``_CELL_FIELDS`` (NaN equals NaN)."""
    for name in _CELL_FIELDS:
        a, b = getattr(left, name, None), getattr(right, name, None)
        if isinstance(a, (float, np.floating)) and isinstance(b, (float, np.floating)):
            if not (a == b or (np.isnan(a) and np.isnan(b))):
                return False
        elif a != b:
            return False
    return True


def _treated_periods_problem(data: Mapping[str, Any]) -> Optional[str]:
    """Why ``treated_periods`` does not fit the other fields of a lock, or None."""
    units, cohorts = data.get("treated_units"), data.get("cohort_periods")
    given = data.get("treated_periods")
    cohorts = cohorts if isinstance(cohorts, list) else []
    needed = units is not None and len(cohorts) > 1
    if given is None:
        if needed:
            return (
                "treated_units with several cohort_periods needs treated_periods, the "
                "adoption period of each unit"
            )
        return None
    if not needed:
        return "treated_periods applies only to treated_units with several cohort_periods"
    if not isinstance(given, list) or not isinstance(units, list) or len(given) != len(units):
        return "treated_periods must hold one adoption period for each entry of treated_units"
    if any(period not in cohorts for period in given) or any(c not in given for c in cohorts):
        return "treated_periods and cohort_periods do not name the same periods"
    return None


def _recent_gap_problem(data: Mapping[str, Any]) -> Optional[str]:
    """Why ``recent_gap`` is not a record this library writes, or None."""
    given = data.get("recent_gap")
    if given is None:
        return None
    if data.get("treated_units") is None:
        return "recent_gap applies only to declared treated_units"
    if not isinstance(given, Mapping) or set(given) != {"recent", "earlier"}:
        return "recent_gap must hold exactly recent and earlier"
    if not all(isinstance(value, float) and math.isfinite(value) for value in given.values()):
        return "recent_gap: recent and earlier must be finite decimal numbers"
    if not math.isfinite(given["earlier"] - given["recent"]):
        return "recent_gap: the difference of recent and earlier must be a finite decimal number"
    return None


@dataclass(frozen=True)
class DesignLock(Diagnostic):
    """
    A recorded design: one estimator, its configuration and its diagnosis.

    Made by :meth:`DesignDiagnosisResults.lock`. It records the chosen
    estimator and its configuration, the declared design, a fingerprint of
    the panel, every estimator that was compared, and the chosen estimator's
    size, power, bias, RMSE, coverage and minimum detectable effect. All
    values are plain JSON data, so ``DesignLock.from_json(lock.to_json())``
    equals ``lock``.

    The lock does not record when it was made. Whether a design was fixed
    before the outcomes were seen depends on when the lock file was saved or
    registered, which the library cannot check.

    Attributes
    ----------
    schema_version : str
        ``DESIGN_LOCK_SCHEMA_VERSION`` at the time the lock was made.
    diff_diff_version : str
        Library version that made the lock.
    label : str
        The chosen estimator's label in the comparison.
    estimator_name : str
        Its class name.
    params : dict
        Its constructor parameters.
    estimator_kwargs : dict
        Extra ``fit()`` keywords that were applied.
    outcome, unit, time : str
        Column names of the diagnosed panel.
    first_treat : str or None
        Real first-treatment column used to truncate the diagnosed panel.
    alpha : float
        Significance level.
    target_power : float or None
        Target power of the minimum-detectable-effect search.
    effect_sizes : list of float
        Injected effects, 0 first.
    n_treated : int
        Placebo-treated units per replicate (with declared treated units,
        their number).
    treatment_fraction : float or None
        Declared share of treated units, when given.
    cohort_periods : list
        Declared adoption periods.
    resample_units : bool
        Whether units were resampled in each replicate.
    seed : int
        Seed of the comparison. The rerun uses a seed derived from it.
    n_units, n_periods, n_obs : int
        Shape of the diagnosed panel.
    time_periods : list
        Its period values.
    data_sha256 : str
        Its fingerprint.
    data_columns : list of str
        Columns the fingerprint covers.
    comparison_results : list of dict
        One record per estimator and effect from the comparison, for every
        estimator that was compared.
    rerun_results : list of dict
        The chosen estimator's records from the rerun (the chosen estimator
        alone, new placebo draws, same panel; with declared treated units the
        placebo dates repeat and only the random-units check is redrawn).
        Empty when one estimator was diagnosed: nothing was chosen, so there
        was no rerun.
    size_controlled : bool
        Whether the chosen estimator passed the size check in the run the
        lock reports (the rerun when there was one). The comparison's
        verdict is in ``comparison_results``.
    mde : float or None
        Its minimum detectable effect; ``None`` when not reported.
    sha256 : str
        SHA-256 of the canonical JSON of every other field. It detects
        accidental edits; it is not a signature.
    treated_units : list or None
        Declared treated units only (``None`` otherwise, like the
        fields below, and then left out of the JSON). Each unit as
        ``[type tag, text]``, the encoding of the fingerprint (a
        timezone-aware timestamp in UTC).
    treated_periods : list or None
        The adoption period of each entry of ``treated_units``, when several
        adoption periods were declared; ``None``, and left out of the JSON,
        otherwise.
    n_pre : int or None
        Periods before the (first) adoption in each placebo fit. With the
        periods from that adoption on, the window :meth:`fit` keeps.
    period_sha256 : list of str or None
        One fingerprint per entry of ``time_periods`` (the rows of that
        period), so that :meth:`reconcile` can check an analysis that holds
        only some of the diagnosed periods.
    size_checks : dict or None
        The two size checks behind ``size_controlled`` in the run the lock
        reports: ``{"placebo_dates": {...}, "random_units": {...}}``, as in
        :meth:`DesignDiagnosisResults.to_dict`.
    recent_gap : dict or None
        The declared units' average minus the other units', in the last
        ``n_pre`` periods of the diagnosed panel and before, as in
        :class:`DesignDiagnosisResults`. ``None``, and left out of the JSON,
        in a lock made before schema 1.3. :meth:`reconcile` does not compare
        it: it describes the plan, not the realized design.
    estimand : str or None
        The effect the study is to estimate, as stated in
        :meth:`DesignDiagnosisResults.lock`. ``None``, and left out of the
        JSON, when none was stated. Nothing checks it, :meth:`reconcile`
        included.
    """

    schema_version: str
    diff_diff_version: str
    label: str
    estimator_name: str
    params: Dict[str, Any]
    estimator_kwargs: Dict[str, Any]
    outcome: str
    unit: str
    time: str
    first_treat: Optional[str]
    alpha: float
    target_power: Optional[float]
    effect_sizes: List[float]
    n_treated: int
    treatment_fraction: Optional[float]
    cohort_periods: List[Any]
    resample_units: bool
    seed: int
    n_units: int
    n_periods: int
    n_obs: int
    time_periods: List[Any]
    data_sha256: str
    data_columns: List[str]
    comparison_results: List[Dict[str, Any]]
    rerun_results: List[Dict[str, Any]]
    size_controlled: bool
    mde: Optional[float]
    sha256: str
    # Declared treated units only (None otherwise; see _DECLARED_LOCK_FIELDS).
    treated_units: Optional[List[List[str]]] = None
    n_pre: Optional[int] = None
    period_sha256: Optional[List[str]] = None
    size_checks: Optional[Dict[str, Dict[str, Any]]] = None
    # Declared treated units with several adoption periods only.
    treated_periods: Optional[List[Any]] = None
    # Declared treated units only; None in a lock made before schema 1.3.
    recent_gap: Optional[Dict[str, Any]] = None
    # As stated by the user; None when not stated.
    estimand: Optional[str] = None

    def __repr__(self) -> str:
        """Concise string representation."""
        return (
            f"DesignLock(label={self.label!r}, estimator_name={self.estimator_name!r}, "
            f"rerun={bool(self.rerun_results)}, sha256={self.sha256[:12]!r}...)"
        )

    def __hash__(self) -> int:
        # The generated hash would fail on the dict and list fields.
        return hash(self.sha256)

    def _payload(self) -> Dict[str, Any]:
        # The declared-units fields are left out when unset, so that a lock of
        # random assignment keeps the schema-1.0 keys, and a 1.0 file keeps its
        # digest (a new lock's digest differs through schema_version only).
        return {
            f.name: getattr(self, f.name)
            for f in dataclasses.fields(self)
            if f.name != "sha256"
            and not (
                f.name in _DECLARED_LOCK_FIELDS + _OPTIONAL_LOCK_FIELDS
                and getattr(self, f.name) is None
            )
        }

    @property
    def _n_waves(self) -> int:
        """Adoption periods of declared treated units (1 for any other lock)."""
        return 1 if self.treated_periods is None else len(set(self.treated_periods))

    @property
    def _declared(self) -> bool:
        """Whether the lock records declared treated units."""
        return self.treated_units is not None

    def _verify(self) -> None:
        """Raise if the fields no longer match ``sha256``."""
        try:
            digest = _lock_digest(self._payload())
        except (TypeError, ValueError) as exc:
            raise ValueError(f"The design lock holds a value that is not JSON data: {exc}.")
        if digest != self.sha256:
            raise ValueError(
                "The design lock does not match its sha256: it was edited after it "
                "was made. Reload it from the original file."
            )

    def to_dict(self) -> Dict[str, Any]:
        """
        Convert the lock to a dictionary of plain JSON data.

        Returns
        -------
        Dict[str, Any]
            Every field, as a deep copy. The fields of declared treated units
            (``treated_units``, ``n_pre``, ``period_sha256``,
            ``size_checks``, ``treated_periods``, ``recent_gap``) and
            ``estimand`` are left out when unset.
        """
        result = copy.deepcopy(self._payload())
        result["sha256"] = self.sha256
        return result

    def to_json(self, *, indent: int = 2) -> str:
        """Return ``to_dict()`` serialized as JSON."""
        return json.dumps(self.to_dict(), indent=indent, allow_nan=False)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "DesignLock":
        """
        Rebuild a lock from ``to_dict()`` output.

        Raises
        ------
        ValueError
            If a key is unknown or missing, the schema version has a
            different major number, or the content does not match ``sha256``.
        """
        if not isinstance(data, Mapping):
            raise TypeError("A design lock is read from a dictionary.")
        names = [f.name for f in dataclasses.fields(cls)]
        unknown = sorted(str(key) for key in set(data) - set(names))
        missing = sorted(
            set(names) - set(data) - set(_DECLARED_LOCK_FIELDS + _OPTIONAL_LOCK_FIELDS)
        )
        if unknown or missing:
            raise ValueError(
                f"Not a design lock: unknown key(s) {unknown}, missing key(s) {missing}."
            )
        given = [name for name in _DECLARED_LOCK_FIELDS if data.get(name) is not None]
        if given and len(given) != len(_DECLARED_LOCK_FIELDS):
            raise ValueError(
                f"Not a design lock: the declared-units fields of a design lock come "
                f"together ({', '.join(_DECLARED_LOCK_FIELDS)}); found only "
                f"{', '.join(given)}."
            )
        problem = _treated_periods_problem(data) or _recent_gap_problem(data)
        if problem is not None:
            raise ValueError(f"Not a design lock: {problem}.")
        estimand = data.get("estimand")
        if estimand is not None and not (isinstance(estimand, str) and estimand.strip()):
            raise ValueError("Not a design lock: estimand must be text that is not blank.")
        version = str(data["schema_version"])
        if version.split(".")[0] != DESIGN_LOCK_SCHEMA_VERSION.split(".")[0]:
            raise ValueError(
                f"Design lock schema version {version!r} is not supported by this "
                f"library version (which reads {DESIGN_LOCK_SCHEMA_VERSION!r})."
            )
        lock = cls(**copy.deepcopy(dict(data)))
        lock._verify()
        return lock

    @classmethod
    def from_json(cls, text: str) -> "DesignLock":
        """Rebuild a lock from ``to_json()`` output."""
        return cls.from_dict(json.loads(text))

    def to_dataframe(self) -> pd.DataFrame:
        """
        The chosen estimator's reported rows, one per effect size.

        Returns
        -------
        pd.DataFrame
            ``rerun_results`` when a rerun was made, otherwise the chosen
            estimator's rows of ``comparison_results``.
        """
        if self.rerun_results:
            return pd.DataFrame(copy.deepcopy(self.rerun_results))
        return pd.DataFrame(copy.deepcopy(self._compared_rows()))

    def _compared_rows(self) -> List[Dict[str, Any]]:
        """The chosen estimator's rows of the comparison."""
        return [row for row in self.comparison_results if row.get("label") == self.label]

    def _n_post(self) -> int:
        """Periods of the diagnosed panel from the (first) adoption period on."""
        cohort = min(self.cohort_periods)
        return sum(1 for period in self.time_periods if period >= cohort)

    def _period_step(self) -> Optional[int]:
        """Distance between consecutive diagnosed periods of a rollout, else None."""
        if self._n_waves == 1:
            return None
        return int(self.time_periods[1] - self.time_periods[0])

    def _dates_repeated(self) -> bool:
        """Whether the rerun's no-effect placebo-date row equals the comparison's."""
        compared = self._compared_rows()
        if not compared or not self.rerun_results:
            return False
        return all(
            compared[0].get(name) == self.rerun_results[0].get(name) for name in _CELL_FIELDS
        )

    def _no_effect_range_line(self) -> List[str]:
        """The reported no-effect rate with its 95% range (random assignment).

        No limit is printed: a lock stores its verdict, not the limit behind
        it, and one recomputed under today's rule could contradict the
        verdict of a lock made by an earlier version.
        """
        if self._declared:
            return []
        rows = self.to_dataframe().to_dict("records")
        if not rows:
            return []
        rate = _stored_rate(rows[0].get("rejection_rate"))
        scored = int(rows[0].get("n_simulations") or 0)
        if _rate_range(rate, scored) is None:
            return [f"{'No-effect rate:':<32} -"]
        return [f"{'No-effect rate:':<32} {_fmt_rate(rate)} (95% range {_fmt_range(rate, scored)})"]

    def _size_check_summary(self) -> List[str]:
        """The two checks of a lock of declared treated units, one line each."""
        if not self.size_checks:
            return []
        lines = []
        for key, name, ceiling in (
            ("placebo_dates", "Placebo-date check:", _MAX_DATES_BOUND),
            ("random_units", "Random-units check:", _UNITS_BOUND_FACTOR * self.alpha),
        ):
            check = self.size_checks.get(key) or {}
            rate = check.get("rejection_rate")
            bound = check.get("bound")
            lines.append(
                f"{name:<32} rate {_fmt_cell(rate, rate=True)}, bound "
                f"{_fmt_bound(float('nan') if bound is None else bound, ceiling)}, "
                f"passed {'yes' if check.get('passed') else 'NO'}"
            )
            if key == "random_units":
                # Independent draws: the stored rate and scored count give a
                # range. The placebo dates are dependent and get none.
                lines.append(
                    f"{'Random-units 95% range:':<32} "
                    f"{_fmt_range(_stored_rate(rate), int(check.get('n_scored') or 0))}"
                )
        lines.extend(textwrap.wrap(_BOUND_FOOTNOTE, 78, break_on_hyphens=False))
        return lines

    def summary(self) -> str:
        """
        Generate a formatted summary of the lock.

        Returns
        -------
        str
            Formatted summary.
        """
        width = 78
        timing = "common" if len(self.cohort_periods) == 1 else "staggered"
        if not self.rerun_results:
            source = "comparison run (one estimator, nothing was chosen)"
        elif not self._declared:
            source = "rerun of the chosen estimator (new placebo draws, same panel)"
        elif self._dates_repeated():
            source = "rerun (random-units check redrawn; the placebo dates repeat the comparison)"
        else:
            source = "rerun (random-units check redrawn; the placebo-date results differ)"
        size_text = "yes" if self.size_controlled else "NO"
        compared_rows = self._compared_rows()
        if self.rerun_results and compared_rows:
            compared_ok = bool(compared_rows[0].get("size_controlled"))
            if compared_ok != self.size_controlled:
                size_text += f" (rerun); comparison: {'yes' if compared_ok else 'NO'}"
        compared = list(dict.fromkeys(str(row.get("label")) for row in self.comparison_results))
        mde_text = f"{self.mde:.4g}" if self.mde is not None else "-"
        lines = [
            "=" * width,
            "Design Lock".center(width),
            "=" * width,
            "",
            f"{'Chosen:':<32} {self.label} ({self.estimator_name})",
            f"{'Compared:':<32} {', '.join(compared)}",
            *(
                textwrap.wrap(
                    f"{'Estimand (stated, not checked):':<32} {self.estimand}",
                    width,
                    subsequent_indent=" " * 33,
                    drop_whitespace=True,
                )
                if self.estimand is not None
                else []
            ),
            f"{'Units x periods:':<32} {self.n_units} x {self.n_periods}",
            *(
                [
                    f"{'Declared treated units:':<32} {self.n_treated}",
                    f"{'Periods per fit (pre + post):':<32} {self.n_pre} + {self._n_post()}",
                ]
                if self._declared
                else [f"{'Placebo-treated units:':<32} {self.n_treated}"]
            ),
            *(
                [f"{'Adoption periods (' + timing + '):':<32} {list(self.cohort_periods)}"]
                if self.treated_periods is None
                else _schedule_lines(self.cohort_periods, self.treated_periods, width)
            ),
            f"{'Significance level (alpha):':<32} {self.alpha:.3f}",
            f"{'Reported numbers from:':<32} {source}",
            f"{'Size OK:':<32} {size_text}",
            *self._no_effect_range_line(),
            f"{'MDE:':<32} {mde_text}",
            *self._size_check_summary(),
            *(
                _recent_gap_lines(self.recent_gap, self.time_periods, self.n_pre)
                if self._declared
                else []
            ),
            "",
            "-" * width,
            f"{'Effect':>10}{'Rejects':>10}{'Bias':>12}{'RMSE':>12}{'Coverage':>10}"
            f"{'Scored':>8}{'Lost':>7}",
            "-" * width,
        ]
        for row in self.to_dataframe().to_dict("records"):
            lines.append(
                f"{row['true_effect']:>10.4g}{_fmt_cell(row['rejection_rate'], rate=True):>10}"
                f"{_fmt_cell(row['bias']):>12}{_fmt_cell(row['rmse']):>12}"
                f"{_fmt_cell(row['coverage'], rate=True):>10}"
                f"{row['n_simulations']:>8}{row['n_simulation_failures']:>7}"
            )
        lines.extend(
            [
                "",
                *(_DATES_SCOPE_LINES if self._declared else _SCOPE_LINES),
                "",
                f"diff-diff {self.diff_diff_version}, lock schema {self.schema_version}",
                f"sha256 {self.sha256}",
                "=" * width,
            ]
        )
        # The text comes from a file that another person can have written.
        return "\n".join(_ledger_report.printable(line) for line in lines)

    def print_summary(self) -> None:
        """Print the summary to stdout."""
        print(self.summary())

    def to_estimator(self) -> Any:
        """
        Build the locked estimator.

        Returns
        -------
        estimator
            A fresh, unfitted instance of ``estimator_name`` configured with
            ``params``. Fitting it, with ``estimator_kwargs``, is the locked
            analysis.
        """
        self._verify()
        if self.estimator_name not in _SUPPORTED_ESTIMATORS:
            raise ValueError(
                f"The lock names {self.estimator_name!r}, which is not one of "
                f"{', '.join(_SUPPORTED_ESTIMATORS)}."
            )
        import diff_diff

        return getattr(diff_diff, self.estimator_name)(**copy.deepcopy(self.params))

    def fit(
        self,
        data: pd.DataFrame,
        *,
        first_treat: Optional[str] = None,
        treatment: Optional[str] = None,
        post: Optional[str] = None,
    ) -> "DesignReconciliationResults":
        """
        Fit the locked analysis and reconcile it against this lock.

        Builds the locked estimator (:meth:`to_estimator`), fits it on
        ``data`` with the locked outcome, unit and time columns and the
        locked ``estimator_kwargs``, and runs the checks of
        :meth:`reconcile` on that same frame.

        Parameters
        ----------
        data : pd.DataFrame
            The analysis data.
        first_treat : str, optional
            Column with each unit's real first treatment period (0 or inf
            for never-treated). Required for the estimators that take one,
            refused for the others. The time and ``first_treat`` labels go
            through the input contract's label clauses before the fit
            (IC-10 to IC-13, IC-15, IC-19): fractional, missing or
            out-of-range labels, an infinite period, and a negative or
            ``-inf`` cohort code raise, under this method's name (``+inf``
            marks never-treated units).
        treatment : str, optional
            0/1 group column. Required, with ``post``, for
            ``DifferenceInDifferences`` and ``TwoWayFixedEffects``; refused
            for the others.
        post : str, optional
            0/1 post-period column that goes with ``treatment``.

        Returns
        -------
        DesignReconciliationResults
            The checks, with the fitted results in ``results`` and
            ``declared=False``.

        Notes
        -----
        The estimator class, its parameters, the outcome, unit and time
        columns and the ``fit()`` keywords are the locked ones by
        construction, and the data checks run on the frame that was fitted.
        The realized design can still deviate (unit count, number of treated
        units, number of cohorts, post-window lengths, the fingerprint of the
        diagnosed periods). Nothing here says when the lock was made.

        The column arguments name columns of the analysis data and are not
        taken from the lock: the lock's own ``first_treat`` is the column
        that truncated the diagnosed panel.

        For a lock of declared treated units the locked analysis is the
        diagnosed one: ``fit`` keeps the window of each placebo fit, the
        ``n_pre`` periods before the real adoption and the ``n_post``
        periods from it (by position among the sorted periods of ``data``; an
        ordered categorical period column keeps its own order),
        and warns when it leaves periods out. It raises ``ValueError`` when
        ``data`` has no treated unit or another number of adoption periods
        than the lock, a missing unit or period label, a ``treatment``
        column that holds a value other than 0 and 1 or varies within a
        unit, or when ``post`` holds a value other than 0 and 1, is never 1,
        or is not 0 before its first 1 and 1 from then on. For a lock with
        several adoption periods the window starts ``n_pre`` periods before
        the first wave, and ``fit`` also raises when a wave adopts in a
        period that ``data`` does not have or after the window ends, or when
        the kept periods are not evenly spaced. With fewer periods than the
        window, it keeps what exists, and the reconciliation reports the
        shorter window.

        An exception raised by the estimator's ``fit()`` propagates, and no
        reconciliation is returned.
        """
        from diff_diff.fit_ledger import _user_fit

        # Records into an open FitLedger as one entry for the locked
        # estimator (no-op otherwise); see diff_diff/fit_ledger.py.
        with _user_fit(
            "DesignLock.fit",
            buffer=True,
            class_name=self.estimator_name,
            params=self.params,
            arguments={
                "data": data,
                "first_treat": first_treat,
                "treatment": treatment,
                "post": post,
            },
            only_estimator=True,
            lock_sha256=self.sha256,
        ) as record:
            record.estimator = estimator = self.to_estimator()
            if not isinstance(data, pd.DataFrame):
                raise TypeError("data must be a pandas DataFrame.")
            # Rows of a run-end-encoded outcome cannot be taken (IC-01 covers it).
            data = _selectable_columns(data, self.outcome)
            columns: Dict[str, str]
            if self.estimator_name in _COMMON_TIMING_ESTIMATORS:
                if treatment is None or post is None or first_treat is not None:
                    raise ValueError(
                        f"{self.estimator_name} is fitted with a 0/1 group column and a "
                        f"0/1 post-period column: pass treatment= and post=, not "
                        f"first_treat=."
                    )
                columns = {"treatment": treatment, "post": post}
            else:
                if first_treat is None or treatment is not None or post is not None:
                    raise ValueError(
                        f"{self.estimator_name} is fitted with a first-treatment-period "
                        f"column: pass first_treat=, not treatment= or post=."
                    )
                columns = {"first_treat": first_treat}
                # The labels the estimator would refuse are refused here, under
                # the lock's name, and the fit and the reconciliation read the
                # converted frame (IC-14 is left to the estimator's own fit).
                data = _input_boundary.check_inputs(
                    data,
                    owner="DesignLock.fit",
                    labels=(self.time, first_treat),
                    label_exempt=("IC-14",),
                )
            aliased = _aliased_column(
                data,
                (self.outcome, self.unit, self.time, first_treat, treatment, post)
                + tuple(self.data_columns),
            )
            if aliased is not None:
                raise ValueError(f"DesignLock.fit: {aliased}.")
            # A numeric calendar is read as the diagnosis read it (the
            # treatment/post estimators apply no label clauses), so that
            # windowing and the reconciliation can take its rows.
            data = _numeric_calendar(data, (self.time,), "DesignLock.fit")
            keywords = _fit_kwargs(
                estimator,
                self.outcome,
                self.unit,
                self.time,
                copy.deepcopy(self.estimator_kwargs),
                **columns,
            )
            if self._declared:
                data = self._locked_window(data, first_treat, treatment, post)
            results = estimator.fit(data, **keywords)
            reconciliation = self._reconcile(
                estimator,
                outcome=self.outcome,
                unit=self.unit,
                time=self.time,
                first_treat=first_treat,
                treatment=treatment,
                post=post,
                estimator_kwargs=self.estimator_kwargs,
                data=data,
                results=results,
                declared=False,
            )
            record.link(reconciliation)
            return reconciliation

    def _locked_window(
        self,
        data: pd.DataFrame,
        first_treat: Optional[str],
        treatment: Optional[str],
        post: Optional[str],
    ) -> pd.DataFrame:
        """The rows of the locked window: ``n_pre`` periods before the adoption, ``n_post`` from it.

        Periods are taken by position among the sorted periods of ``data``.
        With several adoption periods the window is set by the first one.
        """
        assert self.n_pre is not None
        time = self.time
        for column in (self.unit, time, first_treat, treatment, post):
            if column is not None:
                problem = _column_problem(data, column)
                if problem is not None:
                    raise ValueError(f"Cannot find the locked window: {problem}.")
        incomplete = [column for column in (self.unit, time) if data[column].isna().any()]
        if incomplete:
            # A row with no period label cannot be placed in the window; dropping
            # it would move the window onto other periods without a word.
            raise ValueError(
                f"Cannot find the locked window: missing values in column(s) {incomplete}."
            )
        # The labels as the diagnosis used them (half-precision units widened,
        # unsigned periods held as int64) and columns in native byte order, so
        # rows can be taken; the estimator is fitted on these too.
        data = _with_exact_keys(data, self.unit, time)
        if first_treat is not None:
            periods = np.sort(pd.unique(data[time]))
            problem, values, _ids = _realized_first_treat(data, self.unit, self.time, first_treat)
            if problem is not None:
                raise ValueError(f"Cannot read '{first_treat}': {problem}.")
            cohorts = sorted(set(values))
            if not cohorts:
                raise ValueError(f"data has no treated unit ('{first_treat}').")
            if self._n_waves == 1 and len(cohorts) > 1:
                raise ValueError(
                    f"The lock was diagnosed for one adoption period; data has "
                    f"{len(cohorts)} ({cohorts})."
                )
            if len(cohorts) != self._n_waves:
                raise ValueError(
                    f"The lock was diagnosed for {self._n_waves} adoption periods; data "
                    f"has {len(cohorts)} ({cohorts})."
                )
            adoption = int(np.sum(periods < cohorts[0]))
            if self._n_waves > 1:
                self._check_rollout_window(periods, cohorts, adoption, first_treat)
        else:
            assert treatment is not None and post is not None
            # The estimator multiplies the raw codes (TwoWayFixedEffects forms
            # treatment x post), so a code other than 0/1 changes the estimate.
            if not data[treatment].isin([0, 1]).all():
                raise ValueError(f"'{treatment}' must hold only 0 and 1.")
            if (data.groupby(self.unit, observed=True)[treatment].nunique(dropna=False) > 1).any():
                raise ValueError(f"'{treatment}' varies within a unit.")
            if not (data.groupby(self.unit, observed=True)[treatment].first() == 1).any():
                raise ValueError(f"data has no treated unit ('{treatment}' == 1).")
            if not data[post].isin([0, 1]).all():
                raise ValueError(f"'{post}' must hold only 0 and 1.")
            if (data.groupby(time, observed=True)[post].nunique(dropna=False) > 1).any():
                raise ValueError(f"'{post}' varies within a period.")
            periods, flags = _post_by_period(data, time, post)
            if not flags.any():
                raise ValueError(f"No period of data has {post} == 1.")
            adoption = int(np.argmax(flags))
            if not flags[adoption:].all():
                raise ValueError(
                    f"'{post}' must be 0 before its first 1 and 1 from then on: the lock "
                    f"was diagnosed on one contiguous post window."
                )
        n_post = self._n_post()
        start = max(0, adoption - self.n_pre)
        stop = min(len(periods), adoption + n_post)
        kept = periods[start:stop]
        earlier, later = start, len(periods) - stop
        if earlier or later:
            shown = f"{kept[0]}..{kept[-1]}" if len(kept) else "none"
            warnings.warn(
                f"The lock was diagnosed on a window of {self.n_pre} + {n_post} periods, "
                f"so fit() used periods {shown}; {earlier} earlier and {later} later "
                f"period(s) of data were left out. To analyse another window, fit the "
                f"estimator yourself; reconcile() will report the deviation.",
                UserWarning,
                stacklevel=3,
            )
        return data.loc[data[time].isin(kept)]

    def _check_rollout_window(
        self, periods: np.ndarray, cohorts: Sequence[float], adoption: int, first_treat: str
    ) -> None:
        """Raise when the locked window cannot hold the real rollout.

        Each case would otherwise leave a wave out of the fit, or mix waves
        in its event study, without an error.
        """
        assert self.n_pre is not None
        unobserved = [f"{cohort:g}" for cohort in cohorts if not np.any(periods == cohort)]
        if unobserved:
            raise ValueError(
                f"'{first_treat}' holds adoption period(s) {_shown(unobserved)} that are "
                f"not periods of data."
            )
        n_post = self._n_post()
        kept = periods[max(0, adoption - self.n_pre) : adoption + n_post]
        outside = [f"{cohort:g}" for cohort in cohorts if cohort > kept[-1]]
        if outside:
            raise ValueError(
                f"The lock was diagnosed on a window of {self.n_pre} + {n_post} periods "
                f"around the first adoption period, and the units adopting at "
                f"{_shown(outside)} start after it ends ({kept[-1]!s}): the gap between "
                f"the waves is longer than the one diagnosed."
            )
        uneven = _uneven_periods_problem(kept)
        if uneven is not None:
            raise ValueError(
                f"A lock with several adoption periods needs evenly spaced periods: "
                f"{uneven}. Number the periods 1, 2, 3, ... and give '{first_treat}' in "
                f"those numbers."
            )

    def reconcile(
        self,
        estimator: Any,
        *,
        outcome: str,
        unit: str,
        time: str,
        first_treat: Optional[str] = None,
        treatment: Optional[str] = None,
        post: Optional[str] = None,
        estimator_kwargs: Optional[Dict[str, Any]] = None,
        data: Optional[pd.DataFrame] = None,
        results: Optional[Any] = None,
    ) -> "DesignReconciliationResults":
        """
        Check the analysis that was run against this lock.

        Parameters
        ----------
        estimator : estimator
            The estimator used for the analysis.
        outcome, unit, time : str
            Outcome, unit and calendar-period column names of the analysis.
        first_treat : str, optional
            Column with each unit's real first treatment period (0 or inf
            for never-treated), for the estimators that take one. The time
            and ``first_treat`` labels of ``data`` are read through the
            input contract's label clauses (IC-10 to IC-13, IC-15, IC-19):
            fractional, missing or out-of-range labels, an infinite period,
            and a negative or ``-inf`` cohort code make the timing checks
            deviate, with the reason (``+inf`` marks never-treated units).
        treatment : str, optional
            0/1 group column, for ``DifferenceInDifferences`` and
            ``TwoWayFixedEffects``. Pass ``first_treat`` or ``treatment``,
            not both.
        post : str, optional
            0/1 post-period column that goes with ``treatment``.
        estimator_kwargs : dict, optional
            Extra ``fit()`` keywords the analysis used. Passing one at its
            default is the same as leaving it out.
        data : pd.DataFrame, optional
            The analysis data. When given, the data and the realized design
            are checked too.
        results : results object, optional
            The fitted results. It must be ``estimator.results_``.

        Returns
        -------
        DesignReconciliationResults
            One check per item and an overall ``status``: ``"match"`` when
            every check that was run matches, otherwise ``"deviates"``.

        Notes
        -----
        This compares what the analyst declares with the lock. Fitted results
        do not record the constructor parameters or column names that
        produced them, so a parameter changed with ``set_params()`` after
        fitting cannot be detected. :meth:`fit` runs the locked analysis
        itself and does not rely on a declaration. ``"match"`` covers the
        listed checks that were run, and says nothing about when the design
        was fixed.

        The data fingerprint covers every column the diagnosed panel had, on
        the locked periods. A column whose values changed there deviates;
        that includes an adoption column that was all never-treated when the
        design was diagnosed and holds the real dates now.

        Adoption dates are not compared: placebo dates lie inside the
        diagnosed panel and real ones after it. The number of cohorts, the
        number of treated units, the length of each cohort's post window and
        whether the panel is balanced are.

        For a lock of declared treated units, ``data`` is the frame the
        analysis was fitted on, and two items are added: ``treated_units``
        (the realized treated units as a set; not checked without a
        treatment column) and ``n_pre`` (periods of ``data`` before the
        realized adoption; not checked with ``treatment`` but no ``post``,
        and deviating with several adoption periods). When the lock itself
        has several adoption periods, ``treated_units`` compares the units
        wave by wave, in adoption order, and ``n_pre`` counts the periods
        before the first wave. That needs ``first_treat``: ``treatment`` and
        ``post`` cannot show who adopted when, so those items deviate and ask
        for it. A fit in ``results`` that left a wave out deviates in
        ``n_cohorts``; periods another distance apart than the diagnosed ones
        deviate in ``n_post_by_cohort``. ``data_sha256`` then
        compares the diagnosed periods that ``data`` holds, period by
        period: its locked and realized values are digests of those
        periods' fingerprints, not the lock's ``data_sha256``. Those periods
        must be consecutive periods of the diagnosed panel (a gap deviates);
        with none, the check is not run. A ``post`` column that returns to 0
        after its first 1 deviates. For every lock, a ``treatment`` or
        ``post`` column with a value other than 0 and 1 deviates (an
        estimator multiplies the raw codes).
        """
        return self._reconcile(
            estimator,
            outcome=outcome,
            unit=unit,
            time=time,
            first_treat=first_treat,
            treatment=treatment,
            post=post,
            estimator_kwargs=estimator_kwargs,
            data=data,
            results=results,
            declared=True,
        )

    def _reconcile(
        self,
        estimator: Any,
        *,
        outcome: str,
        unit: str,
        time: str,
        first_treat: Optional[str],
        treatment: Optional[str],
        post: Optional[str],
        estimator_kwargs: Optional[Dict[str, Any]],
        data: Optional[pd.DataFrame],
        results: Optional[Any],
        declared: bool,
    ) -> "DesignReconciliationResults":
        """The checks behind :meth:`reconcile` and :meth:`fit`."""
        self._verify()
        if not hasattr(estimator, "get_params"):
            raise TypeError("reconcile needs the estimator instance used for the analysis.")
        if first_treat is not None and treatment is not None:
            raise ValueError(
                "Pass first_treat (a first-treatment-period column) or treatment (a "
                "0/1 group column), not both."
            )
        if results is not None and getattr(estimator, "results_", None) is not results:
            raise ValueError(
                "results is not this estimator's results_: it was not produced by "
                "the estimator being reconciled."
            )
        if data is not None and not isinstance(data, pd.DataFrame):
            raise TypeError("data must be a pandas DataFrame.")

        # An argument that the lock fills in itself (the columns) has no default
        # here: unit=None is then another call, not an omission.
        name = self.estimator_name
        bound = {*_fit_kwargs_for(name, self.outcome, self.unit, self.time, {}), *_NOT_IN_LOCK}
        defaults = {key: v for key, v in _fit_defaults(name).items() if key not in bound}

        checks = [_compare("estimator_name", self.estimator_name, type(estimator).__name__)]
        checks.extend(_compare_mapping("params", self.params, estimator.get_params()))
        checks.extend(
            _compare_mapping(
                "estimator_kwargs",
                self.estimator_kwargs,
                dict(estimator_kwargs or {}),
                defaults,
            )
        )
        checks.append(_compare("outcome", self.outcome, outcome))
        checks.append(_compare("unit", self.unit, unit))
        checks.append(_compare("time", self.time, time))
        if results is None:
            checks.append(_check_row("alpha", self.alpha, None, _NOT_CHECKED))
        else:
            checks.append(_compare("alpha", self.alpha, getattr(results, "alpha", _ABSENT)))
        explained: Set[str] = set()
        checks.extend(
            _design_checks(
                self, data, unit, time, first_treat, treatment, post, outcome, explained=explained
            )
        )
        if (
            self._n_waves > 1
            and results is not None
            and type(estimator).__name__ == self.estimator_name
        ):
            _check_fitted_waves(checks, self._n_waves, results, explained)

        deviates = any(check["status"] == _DEVIATES for check in checks)
        return DesignReconciliationResults(
            status=_DEVIATES if deviates else _MATCH,
            checks=checks,
            label=self.label,
            lock_sha256=self.sha256,
            results=results,
            declared=declared,
            _explained=frozenset(explained),
        )


def _check_fitted_waves(
    checks: List[Dict[str, Any]], n_waves: int, results: Any, explained: Set[str]
) -> None:
    """Make ``n_cohorts`` deviate when the fit left a wave of a rollout out.

    The data can hold every wave while the estimate does not: ``StackedDiD``
    trims an adoption period its event window does not fit around, and a wave
    can have no usable outcomes or no weight. A row that already deviates,
    because the data hold another number of waves, stays as it is. The item is
    added to ``explained``: its realized value is a text.
    """
    used = len(_waves_in_estimate(results))
    if used == n_waves:
        return
    for check in checks:
        if check["item"] == "n_cohorts" and check["status"] != _DEVIATES:
            check["realized"] = (
                f"{used} (the fit left out a wave)" if used < n_waves else f"{used} in the fit"
            )
            check["status"] = _DEVIATES
            explained.add("n_cohorts")


def _fmt_cell(value: Optional[float], rate: bool = False) -> str:
    if value is None:
        return "-"
    return _fmt_rate(value) if rate else _fmt_num(value)


# The checks on what the analyst chose: these, every parameter and every
# ``fit()`` keyword. All other checks are on the data and the realized design.
_CHOICE_ITEMS = frozenset({"estimator_name", "outcome", "unit", "time", "alpha"})
_COUNTED_ITEMS = frozenset(
    {"n_units", "is_balanced", "n_treated", "n_cohorts", "n_post_by_cohort", "n_pre"}
)


def _is_choice(item: str) -> bool:
    return item in _CHOICE_ITEMS or item.startswith(("params.", "estimator_kwargs."))


def _is_count(value: Any) -> bool:
    """An integer, a boolean, or a list of integers that is short enough to print."""
    if isinstance(value, list):
        return len(value) <= _ledger_report.MAX_COUNTS and all(type(v) is int for v in value)
    return type(value) in (int, bool)


def _check_row(item: str, locked: Any, realized: Any, status: str) -> Dict[str, Any]:
    return {"item": item, "locked": locked, "realized": realized, "status": status}


def _same(locked: Any, realized: Any) -> bool:
    """Equality of two JSON values; a boolean never equals a number."""
    if isinstance(locked, bool) != isinstance(realized, bool):
        return False
    if isinstance(locked, list) and isinstance(realized, list):
        return len(locked) == len(realized) and all(_same(a, b) for a, b in zip(locked, realized))
    if isinstance(locked, dict) and isinstance(realized, dict):
        return set(locked) == set(realized) and all(
            _same(locked[key], realized[key]) for key in locked
        )
    return bool(locked == realized)


def _compare(item: str, locked: Any, realized: Any) -> Dict[str, Any]:
    """One check. A realized value that is not JSON data cannot match a lock."""
    try:
        value = _json_value(realized, item)
    except ValueError:
        return _check_row(item, locked, repr(realized), _DEVIATES)
    return _check_row(item, locked, value, _MATCH if _same(locked, value) else _DEVIATES)


def _compare_mapping(
    group: str,
    locked: Mapping[str, Any],
    realized: Mapping[str, Any],
    defaults: Optional[Mapping[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """One check per name. A name that only one side has matches when its value
    is the one in ``defaults``: passing a default is the same call."""

    def is_default(name: str, value: Any) -> bool:
        if defaults is None or name not in defaults:
            return False
        try:
            return _same(_json_value(defaults[name], name), _json_value(value, name))
        except ValueError:
            return False

    names = list(locked) + [name for name in realized if name not in locked]
    rows = []
    for name in names:
        item = f"{group}.{name}"
        if name not in realized:
            status = _MATCH if is_default(name, locked[name]) else _DEVIATES
            rows.append(_check_row(item, locked[name], _ABSENT, status))
        elif name not in locked:
            status = _MATCH if is_default(name, realized[name]) else _DEVIATES
            rows.append(_check_row(item, _ABSENT, repr(realized[name]), status))
        else:
            rows.append(_compare(item, locked[name], realized[name]))
    return rows


# fit() arguments that a lock does not hold: the analysis data and its real
# treatment columns.
_NOT_IN_LOCK = frozenset({"data", "first_treat", "treatment", "post"})
_Named = Tuple[str, str]  # a setting, and a remark on it ("" for none)


def _recorded_same(locked: Any, recorded: Any) -> Optional[bool]:
    """Whether a recorded setting equals the lock's; None when that cannot be told.

    Both are records of ``FitLedger``. An array, and a container with many
    values, is recorded as a digest, which can only be compared with another
    digest of the same kind.
    """

    def digest(value: Any) -> Optional[str]:
        kinds = ("long", "array", "series", "$frame")
        if isinstance(value, dict) and len(value) == 1:
            (kind,) = value
            return kind if kind in kinds and isinstance(value[kind], dict) else None
        return None

    if _ledger_report._has_gap(recorded):
        return None
    kinds = digest(locked), digest(recorded)
    if kinds == ("long", "long"):
        # A tuple and a list of the same values are the same setting.
        return all(locked["long"].get(k) == recorded["long"].get(k) for k in ("length", "sha256"))
    if kinds[0] != kinds[1]:
        # Unknown for a digest against values or another kind of digest; a
        # digest never stands for None or a single value.
        plain = [value for value, kind in zip((locked, recorded), kinds) if kind is None]
        return None if all(isinstance(value, (list, dict)) for value in plain) else False
    return _same(locked, recorded)


def _fit_defaults(estimator_name: str) -> Dict[str, Any]:
    """The defaults in the signature of an estimator's ``fit()``; none for a name
    that is not an estimator of this version."""
    import diff_diff
    from diff_diff._deprecation import NOT_SUPPLIED

    fit = getattr(getattr(diff_diff, estimator_name, None), "fit", None)
    if fit is None:
        return {}
    return {
        name: parameter.default
        for name, parameter in inspect.signature(fit).parameters.items()
        if parameter.default is not inspect.Parameter.empty
        and parameter.default is not NOT_SUPPLIED
    }


def _call_differences(
    lock: DesignLock, params: Optional[Dict[str, Any]], arguments: Optional[Dict[str, Any]]
) -> Tuple[List[_Named], List[_Named]]:
    """The settings in which a recorded ``fit()`` of the locked class differs
    from the call the lock would make, and those that cannot be compared.

    ``params`` and ``arguments`` are the entry's records. The class is the
    locked one by name. Its data and treatment columns are not compared.
    """
    from diff_diff.fit_ledger import _value_record

    differs: List[_Named] = []
    unknown: List[_Named] = []

    def compare(name: str, locked: Any, recorded: Any) -> None:
        same = _recorded_same(_value_record(locked), recorded)
        if same is None:
            unknown.append((name, ""))
        elif not same:
            differs.append((name, "not passed" if recorded is None else ""))

    if params is None:
        unknown.append(("params", "not recorded"))
    else:
        for name in list(lock.params) + [name for name in params if name not in lock.params]:
            if name not in params:
                differs.append((name, "not recorded"))
            elif name not in lock.params:
                differs.append((name, "not in the lock"))
            else:
                # None is a value a constructor takes, not an omission.
                same = _recorded_same(_value_record(lock.params[name]), params[name])
                if same is None:
                    unknown.append((name, ""))
                elif not same:
                    differs.append((name, ""))
    if arguments is None:
        unknown.append(("arguments", "not recorded"))
        return differs, unknown

    defaults = _fit_defaults(lock.estimator_name)
    expected = {
        **defaults,
        **_fit_kwargs_for(
            lock.estimator_name, lock.outcome, lock.unit, lock.time, lock.estimator_kwargs
        ),
    }
    skipped = set(_NOT_IN_LOCK)
    if arguments.get("formula") is not None:
        # The formula names the columns; it is not read here.
        for name in ("formula", "outcome", "covariates"):
            skipped.add(name)
            if name != "covariates" or expected.get(name):
                unknown.append((name, ""))
    for name in list(expected) + [name for name in arguments if name not in expected]:
        if name in skipped:
            continue
        if name not in expected:
            if arguments[name] is not None:
                differs.append((name, "not in the lock"))
        elif name in arguments:
            compare(name, expected[name], arguments[name])
        elif expected[name] is not None and not (
            name in defaults and _same(expected[name], defaults[name])
        ):
            differs.append((name, "not passed"))
    return differs, unknown


def _design_checks(
    lock: DesignLock,
    data: Optional[pd.DataFrame],
    unit: str,
    time: str,
    first_treat: Optional[str],
    treatment: Optional[str],
    post: Optional[str],
    outcome: Optional[str] = None,
    explained: Optional[Set[str]] = None,
) -> List[Dict[str, Any]]:
    """The checks that need the analysis data.

    The items whose realized value is a text that says why they deviate are
    added to ``explained``.
    """
    cohorts = sorted(lock.cohort_periods)
    locked: Dict[str, Any] = {
        "data_sha256": lock.data_sha256,
        "n_units": lock.n_units,
        "is_balanced": True,
        "n_treated": lock.n_treated,
        "n_cohorts": len(cohorts),
        "n_post_by_cohort": [
            sum(1 for period in lock.time_periods if period >= cohort) for cohort in cohorts
        ],
    }
    realized: Dict[str, Any] = {}
    problems: Dict[str, str] = {}
    # Checks that were not run, with the reason (shown in ``realized``).
    unchecked: Dict[str, str] = {}
    timing: Tuple[str, ...] = ("n_treated", "n_cohorts", "n_post_by_cohort")
    if lock._declared:
        assert lock.treated_units is not None
        if lock.treated_periods is None:
            locked["treated_units"] = _sorted_codes(lock.treated_units)
        else:
            locked["treated_units"] = _codes_by_wave(lock.treated_periods, lock.treated_units)
        locked["n_pre"] = lock.n_pre
        timing += ("treated_units", "n_pre")

    label_problem: Optional[str] = None
    aliased = _aliased_column(
        data,
        (lock.outcome, lock.unit, lock.time, outcome, unit, time, first_treat, treatment, post)
        + tuple(lock.data_columns),
    )
    if aliased is not None:
        # The analysis and the check would read different columns: the data
        # and every timing item deviate, with the reason.
        for item in ("data_sha256", "n_units", "is_balanced") + timing:
            problems[item] = f"DesignLock.reconcile: {aliased}"
        data = None
    if data is not None:
        # The columns the timing and overlap checks read (the analysis roles
        # and the lock's calendar); the fingerprint decodes the columns it
        # selects, the locked outcome and unit among them, once it knows it
        # will read them.
        data = _selectable_columns(
            data,
            lock.outcome,
            strict=False,
            decode=(lock.time, unit, time, first_treat, treatment, post),
        )
        if first_treat is not None:
            # The time and cohort labels as the estimator reads them (the
            # input contract's label clauses, IC-14 left to its fit). Labels
            # it would refuse make the timing items deviate; the frame it
            # returns is read from here on (an object column of whole numbers
            # becomes int64; a float32 calendar is widened to float64).
            try:
                data = _input_boundary.check_inputs(
                    data,
                    owner="DesignLock.reconcile",
                    labels=(time, first_treat),
                    label_exempt=("IC-14",),
                )
            except (TypeError, ValueError) as exc:
                label_problem = str(exc)
        # The analysis calendar and the lock's own (the fingerprint reads the
        # latter), read as the diagnosis read them, so that the remaining
        # checks can take their rows; already converted columns are unchanged.
        data = _numeric_calendar(data, (time, lock.time), "DesignLock.reconcile")
        # The fingerprint is taken with the lock's own column names: it asks
        # whether the diagnosed panel is still in the data.
        try:
            if lock._declared:
                _declared_fingerprint(lock, data, locked, realized, problems, unchecked)
            else:
                selected = _select_columns(data, lock.data_columns)
                by_name = {str(column): column for column in selected.columns}
                lock_unit, lock_time = by_name[str(lock.unit)], by_name[str(lock.time)]
                selected = _with_exact_keys(
                    _selectable_columns(selected, lock.outcome), lock_unit, lock_time
                )
                rows = selected.loc[selected[lock_time].isin(lock.time_periods)]
                rows = _as_fitted_outcome(rows, lock.outcome)
                realized["data_sha256"], _ = _data_fingerprint(rows, lock_unit, lock_time)
        except (KeyError, ValueError, TypeError, NotImplementedError) as exc:
            # NotImplementedError: storage pandas or Arrow cannot take rows of.
            problems["data_sha256"] = f"unavailable: {exc}"

        requested = timing if (first_treat is not None or treatment is not None) else ()
        if label_problem is not None:
            for item in requested:
                problems[item] = label_problem
            requested = ()
        try:
            _realized_design(
                _with_exact_keys(data, unit, time),
                unit,
                time,
                first_treat if label_problem is None else None,
                treatment,
                post,
                requested,
                realized,
                problems,
                n_waves=lock._n_waves,
                period_step=lock._period_step(),
            )
        except (KeyError, TypeError, ValueError, NotImplementedError) as exc:
            # reconcile() does not raise because of what the analysis frame
            # looks like: a check that could not be read is a deviation.
            for item in ("n_units", "is_balanced") + requested:
                if item not in realized:
                    problems.setdefault(item, f"could not be read: {exc}")

    if explained is not None:
        explained.update(problems)
    rows_out = []
    for item, value in locked.items():
        if item in problems:
            rows_out.append(_check_row(item, value, problems[item], _DEVIATES))
        elif item in realized:
            rows_out.append(_compare(item, value, realized[item]))
        else:
            rows_out.append(_check_row(item, value, unchecked.get(item), _NOT_CHECKED))
    return rows_out


def _string_positions(data: pd.DataFrame) -> Dict[str, List[int]]:
    """Column positions by the string name of their label."""
    positions: Dict[str, List[int]] = {}
    for i, label in enumerate(data.columns):
        positions.setdefault(str(label), []).append(i)
    return positions


def _column_positions(
    data: pd.DataFrame, wanted: Any, strings: Optional[Dict[str, List[int]]] = None
) -> List[int]:
    """The positions of the columns a lookup of ``wanted`` can select.

    Two lookups read a column name: pandas' own (as the estimators and the
    window take it) and the fingerprint's, by unique string name (a lock
    records the calendar "1" for a column labelled 1). They can pick
    different columns when labels alias one another, so both are returned,
    once each; a lookup that finds no single column adds nothing.
    """
    positions: List[int] = []
    try:
        found = data.columns.get_loc(wanted)
    except (KeyError, TypeError, ValueError, pd.errors.InvalidIndexError):
        found = None
    if isinstance(found, (int, np.integer)):
        positions.append(int(found))
    if strings is None:
        strings = _string_positions(data)
    matches = strings.get(str(wanted), [])
    if len(matches) == 1 and matches[0] not in positions:
        positions.append(matches[0])
    return positions


def _aliased_column(data: Any, names: Sequence[Any]) -> Optional[str]:
    """Why a column name of ``names`` is ambiguous in ``data``, or None.

    The estimators take a column through pandas' lookup and the fingerprint
    through its unique string name. When the two take the same stored name to
    different columns (a label that compares equal to the name without
    printing as it, such as a ``str`` enum member, beside one that prints as
    the name), the fit and the check would read different data, so the frame
    is not reconciled. Labels that differ in both lookups are different
    names and are not compared.
    """
    if not isinstance(data, pd.DataFrame):
        return None
    strings = _string_positions(data)  # once: a wide panel has many names
    seen = set()
    for name in names:
        # The key as given goes to pandas' lookup (a str enum member selects
        # the column of its value), its string to the fingerprint's. Only
        # plain strings are checked once; any other key is checked as given.
        if name is None or (type(name) is str and name in seen):
            continue
        if type(name) is str:
            seen.add(name)
        positions = _column_positions(data, name, strings)
        if len(positions) > 1:
            first, second = (data.columns[i] for i in positions[:2])
            return (
                f"the column name {name!r} selects the column labelled "
                f"{first!r} and, by its string name, the column labelled "
                f"{second!r}; rename one of them"
            )
    # A str-subclass label that prints other than its value (a str enum
    # member): pandas selects it by its value, the fingerprint records what it
    # prints, so a lock could record it while the fit reads another column.
    wanted = set(str(name) for name in names if name is not None)
    for label in data.columns:
        if isinstance(label, str) and type(label) is not str:
            value, printed = str.__str__(label), str(label)
            if value != printed and (value in wanted or printed in wanted):
                return (
                    f"the column labelled {label!r} is selected by pandas as "
                    f"{value!r} but prints as {printed!r}; rename it to a plain string"
                )
    return None


def _numeric_calendar(data: pd.DataFrame, times: Sequence[Any], owner: str) -> pd.DataFrame:
    """``data`` with its calendar columns read through the shared label check.

    The diagnosis reads the calendar through that check, so a ``float16``, an
    encoded Arrow or an ``object`` column of whole numbers reaches the lock as
    plain numbers. The lock's own steps read each column of ``times`` the
    same way where the check accepts it. A column it refuses (text, ordered
    categories, fractional or missing labels) keeps its values, as the
    treatment/post path accepts such calendars and the refusal is reported
    elsewhere; only its storage is made selectable: a run-end-encoded column
    of integers, floats or booleans is decoded to its plain Arrow type and a
    ``float16`` one widened to ``float64``, both without changing a value. A
    run-end-encoded column of text is left as it is here; both callers read
    the frame through ``_selectable_columns`` first, which decodes every
    run-end-encoded column they read.
    """
    if not isinstance(data, pd.DataFrame):
        return data
    positions = dict.fromkeys(i for wanted in times for i in _column_positions(data, wanted))
    for position in positions:
        time = data.columns[position]
        try:
            data = _input_boundary.check_inputs(
                data, owner=owner, labels=(time,), label_exempt=("IC-14",)
            )
        except (TypeError, ValueError):
            column = data[time]
            if _is_run_end_encoded(column.dtype):
                try:
                    column = _decode_encoded_arrow(column, owner=owner, name=time)
                except TypeError:
                    continue
            elif column.dtype == np.float16:
                column = column.astype(np.float64)
            else:
                continue
            data = data.copy()
            data[time] = column
    return data


def _sorted_codes(codes: Sequence[Any]) -> List[Any]:
    """Encoded unit identifiers in a fixed order (by their JSON text)."""
    return sorted((list(code) for code in codes), key=lambda code: json.dumps(code))


def _declared_fingerprint(
    lock: DesignLock,
    data: pd.DataFrame,
    locked: Dict[str, Any],
    realized: Dict[str, Any],
    problems: Dict[str, str],
    unchecked: Dict[str, str],
) -> None:
    """The fingerprint check of a lock of declared treated units.

    The analysis frame holds the locked window, which need not cover the
    whole diagnosed panel, so the check compares the diagnosed periods the
    frame holds, period by period. Those periods must be consecutive periods
    of the diagnosed panel: a gap inside them would let a dropped period pass.
    The overlap is found first, so that an analysis sharing no period with
    the diagnosis is not asked for the diagnosed panel's other columns.
    """
    assert lock.period_sha256 is not None
    times = [label for label in data.columns if str(label) == str(lock.time)]
    if len(times) != 1:
        raise ValueError(f"column {lock.time!r} not found exactly once in data")
    present = set(pd.unique(data[times[0]].dropna()))
    indices = [index for index, period in enumerate(lock.time_periods) if period in present]
    if not indices:
        unchecked["data_sha256"] = "no period of the analysis lies in the diagnosed panel"
        return
    held = set(indices)
    missing = [
        lock.time_periods[index]
        for index in range(indices[0], indices[-1] + 1)
        if index not in held
    ]
    if missing:
        problems["data_sha256"] = (
            f"period(s) of the diagnosed panel missing inside the analysis: {missing}"
        )
        return
    shared = [lock.time_periods[index] for index in indices]
    selected = _select_columns(data, lock.data_columns)
    by_name = {str(column): column for column in selected.columns}
    unit, time = by_name[str(lock.unit)], by_name[str(lock.time)]
    selected = _with_exact_keys(_selectable_columns(selected, lock.outcome), unit, time)
    rows = _as_fitted_outcome(selected.loc[selected[time].isin(shared)], lock.outcome)
    locked["data_sha256"] = _concatenated_digest([lock.period_sha256[i] for i in indices])
    realized["data_sha256"] = _concatenated_digest(_period_digests(rows, unit, time, shared))


def _column_problem(data: pd.DataFrame, column: Any) -> Optional[str]:
    """Why ``column`` cannot be read from ``data``, or None when it can."""
    count = sum(1 for label in data.columns if label is column or label == column)
    if count == 0:
        return f"column {column!r} not in data"
    if count > 1:
        return f"column label {column!r} appears {count} times in data"
    return None


def _post_by_period(data: pd.DataFrame, time: Any, post: Any) -> Tuple[np.ndarray, np.ndarray]:
    """The observed periods in calendar order and whether ``post`` is 1 in each.

    An ordered categorical states its own order (``m9`` before ``m10``); any
    other column is ordered by its labels, so the order in which an unordered
    categorical lists its categories does not matter. Periods and flags come
    back in one order: ``DesignLock.fit`` takes its window by position.
    """
    by_period = data.groupby(time, observed=True)[post].first() == 1
    labels = np.asarray(by_period.index)
    dtype = data[time].dtype
    if isinstance(dtype, pd.CategoricalDtype) and dtype.ordered:
        order = np.argsort(dtype.categories.get_indexer(labels))
    else:
        order = np.argsort(labels)
    return labels[order], by_period.to_numpy()[order]


def _realized_design(
    data: pd.DataFrame,
    unit: str,
    time: str,
    first_treat: Optional[str],
    treatment: Optional[str],
    post: Optional[str],
    requested: Tuple[str, ...],
    realized: Dict[str, Any],
    problems: Dict[str, str],
    n_waves: int = 1,
    period_step: Optional[int] = None,
) -> None:
    """Read the realized design from the analysis frame into ``realized``.

    Every column that is read must be present exactly once and, for the unit
    and period identifiers, complete: a row whose unit or period is missing
    cannot be placed, so the unit count, the balance and the timing are then
    reported as deviations and never as matches. ``n_waves`` is the number of
    adoption periods of a lock of declared treated units; with several,
    ``period_step`` is the distance between consecutive diagnosed periods.
    """
    panel_items = ("n_units", "is_balanced") + requested
    unreadable = [text for text in (_column_problem(data, c) for c in (unit, time)) if text]
    if unreadable:
        for item in panel_items:
            problems[item] = "; ".join(unreadable)
        return
    incomplete = [column for column in (unit, time) if data[column].isna().any()]
    if incomplete:
        for item in panel_items:
            problems[item] = f"missing values in column(s) {incomplete}"
        return

    n_units = int(data[unit].nunique())
    periods = pd.unique(data[time])
    realized["n_units"] = n_units
    realized["is_balanced"] = bool(
        not data.duplicated([unit, time]).any() and len(data) == n_units * len(periods)
    )
    declared = "treated_units" in requested
    if first_treat is not None:
        problem, values, ids = _realized_first_treat(data, unit, time, first_treat)
        if problem is not None:
            for item in requested:
                problems[item] = problem
            return
        realized_cohorts = sorted(set(values))
        realized["n_treated"] = len(values)
        realized["n_cohorts"] = len(realized_cohorts)
        if n_waves > 1:
            _realized_rollout(periods, values, ids, n_waves, period_step, realized, problems)
            return
        if declared:
            realized["treated_units"] = _sorted_codes([_unit_code(value) for value in ids])
        try:
            realized["n_post_by_cohort"] = [
                int(np.sum(periods >= cohort)) for cohort in realized_cohorts
            ]
            if declared:
                if len(realized_cohorts) == 1:
                    realized["n_pre"] = int(np.sum(periods < realized_cohorts[0]))
                elif realized_cohorts:
                    problems["n_pre"] = "several adoption periods"
                else:
                    problems["n_pre"] = "no treated unit"
        except TypeError:
            problems["n_post_by_cohort"] = f"'{time}' cannot be compared with '{first_treat}'"
            if declared:
                problems["n_pre"] = problems["n_post_by_cohort"]
    elif treatment is not None:
        problem = _column_problem(data, treatment)
        if problem is not None:
            problems["n_treated"] = problems["n_cohorts"] = problem
        elif not data[treatment].isin([0, 1]).all():
            problems["n_treated"] = problems["n_cohorts"] = "holds values other than 0 and 1"
        elif (data.groupby(unit, observed=True)[treatment].nunique(dropna=False) > 1).any():
            problems["n_treated"] = problems["n_cohorts"] = "varies within unit"
        else:
            by_unit = data.groupby(unit, sort=False, observed=True)[treatment].first() == 1
            n_treated = int(by_unit.sum())
            realized["n_treated"] = n_treated
            realized["n_cohorts"] = 1 if n_treated else 0
            if declared:
                realized["treated_units"] = _sorted_codes(
                    [_unit_code(value) for value in by_unit.index[by_unit.to_numpy()]]
                )
        if declared and "treated_units" not in realized:
            problems["treated_units"] = problems.get("n_treated", "could not be read")
        if post is not None:
            problem = _column_problem(data, post)
            if problem is not None:
                problems["n_post_by_cohort"] = problem
            elif not data[post].isin([0, 1]).all():
                problems["n_post_by_cohort"] = "holds values other than 0 and 1"
            elif (data.groupby(time, observed=True)[post].nunique(dropna=False) > 1).any():
                problems["n_post_by_cohort"] = "varies within period"
            else:
                _, flags = _post_by_period(data, time, post)
                realized["n_post_by_cohort"] = [int(flags.sum())]
                if declared and not flags.any():
                    problems["n_pre"] = f"no period has {post} == 1"
                elif declared:
                    adoption = int(np.argmax(flags))
                    if flags[adoption:].all():
                        realized["n_pre"] = adoption
                    else:
                        problems["n_pre"] = f"{post} returns to 0 after its first 1"
            if declared and "n_pre" not in realized:
                problems.setdefault("n_pre", problems.get("n_post_by_cohort", "could not be read"))
        if n_waves > 1:
            # A 0/1 group column says who is treated, not in which wave.
            for item in ("treated_units", "n_cohorts", "n_post_by_cohort", "n_pre"):
                problems[item] = "cannot be read from treatment= and post=; pass first_treat="
    if n_waves > 1 and first_treat is None:
        # The calendar can be checked without knowing who adopted when.
        try:
            reason = _calendar_problem(np.sort(np.asarray(periods)), period_step)
        except (TypeError, ValueError) as exc:
            reason = f"the periods could not be read: {exc}"
        if reason is not None:
            for item in ("n_post_by_cohort", "n_pre"):
                known = problems.get(item)
                problems[item] = reason if known is None else f"{known}; {reason}"


def _codes_by_wave(periods: Sequence[Any], codes: Sequence[Any]) -> List[Any]:
    """Unit codes per adoption period, in the order of the periods.

    The periods themselves are left out: real adoption dates differ from the
    diagnosed ones.
    """
    return [
        _sorted_codes([code for period, code in zip(periods, codes) if period == wave])
        for wave in sorted(set(periods))
    ]


def _calendar_problem(ordered: np.ndarray, step: Optional[int]) -> Optional[str]:
    """Why sorted periods are another calendar than the diagnosed one, or None.

    ``step`` is the distance between consecutive diagnosed periods. Event
    times and an estimator's windows are differences between period labels, so
    a calendar with another step is another design, although the number of
    periods is the same.
    """
    if np.any(np.mod(ordered.astype(float), 1) != 0):
        return "the period labels are not whole numbers"
    reason = _uneven_periods_problem(ordered)
    if reason is None and step is not None and len(ordered) > 1:
        found = int(ordered[1] - ordered[0])
        if found != step:
            reason = f"consecutive periods are {found} apart, and {step} apart in the diagnosis"
    return reason


def _realized_rollout(
    periods: Any,
    values: List[float],
    ids: List[Any],
    n_waves: int,
    step: Optional[int],
    realized: Dict[str, Any],
    problems: Dict[str, str],
) -> None:
    """The timing items of a lock with several declared adoption periods."""
    ordered = np.sort(np.asarray(periods))
    cohorts = sorted(set(values))
    realized["n_post_by_cohort"] = [int(np.sum(ordered >= cohort)) for cohort in cohorts]
    if len(cohorts) == n_waves:
        realized["treated_units"] = _codes_by_wave(values, [_unit_code(value) for value in ids])
        realized["n_pre"] = int(np.sum(ordered < cohorts[0]))
    else:
        count = f"{len(cohorts)} adoption period(s) instead of {n_waves}"
        problems["treated_units"] = problems["n_pre"] = count if cohorts else "no treated unit"
    unobserved = [f"{cohort:g}" for cohort in cohorts if not np.any(ordered == cohort)]
    reason = (
        f"adoption period(s) {_shown(unobserved)} are not periods of the data"
        if unobserved
        else _calendar_problem(ordered, step)
    )
    if reason is not None:
        problems["n_post_by_cohort"] = reason
        problems.setdefault("n_pre", reason)


def _cohort_code_problem(
    values: np.ndarray, unit_ids: Optional[np.ndarray], name: Any
) -> Optional[str]:
    """Why per-unit cohort codes break IC-15's never-treated coding, or None.

    Never-treated units are coded ``0`` or ``+inf``. A missing (``NaN``,
    ``pd.NA``), ``-inf`` or negative code is refused, and so is one at or
    above ``2**53`` in magnitude (IC-11), which the design stage would round.
    ``diagnose_design`` and ``DesignLock.reconcile`` read the column without
    fitting a cohort estimator on it, so the estimators' own entry check
    does not cover them.
    """
    from diff_diff.twfe_weights import _validate_cohort_labels

    ids = None if unit_ids is None else np.asarray(unit_ids, dtype=object)
    try:
        _validate_cohort_labels(values, unit_ids=ids, what=str(name))
    except ValueError as exc:
        return f"{exc} (input contract IC-15)"
    negative = np.flatnonzero(np.isfinite(values) & (values < 0))
    if negative.size:
        who = [ids[i] for i in negative[:5]] if ids is not None else negative[:5].tolist()
        return (
            f"'{name}' has negative cohort label(s) for unit(s) {who!r}; code "
            f"never-treated units 0 or inf (input contract IC-15)"
        )
    if np.any(np.isfinite(values) & (values >= _LABEL_LIMIT)):
        return f"'{name}' has cohort label(s) at or above 2**53 (input contract IC-11)"
    return None


def _zero_code_problem(
    data: pd.DataFrame, time: str, values: np.ndarray, first_treat: str
) -> Optional[str]:
    """IC-15: on a calendar with labels below 0, a ``0`` code is ambiguous."""
    if _column_problem(data, time) is not None or not np.any(values == 0):
        return None
    column = data[time]
    if not (pd.api.types.is_numeric_dtype(column) or column.dtype == object):
        return None
    labels = pd.to_numeric(column, errors="coerce").to_numpy(dtype=float, na_value=np.nan)
    if not np.any(labels < 0):
        return None
    return (
        f"'{first_treat}' holds 0 while '{time}' has labels below 0, so 0 could mean "
        "never treated or treated at period 0. Code never-treated units inf; if units "
        "are treated at period 0, also add a constant to the time column and to the "
        "treatment dates so that every date is positive (input contract IC-15)"
    )


def _first_treat_code_problem(
    data: pd.DataFrame, unit: str, time: str, first_treat: str
) -> Optional[str]:
    """The IC-15 problem of a numeric ``first_treat`` column, or None.

    Every row is checked (a unit coded 0 on its first row and missing on a
    later one is caught); each offending unit is named once. A missing,
    repeated or non-numeric column is left to the caller.
    """
    if _column_problem(data, first_treat) is not None:
        return None
    if not pd.api.types.is_numeric_dtype(data[first_treat]):
        return None
    values = data[first_treat].to_numpy(dtype=float, na_value=np.nan)
    bad = np.isnan(values) | (values < 0) | (np.isfinite(values) & (values >= _LABEL_LIMIT))
    if not bad.any():
        return _zero_code_problem(data, time, values, first_treat)
    if _column_problem(data, unit) is None:
        rows = data.loc[bad]
        first_rows = ~rows[unit].duplicated().to_numpy()
        return _cohort_code_problem(
            values[bad][first_rows], rows[unit].to_numpy()[first_rows], first_treat
        )
    return _cohort_code_problem(values[bad], None, first_treat)


def _realized_first_treat(
    data: pd.DataFrame, unit: str, time: str, first_treat: str
) -> Tuple[Optional[str], List[float], List[Any]]:
    """Each treated unit's adoption period and identifier, or why they cannot be read."""
    problem = _column_problem(data, first_treat)
    if problem is not None:
        return problem, [], []
    if not pd.api.types.is_numeric_dtype(data[first_treat]):
        return f"'{first_treat}' is not numeric", [], []
    if (data.groupby(unit, observed=True)[first_treat].nunique(dropna=False) > 1).any():
        return "varies within unit", [], []
    values = data[first_treat].to_numpy(dtype=float, na_value=np.nan)
    first_rows = ~data[unit].duplicated().to_numpy()
    per_unit = values[first_rows]
    problem = _cohort_code_problem(
        per_unit, data[unit].to_numpy()[first_rows], first_treat
    ) or _zero_code_problem(data, time, per_unit, first_treat)
    if problem is not None:
        return problem, [], []
    is_adopted = np.isfinite(per_unit) & (per_unit > 0)
    ids = data[unit].to_numpy()[first_rows][is_adopted]
    return None, [float(value) for value in per_unit[is_adopted]], list(ids)


@dataclass
class DesignReconciliationResults(Diagnostic):
    """
    Results of :meth:`DesignLock.reconcile` and :meth:`DesignLock.fit`.

    Attributes
    ----------
    status : str
        ``"match"`` when every check that was run matches the lock,
        otherwise ``"deviates"``. The size of a deviation is not graded, and
        checks whose inputs were not passed are ``"not_checked"``.
        ``choices_status`` and ``design_status`` answer its two questions
        separately.
    choices_status : str
        Whether the analysis is the locked one: the estimator, its
        parameters, the ``fit()`` keywords, the outcome, unit and time
        columns and alpha. ``"match"``, ``"deviates"`` or ``"not_checked"``
        (when none of these checks was run).
    design_status : str
        Whether the data and the realized design are those that were
        diagnosed: every other item. The same three values. A diagnosis uses
        untreated periods, so the real analysis often has more cohorts or
        longer post windows, and this is then ``"deviates"`` although the
        locked analysis was run.
    checks : list of dict
        One entry per reconciled item, with keys ``item``, ``locked``,
        ``realized`` and ``status`` (``"match"``, ``"deviates"`` or
        ``"not_checked"``).
    label : str
        Label of the locked estimator.
    lock_sha256 : str
        ``sha256`` of the lock that was reconciled against.
    results : results object or None
        The fitted results the checks were made for: the fit made by
        :meth:`DesignLock.fit`, or the ``results`` passed to
        :meth:`DesignLock.reconcile` (``None`` when none was passed). Not
        part of ``to_dict()``.
    declared : bool
        ``True`` when the estimator, the column names and the ``fit()``
        keywords were declared to :meth:`DesignLock.reconcile`; ``False``
        when :meth:`DesignLock.fit` ran the analysis itself.
    """

    status: str
    checks: List[Dict[str, Any]]
    label: str
    lock_sha256: str
    results: Optional[Any] = field(default=None, repr=False, compare=False)
    declared: bool = True
    # The items whose realized value is a text that says why they deviate. None
    # when unknown: a result made by hand, or pickled by an older version.
    _explained: Optional[FrozenSet[str]] = field(default=None, repr=False, compare=False)

    def _part_status(self, choices: bool) -> str:
        found = {check["status"] for check in self.checks if _is_choice(check["item"]) == choices}
        if _DEVIATES in found:
            return _DEVIATES
        return _MATCH if _MATCH in found else _NOT_CHECKED

    @property
    def choices_status(self) -> str:
        """Whether the analysis is the locked one (estimator, settings, columns, alpha)."""
        return self._part_status(True)

    @property
    def design_status(self) -> str:
        """Whether the data and the realized design are those that were diagnosed."""
        return self._part_status(False)

    def _design_differences(self) -> List[Dict[str, Any]]:
        """One record per item of the data and the design that deviates.

        Numbers stand in the record only for the counts of the design. Unit
        names, digests and explanations, which can quote the data, never do.
        """
        records: List[Dict[str, Any]] = []
        for check in self.checks:
            item = check["item"]
            if check["status"] != _DEVIATES or _is_choice(item):
                continue
            record: Dict[str, Any] = {"item": item}
            if self._explained is None or item in self._explained:
                record["explained"] = True
            elif item in _COUNTED_ITEMS:
                values = check["locked"], check["realized"]
                if all(_is_count(value) for value in values):
                    record["locked"], record["realized"] = copy.deepcopy(values)
            records.append(record)
        return records

    def _ledger_record(self) -> Dict[str, Any]:
        """What the ``lock`` key of a ``FitLedger`` entry says beside the status."""
        return {
            "choices": self.choices_status,
            "design": self.design_status,
            "differs": {
                "choices": [
                    check["item"]
                    for check in self.checks
                    if check["status"] == _DEVIATES and _is_choice(check["item"])
                ],
                "design": self._design_differences(),
            },
            "not_checked": [
                check["item"] for check in self.checks if check["status"] == _NOT_CHECKED
            ],
        }

    def __repr__(self) -> str:
        """Concise string representation."""
        n_deviating = sum(1 for check in self.checks if check["status"] == _DEVIATES)
        n_skipped = sum(1 for check in self.checks if check["status"] == _NOT_CHECKED)
        return (
            f"DesignReconciliationResults(status={self.status!r}, "
            f"checks={len(self.checks)}, deviating={n_deviating}, "
            f"not_checked={n_skipped}, declared={self.declared})"
        )

    def to_dataframe(self) -> pd.DataFrame:
        """
        One row per reconciled item.

        Returns
        -------
        pd.DataFrame
            Columns ``item``, ``locked``, ``realized``, ``status``.
        """
        return pd.DataFrame(
            copy.deepcopy(self.checks), columns=["item", "locked", "realized", "status"]
        )

    def to_dict(self) -> Dict[str, Any]:
        """
        Convert results to a dictionary.

        Returns
        -------
        Dict[str, Any]
            The overall status and that of its two parts, the lock reconciled
            against, whether the configuration was declared, and every check.
            ``results`` is not included.
        """
        return {
            "status": self.status,
            "choices_status": self.choices_status,
            "design_status": self.design_status,
            "declared": self.declared,
            "label": self.label,
            "lock_sha256": self.lock_sha256,
            "checks": copy.deepcopy(self.checks),
        }

    def summary(self) -> str:
        """
        Generate a formatted summary of the reconciliation.

        Returns
        -------
        str
            Formatted summary: the overall status and every item that
            deviates or was not checked.
        """
        width = 78
        counts = {status: 0 for status in (_MATCH, _DEVIATES, _NOT_CHECKED)}
        for check in self.checks:
            counts[check["status"]] = counts.get(check["status"], 0) + 1
        # The status is never shown without the checks that were not run.
        skipped = f" - {counts[_NOT_CHECKED]} not checked" if counts[_NOT_CHECKED] else ""

        def part(status: str, choices: bool) -> str:
            left = sum(
                1
                for check in self.checks
                if check["status"] == _NOT_CHECKED and _is_choice(check["item"]) == choices
            )
            return f"{status} - {left} not checked" if left and status != _NOT_CHECKED else status

        lines = [
            "=" * width,
            "Design Reconciliation (analysis vs. design lock)".center(width),
            "=" * width,
            "",
            f"{'Locked estimator:':<24} {self.label}",
            f"{'Status:':<24} {self.status}{skipped}",
            f"{'Analysis choices:':<24} {part(self.choices_status, True)}",
            f"{'Data and design:':<24} {part(self.design_status, False)}",
            f"{'Configuration:':<24} "
            f"{'declared to reconcile()' if self.declared else 'fitted from the lock'}",
            f"{'Checks:':<24} {counts[_MATCH]} match, {counts[_DEVIATES]} deviate, "
            f"{counts[_NOT_CHECKED]} not checked",
            f"{'Lock sha256:':<24} {self.lock_sha256}",
        ]
        shown = [check for check in self.checks if check["status"] != _MATCH]
        if shown:
            lines.extend(
                [
                    "",
                    "-" * width,
                    f"{'Item':<30}{'Locked':<17}{'Realized':<17}{'Status':<14}",
                    "-" * width,
                ]
            )
            for check in shown:
                realized = "" if check["realized"] is None else str(check["realized"])
                lines.append(
                    f"{str(check['item'])[:29]:<30}{str(check['locked'])[:16]:<17}"
                    f"{realized[:16]:<17}{check['status']:<14}"
                )
        lines.extend(["", "'match' means every check that was run agrees with the lock. It covers"])
        if self.declared:
            lines.extend(
                [
                    "what was declared to reconcile() and the listed items only; it does not",
                    "say when the design was fixed, and deviations are not graded.",
                ]
            )
        else:
            lines.extend(
                [
                    "the listed items only; it does not say when the design was fixed, and",
                    "deviations are not graded.",
                ]
            )
        lines.append("=" * width)
        return "\n".join(lines)

    def print_summary(self) -> None:
        """Print the summary to stdout."""
        print(self.summary())
