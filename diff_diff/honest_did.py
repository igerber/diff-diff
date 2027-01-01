"""
Honest DiD sensitivity analysis (Rambachan & Roth 2023).

Provides robust inference for difference-in-differences designs when
parallel trends may be violated. Instead of assuming parallel trends
holds exactly, this module allows for bounded violations and computes
partially identified treatment effect bounds.

References
----------
Rambachan, A., & Roth, J. (2023). A More Credible Approach to Parallel Trends.
The Review of Economic Studies, 90(5), 2555-2591.
https://doi.org/10.1093/restud/rdad018

See Also
--------
https://github.com/asheshrambachan/HonestDiD - R package implementation
"""

import contextlib
import contextvars
import datetime
import re
import warnings
from dataclasses import dataclass, field
from functools import partial
from typing import Any, Dict, Iterable, Iterator, List, Literal, Optional, Tuple, Union

import numpy as np
import pandas as pd
from scipy import optimize, special

from diff_diff._base import BaseEstimator
from diff_diff._treated_support import SUPPORT_ATTR, UNITS_PER_PRE_PERIOD, too_few_for
from diff_diff.aggregation import resolve_inference_df
from diff_diff.fit_ledger import _user_helper
from diff_diff.results_base import (
    Diagnostic,
    _calendar_order,
    _coverage_pct,
    _validate_vcov_subblock,
)
from diff_diff.utils import _get_critical_value, stacklevel_outside_package

#: Opening words of the small-sample warning for smoothness intervals at M = 0.
_SMALL_SMOOTHNESS = "HonestDiD smoothness interval at M=0: only"

#: Opening words of the warning for a ``method="combined"`` fit whose two sets
#: do not overlap (the bounds fall back to the original estimate).
_COMBINED_FALLBACK = "HonestDiD method='combined' at M="

#: Whether ``method="combined"`` fits issue the fallback warning, and the warning
#: that their interval has no coverage guarantee (see ``_silenced``).
_WARN_COMBINED_FALLBACK: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "_WARN_COMBINED_FALLBACK", default=True
)
_WARN_COMBINED_COVERAGE: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "_WARN_COMBINED_COVERAGE", default=True
)

#: Opening words of the warning that names estimates the bounds do not cover, and
#: whether a fit issues it.
_LEAVES_OUT = "HonestDiD leaves out"
_WARN_LEAVES_OUT: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "_WARN_LEAVES_OUT", default=True
)


@contextlib.contextmanager
def _silenced(*flags: contextvars.ContextVar[bool]) -> Iterator[None]:
    """Turn the given warnings off for internal fits, at M values the user did
    not request, and for repeats of a warning the same call has issued.

    Context variables, not a warning filter, so other warnings keep their usual
    once-per-location delivery, and calls in other threads or tasks are unaffected.
    """
    tokens = [(flag, flag.set(False)) for flag in flags]
    try:
        yield
    finally:
        for flag, token in tokens:
            flag.reset(token)


#: Points on the unit circle over which ``_rm_lf_critical_value`` averages.
_UNIT_CIRCLE = np.stack([f(2.0 * np.pi * (np.arange(2048) + 0.5) / 2048) for f in (np.cos, np.sin)])

#: Grid that locates the ends of the Delta^RM confidence set, and the subdivisions
#: (each by ``_RM_REFINEMENT_POINTS - 1``) that then narrow each end.
_RM_GRID_POINTS = 400
_RM_REFINEMENT_POINTS = 65
_RM_REFINEMENTS = 5


# =============================================================================
# Delta Restriction Classes
# =============================================================================


@dataclass
class DeltaSD:
    """
    Smoothness restriction on trend violations (Delta^{SD}).

    Restricts the second differences of the trend violations:

    .. math::

        |\\delta_{t+1} - 2\\delta_t + \\delta_{t-1}| \\le M

    When M=0, this enforces that violations follow a linear trend
    (linear extrapolation of pre-trends). Larger M allows more
    curvature in the violation path.

    Parameters
    ----------
    M : float
        Maximum allowed second difference. M=0 means linear trends only.

    Examples
    --------
    >>> delta = DeltaSD(M=0.5)
    >>> delta.M
    0.5
    """

    M: float = 0.0

    def __post_init__(self):
        if self.M < 0:
            raise ValueError(f"M must be non-negative, got M={self.M}")

    def __repr__(self) -> str:
        return f"DeltaSD(M={self.M})"


@dataclass
class DeltaRM:
    """
    Relative magnitudes restriction on trend violations (Delta^{RM}).

    Post-treatment consecutive first differences are bounded by Mbar
    times the maximum pre-treatment first difference:

    .. math::

        |\\delta_{t+1} - \\delta_t| \\le \\overline{M} \\cdot \\max_{s<0} |\\delta_{s+1} - \\delta_s|

    When Mbar=0, this enforces zero post-treatment first differences.
    Mbar=1 means post-period first differences can be as large as the
    worst observed pre-period first difference.

    Parameters
    ----------
    Mbar : float
        Scaling factor for maximum pre-period first difference.

    Examples
    --------
    >>> delta = DeltaRM(Mbar=1.0)
    >>> delta.Mbar
    1.0
    """

    Mbar: float = 1.0

    def __post_init__(self):
        if self.Mbar < 0:
            raise ValueError(f"Mbar must be non-negative, got Mbar={self.Mbar}")

    def __repr__(self) -> str:
        return f"DeltaRM(Mbar={self.Mbar})"


@dataclass
class DeltaSDRM:
    """
    Combined smoothness and relative magnitudes restriction.

    Imposes both:

    1. Smoothness: :math:`|\\delta_{t+1} - 2\\delta_t + \\delta_{t-1}| \\le M`
    2. Relative magnitudes: :math:`|\\delta_{t+1} - \\delta_t| \\le \\overline{M} \\cdot \\max_{s<0} |\\delta_{s+1} - \\delta_s|`

    This is more restrictive than either constraint alone.

    Parameters
    ----------
    M : float
        Maximum allowed second difference (smoothness).
    Mbar : float
        Scaling factor for maximum pre-period first difference (relative magnitudes).

    Examples
    --------
    >>> delta = DeltaSDRM(M=0.5, Mbar=1.0)
    """

    M: float = 0.0
    Mbar: float = 1.0

    def __post_init__(self):
        if self.M < 0:
            raise ValueError(f"M must be non-negative, got M={self.M}")
        if self.Mbar < 0:
            raise ValueError(f"Mbar must be non-negative, got Mbar={self.Mbar}")

    def __repr__(self) -> str:
        return f"DeltaSDRM(M={self.M}, Mbar={self.Mbar})"


DeltaType = Union[DeltaSD, DeltaRM, DeltaSDRM]


# =============================================================================
# Results Classes
# =============================================================================


@dataclass
class HonestDiDResults(Diagnostic):
    """
    Results from Honest DiD sensitivity analysis.

    Contains bounds on the treatment effect under the specified
    restrictions on violations of parallel trends.

    Attributes
    ----------
    lb : float
        Lower bound of identified set.
    ub : float
        Upper bound of identified set.
    ci_lb : float
        Lower bound of robust confidence interval.
    ci_ub : float
        Upper bound of robust confidence interval.
    M : float
        The restriction parameter value used.
    method : str
        The type of restriction ("smoothness", "relative_magnitude", or "combined").
    original_estimate : float
        The original point estimate (under parallel trends).
    original_se : float
        The original standard error.
    alpha : float
        Significance level for confidence interval.
    ci_method : str
        Method used for CI construction ("FLCI" or "C-LF").
    original_results : Any
        The original estimation results object.
    event_study_bounds : dict or None
        Bounds by retained post-period label from ``fit(event_study=True)``.
        Each row contains ``lb``, ``ub``, ``ci_lb`` and ``ci_ub``. The intervals
        are pointwise and provide no simultaneous coverage guarantee; those of
        ``method="combined"`` have no coverage guarantee at all.
        Defaults to None.
    """

    lb: float
    ub: float
    ci_lb: float
    ci_ub: float
    M: float
    method: str
    original_estimate: float
    original_se: float
    alpha: float = 0.05
    ci_method: str = "FLCI"
    target_label: str = "Equal-weight avg over post horizons"
    pre_periods_used: Optional[List[Any]] = field(default=None, repr=False)
    post_periods_used: Optional[List[Any]] = field(default=None, repr=False)
    original_results: Optional[Any] = field(default=None, repr=False)
    # Event study bounds (optional)
    event_study_bounds: Optional[Dict[Any, Dict[str, float]]] = field(default=None, repr=False)
    # Survey design metadata (Phase 7d)
    survey_metadata: Optional[Any] = field(default=None, repr=False)
    df_survey: Optional[float] = field(default=None, repr=False)
    # Post-treatment event times with an estimate that the target does not cover
    post_periods_left_out: Optional[List[Any]] = field(default=None, repr=False)

    def _ci_is_finite(self) -> bool:
        """Check if CI endpoints are finite (not NaN/inf)."""
        return np.isfinite(self.ci_lb) and np.isfinite(self.ci_ub)

    def __repr__(self) -> str:
        if not self._ci_is_finite():
            return (
                f"HonestDiDResults(bounds=[{self.lb}, {self.ub}], "
                f"CI=[{self.ci_lb}, {self.ci_ub}] (undefined), "
                f"M={self.M})"
            )
        sig = "" if self.ci_lb <= 0 <= self.ci_ub else "*"
        return (
            f"HonestDiDResults(bounds=[{self.lb:.4f}, {self.ub:.4f}], "
            f"CI=[{self.ci_lb:.4f}, {self.ci_ub:.4f}]{sig}, "
            f"M={self.M})"
        )

    @property
    def is_significant(self) -> bool:
        """Check if CI excludes zero (effect is robust to violations).

        Returns False for undefined (NaN) CIs.
        """
        if not self._ci_is_finite():
            return False
        return not (self.ci_lb <= 0 <= self.ci_ub)

    @property
    def significance_stars(self) -> str:
        """
        Return significance indicator if robust CI excludes zero.

        Note: Unlike point estimation, partial identification does not yield
        a single p-value. This returns "*" if the robust CI excludes zero
        at the specified alpha level, indicating the effect is robust to
        the assumed violations of parallel trends.
        """
        return "*" if self.is_significant else ""

    @property
    def identified_set_width(self) -> float:
        """Width of the identified set."""
        return self.ub - self.lb

    @property
    def ci_width(self) -> float:
        """Width of the confidence interval."""
        return self.ci_ub - self.ci_lb

    def summary(self) -> str:
        """
        Generate formatted summary of sensitivity analysis results.

        Returns
        -------
        str
            Formatted summary.
        """
        conf_level = _coverage_pct(self.alpha)

        method_names = {
            "smoothness": "Smoothness (Delta^SD)",
            "relative_magnitude": "Relative Magnitudes (Delta^RM)",
            "combined": "Combined (Delta^SD and Delta^RM bounds intersected)",
        }
        method_display = method_names.get(self.method, self.method)

        lines = [
            "=" * 70,
            "Honest DiD Sensitivity Analysis Results".center(70),
            "(Rambachan & Roth 2023)".center(70),
            "=" * 70,
            "",
            f"{'Method:':<30} {method_display}",
            f"{'Target:':<30} {self.target_label}",
            f"{'Restriction parameter (M):':<30} {self.M:.4f}",
            f"{'CI method:':<30} {self.ci_method}",
            "",
            "-" * 70,
            "Original Estimate (under parallel trends)".center(70),
            "-" * 70,
            f"{'Point estimate:':<30} {self.original_estimate:.4f}",
            f"{'Standard error:':<30} {self.original_se:.4f}",
            "",
            "-" * 70,
            "Robust Results (allowing for violations)".center(70),
            "-" * 70,
            f"{'Identified set:':<30} [{self.lb:.4f}, {self.ub:.4f}]",
            f"{f'{conf_level}% Robust CI:':<30} [{self.ci_lb:.4f}, {self.ci_ub:.4f}]",
            "",
            f"{'Effect robust to violations:':<30} {'Yes' if self.is_significant else 'No'}",
            "",
        ]

        # Interpretation
        if self.pre_periods_used is not None:
            lines.append(f"{'Pre horizons used:':<30} {self.pre_periods_used}")
        if self.post_periods_used is not None:
            lines.append(f"{'Post horizons used:':<30} {self.post_periods_used}")
        if self.pre_periods_used is not None or self.post_periods_used is not None:
            lines.append("")

        lines.extend(
            [
                "-" * 70,
                "Interpretation".center(70),
                "-" * 70,
            ]
        )

        if self.method == "relative_magnitude":
            lines.append(
                f"Post-treatment first differences bounded at {self.M:.1f}x max pre-period first difference."
            )
        elif self.method == "smoothness":
            if self.M == 0:
                lines.append("Violations follow linear extrapolation of pre-trends.")
            else:
                lines.append(
                    f"Violation curvature (second diff) bounded by {self.M:.4f} per period."
                )
        else:
            lines.append(f"Combined smoothness (M={self.M:.2f}) and relative magnitude bounds.")

        if self.is_significant:
            if self.ci_lb > 0:
                lines.append(f"Effect remains POSITIVE even with violations up to M={self.M}.")
            else:
                lines.append(f"Effect remains NEGATIVE even with violations up to M={self.M}.")
        else:
            lines.append(f"Cannot rule out zero effect when allowing violations up to M={self.M}.")

        if self.event_study_bounds is not None:
            heading = f"Post-period {conf_level}% robust CIs"
            caveat = "Intervals are pointwise, not simultaneous."
            if self.method == "combined":
                heading = "Post-period intervals"
                caveat = "The combined method has no coverage guarantee."
            lines.extend(["", "-" * 70, heading.center(70), "-" * 70, caveat, f"{'Period':<30} CI"])
            for period, row in self.event_study_bounds.items():
                lines.append(f"{str(period):<30} [{row['ci_lb']:.4f}, {row['ci_ub']:.4f}]")

        lines.extend(["", "=" * 70])

        return "\n".join(lines)

    def print_summary(self) -> None:
        """Print summary to stdout."""
        print(self.summary())

    def to_dict(self) -> Dict[str, Any]:
        """Convert results to dictionary."""
        return {
            "lb": self.lb,
            "ub": self.ub,
            "ci_lb": self.ci_lb,
            "ci_ub": self.ci_ub,
            "M": self.M,
            "method": self.method,
            "target_label": self.target_label,
            "pre_periods_used": self.pre_periods_used,
            "post_periods_used": self.post_periods_used,
            "post_periods_left_out": self.post_periods_left_out,
            "original_estimate": self.original_estimate,
            "original_se": self.original_se,
            "alpha": self.alpha,
            "ci_method": self.ci_method,
            "is_significant": self.is_significant,
            "identified_set_width": self.identified_set_width,
            "ci_width": self.ci_width,
        }

    def to_dataframe(self) -> pd.DataFrame:
        """Convert results to DataFrame."""
        return pd.DataFrame([self.to_dict()])


@dataclass
class SensitivityResults(Diagnostic):
    """
    Results from sensitivity analysis over a grid of M values.

    Contains bounds and confidence intervals for each M value,
    plus the breakdown value.

    Attributes
    ----------
    M_values : np.ndarray
        Grid of M parameter values.
    bounds : List[Tuple[float, float]]
        List of (lb, ub) identified set bounds for each M.
    robust_cis : List[Tuple[float, float]]
        List of (ci_lb, ci_ub) robust CIs for each M.
    breakdown_M : float or None
        Smallest M found where the robust CI loses the significance or sign
        it has at M = 0. ``0.0`` when it includes zero already at M = 0 (or is
        undefined there). ``None`` when it was not
        reached by the largest M in the grid, which does not mean the effect
        is always significant. ``HonestDiD.breakdown_value`` searches beyond
        the grid, and describes the limits of the smoothness search.
    method : str
        Type of restriction used.
    original_estimate : float
        Original point estimate.
    original_se : float
        Original standard error.
    alpha : float
        Significance level.
    target_label : str
        The weighted average of post-treatment effects that was analyzed.
    """

    M_values: np.ndarray
    bounds: List[Tuple[float, float]]
    robust_cis: List[Tuple[float, float]]
    breakdown_M: Optional[float]
    method: str
    original_estimate: float
    original_se: float
    alpha: float = 0.05
    target_label: str = "Equal-weight avg over post horizons"
    # The post-treatment event times the bounds cover, and those with an estimate
    # that they do not cover
    post_periods_used: Optional[List[Any]] = field(default=None, repr=False)
    post_periods_left_out: Optional[List[Any]] = field(default=None, repr=False)

    def __repr__(self) -> str:
        breakdown_str = f"{self.breakdown_M:.4f}" if self.breakdown_M is not None else "None"
        return f"SensitivityResults(n_M={len(self.M_values)}, " f"breakdown_M={breakdown_str})"

    @property
    def has_breakdown(self) -> bool:
        """Whether the breakdown value was reached on the grid."""
        return self.breakdown_M is not None

    def summary(self) -> str:
        """Generate formatted summary."""
        lines = [
            "=" * 70,
            "Honest DiD Sensitivity Analysis".center(70),
            "=" * 70,
            "",
            f"{'Method:':<30} {self.method}",
            f"{'Original estimate:':<30} {self.original_estimate:.4f}",
            f"{'Original SE:':<30} {self.original_se:.4f}",
            f"{'M values tested:':<30} {len(self.M_values)}",
            "",
        ]

        if self.breakdown_M is not None:
            lines.append(f"{'Breakdown value:':<30} {self.breakdown_M:.4f}")
            lines.append("")
            if self.breakdown_M == 0:
                lines.append("Robust CI includes zero, or is undefined, already at M = 0")
            elif self.method != "relative_magnitude":
                lines.append(
                    "Loses the significance or sign it has at M = 0 at about "
                    f"M = {self.breakdown_M:.4f}"
                )
            else:
                lines.append(f"Result is robust to violations up to M = {self.breakdown_M:.4f}")
        else:
            lines.append(
                f"{'Breakdown value:':<30} not reached by M = {np.max(self.M_values):.4f} "
                "(largest M tested)"
            )

        lines.extend(
            [
                "",
                "-" * 70,
                f"{'M':<10} {'Lower Bound':>12} {'Upper Bound':>12} {'CI Lower':>12} {'CI Upper':>12}",
                "-" * 70,
            ]
        )

        for i, M in enumerate(self.M_values):
            lb, ub = self.bounds[i]
            ci_lb, ci_ub = self.robust_cis[i]
            lines.append(f"{M:<10.4f} {lb:>12.4f} {ub:>12.4f} {ci_lb:>12.4f} {ci_ub:>12.4f}")

        lines.extend(["", "=" * 70])

        return "\n".join(lines)

    def print_summary(self) -> None:
        """Print summary to stdout."""
        print(self.summary())

    def to_dataframe(self) -> pd.DataFrame:
        """Convert to DataFrame with one row per M value."""
        rows = []
        for i, M in enumerate(self.M_values):
            lb, ub = self.bounds[i]
            ci_lb, ci_ub = self.robust_cis[i]
            rows.append(
                {
                    "M": M,
                    "lb": lb,
                    "ub": ub,
                    "ci_lb": ci_lb,
                    "ci_ub": ci_ub,
                    "is_significant": (
                        np.isfinite(ci_lb) and np.isfinite(ci_ub) and not (ci_lb <= 0 <= ci_ub)
                    ),
                }
            )
        return pd.DataFrame(rows)

    def plot(
        self,
        ax=None,
        show_bounds: bool = True,
        show_ci: bool = True,
        breakdown_line: bool = True,
        **kwargs,
    ):
        """
        Plot sensitivity analysis results.

        Parameters
        ----------
        ax : matplotlib.axes.Axes, optional
            Axes to plot on. If None, creates new figure.
        show_bounds : bool
            Whether to show identified set bounds.
        show_ci : bool
            Whether to show confidence intervals.
        breakdown_line : bool
            Whether to show vertical line at breakdown value.
        **kwargs
            Additional arguments passed to plotting functions.

        Returns
        -------
        ax : matplotlib.axes.Axes
            The axes with the plot.
        """
        try:
            import matplotlib.pyplot as plt
        except ImportError:
            raise ImportError("matplotlib is required for plotting")

        if ax is None:
            fig, ax = plt.subplots(figsize=(10, 6))

        M = self.M_values
        bounds_arr = np.array(self.bounds)
        ci_arr = np.array(self.robust_cis)

        # Plot original estimate
        ax.axhline(
            y=self.original_estimate,
            color="black",
            linestyle="-",
            linewidth=1.5,
            label="Original estimate",
            alpha=0.7,
        )

        # Plot zero line
        ax.axhline(y=0, color="gray", linestyle="--", linewidth=1, alpha=0.5)

        if show_bounds:
            ax.fill_between(
                M,
                bounds_arr[:, 0],
                bounds_arr[:, 1],
                alpha=0.3,
                color="blue",
                label="Identified set",
            )

        if show_ci:
            ax.plot(M, ci_arr[:, 0], "b-", linewidth=1.5, label="Robust CI")
            ax.plot(M, ci_arr[:, 1], "b-", linewidth=1.5)

        if breakdown_line and self.breakdown_M is not None:
            ax.axvline(
                x=self.breakdown_M,
                color="red",
                linestyle=":",
                linewidth=2,
                label=f"Breakdown (M={self.breakdown_M:.2f})",
            )

        ax.set_xlabel("M (restriction parameter)")
        ax.set_ylabel("Treatment Effect")
        ax.set_title("Sensitivity Analysis: Treatment Effect Bounds")
        ax.legend(loc="best")

        return ax


# =============================================================================
# Helper Functions
# =============================================================================


def _year_part_positions(parts: List[Tuple[int, int]]) -> Iterator[List[int]]:
    """Period numbers of (year, month) pairs, or (year, ISO week) if a part exceeds 12."""
    if all(1 <= part <= 12 for _, part in parts):
        yield [12 * year + month for year, month in parts]
    elif all(1 <= part <= 53 for _, part in parts):
        with contextlib.suppress(ValueError):  # not every year has a week 53
            yield [datetime.date.fromisocalendar(y, w, 1).toordinal() // 7 for y, w in parts]


def _code_positions(codes: List[int]) -> Iterator[List[int]]:
    """Period numbers of whole numbers that all read as one kind of calendar code."""
    if all(1800 <= c // 100 <= 2200 for c in codes):  # 202312, 202401
        yield from _year_part_positions([divmod(c, 100) for c in codes])
    if all(1800 <= c // 10 <= 2200 and 1 <= c % 10 <= 4 for c in codes):  # 20234, 20241: quarters
        yield [4 * (c // 10) + c % 10 for c in codes]
    if all(len(str(c)) == 8 for c in codes):
        with contextlib.suppress(ValueError):  # 20231231, 20240101: days
            dates = [datetime.datetime.strptime(str(c), "%Y%m%d") for c in codes]
            yield from _elapsed_positions(dates)


def _iso_positions(labels: List[str]) -> Iterator[List[int]]:
    """Period numbers of "2024-01", "2024-01-31", "2024Q1" or "2024-Q1", by their own unit."""
    if all(re.fullmatch(r"\d{4}-\d\d", t) for t in labels):
        yield from _year_part_positions([(int(t[:4]), int(t[5:])) for t in labels])
    elif any(
        all(re.fullmatch(form, t) for t in labels) for form in (r"\d{4}Q[1-4]", r"\d{4}-Q[1-4]")
    ):
        yield [4 * int(t[:4]) + int(t[-1]) for t in labels]
    elif all(re.fullmatch(r"\d{4}-\d\d-\d\d", t) for t in labels):
        with contextlib.suppress(ValueError):
            yield from _elapsed_positions([datetime.datetime.fromisoformat(t) for t in labels])
    elif all(re.fullmatch(r"\d{4}(-?\d\d(-?\d\d)?|(-?Q)?[1-4])?", t) for t in labels):
        raise ValueError(
            "HonestDiD needs evenly spaced periods, and cannot compare the steps between "
            f"period labels in different date formats: {', '.join(labels[:8])}. Use one format "
            "for all periods, then fit the event study again."
        )


def _date_positions(dates: List[Any]) -> Iterator[List[int]]:
    """Period numbers of dates whose distances in days are uneven, by calendar."""
    if all(d.day_of_week < 5 for d in dates):  # Friday to Monday is one step
        days = np.array([d.to_datetime64().astype("datetime64[D]") for d in dates])
        yield np.busday_count("1970-01-01", days).tolist()
    # One date per month: the same day (or the last one of a shorter month), the first or last
    # business day, the third or last Friday, ... all lie within one week of the month,
    # counted from its start or its end.
    from_end = [d.days_in_month - d.day for d in dates]
    if any(max(days) - min(days) < 7 for days in ([d.day for d in dates], from_end)):
        yield [12 * d.year + d.month for d in dates]


def _elapsed_positions(labels: List[Any]) -> Iterator[List[int]]:
    """Exact elapsed time of dates, times or timedeltas, then their calendar readings."""
    from diff_diff.pretrends import _elapsed_ns

    ticks = [_elapsed_ns(t) for t in labels]
    if any(t is None for t in ticks) or len({t[0] for t in ticks if t is not None}) > 1:
        return
    yield [t[1] for t in ticks if t is not None]
    if ticks[0] is None or ticks[0][0] == "delta":
        return
    dates = [pd.Timestamp(t) for t in labels]
    if len({(d.hour, d.minute, d.second, d.microsecond, d.nanosecond) for d in dates}) > 1:
        return  # hours are elapsed time, not days or months, also across a clock change
    if ticks[0][0] == "aware":  # a local day with a clock change is one day
        dates = [d.tz_localize(None) for d in dates]
        yield from _elapsed_positions(dates)
    else:
        yield from _date_positions(dates)


def _period_positions(labels: List[Any]) -> Iterator[List[Any]]:
    """The ways to read ordered calendar labels as period numbers, nothing if there is none.

    Whole numbers that read as calendar codes are not compared as numbers: 202312 and 202401
    are one month apart, not 89.
    """
    if all(isinstance(t, pd.Period) for t in labels):
        yield [t.ordinal for t in labels]
        return
    if all(isinstance(t, str) for t in labels):
        try:
            labels = [int(t) for t in labels]
        except ValueError:
            yield from _iso_positions(labels)
            return
    if not all(isinstance(t, (int, float, np.number)) for t in labels) or any(
        isinstance(t, np.timedelta64) for t in labels
    ):
        yield from _elapsed_positions(labels)
        return
    if any(t != int(t) for t in labels):
        yield [float(t) for t in labels]
        return
    codes = [int(t) for t in labels]
    yield from list(_code_positions(codes)) or [codes]


def _long_steps(labels: List[Any]) -> List[Tuple[Any, Any]]:
    """Pairs of neighbouring periods that are further apart than the closest pair.

    Empty if the steps are equal in any reading of the labels, or if the labels have no
    distance (names).
    """
    gaps: List[Tuple[Any, Any]] = []
    for numbers in _period_positions(labels):
        steps = [after - before for before, after in zip(numbers, numbers[1:])]
        if min(steps) <= 0:
            continue  # not the order of the periods, or two of them in one
        # Fractions are rounded (2003.08, 2003.17), a missing period doubles the step.
        limit = min(steps) * (1.25 if isinstance(numbers[0], float) else 1)
        gaps = [(labels[i], labels[i + 1]) for i, step in enumerate(steps) if step > limit]
        if not gaps:
            break
    return gaps


def _panel_step(periods: Any) -> Tuple[Any, List[Tuple[Any, Any]]]:
    """Distance between neighbouring periods of a fit, and the longer steps if it varies.

    A fit with unevenly spaced (or unknown) periods has no common step: event times must
    then be 1 apart.
    """
    labels = sorted({t.item() if isinstance(t, np.generic) else t for t in periods or ()})
    steps = [after - before for before, after in zip(labels, labels[1:])]
    if not steps:
        return 1, []
    if min(steps) == max(steps):
        return steps[0], []
    return 1, [(labels[i], labels[i + 1]) for i, step in enumerate(steps) if step > min(steps)]


def _between_periods_hint(periods: Any, event_times: List[Any]) -> str:
    """What to do when event times of evenly spaced periods do not share one grid, or ''."""
    step, _ = _panel_step(periods)
    if len({t % step for t in event_times}) < 2:
        return ""
    hint = (
        f" The periods of this fit are {step} apart, but some cohorts have a first-treatment "
        "date between two periods, so their event times fall between those of the other "
        "cohorts. Set such a date to the first period on or after it, then fit again. In a fit "
        "with anticipation, set the date of every cohort to the first period that its treatment "
        "can affect (on or after the date minus `anticipation`), and use anticipation=0."
    )
    if min(periods) <= 0:
        hint += (
            " A first-treatment date of 0 means never treated, so first add a constant to the "
            "periods and to the dates of the treated units that makes all of them positive."
        )
    return hint


def _anticipated_changes_clause(periods: Any, event_times: Any, anticipation: Any) -> str:
    """Warning text on a varying base inside the anticipation window, or ''.

    Before the first-treatment date, a varying base compares each period with the one
    before it. From the second period of the window on, that one may be affected too.
    """
    window = int(anticipation or 0)
    step, _ = _panel_step(periods)
    changes = [e for e in sorted(event_times) if e < 0 and e - step >= -window]
    if not changes:
        return ""
    return (
        f"With anticipation={window}, the estimates at event times {changes} are changes from "
        "the period before, which may be affected already, so they can miss part of the "
        "effect, and so can bounds that use them, such as those for the default average. "
    )


def _require_neighbouring_event_times(
    pre_times: List[Any],
    post_times: List[Any],
    ref_period: Any,
    periods: Any,
    rows: Any,
    remedy: str,
) -> None:
    """Refuse event times that are not neighbours on the time axis of the fit.

    The restrictions are built by position, so each step between the event times used
    (with the reference, if there is one) must be one step of the panel. The step comes
    from ``periods``, the periods of the fit, and not from the event times that are left:
    if every second one lost its standard error, those would look evenly spaced.
    ``rows`` holds every event time that the event study lists.
    """
    # Without post-periods there is no boundary to check; ``fit`` refuses that case itself.
    around = [ref_period] if ref_period is not None and post_times else []
    used = [*pre_times, *around, *post_times]
    step, long_steps = _panel_step(periods)
    no_se = [t for t in sorted(rows) if used[0] < t < used[-1] and t not in used] if used else []
    even = all(after - before == step for before, after in zip(used, used[1:]))
    if even and not no_se:
        return

    reference = f", reference {ref_period}" if ref_period is not None else ""
    message = (
        "HonestDiD requires a consecutive event-time grid, because the Rambachan-Roth "
        "restrictions compare neighbouring periods. Event times with a usable standard "
        f"error: pre-periods {pre_times}{reference}, post-periods {post_times}."
    )
    if no_se:
        message += f" Event times {no_se} have no usable standard error (non-finite or 0)."
    # If the usable ones are neighbours, those without a standard error lie between periods.
    between = _between_periods_hint(periods, [*used, *no_se] if even else used)
    if between:
        raise ValueError(message + between)
    if not periods:
        message += (
            " This object does not record the periods of its fit, so they are taken to be 1 "
            "apart. If they are not, build it again with aggregate('event_study')."
        )
    elif long_steps:
        shown = ", ".join(f"{before} to {after}" for before, after in long_steps[:5])
        message += (
            f" The periods of the fit are not evenly spaced: {shown}. If periods are missing "
            "there, keep only periods that are evenly spaced. If none is missing (survey "
            "waves), number the periods 1, 2, 3, ... in order, in both the time and the "
            "first-treatment column, and count `anticipation` in waves. Then fit again."
        )
    else:
        on_grid = (t for t in rows if used[0] < t < used[-1] and (t - used[0]) % step == 0)
        listed = sorted({*used, *on_grid})
        absent = [f"{a} and {b}" for a, b in zip(listed, listed[1:]) if b - a > step]
        if absent:
            message += f" The event study has no event time between {', '.join(absent[:5])}."
    raise ValueError(f"{message} {remedy}" if no_se or not long_steps else message)


def _extract_calendar_container_params(
    surface: Any,
) -> Tuple[np.ndarray, np.ndarray, int, int, List[Any], List[Any], Optional[float]]:
    """Calendar-scale container branch (TWFE event-study mode, row M-010).

    Reconstructs EXACTLY the inputs the former native per-period-dict
    branch read - the authoritative pre/post partition (from the
    container's ``post_periods`` provenance, never derived positionally),
    the per-period estimates, the event-study vcov sub-block, and the
    scalar ``df_survey`` - and applies the same row filter and
    consecutive-grid validation, so the calendar route can never create a
    third behavior. Admission is provenance-gated and GEOMETRY-SCOPED:

    - ``post_periods`` provenance must be present (a hand-built calendar
      surface without the partition is rejected - the partition is not
      recoverable from ``event_time``/``is_reference``).
    - Exactly ONE reference row (the native branch never needed this
      guard - a fitted producer always has one - but containers are
      publicly constructible, and with several references the scalar
      ``reference_period`` is None and the boundary is undefined).
    - Registry geometry only: the Rambachan-Roth restriction matrices are
      built positionally around a single chronological pre/post boundary
      (Delta^SD over consecutive second differences with delta_0 = 0 at
      the boundary), so a non-suffix ``post_periods`` or a reference that
      is not the last pre-period is REJECTED rather than silently fed to
      the restriction builders. The native route does not validate
      declared partitions (a pre-existing limitation - see the REGISTRY
      HonestDiD Note and the DEFERRED.md row); this new route fails
      closed instead of reproducing that geometry.

    No unknown-provenance/base-period warning fires here: a first-party
    calendar surface with the partition provenance and a marked reference
    IS verified provenance (the native branch these surfaces replicate
    has no such warning).
    """
    if surface.source != "TwoWayFixedEffects":
        raise TypeError(
            "HonestDiD accepts calendar-scale EventStudyResults containers "
            "from the TwoWayFixedEffects event-study mode only (got "
            f"source={surface.source!r})."
        )
    if surface.post_periods is None:
        raise TypeError(
            "HonestDiD requires the calendar container's post_periods "
            "partition provenance (present on producer-built "
            "TwoWayFixedEffects event-study surfaces); a calendar surface "
            "without it cannot be partitioned into pre/post periods - the "
            "partition is not recoverable from event_time positions."
        )

    _all_labels = surface.event_time.tolist()
    if len(set(_all_labels)) != len(_all_labels):
        raise ValueError(
            "The event-study container carries duplicate event_time "
            f"labels ({_all_labels}); each horizon must appear exactly "
            "once."
        )

    ref_rows = surface.event_time[surface.is_reference].tolist()
    if len(ref_rows) != 1:
        raise ValueError(
            "HonestDiD requires exactly one reference row on a "
            f"calendar-scale container (got {sorted(ref_rows)}): the "
            "Rambachan-Roth boundary (delta_0 = 0) is defined at the "
            "single omitted reference period."
        )
    ref_period = ref_rows[0]

    # Registry geometry scoping: chronological boundary only.
    post_set = set(surface.post_periods)
    sorted_labels = _calendar_order(surface)
    n_post = len(post_set)
    is_suffix = set(sorted_labels[-n_post:]) == post_set
    pre_labels = [p for p in sorted_labels if p not in post_set]
    ref_is_last_pre = bool(pre_labels) and pre_labels[-1] == ref_period
    if not (is_suffix and ref_is_last_pre):
        raise ValueError(
            "HonestDiD requires Registry-valid chronological geometry on "
            "a calendar-scale container: post_periods must be the suffix "
            "of the sorted period grid and the reference must be the last "
            f"pre-period (got post_periods={[p for p in sorted_labels if p in post_set]}, "
            f"reference={ref_period!r}, periods={sorted_labels}). The "
            "Rambachan-Roth restrictions are built positionally over "
            "consecutive differences around a single pre/post boundary; "
            "a non-chronological declared partition is not expressible in "
            "that system (see the Methodology Registry HonestDiD Note)."
        )

    # String calendar labels (an ordered categorical states its order and is
    # exempt): chronology is unverifiable, and every
    # ordering step here (and in the FIT that produced a first-party
    # surface - the estimator sorts its calendar the same way) assumes
    # sorted() order. The Rambachan-Roth restrictions are positional over
    # consecutive periods, so a true chronology that differs from lexical
    # sorting (unpadded numeric suffixes: 'c10' sorts before 'c2') would
    # silently shift the l_vec sensitivity target - warn loudly (the
    # pretrends string-label degradation convention; stacklevel=5 as for
    # the vcov-less warning below).
    if surface._declared_categories is None and any(isinstance(t, str) for t in _all_labels):
        warnings.warn(
            "The event-study container carries STRING calendar labels; "
            "chronological order cannot be verified and is assumed to be "
            "sorted() order (the same assumption the estimator made at "
            "fit time). The Rambachan-Roth restrictions are positional "
            "over consecutive periods, so a chronology that differs from "
            "lexical sorting (e.g. unpadded numeric suffixes, where "
            "'c10' sorts before 'c2') silently shifts the sensitivity "
            "target. Use numeric, Period, or Timestamp calendar labels "
            "to make the order verifiable.",
            UserWarning,
            stacklevel=5,
        )

    # Native-branch reconstruction. Row filter mirrors the former native branch:
    # non-reference rows with finite EFFECT and finite, positive SE (the
    # native branch requires both - a NaN/Inf coefficient with a positive
    # SE must not reach the LP/optimizer).
    _by_label = {t: i for i, t in enumerate(_all_labels)}
    keep_mask = (
        (~surface.is_reference)
        & np.isfinite(surface.att)
        & np.isfinite(surface.se)
        & (surface.se > 0)
    )
    finite_labels = {t for t, k in zip(_all_labels, keep_mask) if k}

    declared_pre = [p for p in sorted_labels if p not in post_set]  # incl. reference
    declared_post = [p for p in sorted_labels if p in post_set]
    pre_estimated = [p for p in declared_pre if p in finite_labels]
    post_estimated = [p for p in declared_post if p in finite_labels]

    # Consecutive estimated horizons around the reference (the native
    # branch's positional-geometry guard, verbatim semantics: the
    # estimable grid is every non-reference row).
    _pre_grid = [p for p in declared_pre if p != ref_period]
    _post_grid = declared_post
    _pre_ok = pre_estimated == _pre_grid[len(_pre_grid) - len(pre_estimated) :]
    _post_ok = post_estimated == _post_grid[: len(post_estimated)]
    if not (_pre_ok and _post_ok):
        _dropped_pre = [p for p in _pre_grid if p not in finite_labels]
        _dropped_post = [p for p in _post_grid if p not in finite_labels]
        raise ValueError(
            "HonestDiD requires consecutive estimated horizons around "
            "the reference period: retained pre-periods must end "
            "immediately before it and retained post-periods must "
            "start immediately after it, with no interior gaps (the "
            "Rambachan-Roth restrictions are built positionally). "
            "Horizons with undefined inference (non-finite or zero "
            f"SE) break that grid here: dropped pre {_dropped_pre}, "
            f"dropped post {_dropped_post}. Only leading pre-periods "
            "and trailing post-periods can be dropped safely."
        )

    all_estimated = pre_estimated + post_estimated
    if not all_estimated:
        raise ValueError(
            "No period effects with finite estimates found. " "Cannot compute HonestDiD bounds."
        )
    if len(pre_estimated) == 0:
        raise ValueError(
            "No pre-period effects with finite estimates found. "
            "HonestDiD requires at least one identified pre-period "
            "coefficient."
        )
    if len(post_estimated) == 0:
        raise ValueError(
            "No post-period effects with finite estimates found. "
            "HonestDiD requires at least one identified post-treatment "
            "coefficient (the sensitivity target)."
        )

    # A declared calendar shows periods that no row has. Restrictions built by
    # position need equal steps between the periods they use.
    if surface._declared_categories is not None:
        # The rows are the categories that have one, in the same order.
        rows = [i for i, (_, has_row) in enumerate(surface._declared_categories) if has_row]
        used = [rows[_by_label[t]] for t in pre_estimated + [ref_period] + post_estimated]
        steps = np.diff(used)
        if np.any(steps != steps[0]):
            between = surface._declared_categories[used[0] : used[-1]]
            missing_periods = [t for t, has_row in between if not has_row]
            raise ValueError(
                "HonestDiD needs evenly spaced periods, because the Rambachan-Roth "
                "restrictions compare consecutive periods. The time column declares "
                f"periods between the ones used that have no rows: {missing_periods}. If they "
                "are not periods of this calendar, drop them with "
                "`.cat.remove_unused_categories()` and fit again."
            )
    else:
        gaps = _long_steps(pre_estimated + [ref_period] + post_estimated)
        if gaps:
            shown = ", ".join(f"{before} to {after}" for before, after in gaps[:5])
            raise ValueError(
                "HonestDiD needs evenly spaced periods, because the Rambachan-Roth "
                "restrictions compare consecutive periods. Some steps between the periods used "
                f"are longer than the shortest one: {shown}. If periods are missing there, "
                "keep only periods that are evenly spaced. If none is missing (survey waves, "
                "trading days), number the periods 0, 1, 2, ... in order. Then fit again."
            )

    beta_hat = np.array([float(surface.att[_by_label[t]]) for t in all_estimated])
    ses = [float(surface.se[_by_label[t]]) for t in all_estimated]

    # Event-study vcov sub-block via the container's explicit index
    # (mirrors the native interaction_indices lookup), hardened to the
    # relative container path's convention above: duplicate or incomplete
    # vcov_index fails loud, the extracted block passes
    # _validate_vcov_subblock with allow_singular=False (Rambachan-Roth
    # inference assumes eigenvalues bounded away from zero), and the
    # diagonal approximation is reserved for a vcov-less container, with
    # the same warning.
    ses_arr = np.asarray(ses, dtype=float)
    if surface.vcov is not None and surface.vcov_index is not None:
        vcov_labels = list(surface.vcov_index.tolist())
        if len(set(vcov_labels)) != len(vcov_labels):
            raise ValueError(
                "The event-study container's vcov_index carries duplicate "
                f"labels ({vcov_labels}); the covariance sub-block is "
                "ambiguous."
            )
        missing = [t for t in all_estimated if t not in vcov_labels]
        if missing:
            raise ValueError(
                f"The event-study container's vcov_index is missing "
                f"retained horizon(s) {missing}; cannot extract the "
                f"covariance sub-block. Available index: {vcov_labels}."
            )
        idx = [vcov_labels.index(t) for t in all_estimated]
        sigma = _validate_vcov_subblock(
            np.asarray(surface.vcov, dtype=float)[np.ix_(idx, idx)],
            ses_arr,
            "HonestDiD",
            allow_singular=False,
        )
    else:
        # stacklevel=5: one frame deeper than the relative container
        # path's identical warning (this helper is dispatched from
        # _extract_container_params).
        warnings.warn(
            "Event-study container carries no full covariance matrix; "
            "using a diagonal approximation from the stored standard "
            "errors. Cross-event-time covariance is unavailable on this "
            "surface.",
            UserWarning,
            stacklevel=5,
        )
        sigma = np.diag(ses_arr**2)

    return (
        beta_hat,
        sigma,
        len(pre_estimated),
        len(post_estimated),
        pre_estimated,
        post_estimated,
        surface.df_survey,
    )


def _extract_container_params(
    surface: Any,
) -> Tuple[np.ndarray, np.ndarray, int, int, List[Any], List[Any], Optional[float]]:
    """Container branch of ``_extract_event_study_params``.

    Consumes the unified ``EventStudyResults`` surface produced by
    ``CallawaySantAnnaResults.aggregate('event_study')``,
    ``DMLDiDResults.aggregate('event_study')`` (row M-093 amendment; same
    staggered ATT(g,t) payload and semantics as CS), or
    ``StackedDiDResults.aggregate('event_study')`` (row M-024; Stacked
    containers require ``kappa_pre >= 2`` so estimated pre-periods
    exist, and a non-singular FULL retained event-study covariance
    (the pre+post sub-block, per Rambachan-Roth's Assumption 3) - honest
    validates with ``allow_singular=False``, so keep ``kappa_pre`` small
    relative to the cluster count). Admission is SOURCE-SCOPED:
    containers from other producers are rejected rather than silently
    admitted - widening is a per-estimator methodology decision in each
    estimator's own ``aggregate()`` migration (row M-093), not a side
    effect of the container existing. dCDH containers in particular are
    rejected BY DESIGN: their ``l1_first_switch`` placebo rows need the
    native dCDH branch's mandatory reinterpretation warning and
    consecutive-horizon trimming.
    """
    import warnings

    # Calendar-scale surfaces (the TWFE event-study mode, row M-010) route
    # into the native-branch reconstruction - the relative-scale arithmetic
    # below (anticipation cutoffs, ref-gap literals) never applies to
    # calendar labels.
    if surface.time_scale == "calendar":
        return _extract_calendar_container_params(surface)

    if surface.source not in (
        "CallawaySantAnnaResults",
        "StackedDiDResults",
        "DMLDiDResults",
    ):
        raise TypeError(
            "HonestDiD accepts EventStudyResults containers produced by "
            "CallawaySantAnnaResults.aggregate('event_study'), "
            "DMLDiDResults.aggregate('event_study'), "
            "StackedDiDResults.aggregate('event_study'), or the "
            "TwoWayFixedEffects event-study mode (calendar-scale "
            "surfaces) only "
            f"(got source={surface.source!r}). For other estimators pass "
            "the native results object where supported "
            "(CallawaySantAnnaResults or "
            "ChaisemartinDHaultfoeuilleResults); "
            "EfficientDiDResults, ImputationDiDResults and "
            "ContinuousDiDResults containers are rejected BY DESIGN "
            "(their surfaces carry no joint event-study covariance - "
            "per-horizon SEs only - and ContinuousDiD's binarized bins "
            "additionally carry no reference-period normalization "
            "unless base_period='universal'; see the REGISTRY EfficientDiD, ImputationDiD and "
            "ContinuousDiD Notes); TwoStageDiDResults "
            "container is not supported: no normalization is "
            "derived - analytical fits carry the joint Gardner-GMM "
            "covariance, but the pre-period coefficients are stage-1 "
            "residual means, not contrasts against a reference period as "
            "HonestDiD's delta_0=0 arithmetic requires (see the REGISTRY "
            "TwoStageDiD Note); "
            "HeterogeneousAdoptionDiDEventStudyResults container "
            "is not supported: it has no joint cross-horizon "
            "covariance (per-horizon independent sandwiches only) - its coefficients ARE reference-normalized "
            "(each horizon differences against the F-1 anchor), but the "
            "anchor row itself is omitted from the container (its "
            "coefficient is identically zero and the WAS is not "
            "identified there), so no reference row exists for the "
            "consumer grid (see the REGISTRY HeterogeneousAdoptionDiD "
            "Note)."
        )
    _producer = surface.source.replace("Results", "")
    if surface.time_scale != "relative":
        raise TypeError(
            "HonestDiD requires a relative-time event-study container; "
            f"got time_scale={surface.time_scale!r}."
        )

    # Common-reference guard: reference_event_times is the producer's
    # cohort-level normalization-base provenance. More than one entry
    # means the coefficients were normalized against DIFFERENT bases
    # (CS universal on a gapped grid) - including the layout where one
    # cohort's base OVERLAPS another cohort's estimated horizon, which
    # no is_reference row marks. Mirrors the native CS branch. A
    # universal container WITHOUT the field (hand-built - CS-produced
    # containers always record it) cannot be verified: warn fail-safe
    # rather than fail open silently.
    _ref_e = surface.reference_event_times
    if _ref_e is None and surface.base_period == "universal":
        warnings.warn(
            f"This {_producer} event-study container carries no "
            "reference_event_times provenance, so a common reference "
            "period cannot be verified (a universal base on a gapped "
            "time grid may mix cohort-specific bases). Producer-built "
            "containers record it - re-aggregate from the fitted "
            "results object.",
            UserWarning,
            stacklevel=4,
        )
    if _ref_e is not None and len(set(_ref_e)) > 1:
        raise ValueError(
            "HonestDiD requires event-study coefficients normalized "
            "against one common reference period, but this "
            f"{_producer} container records DISTINCT normalization bases "
            f"at event times {sorted(set(_ref_e))}. Coefficients "
            "normalized against different bases are not jointly "
            "interpretable under Rambachan-Roth's delta_0 = 0 "
            "normalization."
            + (
                _between_periods_hint(surface._time_periods, list(_ref_e))
                or " For CallawaySantAnna and DMLDiD this arises "
                "from base_period='universal' on a gapped time grid - "
                "re-estimate on a consecutive (ungapped) time grid so every "
                "cohort's base falls at the same event time."
            )
        )

    # Universal-base interpretation warning. Fail-safe: a container with
    # base_period=None (unknown provenance, e.g. hand-built) cannot be
    # verified, so it warns too. CS-produced containers always carry the
    # real value.
    if surface.base_period != "universal":
        provenance_clause = (
            "This container carries no base_period provenance, so the "
            "base-period regime cannot be verified. "
            if surface.base_period is None
            else "With base_period='varying', pre-treatment coefficients "
            "use consecutive comparisons (not a common reference period), "
            "which changes the meaning of the parallel trends restriction. "
            + _anticipated_changes_clause(
                surface._time_periods, surface.event_time.tolist(), surface.anticipation
            )
        )
        # Remedy is producer-conditional: CallawaySantAnna and DMLDiD
        # expose a base_period knob (StackedDiD is single-reference by
        # construction and always records "universal", so a Stacked-sourced
        # container can only land here hand-built/modified).
        _bp_producer = {
            "CallawaySantAnnaResults": "CallawaySantAnna",
            "DMLDiDResults": "DMLDiD",
        }.get(surface.source)
        remedy_clause = (
            f"Re-run with {_bp_producer}(base_period='universal') for "
            "methodologically valid HonestDiD bounds."
            if _bp_producer is not None
            else "Rebuild the container from the fitted results object "
            "(producer-built containers record the true regime)."
        )
        warnings.warn(
            f"HonestDiD sensitivity analysis on {_producer} results "
            "requires a universal (common-reference) base for valid "
            "interpretation. " + provenance_clause + remedy_clause,
            UserWarning,
            stacklevel=4,
        )

    # Row filter: is_reference (the same marker the fit-time dict carries since 4.0);
    # non-finite-SE rows (genuinely non-estimable horizons) drop exactly as
    # the fit-time branch drops them. se == 0 rows drop too: safe_inference
    # treats a zero SE as undefined inference (NaN t/p/CI), and admitting
    # such a row here would launder undefined source inference into finite
    # sensitivity bounds (mirrors the native CS branch and pretrends).
    # Containers are publicly constructible: duplicate event-time labels
    # would make every label-keyed subset below ambiguous.
    _all_labels = surface.event_time.tolist()
    if len(set(_all_labels)) != len(_all_labels):
        raise ValueError(
            "The event-study container carries duplicate event_time "
            f"labels ({_all_labels}); each horizon must appear exactly "
            "once."
        )

    keep = (~surface.is_reference) & np.isfinite(surface.se) & (surface.se > 0)

    # Withheld-inference transparency (row M-024, StackedDiD admission):
    # a retained row with finite se but non-finite p_value means the
    # producer withheld/never computed its per-row inference (StackedDiD's
    # hc2_bm BM-DOF fail-close and replicate-undefined designs both emit
    # this shape; a hand-built container can too). The bounds below
    # consume only the point estimates and covariance - both valid - so
    # the row is ADMITTED, with a warning so the withheld state is never
    # silently laundered. Shape-descriptive by design: the container
    # cannot prove WHY the producer withheld it. Source-scoped to Stacked
    # so no CS-path behavior changes (CS replicate-undefined containers
    # keep their pinned silent fail-close via df_survey=0.0).
    if surface.source == "StackedDiDResults":
        _withheld = keep & ~np.isfinite(surface.p_value)
        if bool(np.any(_withheld)):
            warnings.warn(
                "This container carries non-reference rows whose stored "
                "per-row inference is withheld/undefined (finite se, "
                "non-finite p_value) at event times "
                f"{surface.event_time[_withheld].tolist()}; results are "
                "computed from the point estimates and covariance alone, "
                "using this consumer's own reference distribution.",
                UserWarning,
                stacklevel=4,
            )

    rel_times = [t for t, k in zip(surface.event_time.tolist(), keep) if k]

    ref_rows = surface.event_time[surface.is_reference].tolist()
    if len(ref_rows) > 1:
        # No route recommendation here: the native-results path picks the
        # first is_reference marker and then fails its own consecutive-grid
        # validation on the same gapped layout, so pointing users there
        # would be a dead end.
        raise ValueError(
            "HonestDiD cannot consume an event-study container with "
            f"multiple reference rows ({sorted(ref_rows)}): its "
            "consecutive-grid contract is defined around a single omitted "
            "reference. For CallawaySantAnna and DMLDiD, multiple references "
            "arise from base_period='universal' on a gapped time grid, where "
            "each cohort's positional base is its own reference-only "
            "horizon - re-estimate on a consecutive (ungapped) time grid "
            "so a single common reference is materialized."
        )
    ref_period = ref_rows[0] if ref_rows else None

    if ref_period is not None:
        pre_times = sorted(t for t in rel_times if t < ref_period)
        post_times = sorted(t for t in rel_times if t > ref_period)
    else:
        # No reference row (varying base): the anticipation window
        # [e = -k, -1] carries anticipated TREATMENT effects (REGISTRY
        # anticipation contract; pretrends applies the same cutoff), so
        # the clean pre-period set is e < -k and beta_post starts at -k.
        # Splitting at 0 would misclassify anticipated effects as
        # pre-trend coefficients. Mirrors the native CS branch.
        _post_start = -int(surface.anticipation or 0)
        pre_times = sorted(t for t in rel_times if t < _post_start)
        post_times = sorted(t for t in rel_times if t >= _post_start)

    if len(pre_times) == 0:
        raise ValueError(
            "No pre-period effects with finite estimates found in the "
            "event-study container. HonestDiD requires at least one "
            "identified pre-period coefficient."
        )

    # Remedy is producer-conditional: balance_e is CS aggregation
    # machinery; StackedDiD's aggregate() has no balance_e level
    # (its kappa trimming already balances retained windows), so
    # recommending it there would point at a non-existent recovery.
    _require_neighbouring_event_times(
        pre_times,
        post_times,
        ref_period,
        surface._time_periods,
        _all_labels,
        (
            "Ensure all event-study periods have valid estimates, "
            "or use balance_e to restrict to a balanced subset."
            if surface.source in ("CallawaySantAnnaResults", "DMLDiDResults")
            else "Ensure all event-study periods have valid estimates "
            "(for StackedDiD, an interior horizon with a non-finite SE "
            "indicates a rank-dropped event-time column - inspect the "
            "fit's rank_deficient_action warnings)."
        ),
    )

    # beta_hat/sigma are subset in EXPLICIT [sorted pre; sorted post]
    # order: the fit-side Rambachan-Roth split takes the first num_pre
    # entries as beta_pre, and a hand-built container's rows need not
    # arrive sorted - row-order subsetting would silently misalign the
    # coefficient blocks and the covariance.
    _row_of = {t: i for i, t in enumerate(surface.event_time.tolist())}
    ordered_times = list(pre_times) + list(post_times)
    idx_ordered = np.asarray([_row_of[t] for t in ordered_times], dtype=int)
    beta_hat = np.asarray(surface.att[idx_ordered], dtype=float)
    ses = np.asarray(surface.se[idx_ordered], dtype=float)

    if surface.vcov is not None and surface.vcov_index is not None:
        vcov_labels = list(surface.vcov_index.tolist())
        if len(set(vcov_labels)) != len(vcov_labels):
            raise ValueError(
                "The event-study container's vcov_index carries duplicate "
                f"labels ({vcov_labels}); the covariance sub-block is "
                "ambiguous."
            )
        missing = [t for t in ordered_times if t not in vcov_labels]
        if missing:
            # A SUPPLIED covariance whose index omits a retained horizon is
            # inconsistent - fail loud rather than silently degrading to a
            # diagonal approximation (the pretrends helper's convention;
            # diagonal fallback is reserved for vcov is None).
            raise ValueError(
                f"The event-study container's vcov_index is missing "
                f"retained horizon(s) {missing}; cannot extract the "
                f"covariance sub-block. Available index: {vcov_labels}."
            )
        idx = [vcov_labels.index(t) for t in ordered_times]
        # allow_singular=False: Rambachan-Roth inference assumes covariance
        # eigenvalues bounded away from zero (PreTrendsPower passes the
        # default True: its NIS form keeps its documented singular handling,
        # and its Wald form refuses a numerically singular block itself).
        sigma = _validate_vcov_subblock(
            surface.vcov[np.ix_(idx, idx)], ses, "HonestDiD", allow_singular=False
        )
    else:
        # Container-specific message: a vcov-less container has several
        # documented causes (bootstrap/replicate overrides, producers that
        # record no matrix) - do not attribute it to bootstrap.
        warnings.warn(
            "Event-study container carries no full covariance matrix; "
            "using a diagonal approximation from the stored standard "
            "errors. Cross-event-time covariance is unavailable on this "
            "surface.",
            UserWarning,
            stacklevel=4,
        )
        sigma = np.diag(ses**2)

    # Scalar df provenance threaded by the builder - exact fit-time parity,
    # including the replicate-undefined 0.0 sentinel.
    return (
        beta_hat,
        sigma,
        len(pre_times),
        len(post_times),
        pre_times,
        post_times,
        surface.df_survey,
    )


def _single_period_label(results: Any, period: Any) -> str:
    """Name the one period an ``l_vec`` selects; on-impact only where treatment starts.

    The first tested effect is not always the onset: with ``anticipation=k`` it is event
    time ``-k``, and a horizon without a standard error is left out.
    """
    from diff_diff.chaisemartin_dhaultfoeuille_results import ChaisemartinDHaultfoeuilleResults
    from diff_diff.results_base import EventStudyResults, _calendar_order

    unit, onset = "event time", 0
    if isinstance(results, ChaisemartinDHaultfoeuilleResults):
        unit, onset = "horizon", 1  # dCDH counts the first period of the switch as 1
    elif isinstance(results, EventStudyResults) and results.time_scale == "calendar":
        unit = "period"
        declared = set(results.post_periods or ())
        onset = next((p for p in _calendar_order(results) if p in declared), None)
    return f"Effect at {unit} {period}" + (" (on-impact)" if period == onset else "")


def _warn_left_out(results: Any, pre_periods: List[Any], post_periods: List[Any]) -> List[Any]:
    """Post-treatment event times with an estimate that ``post_periods`` does not hold.

    Warns, for every input alike, about those without a usable standard error. (Chaisemartin-
    D'Haultfoeuille fits also lose horizons behind such a one, with a warning of their own.)
    """
    from diff_diff.results_base import EventStudyResults

    def estimated(rows: Any) -> Dict[Any, bool]:
        """Whether each row with a finite estimate has a usable standard error."""
        return {t: bool(np.isfinite(se) and se > 0) for t, att, se in rows if np.isfinite(att)}

    def cells(effects: Dict[Any, Dict[str, Any]]) -> Any:
        return ((h, d.get("effect", np.nan), d.get("se", np.nan)) for h, d in effects.items())

    after, extra, lags = None, "", {}
    if not isinstance(results, EventStudyResults):
        rows = estimated(cells(results.event_study_effects))
        lags = estimated(cells(getattr(results, "placebo_event_study", None) or {}))
    else:
        rows = estimated(zip(results.event_time.tolist(), results.att, results.se))
        after = results.post_periods  # calendar periods: the declared ones
    left_out = [
        t
        for t in (rows if after is not None else sorted(rows))
        if t not in post_periods and (t in after if after is not None else t > post_periods[-1])
    ]
    word = "horizon" if after is None else "period"
    names = [f"{word} {t}" for t in left_out if not rows[t]]
    lag_names = [f"placebo lag {-h}" for h in sorted(lags, reverse=True) if not lags[h]]
    if lag_names:
        extra = f", with pre-periods {pre_periods}"
    if _WARN_LEAVES_OUT.get() and names + lag_names:
        warnings.warn(
            f"{_LEAVES_OUT} {', '.join(names + lag_names)}: estimated, but without a standard "
            f"error. The analysis keeps the effects at {word}s {post_periods} only (the default "
            f"target is their equal-weight average, and l_vec has one weight for each){extra}.",
            UserWarning,
            stacklevel=stacklevel_outside_package(),
        )
    return left_out


def _extract_event_study_params(
    results: Any,
) -> Tuple[np.ndarray, np.ndarray, int, int, List[Any], List[Any], Optional[float]]:
    """
    Extract event study parameters from results objects.

    Parameters
    ----------
    results : CallawaySantAnnaResults, ChaisemartinDHaultfoeuilleResults, or EventStudyResults
        Estimation results with event study structure, or the unified
        event-study container produced by
        ``CallawaySantAnnaResults.aggregate('event_study')``,
        ``DMLDiDResults.aggregate('event_study')``, or
        ``StackedDiDResults.aggregate('event_study')`` (CS-, DML-, and
        Stacked-sourced containers only; see
        ``_extract_container_params``. Stacked containers need
        ``kappa_pre >= 2`` so estimated pre-periods exist).

    Returns
    -------
    beta_hat : np.ndarray
        Vector of event study coefficients (pre + post periods).
    sigma : np.ndarray
        Variance-covariance matrix of coefficients.
    num_pre_periods : int
        Number of pre-treatment periods.
    num_post_periods : int
        Number of post-treatment periods.
    pre_periods : list
        Pre-period identifiers.
    post_periods : list
        Post-period identifiers.
    df_survey : float or None
        Survey degrees of freedom for t-distribution inference
        (``0.0`` = replicate design with undefined df).
    """
    from diff_diff.design import _PLACEBO_ESTIMAND, DesignDiagnosisResults
    from diff_diff.results_base import EventStudyResults

    if isinstance(results, DesignDiagnosisResults):
        raise ValueError(
            "This is a design diagnosis from diagnose_design: it holds placebo "
            "draws, not an estimate of an effect, so HonestDiD bounds on it "
            "have no meaning. To plan a sensitivity analysis from it, use "
            "HonestDiD.power_by_M (the diagnosis must have been run with "
            "event_study=True); PreTrendsPower accepts it for planned "
            "pre-trend power."
        )
    if isinstance(results, EventStudyResults):
        if results.estimand == _PLACEBO_ESTIMAND:
            raise ValueError(
                "This is a placebo event study from diagnose_design(..., "
                "event_study=True): its coefficients are means over placebo "
                "draws, not estimates of an effect, so HonestDiD bounds on it "
                "have no meaning. To plan a sensitivity analysis from it, use "
                "HonestDiD.power_by_M; PreTrendsPower accepts this object for "
                "planned pre-trend power."
            )
        return _extract_container_params(results)

    # Try CallawaySantAnnaResults
    try:
        from diff_diff.staggered import CallawaySantAnnaResults

        if isinstance(results, CallawaySantAnnaResults):
            if results.event_study_effects is None:
                raise ValueError(
                    f"{type(results).__name__} must have event_study_effects "
                    "for HonestDiD. Pass the post-fit container "
                    "(compute_honest_did(results.aggregate('event_study')))"
                    " instead."
                )

            # Common-reference guard, mirroring the container branch:
            # multiple distinct cohort base event times = coefficients
            # normalized against different bases (gapped universal
            # grid, including the overlapped-base layout no
            # reference-only row marks). Provenance-less universal
            # results (pre-3.9 pickles, replace()-stripped copies)
            # must not FAIL OPEN: derive the bases from the
            # materialized reference cells; warn fail-safe when even
            # those are absent.
            _ref_e = getattr(results, "reference_event_times", None)
            if _ref_e is None and getattr(results, "base_period", None) == "universal":
                _gte = getattr(results, "group_time_effects", None) or {}
                _derived = {t - g for (g, t), _d in _gte.items() if _d.get("is_reference")}
                if _derived:
                    _ref_e = tuple(sorted(_derived))
                else:
                    import warnings

                    warnings.warn(
                        "This CallawaySantAnna base_period='universal' "
                        "result carries no reference_event_times "
                        "provenance and no materialized reference "
                        "cells, so a common reference period cannot "
                        "be verified (a gapped time grid may mix "
                        "cohort-specific bases). Re-fit with the "
                        "current version to record provenance.",
                        UserWarning,
                        stacklevel=4,
                    )
            if _ref_e is not None and len(set(_ref_e)) > 1:
                raise ValueError(
                    "HonestDiD requires event-study coefficients "
                    "normalized against one common reference period, "
                    "but this CallawaySantAnna base_period='universal' "
                    "fit selected cohort-specific positional bases at "
                    f"event times {sorted(set(_ref_e))}. A cohort's base "
                    "can then overlap "
                    "another cohort's estimated horizon, so the "
                    "coefficients are normalized against different "
                    "bases and are not jointly interpretable under "
                    "Rambachan-Roth's delta_0 = 0 normalization."
                    + (
                        _between_periods_hint(results.time_periods, list(_ref_e))
                        or " This arises on a gapped time grid. "
                        "Re-estimate on a consecutive (ungapped) time grid "
                        "so every cohort's base falls at the same event "
                        "time."
                    )
                )

            # Warn if not using universal base period (R's HonestDiD requires it)
            if getattr(results, "base_period", "universal") != "universal":
                import warnings

                warnings.warn(
                    "HonestDiD sensitivity analysis on CallawaySantAnna results "
                    "requires base_period='universal' for valid interpretation. "
                    "With base_period='varying', pre-treatment coefficients use "
                    "consecutive comparisons (not a common reference period), "
                    "which changes the meaning of the parallel trends restriction. "
                    + _anticipated_changes_clause(
                        results.time_periods,
                        results.event_study_effects,
                        getattr(results, "anticipation", 0),
                    )
                    + "Re-run with CallawaySantAnna(base_period='universal') for "
                    "methodologically valid HonestDiD bounds.",
                    UserWarning,
                    stacklevel=3,
                )

            # Extract event study effects by relative time
            # Filter out normalization constraints (the ``is_reference`` row;
            # 4.0, row M-093 - the n_groups==0 sentinel is retired), non-finite
            # SEs, and zero SEs (safe_inference treats se <= 0 as undefined
            # inference - admitting such a row would launder NaN source
            # inference into finite sensitivity bounds; mirrors pretrends).
            event_effects = {
                t: data
                for t, data in results.event_study_effects.items()
                if not data.get("is_reference", False)
                and np.isfinite(data.get("se", np.nan))
                and float(data.get("se", 0.0)) > 0
            }
            rel_times = sorted(event_effects.keys())

            # Infer the omitted reference period from the normalization
            # marker _aggregate_event_study writes for the universal base:
            # the ``is_reference`` row with effect=0.0 and se=NaN. Empty bins
            # with NaN effect carry no marker and are never a reference.
            ref_period = None
            for t, data in results.event_study_effects.items():
                if (
                    data.get("is_reference", False)
                    and data.get("effect", None) == 0.0
                    and not np.isfinite(data.get("se", 0.0))
                ):
                    ref_period = t
                    break

            if ref_period is not None:
                # Universal base: split relative to the reference period
                pre_times = [t for t in rel_times if t < ref_period]
                post_times = [t for t in rel_times if t > ref_period]
            else:
                # Varying base or no reference marker: the anticipation
                # window [e = -k, -1] carries anticipated TREATMENT
                # effects (REGISTRY anticipation contract; pretrends
                # applies the same cutoff), so the clean pre-period set
                # is e < -k and beta_post starts at -k. Splitting at 0
                # would misclassify anticipated effects as pre-trend
                # coefficients. Mirrors the container branch.
                _post_start = -int(getattr(results, "anticipation", 0) or 0)
                pre_times = [t for t in rel_times if t < _post_start]
                post_times = [t for t in rel_times if t >= _post_start]

            if len(pre_times) == 0:
                raise ValueError(
                    "No pre-period effects with finite estimates found in "
                    "CallawaySantAnna event study. HonestDiD requires at "
                    "least one identified pre-period coefficient."
                )

            effects = []
            ses = []
            for t in rel_times:
                effects.append(event_effects[t]["effect"])
                ses.append(event_effects[t]["se"])

            beta_hat = np.array(effects)

            # Use full event-study VCV if available (Phase 7d),
            # otherwise fall back to diagonal from SEs
            if hasattr(results, "event_study_vcov") and results.event_study_vcov is not None:
                vcov = results.event_study_vcov
                # VCV is indexed by the aggregated event times (stored in
                # event_study_vcov_index), NOT by event_study_effects keys
                # (which may include an injected reference period).
                # Subset to match the surviving rel_times.
                vcov_index = getattr(results, "event_study_vcov_index", None)
                if vcov_index is not None and len(rel_times) < len(vcov_index):
                    idx = [vcov_index.index(t) for t in rel_times if t in vcov_index]
                    if len(idx) == len(rel_times):
                        sigma = vcov[np.ix_(idx, idx)]
                    else:
                        sigma = np.diag(np.array(ses) ** 2)
                elif vcov.shape[0] == len(rel_times):
                    sigma = vcov
                else:
                    sigma = np.diag(np.array(ses) ** 2)
                # Same integrity contract as the container route
                # (_extract_container_params): finite, symmetric,
                # diagonal == se**2, and allow_singular=False because
                # Rambachan-Roth inference assumes covariance eigenvalues
                # bounded away from zero. A few-PSU fit (fewer clusters
                # than horizons) stores a singular matrix on both the
                # analytical and the bootstrap path, so it fails loud
                # here exactly as results.aggregate('event_study') does.
                sigma = _validate_vcov_subblock(
                    sigma, np.asarray(ses, dtype=float), "HonestDiD", allow_singular=False
                )
            else:
                # No full VCV available. A bootstrap fit carries the
                # covariance of its event-study draws instead of the
                # analytical VCV, except when n_bootstrap does not exceed
                # the number of event times (singular by construction) or
                # a draw is non-finite.
                if hasattr(results, "bootstrap_results") and results.bootstrap_results is not None:
                    import warnings

                    warnings.warn(
                        "HonestDiD on bootstrap-fitted CallawaySantAnna results "
                        "uses a diagonal covariance matrix (no covariance of the "
                        "event-study bootstrap draws is available: n_bootstrap "
                        "does not exceed the number of event times, or a draw is "
                        "non-finite). For full covariance structure, increase "
                        "n_bootstrap or use analytical SEs (n_bootstrap=0).",
                        UserWarning,
                        stacklevel=4,
                    )
                sigma = np.diag(np.array(ses) ** 2)

            _require_neighbouring_event_times(
                pre_times,
                post_times,
                ref_period,
                results.time_periods,
                results.event_study_effects,
                "Ensure all event-study periods have valid estimates, "
                "or use balance_e to restrict to a balanced subset.",
            )

            # Extract inference df via the shared precedence helper
            # (``survey_metadata.df_survey`` -> replicate 0.0 sentinel
            # -> ``df_inference`` fallback carrier) - the same order the
            # calendar branch uses, so all branches agree.
            df_survey = resolve_inference_df(results)

            return (
                beta_hat,
                sigma,
                len(pre_times),
                len(post_times),
                pre_times,
                post_times,
                df_survey,
            )
    except ImportError:
        pass

    # Try ChaisemartinDHaultfoeuilleResults (dCDH estimator)
    try:
        from diff_diff.chaisemartin_dhaultfoeuille_results import (
            ChaisemartinDHaultfoeuilleResults,
        )

        if isinstance(results, ChaisemartinDHaultfoeuilleResults):
            import warnings

            warnings.warn(
                "HonestDiD on dCDH results uses DID^{pl}_l placebo "
                "estimates as pre-period coefficients, not standard "
                "event-study pre-treatment coefficients. The Rambachan-"
                "Roth restrictions bound violations of the parallel "
                "trends assumption underlying the dCDH placebo "
                "estimand. This is a library extension; interpretation "
                "differs from canonical event-study HonestDiD.",
                UserWarning,
                stacklevel=3,
            )

            if results.placebo_event_study is None:
                raise ValueError(
                    "ChaisemartinDHaultfoeuilleResults must have placebo_event_study "
                    "for HonestDiD. Re-run ChaisemartinDHaultfoeuille.fit() with "
                    "L_max >= 1 to compute multi-horizon placebos."
                )
            if results.event_study_effects is None:
                raise ValueError(
                    "ChaisemartinDHaultfoeuilleResults must have event_study_effects "
                    "for HonestDiD."
                )

            # Filter for finite, strictly positive SEs in both surfaces
            # (se <= 0 = undefined inference per safe_inference; a zero
            # row would enter Sigma with zero variance and launder NaN
            # source inference into finite bounds - mirrors the calendar, CS
            # and container branches and pretrends).
            placebo_finite = {
                h: data
                for h, data in results.placebo_event_study.items()
                if np.isfinite(data.get("se", np.nan)) and float(data.get("se", 0.0)) > 0
            }
            effects_finite = {
                h: data
                for h, data in results.event_study_effects.items()
                if np.isfinite(data.get("se", np.nan)) and float(data.get("se", 0.0)) > 0
            }

            pre_times = sorted(placebo_finite.keys())  # -P, ..., -1
            post_times = sorted(effects_finite.keys())  # 1, ..., L_max

            def _withheld(rows: Dict[int, Dict[str, Any]]) -> str:
                """Why the fit reports no standard error for the first such row."""
                notes = [
                    (h, rows[h]["inference_note"]) for h in rows if "inference_note" in rows[h]
                ]
                return f" At horizon {notes[0][0]}: {notes[0][1]}." if notes else ""

            if len(pre_times) == 0:
                raise ValueError(
                    "No placebo horizons with finite SEs found in dCDH results. "
                    "HonestDiD requires at least one identified pre-period "
                    "coefficient." + _withheld(results.placebo_event_study)
                )
            if len(post_times) == 0:
                raise ValueError(
                    "No event study horizons with finite SEs found in dCDH results. "
                    "HonestDiD requires at least one post-period coefficient."
                    + _withheld(results.event_study_effects)
                )

            # Consecutiveness check: more permissive than CS because withheld
            # standard errors and trends_nonparam support-trimming leave gaps.
            # Filter to the largest consecutive block spanning the -1/+1
            # boundary; warn about dropped horizons.
            def _largest_consecutive_block(times, boundary_val, rows):
                """Find largest consecutive block containing boundary_val."""
                if not times:
                    return []
                if boundary_val not in times:
                    raise ValueError(
                        f"HonestDiD requires horizon {boundary_val} in "
                        f"the dCDH "
                        f"{'placebo' if boundary_val < 0 else 'event study'}"
                        f" surface, but it was removed by finite-SE "
                        f"filtering. Retained horizons: {times}. Ensure "
                        f"horizon {boundary_val} has a finite SE."
                        + _withheld({boundary_val: rows.get(boundary_val, {})})
                    )
                # Expand outward from boundary_val
                block = [boundary_val]
                idx = times.index(boundary_val)
                # Expand left
                for i in range(idx - 1, -1, -1):
                    if times[i] == block[0] - 1:
                        block.insert(0, times[i])
                    else:
                        break
                # Expand right
                for i in range(idx + 1, len(times)):
                    if times[i] == block[-1] + 1:
                        block.append(times[i])
                    else:
                        break
                return block

            pre_consec = _largest_consecutive_block(pre_times, -1, results.placebo_event_study)
            post_consec = _largest_consecutive_block(post_times, 1, results.event_study_effects)

            dropped_pre = set(pre_times) - set(pre_consec)
            dropped_post = set(post_times) - set(post_consec)

            if dropped_pre or dropped_post:
                import warnings

                dropped = sorted(dropped_pre | dropped_post)
                warnings.warn(
                    f"HonestDiD requires a consecutive event-time grid. "
                    f"Dropping non-consecutive horizons {dropped} from dCDH "
                    f"results. A horizon in between has no standard error, or "
                    f"trends_nonparam support-trimming removed it. Retained: "
                    f"pre={pre_consec}, post={post_consec}.",
                    UserWarning,
                    stacklevel=3,
                )
                pre_times = pre_consec
                post_times = post_consec

            if len(pre_times) == 0 or len(post_times) == 0:
                raise ValueError(
                    "After filtering for consecutive horizons, no pre- or "
                    "post-periods remain. Cannot compute HonestDiD bounds."
                )

            # Build beta_hat and sigma (diagonal - no full VCV for dCDH)
            effects = []
            ses = []
            for h in pre_times:
                effects.append(placebo_finite[h]["effect"])
                ses.append(placebo_finite[h]["se"])
            for h in post_times:
                effects.append(effects_finite[h]["effect"])
                ses.append(effects_finite[h]["se"])

            beta_hat = np.array(effects)
            sigma = np.diag(np.array(ses) ** 2)

            # Extract inference df via the shared precedence helper
            # (``survey_metadata.df_survey`` -> replicate 0.0 sentinel
            # -> ``df_inference`` fallback carrier) - the same order the
            # calendar branch uses, so all branches agree.
            df_survey = resolve_inference_df(results)
            if isinstance(results.event_study_df, dict):
                # The bounds combine these rows, so the smallest
                # of their df governs them.
                keys = [*pre_times, *post_times]
                df_survey = min(results.event_study_df.get(h, 0.0) for h in keys)

            return (
                beta_hat,
                sigma,
                len(pre_times),
                len(post_times),
                pre_times,
                post_times,
                df_survey,
            )
    except ImportError:
        pass

    raise TypeError(
        f"Unsupported results type: {type(results)}. "
        "Expected CallawaySantAnnaResults, "
        "ChaisemartinDHaultfoeuilleResults, or an EventStudyResults "
        "container (the TwoWayFixedEffects event-study mode, "
        "CallawaySantAnnaResults.aggregate('event_study'), "
        "DMLDiDResults.aggregate('event_study'), "
        "or StackedDiDResults.aggregate('event_study'))."
    )


def _construct_A_sd(num_pre_periods: int, num_post_periods: int) -> np.ndarray:
    """
    Construct constraint matrix for smoothness (second differences).

    Builds the matrix A such that A @ delta gives the second differences,
    accounting for the normalization delta_0 = 0 at the pre-post boundary.

    The delta vector is [delta_{-T}, ..., delta_{-1}, delta_1, ..., delta_{Tbar}]
    (delta_0 = 0 is omitted). Second differences at the boundary use delta_0 = 0:
      t=-1: delta_{-2} - 2*delta_{-1} + 0  (if num_pre >= 2)
      t= 0: delta_{-1} + delta_1           (bridge constraint, always present)
      t= 1: 0 - 2*delta_1 + delta_2        (if num_post >= 2)

    Parameters
    ----------
    num_pre_periods : int
        Number of pre-treatment periods (T).
    num_post_periods : int
        Number of post-treatment periods (Tbar).

    Returns
    -------
    A : np.ndarray
        Constraint matrix of shape (n_constraints, num_pre + num_post).
        n_constraints = num_pre + num_post - 1 for sufficient periods,
        accounting for the delta_0 = 0 boundary.
    """
    T = num_pre_periods
    Tbar = num_post_periods
    total = T + Tbar

    if total < 2:
        return np.zeros((0, total))

    rows = []

    # Pure pre-period second differences: t = -T+1, ..., -2
    # These involve delta[i-1], delta[i], delta[i+1] all in the pre-period block
    # Row i corresponds to: delta_{-(T-i)} - 2*delta_{-(T-i-1)} + delta_{-(T-i-2)}
    for i in range(T - 2):
        row = np.zeros(total)
        row[i] = 1  # delta_{t-1}
        row[i + 1] = -2  # delta_t
        row[i + 2] = 1  # delta_{t+1}
        rows.append(row)

    # Boundary constraint at t = -1: delta_{-2} - 2*delta_{-1} + delta_0
    # With delta_0 = 0: delta_{-2} - 2*delta_{-1}
    if T >= 2:
        row = np.zeros(total)
        row[T - 2] = 1  # delta_{-2}
        row[T - 1] = -2  # delta_{-1}
        # delta_0 = 0, no entry needed
        rows.append(row)

    # Bridge constraint at t = 0: delta_{-1} - 2*delta_0 + delta_1
    # With delta_0 = 0: delta_{-1} + delta_1
    if T >= 1 and Tbar >= 1:
        row = np.zeros(total)
        row[T - 1] = 1  # delta_{-1}
        row[T] = 1  # delta_1
        rows.append(row)

    # Boundary constraint at t = 1: delta_0 - 2*delta_1 + delta_2
    # With delta_0 = 0: -2*delta_1 + delta_2
    if Tbar >= 2:
        row = np.zeros(total)
        row[T] = -2  # delta_1
        row[T + 1] = 1  # delta_2
        rows.append(row)

    # Pure post-period second differences: event times t = 2, ..., Tbar-1
    # delta_{t+1} - 2*delta_t + delta_{t-1}, all within the post-period block
    for t in range(2, Tbar):
        row = np.zeros(total)
        row[T + t - 2] = 1  # delta_{t-1}
        row[T + t - 1] = -2  # delta_t
        row[T + t] = 1  # delta_{t+1}
        rows.append(row)

    if not rows:
        return np.zeros((0, total))

    return np.array(rows)


def _construct_constraints_sd(
    num_pre_periods: int, num_post_periods: int, M: float
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Construct smoothness constraint matrices for Delta^SD(M).

    Returns A, b such that delta in DeltaSD(M) iff |A @ delta| <= b.
    Accounts for delta_0 = 0 normalization at the pre-post boundary.

    Parameters
    ----------
    num_pre_periods : int
        Number of pre-treatment periods.
    num_post_periods : int
        Number of post-treatment periods.
    M : float
        Smoothness parameter (max second difference).

    Returns
    -------
    A_ineq : np.ndarray
        Inequality constraint matrix.
    b_ineq : np.ndarray
        Inequality constraint vector.
    """
    A_base = _construct_A_sd(num_pre_periods, num_post_periods)

    if A_base.shape[0] == 0:
        total = num_pre_periods + num_post_periods
        return np.zeros((0, total)), np.zeros(0)

    # |A @ delta| <= M becomes:
    # A @ delta <= M  and  -A @ delta <= M
    A_ineq = np.vstack([A_base, -A_base])
    b_ineq = np.full(2 * A_base.shape[0], M)

    return A_ineq, b_ineq


def _compute_pre_first_differences(beta_pre: np.ndarray) -> np.ndarray:
    """
    Compute pre-period first differences for Delta^RM.

    With delta_0 = 0 normalization, the pre-period first differences are:
        fd_s = delta_{s+1} - delta_s  for s = -T, ..., -1

    Since delta_pre = beta_pre (by no-anticipation):
        fd_{-T}   = beta_{-T+1} - beta_{-T}
        ...
        fd_{-2}   = beta_{-1} - beta_{-2}
        fd_{-1}   = delta_0 - beta_{-1} = -beta_{-1}  (boundary through delta_0=0)

    Parameters
    ----------
    beta_pre : np.ndarray
        Pre-period coefficient estimates [beta_{-T}, ..., beta_{-1}].

    Returns
    -------
    first_diffs : np.ndarray
        Absolute first differences |fd_{-T}|, ..., |fd_{-1}|.
    """
    if len(beta_pre) == 0:
        return np.array([])

    diffs = []
    # Interior first differences: fd_s = beta_{s+1} - beta_s
    for i in range(len(beta_pre) - 1):
        diffs.append(abs(beta_pre[i + 1] - beta_pre[i]))
    # Boundary: fd_{-1} = delta_0 - delta_{-1} = 0 - beta_{-1} = -beta_{-1}
    diffs.append(abs(beta_pre[-1]))

    return np.array(diffs)


def _solve_rm_bounds_union(
    beta_pre: np.ndarray, beta_post: np.ndarray, l_vec: np.ndarray, Mbar: float
) -> Tuple[float, float]:
    """
    Identified set bounds for Delta^RM.

    Delta^RM is a union of polyhedra, one per location of the largest pre-period
    first difference. Per Lemma 2.2 of Rambachan & Roth (2023) the identified set
    is the union of the component sets; with ``delta_pre = beta_pre`` pinned these
    are nested, so the largest first difference gives the union. There each
    post-period first difference of delta, starting from ``delta_0 = 0``, lies
    freely in ``[-bound, bound]`` with ``bound = Mbar * max_pre_first_diff``. The
    step into period t moves every later delta, so ``l'delta_post`` weights it by
    ``sum(l_vec[t:])`` and its maximum is ``bound`` times the sum of the absolute
    weights.

    Parameters
    ----------
    beta_pre : np.ndarray
        Pre-period coefficients.
    beta_post : np.ndarray
        Post-period coefficients.
    l_vec : np.ndarray
        Weighting vector.
    Mbar : float
        Relative magnitudes scaling factor.

    Returns
    -------
    lb : float
        Lower bound.
    ub : float
        Upper bound.
    """
    pre_diffs = _compute_pre_first_differences(beta_pre)
    theta = float(np.dot(l_vec, beta_post))

    if len(pre_diffs) == 0 or np.max(pre_diffs) == 0:
        return theta, theta

    step_weights = np.cumsum(l_vec[::-1])
    half_width = Mbar * float(np.max(pre_diffs)) * float(np.sum(np.abs(step_weights)))
    return theta - half_width, theta + half_width


def _solve_bounds_lp(
    beta_pre: np.ndarray,
    beta_post: np.ndarray,
    l_vec: np.ndarray,
    A_ineq: np.ndarray,
    b_ineq: np.ndarray,
    num_pre_periods: int,
    lp_method: str = "highs",
) -> Tuple[float, float]:
    """
    Solve for identified set bounds using linear programming.

    Computes the bounds of the identified set S(beta, Delta) per
    Rambachan & Roth (2023) Equations 5-6:

        theta^lb = l'beta_post - max{ l'delta_post : delta in Delta, delta_pre = beta_pre }
        theta^ub = l'beta_post - min{ l'delta_post : delta in Delta, delta_pre = beta_pre }

    The equality constraint delta_pre = beta_pre pins the pre-treatment violations
    to the observed pre-treatment coefficients (since tau_pre = 0 by no-anticipation).

    Parameters
    ----------
    beta_pre : np.ndarray
        Pre-period coefficient estimates (pinned as equality constraints).
    beta_post : np.ndarray
        Post-period coefficient estimates.
    l_vec : np.ndarray
        Weighting vector for aggregation.
    A_ineq : np.ndarray
        Inequality constraint matrix (for all periods).
    b_ineq : np.ndarray
        Inequality constraint vector.
    num_pre_periods : int
        Number of pre-periods (for indexing).
    lp_method : str
        LP solver method for scipy.optimize.linprog. Default 'highs' requires
        scipy >= 1.6.0. Alternatives: 'interior-point', 'revised simplex'.

    Returns
    -------
    lb : float
        Lower bound of identified set.
    ub : float
        Upper bound of identified set.
    """
    num_post = len(beta_post)
    total_periods = A_ineq.shape[1] if A_ineq.shape[0] > 0 else num_pre_periods + num_post

    # Objective: min/max -l' @ delta_post over delta in R^total_periods
    c = np.zeros(total_periods)
    c[num_pre_periods : num_pre_periods + num_post] = -l_vec

    # Equality constraints: delta_pre = beta_pre (Rambachan & Roth Eqs 5-6)
    A_eq = np.zeros((num_pre_periods, total_periods))
    for i in range(num_pre_periods):
        A_eq[i, i] = 1.0
    b_eq = beta_pre

    if A_ineq.shape[0] == 0 and num_pre_periods == 0:
        return -np.inf, np.inf

    # The solver's feasibility tolerance and its limit for infinite bounds are absolute,
    # so solve in units where the largest input is between 1/2 and 1 (a power of two)
    unit = np.ldexp(1.0, np.frexp(np.max(np.abs(np.concatenate([b_eq, b_ineq]))))[1])

    lp_kwargs = dict(
        A_ub=A_ineq if A_ineq.shape[0] > 0 else None,
        b_ub=b_ineq / unit if A_ineq.shape[0] > 0 else None,
        A_eq=A_eq,
        b_eq=b_eq / unit,
        bounds=(None, None),
        method=lp_method,
        options={"primal_feasibility_tolerance": 1e-10},  # the smallest HiGHS accepts
    )

    # Solve for min(-l'@delta_post) → gives upper bound of theta
    try:
        result_min = optimize.linprog(c, **lp_kwargs)
        if result_min.success:
            min_val = result_min.fun * unit
        elif result_min.status == 2:
            # Infeasible: beta_pre inconsistent with Delta at this M
            return np.nan, np.nan
        else:
            min_val = -np.inf
    except (ValueError, TypeError):
        min_val = -np.inf

    # Solve for max(-l'@delta_post) → gives lower bound of theta
    try:
        result_max = optimize.linprog(-c, **lp_kwargs)
        if result_max.success:
            max_val = -result_max.fun * unit
        elif result_max.status == 2:
            return np.nan, np.nan
        else:
            max_val = np.inf
    except (ValueError, TypeError):
        max_val = np.inf

    theta_base = np.dot(l_vec, beta_post)
    lb = theta_base + min_val  # = l'@beta + min(-l'@delta) = min(l'@(beta-delta))
    ub = theta_base + max_val  # = l'@beta + max(-l'@delta) = max(l'@(beta-delta))

    return lb, ub


def _compute_flci(
    lb: float,
    ub: float,
    se: float,
    alpha: float = 0.05,
    df: Optional[float] = None,
) -> Tuple[float, float]:
    """
    Compute Fixed Length Confidence Interval (FLCI).

    The FLCI extends the identified set by a critical value times
    the standard error on each side.

    Parameters
    ----------
    lb : float
        Lower bound of identified set.
    ub : float
        Upper bound of identified set.
    se : float
        Standard error of the estimator.
    alpha : float
        Significance level.
    df : int, optional
        Degrees of freedom. If provided, uses t-distribution critical value
        instead of normal (for survey designs with df = n_PSU - n_strata).

    Returns
    -------
    ci_lb : float
        Lower bound of confidence interval.
    ci_ub : float
        Upper bound of confidence interval.

    Raises
    ------
    ValueError
        If se <= 0 or alpha is not in (0, 1).
    """
    if se <= 0:
        raise ValueError(f"Standard error must be positive, got se={se}")
    if not (0 < alpha < 1):
        raise ValueError(f"alpha must be between 0 and 1, got alpha={alpha}")

    z = _get_critical_value(alpha, df)
    ci_lb = lb - z * se
    ci_ub = ub + z * se
    return ci_lb, ci_ub


# Gauss-Legendre rule on [0, 1] for the folded noncentral t probability.
_GL_NODES, _GL_WEIGHTS = np.polynomial.legendre.leggauss(100)
_GL_NODES = (_GL_NODES + 1.0) / 2.0
_GL_WEIGHTS = _GL_WEIGHTS / 2.0


def _folded_nct_cv(t: float, alpha: float, df: float) -> float:
    """Critical value ``c`` with ``P(|T| > c) = alpha`` for ``T ~ nct(df, t)``, ``t > 0``.

    ``T = Y / S`` with ``Y ~ N(t, 1)`` and ``S^2 ~ chi2(df) / df`` independent, so
    ``P(|T| > c)`` is the integral of the density of ``|Y|`` times ``P(S < |Y| / c)``.
    ``scipy.stats.nct`` is not used: in its far tails it returns NaN or raises.
    Returns NaN with a warning if the value cannot be computed.
    """
    from scipy.special import gammainc, gammainccinv, gammaincinv, ndtr, ndtri

    def s_quantile(p: float) -> float:
        return float(np.sqrt(2.0 * gammaincinv(df / 2.0, p) / df))

    # Range of S and half-width of the range of Y - t: what lies outside is below 1e-16 alpha.
    tail = 1e-17 * alpha
    s_min = s_quantile(tail)
    s_max = float(np.sqrt(2.0 * gammainccinv(df / 2.0, tail) / df))
    width = -float(ndtri(tail))

    def excess(log_c: float) -> float:
        # In u = y - t, because t + u loses the digits of u when t is large.
        c = np.exp(log_c)
        a = max(-t, -width, c * s_min - t)
        b = max(a, min(width, c * s_max - t))
        u = a + (b - a) * _GL_NODES
        density = (np.exp(-0.5 * u**2) + np.exp(-0.5 * (u + 2.0 * t) ** 2)) / np.sqrt(2 * np.pi)
        below = gammainc(df / 2.0, 0.5 * df * ((t + u) / c) ** 2)
        inner = (b - a) * float(_GL_WEIGHTS @ (density * below))
        return inner + float(ndtr(-b) + ndtr(-b - 2.0 * t)) - alpha

    with np.errstate(all="ignore"):
        # |Y| > k and S < q, each with probability sqrt(alpha), give |T| > k / q, so
        # c >= k / q. If each has probability alpha / 2, one of them must hold when
        # |T| > k / q, so c <= k / q. The normal quantiles bound k; 0.1% is for rounding.
        root = np.sqrt(alpha)
        lower = 0.999 * max(t - ndtri(root), -ndtri(root / 2.0)) / s_quantile(root)
        upper = 1.001 * (t - ndtri(alpha / 4.0)) / s_quantile(alpha / 2.0)
        if 0.0 < lower < upper < np.inf:
            lo, hi = float(np.log(lower)), float(np.log(upper))
            if excess(lo) > 0.0 > excess(hi):
                log_c = optimize.brentq(excess, lo, hi, xtol=1e-12)
                if abs(excess(log_c)) < 1e-6 * alpha:
                    return float(np.exp(log_c))

    warnings.warn(
        f"The critical value of the smoothness interval could not be computed "
        f"(degrees of freedom {df:g}, ratio of maximum bias to standard error {t:g}). "
        f"The interval is NaN.",
        UserWarning,
        stacklevel=2,
    )
    return float("nan")


def _cv_alpha(t: float, alpha: float, df: Optional[float] = None) -> float:
    """
    Compute the (1-alpha) quantile of the folded distribution |X|.

    When df is None: X ~ N(t, 1) (folded normal).
    When df > 0: X ~ nct(df, t) (folded non-central t, for survey inference).
    Per Rambachan & Roth (2023) Equation 18.

    Parameters
    ----------
    t : float
        Non-centrality parameter (bias / se ratio).
    alpha : float
        Significance level.
    df : int, optional
        Degrees of freedom for non-central t. None = normal theory.

    Returns
    -------
    cv : float
        Critical value such that P(|X| <= cv) = 1 - alpha.
    """
    from scipy.stats import norm

    target = 1 - alpha
    t = abs(t)

    if df is not None and (not np.isfinite(df) or df <= 0):
        # A PROVIDED nonpositive/non-finite df is the replicate-undefined
        # sentinel (df_survey=0): inference is undefined and must fail
        # closed to NaN - matching utils._get_critical_value's
        # t.ppf(., 0) = NaN on the naive path - never silently fall
        # through to normal theory (that path is reserved for df=None).
        return float("nan")

    if df is not None and df > 0:
        return _folded_nct_cv(t, alpha, df) if t != 0 else _get_critical_value(alpha, df)

    # Folded normal: P(|N(t,1)| <= x) = Phi(x-t) - Phi(-x-t)
    x = norm.ppf(1 - alpha / 2) + t

    for _ in range(20):
        f = norm.cdf(x - t) - norm.cdf(-x - t) - target
        fprime = norm.pdf(x - t) + norm.pdf(-x - t)
        if fprime < 1e-15:
            break
        x_new = x - f / fprime
        x_new = max(x_new, 0.0)
        if abs(x_new - x) < 1e-12:
            break
        x = x_new

    return x


def _build_fd_transform(num_pre: int, num_post: int) -> np.ndarray:
    """
    Build the matrix C mapping first-differences to levels: delta = C @ fd.

    The fd vector has T+Tbar components:
        fd = [fd_{-T}, ..., fd_{-1}, fd_0, ..., fd_{Tbar-1}]
    where fd_s = delta_{s+1} - delta_s (with delta_0 = 0).

    The delta vector is:
        delta = [delta_{-T}, ..., delta_{-1}, delta_1, ..., delta_{Tbar}]

    Pre-period (backward from delta_0=0):
        delta_{-1} = -fd_{T-1}
        delta_{-k} = -(fd_{T-1} + fd_{T-2} + ... + fd_{T-k})

    Post-period (forward from delta_0=0):
        delta_1 = fd_T
        delta_k = fd_T + fd_{T+1} + ... + fd_{T+k-1}
    """
    T = num_pre
    Tbar = num_post
    total = T + Tbar
    C = np.zeros((total, total))

    # Pre-period: delta_{-k} = -(fd_{T-1} + fd_{T-2} + ... + fd_{T-k})
    for k in range(1, T + 1):
        delta_idx = T - k  # delta_{-k} is at index T-k
        for j in range(k):
            fd_idx = T - 1 - j  # fd_{T-1-j}
            C[delta_idx, fd_idx] = -1.0

    # Post-period: delta_k = fd_T + fd_{T+1} + ... + fd_{T+k-1}
    for k in range(1, Tbar + 1):
        delta_idx = T + k - 1  # delta_k is at index T+k-1
        for j in range(k):
            fd_idx = T + j  # fd_{T+j}
            C[delta_idx, fd_idx] = 1.0

    return C


def _build_fd_smoothness_constraints(num_fd: int, M: float) -> Tuple[np.ndarray, np.ndarray]:
    """
    Build smoothness constraints in first-difference space.

    Delta^SD(M) in fd-space: |fd_{i+1} - fd_i| <= M for all consecutive pairs.
    This is a bounded polyhedron (unlike level-space Delta^SD which is unbounded).
    """
    if num_fd < 2:
        return np.zeros((0, num_fd)), np.zeros(0)

    n_constraints = num_fd - 1
    rows = []
    for i in range(n_constraints):
        row_pos = np.zeros(num_fd)
        row_pos[i + 1] = 1
        row_pos[i] = -1
        rows.append(row_pos)
        row_neg = np.zeros(num_fd)
        row_neg[i + 1] = -1
        row_neg[i] = 1
        rows.append(row_neg)

    A = np.array(rows)
    b = np.full(len(rows), M)
    return A, b


def _w_to_v(w: np.ndarray, l: np.ndarray, num_pre: int) -> np.ndarray:
    """
    Map slope weights w to the full estimator direction v.

    The estimator is: theta_hat = l'beta_post - sum_s w_s (beta_s - beta_{s-1})
    for s = -T+1, ..., 0 (T slopes total, including boundary slope s=0
    where beta_0 = 0).

    This gives v = (v_pre, l) where v_pre is determined by differencing w.

    Parameters
    ----------
    w : np.ndarray
        Weights on slopes (length T). Includes the boundary slope at s=0.
    l : np.ndarray
        Target parameter weights (length Tbar).
    num_pre : int
        Number of pre-periods (T).
    """
    T = num_pre
    Tbar = len(l)
    v = np.zeros(T + Tbar)

    if len(w) > 0:
        # v[0] = w[0] (beta_{-T} from slope s=-T+1)
        v[0] = w[0]
        # v[k] = -w[k-1] + w[k] for k=1,...,T-1
        for k in range(1, T):
            v[k] = -w[k - 1] + w[k]

    v[T:] = l
    return v


def _compute_worst_case_bias(
    w: np.ndarray,
    l: np.ndarray,
    num_pre: int,
    num_post: int,
    M: float,
) -> float:
    """
    Compute worst-case bias of the FLCI affine estimator for Delta^SD.

    Per Rambachan & Roth (2023) Eq. 17, the bias is max |v'delta| over
    Delta^SD(M). This is computed in first-difference space where Delta^SD
    is a bounded polyhedron |fd_{i+1} - fd_i| <= M.

    The bias direction in fd-space is C'v, where C maps fd -> delta and
    v is the estimator direction derived from slope weights w.

    Parameters
    ----------
    w : np.ndarray
        Slope weights (length T), sum(w) = sum_j j*l_j (Eq. 17 neutrality).
    l : np.ndarray
        Target parameter weights.
    num_pre : int
        Number of pre-periods (T).
    num_post : int
        Number of post-periods (Tbar).
    M : float
        Smoothness parameter.

    Returns
    -------
    bias : float
        Maximum worst-case bias (finite for M >= 0).
    """
    if M == 0:
        return 0.0  # Linear trends => zero bias when sum(w)=1

    total = num_pre + num_post
    v = _w_to_v(w, l, num_pre)
    C = _build_fd_transform(num_pre, num_post)
    A_fd, b_fd = _build_fd_smoothness_constraints(total, M)

    # Bias direction in fd-space: max (C'v)' fd subject to smoothness
    bias_dir_fd = C.T @ v

    if A_fd.shape[0] == 0:
        return 0.0

    # Centrosymmetric: max |c'fd| = max c'fd
    try:
        res = optimize.linprog(
            -bias_dir_fd,
            A_ub=A_fd,
            b_ub=b_fd,
            bounds=(None, None),
            method="highs",
        )
        return -res.fun if res.success else np.inf
    except (ValueError, TypeError):
        return np.inf


def _flci_bias_constant(l_vec: np.ndarray, num_post: int) -> float:
    """Constant term of the worst-case-bias objective (R's
    ``.createObjectiveObjectForBias``): ``sum_s |sum_{k=1..s} k*l[Tbar-s+k]| -
    sum_s s*l[s]``. For NONNEGATIVE (averaging) ``l_vec`` the closed form
    ``M*(constant + sum_i |cumsum(w)_i|)`` equals ``_compute_worst_case_bias(w,
    ..., M)`` (the LP oracle) to machine precision; for signed/contrast ``l_vec``
    it intentionally follows R's conservative closed form (the FLCI still matches
    R). See REGISTRY.md Delta^SD FLCI note.
    """
    c = 0.0
    for s in range(1, num_post + 1):
        seg = l_vec[num_post - s : num_post]
        c += abs(float(np.dot(np.arange(1, s + 1), seg)))
    c -= float(np.dot(np.arange(1, num_post + 1), l_vec))
    return c


def _flci_precompute(sigma: np.ndarray, l_vec: np.ndarray, num_pre: int, num_post: int) -> dict:
    """Precompute the FLCI inner problem's quadratic-variance and bias pieces
    (``sigma`` ordered ``[pre; post]``). ``D`` is the first-difference operator
    (identical to the pre-block of ``_w_to_v``), ``L`` the cumsum operator, so the
    estimator variance is ``var(w) = w'Qw + q'w + c0`` and the linear-trend
    neutrality target is ``sum(w) = sum_s s*l[s]`` (R & R 2023 Eq. 17)."""
    s_pre = sigma[:num_pre, :num_pre]
    s_pp = sigma[:num_pre, num_pre:]
    s_post = float(l_vec @ sigma[num_pre:, num_pre:] @ l_vec)
    d_mat = np.eye(num_pre)
    for col in range(num_pre - 1):
        d_mat[col + 1, col] = -1.0
    return {
        "Q": d_mat.T @ s_pre @ d_mat,
        "q": 2.0 * (d_mat.T @ s_pp @ l_vec),
        "c0": s_post,
        "L": np.tril(np.ones((num_pre, num_pre))),
        "target": float(np.dot(np.arange(1, num_post + 1), l_vec)),
        "constant": _flci_bias_constant(l_vec, num_post),
        "num_pre": num_pre,
    }


def _flci_var(w: np.ndarray, P: dict) -> float:
    return float(w @ P["Q"] @ w + P["q"] @ w + P["c0"])


def _flci_w_min(P: dict) -> np.ndarray:
    """Minimum-variance weights subject to ``sum(w)=target`` via the
    equality-constrained KKT system (the abs-value constraints are non-binding for
    the min-variance objective; verified against R's ``.findLowestH``)."""
    k = P["num_pre"]
    kkt = np.zeros((k + 1, k + 1))
    kkt[:k, :k] = 2.0 * P["Q"]
    kkt[:k, k] = 1.0
    kkt[k, :k] = 1.0
    rhs = np.concatenate([-P["q"], [P["target"]]])
    try:
        sol = np.linalg.solve(kkt, rhs)
    except np.linalg.LinAlgError:
        sol = np.linalg.lstsq(kkt, rhs, rcond=None)[0]
    return sol[:k]


def _flci_h_bounds(P: dict):
    """FLCI bracket: ``hmin`` = minimum estimator SD (R ``.findLowestH``), ``h0`` =
    SD at the minimum-bias weights (all mass on the boundary slope, R
    ``.findHForMinimumBias``). Both match R's closed forms to ~1e-8."""
    w_min = _flci_w_min(P)
    hmin = float(np.sqrt(max(_flci_var(w_min, P), 0.0)))
    w_hi = np.zeros(P["num_pre"])
    w_hi[-1] = P["target"]
    h0 = float(np.sqrt(max(_flci_var(w_hi, P), 0.0)))
    return hmin, h0, w_min


def _flci_min_bias_given_h(P: dict, h: float, x0_w: Optional[np.ndarray] = None):
    """Inner solve (R's ``.findWorstCaseBiasGivenH``): minimize the worst-case bias
    ``constant + sum_i|cumsum(w)_i|`` subject to ``sum(w)=target`` and the
    second-order-cone ``var(w) <= h^2``, as a smooth convex QCQP over ``x=[U; w]``
    (``U >= |Lw|``) via SLSQP. Returns ``(w, bias_unit, feasible)``.

    Gating is on FEASIBILITY (``var<=h^2`` and ``sum=target``), NOT ``res.success``
    -- SLSQP frequently reports ``success=False`` on a correct convex optimum.
    """
    from scipy.optimize import minimize as _sp_minimize

    k = P["num_pre"]
    L = P["L"]
    if k == 1:
        w = np.array([P["target"]])
        return w, P["constant"] + float(np.abs(L @ w).sum()), True
    if x0_w is None:
        x0_w = _flci_w_min(P)
    x0 = np.concatenate([np.abs(L @ x0_w), x0_w])
    c = np.concatenate([np.ones(k), np.zeros(k)])
    cons = [
        {
            "type": "ineq",
            "fun": lambda x: x[:k] - L @ x[k:],
            "jac": lambda x: np.hstack([np.eye(k), -L]),
        },
        {
            "type": "ineq",
            "fun": lambda x: x[:k] + L @ x[k:],
            "jac": lambda x: np.hstack([np.eye(k), L]),
        },
        {
            "type": "eq",
            "fun": lambda x: float(np.sum(x[k:]) - P["target"]),
            "jac": lambda x: np.concatenate([np.zeros(k), np.ones(k)]),
        },
        {
            "type": "ineq",
            "fun": lambda x: h * h - _flci_var(x[k:], P),
            "jac": lambda x: np.concatenate([np.zeros(k), -(2.0 * P["Q"] @ x[k:] + P["q"])]),
        },
    ]
    res = _sp_minimize(
        lambda x: float(c @ x),
        x0,
        jac=lambda x: c,
        constraints=cons,
        method="SLSQP",
        options={"ftol": 1e-12, "maxiter": 500},
    )
    w = res.x[k:]
    feasible = (_flci_var(w, P) <= h * h + 1e-7) and (abs(float(np.sum(w)) - P["target"]) < 1e-6)
    return w, P["constant"] + float(np.abs(L @ w).sum()), bool(feasible)


def _flci_optimal_h(
    P: dict,
    hmin: float,
    h0: float,
    M: float,
    alpha: float,
    df: Optional[float],
    levels=(40, 120, 120),
) -> float:
    """Argmin over the estimator SD ``h`` of the half-length
    ``W(h)=cv(M*bias(h)/h)*h`` (R's ``.findOptimalCIDerivativeBisection``), by a
    multi-level GRID ZOOM. Each level restarts from ``w_min`` and warm-starts the
    inner solve within the level (``h`` ascending), which keeps the objective
    smooth despite ~1e-6 SLSQP noise; zooming refines resolution.

    A grid zoom (not R's derivative-bisection or an envelope-theorem derivative) is
    used deliberately: the width surface is near-flat at the optimum AND the
    min-bias inner solutions are degenerate (most ``cumsum(w)`` components sit at
    the abs-value kink), so ``mu`` is not recoverable from ``sign(Lw)`` and
    finite-difference derivatives are swamped by solver noise. Matches R's
    (deterministic) center to <3e-4 across the validated stress grid.
    """
    if h0 - hmin < 1e-12:
        return h0
    lo, hi = hmin, h0
    gi, grid = 0, np.array([hmin])
    for npts in levels:
        grid = np.linspace(lo, hi, npts)
        seed = _flci_w_min(P)
        vals = np.full(npts, np.inf)
        for i, h in enumerate(grid):
            if h <= 0.0:  # rank-deficient covariance -> hmin=0; skip (M*bias/h undefined)
                continue
            w, bias_unit, ok = _flci_min_bias_given_h(P, h, x0_w=seed)
            if ok and np.isfinite(bias_unit):
                cv = _cv_alpha(M * bias_unit / h, alpha, df=df)
                if np.isnan(cv):
                    return float("nan")
                vals[i] = cv * h
                seed = w
        gi = int(np.argmin(vals))
        if not np.isfinite(vals[gi]):
            return float("nan")
        step = (hi - lo) / (npts - 1)
        lo = max(grid[gi] - 2 * step, hmin)
        hi = min(grid[gi] + 2 * step, h0)
    return float(grid[gi])


def _flci_solve(
    beta_pre: np.ndarray,
    beta_post: np.ndarray,
    sigma: np.ndarray,
    l_vec: np.ndarray,
    num_pre: int,
    num_post: int,
    M: float,
    alpha: float = 0.05,
    df: Optional[float] = None,
) -> Tuple[float, float, Optional[np.ndarray]]:
    """
    Compute the optimal Fixed Length Confidence Interval for Delta^SD.

    Per Rambachan & Roth (2023) Section 4.1, the optimal FLCI is:
        CI = (a + v'beta_hat) ± chi
    where (a, v) minimize the half-length chi subject to coverage.

    The estimator is parameterized in terms of slope weights w on
    pre-treatment first differences (Section 4.1.1):
        theta_hat = l'beta_post - sum_s w_s (beta_s - beta_{s-1})
    with constraint sum(w) = sum_j j*l_j (linear trend neutrality, Eq. 17).

    The bias is computed in first-difference space where Delta^SD is
    a bounded polyhedron, making the LP well-posed.

    When df is provided, uses the folded non-central t distribution
    for survey inference (replaces the folded normal).

    Parameters
    ----------
    beta_pre : np.ndarray
        Pre-period coefficients.
    beta_post : np.ndarray
        Post-period coefficients.
    sigma : np.ndarray
        Full variance-covariance matrix (pre + post periods).
    l_vec : np.ndarray
        Target parameter weights.
    num_pre : int
        Number of pre-periods (T).
    num_post : int
        Number of post-periods (Tbar).
    M : float
        Smoothness parameter.
    alpha : float
        Significance level.
    df : int, optional
        Survey degrees of freedom for folded t inference.

    Returns
    -------
    ci_lb : float
        Lower bound of FLCI.
    ci_ub : float
        Upper bound of FLCI.
    optimal_vec : np.ndarray or None
        The optimal affine-estimator direction ``v`` (``theta_hat = v'beta``), for
        parity testing; ``None`` when the CI is NaN.
    """
    # Negative smoothness is invalid (cv_alpha's abs() would silently treat it as
    # +|M|); guard the direct helper path too (fit()/sensitivity_analysis() also
    # validate, but tests call this directly).
    if M < 0:
        raise ValueError(f"M must be non-negative, got M={M}")
    # Survey df<=0 sentinel -> NaN inference.
    if df is not None and df <= 0:
        return np.nan, np.nan, None

    P = _flci_precompute(sigma, l_vec, num_pre, num_post)
    beta_full = np.concatenate([beta_pre, beta_post])

    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        if M == 0.0:
            # Zero worst-case bias (linear trends): the FLCI estimator is simply the
            # minimum-variance affine estimator, so this branch is unchanged from the
            # prior optimizer's M=0 behaviour (min variance -> half-length z*sd).
            w_opt = _flci_w_min(P)
            hstar = float(np.sqrt(max(_flci_var(w_opt, P), 0.0)))
            if hstar <= 0.0:
                # Zero estimator SD (degenerate covariance) -> undefined inference.
                return np.nan, np.nan, None
            chi = _cv_alpha(0.0, alpha, df=df) * hstar
        else:
            hmin, h0, _ = _flci_h_bounds(P)
            # The solver's tolerances are absolute, so an estimator SD in the
            # hundreds (an outcome in dollars) fails them and loses the interval.
            # Solve in units where the SD is at most 1; a power of two keeps the
            # rescaling exact, and an SD already below 1 is left as it is.
            unit = 2.0 ** np.ceil(np.log2(h0)) if np.isfinite(h0) and h0 > 1.0 else 1.0
            P.update({name: P[name] / unit**2 for name in ("Q", "q", "c0")})
            M = M / unit
            hstar = _flci_optimal_h(P, hmin / unit, h0 / unit, M, alpha, df)
            # hstar<=0 (zero SD, e.g. degenerate covariance) would divide by zero in
            # M*bias/hstar; NaN the inference per the zero-SE convention.
            if not np.isfinite(hstar) or hstar <= 0.0:
                return np.nan, np.nan, None
            w_opt, bias_unit, feasible = _flci_min_bias_given_h(P, hstar)
            if not feasible:
                return np.nan, np.nan, None
            chi = _cv_alpha(M * bias_unit / hstar, alpha, df=df) * hstar * unit

    v_opt = _w_to_v(w_opt, l_vec, num_pre)
    theta_hat = float(v_opt @ beta_full)
    if not np.isfinite(chi):
        return np.nan, np.nan, None
    return theta_hat - chi, theta_hat + chi, v_opt


def _compute_optimal_flci(
    beta_pre: np.ndarray,
    beta_post: np.ndarray,
    sigma: np.ndarray,
    l_vec: np.ndarray,
    num_pre: int,
    num_post: int,
    M: float,
    alpha: float = 0.05,
    df: Optional[float] = None,
) -> Tuple[float, float]:
    """Optimal Delta^SD FLCI ``(ci_lb, ci_ub)`` (Rambachan & Roth 2023 §4.1).
    Thin wrapper over :func:`_flci_solve` (which also returns the optimal affine
    estimator direction ``v`` for parity testing)."""
    lb, ub, _ = _flci_solve(beta_pre, beta_post, sigma, l_vec, num_pre, num_post, M, alpha, df)
    return lb, ub


def _rm_lf_critical_value(rows: np.ndarray, cov: np.ndarray, size: float) -> float:
    """
    Least-favorable critical value of the relative-magnitudes test.

    The ``1 - size`` quantile of ``max_k rows[k] @ w`` for ``w ~ N(0, cov)``, the
    distribution of the test statistic when every moment binds. ``w`` has two
    entries, so in polar coordinates the exceedance probability at ``c`` is the
    average over the angle of ``exp(-c^2 / (2 m^2))``, with ``m`` the largest row
    value at radius 1 (angles with ``m <= 0`` never exceed ``c > 0``). No
    simulation is involved.
    """
    eigenvalues, vectors = np.linalg.eigh(cov)
    root = vectors * np.sqrt(np.maximum(eigenvalues, 0.0))
    largest = np.max(rows @ root @ _UNIT_CIRCLE, axis=0)
    positive = largest[largest > 0]
    share = positive.size / largest.size
    top = float(np.max(positive)) * float(np.sqrt(-2.0 * np.log(size)))
    scaled = positive / top

    def excess(c: float) -> float:
        return share * float(np.mean(np.exp(-0.5 * (c / scaled) ** 2))) - size

    return top * float(optimize.brentq(excess, 0.0, 1.0 + 1e-9, xtol=1e-14))


def _rm_accepted(
    shift: np.ndarray,
    u: np.ndarray,
    rows: np.ndarray,
    row_cov: np.ndarray,
    lf_cutoff: float,
    size: float,
) -> np.ndarray:
    """
    Whether the hybrid test keeps each value of ``shift = theta_hat - theta``.

    One component of Delta^RM (Rambachan & Roth 2023, Section 3.2.2). The statistic
    is ``t = max_k T_k`` with ``T_k = rows[k] @ (shift, u)``. The first stage
    rejects if ``t`` exceeds ``lf_cutoff``. The second compares ``t`` with a normal
    distribution truncated to ``[v_lo, v_up]``, the values of ``t`` for which row
    ``k`` stays the largest given the part of the rows that is independent of
    ``T_k``, with ``v_up`` capped at ``lf_cutoff``.
    """
    stats_k = np.multiply.outer(shift, rows[:, 0]) + np.multiply.outer(u, rows[:, 1])
    best = np.argmax(stats_k, axis=1)
    t = stats_k[np.arange(len(best)), best]
    variance = row_cov[best, best]
    with np.errstate(divide="ignore", invalid="ignore"):
        slope = row_cov[best] / variance[:, None]
        # Row j overtakes row k at t - gap / (1 - slope)
        distance = (t[:, None] - stats_k) / (1.0 - slope)
        v_lo = t - np.min(np.where(slope < 1.0 - 1e-9, distance, np.inf), axis=1)
        v_up = t + np.min(np.where(slope > 1.0 + 1e-9, -distance, np.inf), axis=1)
        v_up = np.minimum(v_up, lf_cutoff)
        sd = np.sqrt(variance)
        # Upper tails relative to the one at v_lo, so that far tails do not cancel
        log_lo = special.log_ndtr(-v_lo / sd)
        beyond_t = np.exp(special.log_ndtr(-t / sd) - log_lo)
        beyond_up = np.exp(special.log_ndtr(-v_up / sd) - log_lo)
        p_value = (beyond_t - beyond_up) / (1.0 - beyond_up)
    return (t <= 0.0) | ((t <= lf_cutoff) & ~(p_value < size))


def _rm_component_interval(
    rows: np.ndarray,
    cov: np.ndarray,
    u: float,
    alpha: float,
    kappa: float,
    covered: Tuple[float, float],
) -> Optional[Tuple[float, float]]:
    """
    Smallest and largest ``theta_hat - theta`` that one component's test keeps.

    Returns None when the test rejects every value, or when what it keeps lies
    inside ``covered``. The kept values need not form an interval; the ends found
    here are those of the smallest interval that contains them, so filling the gaps
    can only add coverage.
    """
    lf_cutoff = _rm_lf_critical_value(rows, cov, kappa)
    # The first stage alone bounds the kept values: rows 0 and 1 rise and fall in
    # theta_hat - theta, the others do not depend on it
    if np.max(rows[2:, 1] * u) > lf_cutoff:
        return None
    high = (lf_cutoff - rows[0, 1] * u) / rows[0, 0]
    low = (lf_cutoff - rows[1, 1] * u) / rows[1, 0]
    if low > high or (covered[0] <= low and high <= covered[1]):
        return None

    row_cov = rows @ cov @ rows.T
    size = (alpha - kappa) / (1.0 - kappa)

    def accepted(shift: np.ndarray) -> np.ndarray:
        return _rm_accepted(shift, np.full(len(shift), u), rows, row_cov, lf_cutoff, size)

    # Next to a point where two rows are equal and largest the conditional test keeps the
    # value, however narrow the kept range is, so those points join the grid
    slopes, levels = rows[:, 0], rows[:, 1] * u
    with np.errstate(divide="ignore", invalid="ignore"):
        ties = np.subtract.outer(levels, levels) / np.subtract.outer(slopes, slopes).T
    ties = ties[np.isfinite(ties)]
    ties = np.concatenate([ties - 1e-9 * (high - low), ties + 1e-9 * (high - low)])
    points = np.linspace(low, high, _RM_GRID_POINTS)
    points = np.unique(np.concatenate([points, ties[(ties > low) & (ties < high)]]))
    kept = np.flatnonzero(accepted(points))
    if kept.size == 0:
        return None

    # Narrow the step that holds each end by subdivision
    ends = []
    for inside, outside in ((kept[0], kept[0] - 1), (kept[-1], kept[-1] + 1)):
        a = points[inside]
        if not 0 <= outside < len(points):
            ends.append(a)
            continue
        b = points[outside]
        for _ in range(_RM_REFINEMENTS):
            steps = np.linspace(a, b, _RM_REFINEMENT_POINTS)
            last = int(np.flatnonzero(accepted(steps[:-1])).max(initial=0))
            a, b = steps[last], steps[last + 1]
        ends.append(a)
    return float(ends[0]), float(ends[1])


def _rm_confidence_set(
    beta_pre: np.ndarray,
    beta_post: np.ndarray,
    sigma: np.ndarray,
    l_vec: np.ndarray,
    Mbar: float,
    alpha: float = 0.05,
    df: Optional[float] = None,
) -> Tuple[float, float]:
    """
    Conditional least-favorable hybrid confidence set for Delta^RM.

    Rambachan & Roth (2023), Sections 3.2.1-3.2.2, based on Andrews, Roth & Pakes
    (2023). Delta^RM is a union of components, one per location and sign of the
    largest pre-period first difference ``u``. Within a component each post-period
    first difference of ``delta`` lies in ``[-Mbar * u, Mbar * u]``, which gives two
    moment inequalities per post-period. The hybrid test (first stage of size
    ``kappa = alpha / 10``) is inverted for each component, and the result is the
    smallest interval that contains the union.

    **Test statistic.** Eq. (14) is a linear program over the nuisance parameters,
    the post-period effects with ``l'tau = theta`` held fixed. In first differences
    its dual has ``num_post + 2`` vertices, known in closed form. With ``c_t`` the
    sum of ``l_vec`` from period t on, ``C = sum |c_t|``, and ``su_t`` and ``sl_t``
    the standard deviations of the upper and lower moment of period t, they are

    - ``(theta_hat - theta - Mbar * C * u) / N+``, all steps at their upper limit;
    - ``(theta - theta_hat - Mbar * C * u) / N-``, all steps at their lower limit;
    - ``-2 * Mbar * u / (su_t + sl_t)``, one per period: the limits have to satisfy
      ``u >= 0``;

    where ``N+`` sums ``|c_t|`` times ``su_t`` if ``c_t > 0`` and ``sl_t`` otherwise,
    and ``N-`` the other way round. Everything the test needs is therefore a function
    of the pair ``(theta_hat, u)``.

    Parameters
    ----------
    beta_pre, beta_post : np.ndarray
        Pre- and post-period coefficients.
    sigma : np.ndarray
        Covariance matrix of the pre- and post-period coefficients, in that order.
    l_vec : np.ndarray
        Weighting vector.
    Mbar : float
        Relative magnitudes scaling factor.
    alpha : float
        Significance level.
    df : float, optional
        Degrees of freedom of the covariance estimate. The covariance is scaled by
        the squared ratio of the t to the normal critical value, so that the set at
        ``Mbar = 0`` is the usual t interval. NaN is returned if that is undefined.

    Returns
    -------
    ci_lb, ci_ub : float
        Ends of the confidence set.
    """
    num_pre, num_post = len(beta_pre), len(beta_post)
    theta_hat = float(np.dot(l_vec, beta_post))
    theta_loading = np.concatenate([np.zeros(num_pre), l_vec])
    se = float(np.sqrt(theta_loading @ sigma @ theta_loading))
    if Mbar == 0:
        # Parallel trends after treatment: the test is the two-sided z (or t) test
        return _compute_flci(theta_hat, theta_hat, se, alpha, df=df)
    if se <= 0:
        raise ValueError(f"Standard error must be positive, got se={se}")
    if df is not None:
        inflation = _get_critical_value(alpha, df) / _get_critical_value(alpha)
        if not np.isfinite(inflation):
            return np.nan, np.nan
        sigma = sigma * inflation**2

    kappa = alpha / 10.0
    sd_floor = float(np.sqrt(np.max(np.diag(sigma))))
    step_weights = np.cumsum(l_vec[::-1])[::-1]
    up_weights = np.maximum(step_weights, 0.0)
    down_weights = np.maximum(-step_weights, 0.0)
    reach = Mbar * float(np.sum(np.abs(step_weights)))

    # Loadings of the first differences on the coefficients (delta_0 = 0)
    pre_steps = np.eye(num_pre, num_pre + num_post, k=1) - np.eye(num_pre, num_pre + num_post)
    pre_steps[-1, num_pre] = 0.0
    post_steps = np.eye(num_post, num_pre + num_post, k=num_pre)
    post_steps -= np.eye(num_post, num_pre + num_post, k=num_pre - 1)
    post_steps[0, num_pre - 1] = 0.0

    def moment_sd(loadings: np.ndarray) -> np.ndarray:
        sd = np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", loadings, sigma, loadings), 0.0))
        # A moment without sampling error keeps a tiny positive scale. It must not depend
        # on the size of l_vec, which these moments do not contain.
        return np.maximum(sd, 1e-8 * sd_floor)

    # A component with a large u covers those with a small one in most cases, so
    # starting there lets the first-stage bounds rule the others out
    components = [
        (float(sign * (step[:num_pre] @ beta_pre)), sign * step)
        for step in pre_steps
        for sign in (1.0, -1.0)
    ]
    ci_lb = ci_ub = theta_hat
    for u, u_loading in sorted(components, key=lambda component: -component[0]):
        sd_upper = moment_sd(post_steps - Mbar * u_loading)
        sd_lower = moment_sd(-post_steps - Mbar * u_loading)
        scale_up = float(up_weights @ sd_upper + down_weights @ sd_lower)
        scale_down = float(up_weights @ sd_lower + down_weights @ sd_upper)
        rows = np.vstack(
            [
                [1.0 / scale_up, -reach / scale_up],
                [-1.0 / scale_down, -reach / scale_down],
                np.column_stack([np.zeros(num_post), -2.0 * Mbar / (sd_upper + sd_lower)]),
            ]
        )
        pair = np.vstack([theta_loading, u_loading])
        covered = (theta_hat - ci_ub, theta_hat - ci_lb)
        kept = _rm_component_interval(rows, pair @ sigma @ pair.T, u, alpha, kappa, covered)
        if kept is not None:
            ci_lb = min(ci_lb, theta_hat - kept[1])
            ci_ub = max(ci_ub, theta_hat - kept[0])
    return ci_lb, ci_ub


# =============================================================================
# Main Class
# =============================================================================


class HonestDiD(BaseEstimator):
    """
    Honest DiD sensitivity analysis (Rambachan & Roth 2023).

    Computes robust inference for difference-in-differences allowing
    for bounded violations of parallel trends.

    Parameters
    ----------
    method : {"smoothness", "relative_magnitude", "combined"}
        Type of restriction on trend violations:

        - "smoothness": Bounds on second differences of trend violations (Delta^SD)
        - "relative_magnitude": Post first differences <= M * max pre first difference (Delta^RM)
        - "combined": The intersection of the smoothness and relative-magnitudes
          bounds, computed separately at the same M. This is not the paper's
          Delta^SDRM, which bounds second differences relative to the largest
          pre-period second difference. When both sets are finite and do not
          overlap, the bounds fall back to the original estimate, with a
          warning; ``summary()`` does not yet flag that fallback.
    M : float, optional
        Restriction parameter. Interpretation depends on method:

        - smoothness: Max second difference, in units of the outcome per step
          between periods (per wave for a survey held every two years, not per year)
        - relative_magnitude: Scaling factor for max pre-period first difference

        Default is 1.0 for relative_magnitude, 0.0 for smoothness.
        At ``M = 0`` the smoothness interval excludes zero too often on small
        samples: ``fit`` warns when fewer than 10 treated (or comparison)
        units or clusters per pre-period stand behind a coefficient.
    alpha : float
        Significance level for confidence intervals.
    l_vec : array-like or None
        Weighting vector for scalar parameter (length = num_post_periods).
        If None, uses uniform weights (average effect).

    Examples
    --------
    >>> from diff_diff import TwoWayFixedEffects
    >>> from diff_diff.honest_did import HonestDiD
    >>>
    >>> # Fit event study
    >>> twfe = TwoWayFixedEffects()
    >>> results = twfe.fit(data, outcome='y', treatment='treated',
    ...                    unit='unit', event_study=True,
    ...                    time='period', post_periods=[4,5,6,7])
    >>>
    >>> # Sensitivity analysis with relative magnitudes
    >>> honest = HonestDiD(method='relative_magnitude', M=1.0)
    >>> bounds = honest.fit(results)
    >>> print(bounds.summary())
    >>>
    >>> # Sensitivity curve over M values
    >>> sensitivity = honest.sensitivity_analysis(results, M_grid=[0, 0.5, 1, 1.5, 2])
    >>> sensitivity.plot()

    Notes
    -----
    :meth:`power_by_M` plans this analysis before any outcome exists, from the
    placebo draws of ``diagnose_design(..., event_study=True)``.
    """

    def __init__(
        self,
        method: Literal["smoothness", "relative_magnitude", "combined"] = "relative_magnitude",
        M: Optional[float] = None,
        alpha: float = 0.05,
        l_vec: Optional[np.ndarray] = None,
    ):
        self.method = method
        self.alpha = alpha
        self.l_vec = l_vec

        # Set default M based on method
        if M is None:
            self.M = 1.0 if method == "relative_magnitude" else 0.0
        else:
            self.M = M

        self._validate_params()

    def _validate_params(self):
        """Validate initialization parameters."""
        if self.method not in ["smoothness", "relative_magnitude", "combined"]:
            raise ValueError(
                f"method must be 'smoothness', 'relative_magnitude', or 'combined', "
                f"got method='{self.method}'"
            )
        if self.M < 0:
            raise ValueError(f"M must be non-negative, got M={self.M}")
        if not 0 < self.alpha < 1:
            raise ValueError(f"alpha must be between 0 and 1, got alpha={self.alpha}")

    # get_params/set_params come from BaseEstimator.

    def fit(
        self,
        results: Any,
        M: Optional[float] = None,
        *,
        event_study: bool = False,
    ) -> HonestDiDResults:
        """
        Compute bounds and robust confidence intervals.

        Parameters
        ----------
        results : CallawaySantAnnaResults, ChaisemartinDHaultfoeuilleResults, or EventStudyResults
            Results from event study estimation, or the unified event-study
            container from
            ``CallawaySantAnnaResults.aggregate('event_study')``,
            ``DMLDiDResults.aggregate('event_study')``, or
            ``StackedDiDResults.aggregate('event_study')`` (Stacked
            containers require ``kappa_pre >= 2`` so estimated
            pre-periods exist, and a non-singular FULL retained event-study
            covariance (the pre+post sub-block) -
            keep ``kappa_pre`` small relative to the cluster count). On
            the container route the scalar inference df arrives via the
            container's ``df_survey`` provenance field (for CS-sourced
            containers, bounds and CIs match the native route exactly;
            StackedDiD has no native HonestDiD route - the container IS
            its route, with normal-theory critical values on analytical
            fits), while the stored ``HonestDiDResults.survey_metadata``
            is None - the container carries no survey-metadata object.
            That field's only inferential consumer is the df extraction,
            so no number diverges.
        M : float, optional
            Override the M parameter for this fit.
        event_study : bool, default=False
            Also compute bounds and a pointwise interval for each retained
            post-treatment period. The scalar target is unchanged. As for the
            target, the intervals of ``method="combined"`` have no coverage
            guarantee.

        Returns
        -------
        HonestDiDResults
            Results containing bounds and robust confidence intervals.
        """
        M = M if M is not None else self.M
        # The fit()-time M override bypasses constructor validation; re-check here
        # (a negative M would be silently treated as +|M| via cv_alpha's abs()).
        if M < 0:
            raise ValueError(f"M must be non-negative, got M={M}")

        # Extract event study parameters
        beta_hat, sigma, num_pre, num_post, pre_periods, post_periods, df_survey = (
            _extract_event_study_params(results)
        )

        # beta_hat contains [pre-period effects, post-period effects] in order.
        # Extract pre and post components for the identified set LP.
        # The LP pins delta_pre = beta_pre (Rambachan & Roth Eqs 5-6).
        if len(beta_hat) == num_pre + num_post:
            beta_pre = beta_hat[:num_pre]
            beta_post = beta_hat[num_pre:]
        elif len(beta_hat) == num_post:
            beta_pre = np.zeros(num_pre)
            beta_post = beta_hat
        else:
            beta_pre = np.zeros(num_pre)
            beta_post = beta_hat
            num_post = len(beta_hat)

        # Handle sigma extraction for post periods
        if sigma.shape[0] == num_post and sigma.shape[0] == len(beta_post):
            sigma_post = sigma
        elif sigma.shape[0] == num_pre + num_post:
            sigma_post = sigma[num_pre:, num_pre:]
        else:
            sigma_post = sigma[: len(beta_post), : len(beta_post)]

        # Update num_post to match actual data
        num_post = len(beta_post)

        if num_post == 0:
            raise ValueError(
                "No post-period effects with finite estimates found. "
                "HonestDiD requires at least one identified post-period "
                "coefficient to compute bounds."
            )

        left_out = _warn_left_out(results, list(pre_periods), list(post_periods))

        # Set up weighting vector and target label
        if self.l_vec is None:
            l_vec = np.ones(num_post) / num_post  # Uniform weights
            target_label = "Equal-weight avg over post horizons"
        else:
            l_vec = np.asarray(self.l_vec, dtype=float)
            if len(l_vec) != num_post:
                raise ValueError(f"l_vec must have length {num_post}, got {len(l_vec)}")
            # Detect common patterns for a human-readable label
            selected = int(np.argmax(l_vec))
            if l_vec[selected] == 1 and np.count_nonzero(l_vec) == 1:
                target_label = _single_period_label(results, post_periods[selected])
            elif np.array_equal(l_vec, np.ones(num_post) / num_post):
                target_label = "Equal-weight avg over post horizons"
            else:
                target_label = f"Custom l_vec ({l_vec.tolist()})"

        # Compute original estimate and SE
        original_estimate = np.dot(l_vec, beta_post)
        original_se = np.sqrt(l_vec @ sigma_post @ l_vec)

        if self.method == "smoothness" and M == 0:
            used = list(pre_periods) + [
                e for e, w in zip(post_periods, l_vec) if event_study or w != 0
            ]
            support = getattr(results, SUPPORT_ATTR, None)
            few = too_few_for(support, used, num_pre)
            if few is not None and support is not None:
                low = [e for e in used if too_few_for(support, [e], num_pre) is not None]
                where = f" The coefficients are at {low}." if event_study else ""
                warnings.warn(
                    f"{_SMALL_SMOOTHNESS} {few} treated or comparison {support.kind} "
                    f"stand behind one of the event-study coefficients, for {num_pre} "
                    f"pre-period(s) (at least {UNITS_PER_PRE_PERIOD} per pre-period are "
                    f"advised). The weights that remove a linear trend are then estimated "
                    f"too imprecisely, and the interval excludes zero too often when there "
                    f"is no effect: 10% to 47% of the time with 5 to 10 treated units in "
                    f"the library's simulations, at a nominal 5%. Use fewer pre-periods, "
                    f"or method='relative_magnitude'.{where}",
                    UserWarning,
                    stacklevel=2,
                )

        compute_bounds = partial(
            self._compute_bounds,
            beta_pre=beta_pre,
            beta_post=beta_post,
            sigma=sigma,
            sigma_post=sigma_post,
            num_pre=num_pre,
            num_post=num_post,
            M=M,
            pre_periods=pre_periods,
            results=results,
            df=df_survey,
        )
        fallback_messages: Optional[List[str]] = [] if event_study else None
        lb, ub, ci_lb, ci_ub = compute_bounds(l_vec, fallback_messages=fallback_messages)

        event_study_bounds = None
        if fallback_messages is not None:
            target_fallback = bool(fallback_messages)
            fallback_periods = []
            event_study_bounds = {}
            with _silenced(_WARN_COMBINED_COVERAGE):
                for k, period in enumerate(post_periods):
                    selector = np.zeros(num_post)
                    selector[k] = 1.0
                    n_fallbacks = len(fallback_messages)
                    period_bounds = compute_bounds(selector, fallback_messages=fallback_messages)
                    if len(fallback_messages) > n_fallbacks:
                        fallback_periods.append(period)
                    event_study_bounds[period] = dict(
                        zip(("lb", "ub", "ci_lb", "ci_ub"), map(float, period_bounds))
                    )

            if fallback_messages:
                message = fallback_messages[0]
                if fallback_periods:
                    detail = (
                        "the scalar target" if target_fallback else f"period {fallback_periods[0]}"
                    )
                    message += (
                        f" The bounds above are for {detail}. "
                        f"The fallback applies at post-periods {fallback_periods}."
                    )
                warnings.warn(message, UserWarning, stacklevel=2)

        # Extract survey_metadata for storage on results
        survey_metadata = getattr(results, "survey_metadata", None)

        return HonestDiDResults(
            lb=lb,
            ub=ub,
            ci_lb=ci_lb,
            ci_ub=ci_ub,
            M=M,
            method=self.method,
            original_estimate=original_estimate,
            original_se=original_se,
            alpha=self.alpha,
            ci_method="C-LF" if self.method == "relative_magnitude" else "FLCI",
            target_label=target_label,
            pre_periods_used=list(pre_periods),
            post_periods_used=list(post_periods),
            post_periods_left_out=left_out,
            original_results=results,
            event_study_bounds=event_study_bounds,
            survey_metadata=survey_metadata,
            df_survey=df_survey,
        )

    def _compute_bounds(
        self,
        l_vec: np.ndarray,
        *,
        beta_pre: np.ndarray,
        beta_post: np.ndarray,
        sigma: np.ndarray,
        sigma_post: np.ndarray,
        num_pre: int,
        num_post: int,
        M: float,
        pre_periods: List,
        results: Any,
        df: Optional[float],
        fallback_messages: Optional[List[str]],
    ) -> Tuple[float, float, float, float]:
        """Compute the configured bounds for one target on the extracted event study."""
        if self.method == "smoothness":
            return self._compute_smoothness_bounds(
                beta_pre,
                beta_post,
                sigma,
                sigma_post,
                l_vec,
                num_pre,
                num_post,
                M,
                df=df,
            )

        if self.method == "relative_magnitude":
            return self._compute_rm_bounds(
                beta_pre,
                beta_post,
                sigma,
                sigma_post,
                l_vec,
                num_pre,
                num_post,
                M,
                pre_periods,
                results,
                df=df,
            )

        return self._compute_combined_bounds(
            beta_pre,
            beta_post,
            sigma,
            sigma_post,
            l_vec,
            num_pre,
            num_post,
            M,
            pre_periods,
            results,
            df=df,
            fallback_messages=fallback_messages,
        )

    def _compute_smoothness_bounds(
        self,
        beta_pre: np.ndarray,
        beta_post: np.ndarray,
        sigma_full: np.ndarray,
        sigma_post: np.ndarray,
        l_vec: np.ndarray,
        num_pre: int,
        num_post: int,
        M: float,
        df: Optional[float] = None,
    ) -> Tuple[float, float, float, float]:
        """Compute bounds under smoothness restriction (Delta^SD).

        Uses the optimal FLCI from Rambachan & Roth (2023) Section 4.1,
        which jointly optimizes the affine estimator direction to minimize
        CI width. Falls back to naive FLCI if the full covariance matrix
        is not available.
        """
        # Construct constraints
        A_ineq, b_ineq = _construct_constraints_sd(num_pre, num_post, M)

        # Solve for the identified set bounds with delta_pre = beta_pre pinned.
        # When the observed pre-trend's own curvature exceeds M this LP is
        # infeasible and the ESTIMATED identified set is empty (lb/ub = NaN) - the
        # point estimate rejects Delta^SD(M). That does NOT invalidate the FLCI: the
        # optimal FLCI is an affine estimator whose worst-case bias is taken over
        # delta in Delta^SD(M) treating beta as random, so it is well-defined given
        # (sigma, M) regardless of whether the realized beta_pre lies in Delta. R's
        # HonestDiD::createSensitivityResults returns the FLCI in exactly this case,
        # so we compute and return it (leaving lb/ub = NaN to flag the empty
        # estimated id-set) rather than NaN-propagating the whole result.
        lb, ub = _solve_bounds_lp(beta_pre, beta_post, l_vec, A_ineq, b_ineq, num_pre)

        # Compute optimal FLCI (Rambachan & Roth Section 4.1) - independent of the
        # identified-set LP above.
        if sigma_full.shape[0] == num_pre + num_post:
            ci_lb, ci_ub = _compute_optimal_flci(
                beta_pre,
                beta_post,
                sigma_full,
                l_vec,
                num_pre,
                num_post,
                M,
                self.alpha,
                df=df,
            )
        else:
            # The naive fallback FLCI extends the identified set by z*se, so it
            # genuinely needs finite id-set bounds; when the LP was infeasible the
            # naive CI is undefined (this branch is only reachable without the full
            # covariance matrix).
            if np.isnan(lb) or np.isnan(ub):
                return lb, ub, np.nan, np.nan
            se = np.sqrt(l_vec @ sigma_post @ l_vec)
            ci_lb, ci_ub = _compute_flci(lb, ub, se, self.alpha, df=df)

        return lb, ub, ci_lb, ci_ub

    def _compute_rm_bounds(
        self,
        beta_pre: np.ndarray,
        beta_post: np.ndarray,
        sigma_full: np.ndarray,
        sigma_post: np.ndarray,
        l_vec: np.ndarray,
        num_pre: int,
        num_post: int,
        Mbar: float,
        pre_periods: List,
        results: Any,
        df: Optional[float] = None,
    ) -> Tuple[float, float, float, float]:
        """Compute bounds under relative magnitudes restriction (Delta^RM).

        Uses union-of-polyhedra decomposition per Lemma 2.2 of
        Rambachan & Roth (2023). Delta^RM constrains post-treatment
        first differences relative to the max pre-treatment first difference.

        The confidence interval is the paper's conditional least-favorable hybrid
        set (Sections 3.2.1-3.2.2), which allows for the sampling error in the
        pre-period coefficients; see :func:`_rm_confidence_set`.
        """
        # Solve identified set via union of polyhedra
        lb, ub = _solve_rm_bounds_union(beta_pre, beta_post, l_vec, Mbar)
        ci_lb, ci_ub = _rm_confidence_set(
            beta_pre, beta_post, sigma_full, l_vec, Mbar, self.alpha, df=df
        )
        return lb, ub, ci_lb, ci_ub

    def _compute_combined_bounds(
        self,
        beta_pre: np.ndarray,
        beta_post: np.ndarray,
        sigma_full: np.ndarray,
        sigma_post: np.ndarray,
        l_vec: np.ndarray,
        num_pre: int,
        num_post: int,
        M: float,
        pre_periods: List,
        results: Any,
        df: Optional[float] = None,
        fallback_messages: Optional[List[str]] = None,
    ) -> Tuple[float, float, float, float]:
        """Compute bounds under combined smoothness + RM restriction."""
        import warnings

        if _WARN_COMBINED_COVERAGE.get():
            warnings.warn(
                "HonestDiD method='combined' intersects the smoothness and "
                "relative-magnitudes bounds, each computed separately at the same M, "
                "and widens the intersection by a naive FLCI. This is a library "
                "construction, not the paper's Delta^SDRM restriction, and its "
                "interval has no coverage guarantee. Consider method='smoothness' "
                "or method='relative_magnitude' separately.",
                UserWarning,
                stacklevel=4,
            )
        # Get smoothness bounds
        lb_sd, ub_sd, _, _ = self._compute_smoothness_bounds(
            beta_pre,
            beta_post,
            sigma_full,
            sigma_post,
            l_vec,
            num_pre,
            num_post,
            M,
            df=df,
        )

        # Get RM bounds (use M as Mbar for combined)
        lb_rm, ub_rm = _solve_rm_bounds_union(beta_pre, beta_post, l_vec, M)

        # Combined bounds are intersection
        lb = max(lb_sd, lb_rm)
        ub = min(ub_sd, ub_rm)

        # If the two sets do not overlap, no violation satisfies both
        # restrictions; the library reports the original estimate instead
        # (a fallback, not point identification) and says so.
        if lb > ub:
            theta = np.dot(l_vec, beta_post)
            if _WARN_COMBINED_FALLBACK.get():
                message = (
                    f"{_COMBINED_FALLBACK}{M:.4g}: the smoothness bounds "
                    f"[{lb_sd:.4g}, {ub_sd:.4g}] and the relative-magnitudes bounds "
                    f"[{lb_rm:.4g}, {ub_rm:.4g}] do not overlap, so no violation path "
                    "that matches the estimated pre-treatment coefficients satisfies "
                    "both restrictions at this M. The reported bounds are "
                    f"the original estimate, {theta:.4g}, as a fallback; they do not "
                    "mean the effect is point identified."
                )
                if fallback_messages is None:
                    warnings.warn(message, UserWarning, stacklevel=4)
                else:
                    fallback_messages.append(message)
            lb = ub = theta

        # Compute FLCI on combined bounds
        se = np.sqrt(l_vec @ sigma_post @ l_vec)
        ci_lb, ci_ub = _compute_flci(lb, ub, se, self.alpha, df=df)

        return lb, ub, ci_lb, ci_ub

    def _estimate_max_pre_violation(self, results: Any, pre_periods: List) -> float:
        """
        Estimate the maximum pre-period violation.

        Uses pre-period coefficients if available, otherwise returns
        a default based on the overall SE.
        """
        # For CallawaySantAnna, use pre-period event study effects
        try:
            from diff_diff.staggered import CallawaySantAnnaResults

            if isinstance(results, CallawaySantAnnaResults):
                if results.event_study_effects:
                    # Use the reference-aware pre_periods from _extract_event_study_params
                    pre_set = set(pre_periods) if pre_periods else set()
                    pre_effects = [
                        abs(results.event_study_effects[t]["effect"])
                        for t in results.event_study_effects
                        if t in pre_set
                        and not results.event_study_effects[t].get("is_reference", False)
                    ]
                    if pre_effects:
                        return max(pre_effects)
                # No valid pre-effects — should have been caught by
                # _extract_event_study_params pre-period validation
                return 0.0
        except ImportError:
            pass

        # Default fallback
        return 0.1

    def sensitivity_analysis(
        self,
        results: Any,
        M_grid: Optional[List[float]] = None,
    ) -> SensitivityResults:
        """
        Perform sensitivity analysis over a grid of M values.

        Parameters
        ----------
        results : CallawaySantAnnaResults, ChaisemartinDHaultfoeuilleResults, or EventStudyResults
            Results from event study estimation, or the unified
            event-study container from
            ``CallawaySantAnnaResults.aggregate('event_study')``,
            ``DMLDiDResults.aggregate('event_study')``, or
            ``StackedDiDResults.aggregate('event_study')`` (Stacked
            containers require ``kappa_pre >= 2``).
        M_grid : list of float, optional
            Grid of M values to evaluate. If None, uses default grid
            based on method. An empty grid raises ``ValueError``.

        Returns
        -------
        SensitivityResults
            Results containing bounds and CIs for each M value. The breakdown
            value is searched for between M = 0 and the largest M in the grid.
        """
        with _user_helper("HonestDiD.sensitivity_analysis", locals()) as record:
            if M_grid is None:
                M_grid = _default_M_grid(self.method)

            M_values = np.array(M_grid)
            if M_values.size == 0:
                raise ValueError("M_grid is empty; pass at least one value of M")
            if not np.all(np.isfinite(M_values)):
                raise ValueError(f"M must be finite; M_grid has a NaN or infinite value: {M_grid}")
            if np.any(M_values < 0):
                raise ValueError(f"M must be non-negative; M_grid has a negative value: {M_grid}")
            bounds_list = []
            ci_list = []
            # The original estimate, and the M=0 interval the breakdown search starts from
            first_result = None

            for M in M_values:
                # These warnings are the same at every M: issue them once
                with _silenced(*([_WARN_COMBINED_COVERAGE, _WARN_LEAVES_OUT] if ci_list else [])):
                    result = self.fit(results, M=M)
                bounds_list.append((result.lb, result.ub))
                ci_list.append((result.ci_lb, result.ci_ub))
                if M == 0:
                    first_result = result

            if first_result is None:
                with _silenced(_WARN_COMBINED_FALLBACK, _WARN_COMBINED_COVERAGE, _WARN_LEAVES_OUT):
                    first_result = self.fit(results, M=0)

            # Find breakdown value
            breakdown_M = self._first_loss(
                results, first_result, upper=float(max(M_values)), grid=zip(M_values, ci_list)
            )

            return record.returned(
                SensitivityResults(
                    M_values=M_values,
                    bounds=bounds_list,
                    robust_cis=ci_list,
                    breakdown_M=breakdown_M,
                    method=self.method,
                    original_estimate=first_result.original_estimate,
                    original_se=first_result.original_se,
                    alpha=self.alpha,
                    target_label=first_result.target_label,
                    post_periods_used=first_result.post_periods_used,
                    post_periods_left_out=first_result.post_periods_left_out,
                )
            )

    def power_by_M(
        self,
        results: Any,
        M_grid: Optional[List[float]] = None,
        effect_size: Optional[float] = None,
        power: float = 0.80,
        progress: bool = True,
    ) -> pd.DataFrame:
        """
        Planned power of this sensitivity analysis, by ``M``, before any outcome exists.

        Runs this analysis (:meth:`fit`, with this instance's ``method``,
        ``alpha`` and ``l_vec``) on the event study of every no-effect placebo
        draw that ``diagnose_design(..., event_study=True)`` recorded, and
        counts. Nothing is approximated by a formula: each row reports what
        the robust interval did on placebo designs drawn from your own panel.

        An effect that is the same across treated units at each event time
        moves every post-period coefficient by that event time's effect and
        leaves the pre-period coefficients and the covariance unchanged, so it
        moves a draw's robust interval by the value of the target parameter
        ``l_vec' tau`` and changes nothing else. The interval at any effect
        size therefore follows from the draw's no-effect interval.

        Parameters
        ----------
        results : DesignDiagnosisResults or EventStudyResults
            A design diagnosis that holds exactly one placebo event study, or
            one entry of its ``event_study_results``. A fitted model is
            refused with ``TypeError``: choosing ``M``, ``method`` or
            ``l_vec`` from this table after seeing the estimate is a choice
            made on the outcome. Use :meth:`sensitivity_analysis` there.
        M_grid : list of float, optional
            Values of ``M`` to plan, one row each. Default: the grid
            :meth:`sensitivity_analysis` uses for this ``method``.
        effect_size : float, optional
            A value of the target parameter ``l_vec' tau`` at which to report
            ``power``. With the default ``l_vec`` this is the average
            post-period effect, so the constant effect ``e`` that
            ``diagnose_design`` injects is ``effect_size=e``; for another
            ``l_vec`` that effect corresponds to ``e * sum(l_vec)``.
        power : float, default=0.80
            Target power for the ``mde`` column.
        progress : bool, default=True
            Print one line per ``M``.

        Returns
        -------
        pandas.DataFrame
            One row per ``M``:

            - ``M``
            - ``placebo_rejection_rate``: share of the scored draws whose
              robust interval excludes zero although no effect is present. A
              valid interval does so in at most ``alpha`` of them.
            - ``ci_width``: mean width of the robust interval.
            - ``mde``: the effect magnitude above which, for an effect of
              either sign, at least ``power`` of the scored draws have an
              interval lying entirely on the effect's side of zero. Power as
              defined below is at least that share, so the target is reached
              for every effect larger than ``mde``.
            - ``power``: at ``effect_size``, the share of scored draws whose
              interval excludes zero, on either side: the definition of the
              rejection rates ``diagnose_design`` reports. At
              ``effect_size=0`` it is the ``placebo_rejection_rate``. NaN
              when ``effect_size`` is not given.
            - ``n_simulations``: draws with a finite robust interval.
            - ``n_simulation_failures``: no-effect replicates without one
              (the estimator or this analysis failed on them, or their event
              study had a different layout).
            - ``size_controlled``: whether the row passes the size rule
              below.

            ``mde`` and ``power`` are NaN on a row that fails the size rule of
            ``diagnose_design`` (``size_controlled`` is False): more than 10%
            of the replicates were lost, or ``placebo_rejection_rate``
            exceeds ``1.5 * alpha``, or ``alpha`` plus 1.96 Monte Carlo
            standard errors where that is higher. An interval that excludes
            zero too often when nothing happened has no meaningful power. One
            warning lists the rows concerned. For a diagnosis with declared
            treated units the draws are the placebo dates, the Monte Carlo
            error uses the effective number of dates (scored dates over the
            window length, at least 1), and the bound is capped at 0.5 (a row
            whose bound reaches the cap fails the rule).

        Raises
        ------
        TypeError
            If ``results`` is not a design diagnosis or a placebo event study.
        ValueError
            If ``method="combined"`` (a library construction the paper does
            not study, so no planned number is reported for it), if an argument is
            invalid, if the placebo event study does not carry its draws, if
            this analysis could not be computed on any draw, or, with
            declared treated units, if the candidate failed the random-units
            or placebo-date check of the diagnosis (the message names the
            check and its cause), or if ``alpha`` is 1/3 or more (the
            placebo-date size check would then fail every row).

        Notes
        -----
        Under random assignment these are powers when parallel trends hold in
        the placebo draws; under ``method="smoothness"`` a linear difference
        in trends between treated and never-treated units does not change
        them. With declared treated units the placebo dates keep the declared
        set's own historical trend difference from its controls (even when
        both size checks pass), and under ``method="relative_magnitude"`` that
        difference enters the bound. Effects that differ
        across treated units would change the standard errors, as in the rest
        of the diagnosis.

        ``method="smoothness"`` with ``M > 0`` solves an optimization per draw:
        about 0.2 seconds each with 7 pre-periods and close to a second with
        17, so a row takes minutes at 500 draws. ``M = 0`` and
        ``method="relative_magnitude"`` take milliseconds per draw. The
        default grid for ``method="smoothness"`` has six values above 0; pass
        a short ``M_grid`` in the units of your outcome.
        """
        with _user_helper("HonestDiD.power_by_M", locals()) as record:
            from diff_diff.design import (
                _DATA_DEPENDENT_ERRORS,
                _PLACEBO_ESTIMAND,
                _PLACEBO_WINDOW,
                _declared_alpha_problem,
                _placebo_draw_record,
                _reemit,
                _resolve_event_study,
                _size_withheld_message,
            )
            from diff_diff.results_base import EventStudyResults

            surface, _diagnosis, _label = _resolve_event_study(results)
            if not (
                isinstance(surface, EventStudyResults) and surface.estimand == _PLACEBO_ESTIMAND
            ):
                raise TypeError(
                    "power_by_M plans a sensitivity analysis from a design diagnosis "
                    "(diagnose_design(..., event_study=True)) or one of its placebo "
                    f"event studies; got {type(results).__name__}. For a fitted model "
                    "use sensitivity_analysis."
                )
            withheld_message = _size_withheld_message(surface, "sensitivity")
            if withheld_message is not None:
                raise ValueError(withheld_message)
            window = getattr(surface, _PLACEBO_WINDOW, None)
            if window is not None:
                alpha_problem = _declared_alpha_problem(self.alpha)
                if alpha_problem is not None:
                    raise ValueError(
                        f"alpha must be below 1/3 to plan on the placebo dates of "
                        f"declared treated units, got HonestDiD(alpha={self.alpha:g}): "
                        f"{alpha_problem}."
                    )
            if self.method == "combined":
                raise ValueError(
                    "power_by_M does not plan method='combined': it intersects the "
                    "smoothness and relative-magnitudes bounds, a library construction "
                    "that Rambachan & Roth (2023) do not study, so its interval has no "
                    "coverage guarantee. Plan method='smoothness' or "
                    "method='relative_magnitude'."
                )
            if M_grid is None:
                M_grid = _default_M_grid(self.method)
            try:
                M_values = np.asarray(list(M_grid), dtype=float).ravel()
            except (TypeError, ValueError):
                raise ValueError(f"M_grid must be a list of numbers, got {M_grid!r}") from None
            if M_values.size == 0 or not np.all(np.isfinite(M_values)) or np.any(M_values < 0):
                raise ValueError(
                    f"M_grid must be a non-empty list of finite, non-negative values, got {M_grid!r}"
                )
            if isinstance(power, bool) or not isinstance(power, (int, float, np.floating)):
                raise ValueError(f"power must be a number between 0 and 1, got {power!r}")
            if not 0.0 < float(power) < 1.0:
                raise ValueError(f"power must be between 0 and 1, got {power!r}")
            if effect_size is not None:
                if isinstance(effect_size, bool) or not isinstance(
                    effect_size, (int, float, np.integer, np.floating)
                ):
                    raise ValueError(f"effect_size must be a finite number, got {effect_size!r}")
                if not np.isfinite(effect_size):
                    raise ValueError(f"effect_size must be a finite number, got {effect_size!r}")
                effect_size = float(effect_size)
            draws, n_lost = _placebo_draw_record(surface)

            if progress:
                source = (
                    f"{len(draws)} placebo dates (window {window})"
                    if window is not None
                    else f"{len(draws)} placebo draws"
                )
                print(f"  power_by_M: method={self.method}, {source}, {M_values.size} values of M")
            rows: List[Dict[str, Any]] = []
            errors: Dict[str, int] = {}
            captured: List[warnings.WarningMessage] = []
            for M in M_values:
                ci_lb = np.full(len(draws), np.nan)
                ci_ub = np.full(len(draws), np.nan)
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    for position, draw in enumerate(draws):
                        try:
                            fitted = self.fit(draw, M=float(M))
                        except _DATA_DEPENDENT_ERRORS as exc:
                            message = f"{type(exc).__name__}: {exc}"
                            errors[message] = errors.get(message, 0) + 1
                            continue
                        ci_lb[position] = fitted.ci_lb
                        ci_ub[position] = fitted.ci_ub
                # The draws' own rejection rate, counted below, replaces this warning.
                captured.extend(
                    w for w in caught if not str(w.message).startswith(_SMALL_SMOOTHNESS)
                )
                row = _score_planned_intervals(
                    ci_lb, ci_ub, n_lost, self.alpha, float(power), effect_size, window=window
                )
                row = {"M": float(M), **row}
                rows.append(row)
                if progress:
                    rate = row["placebo_rejection_rate"]
                    rate_text = "n/a" if np.isnan(rate) else f"{rate:.1%}"
                    print(
                        f"  power_by_M: M={float(M):g}: excludes zero with no effect in "
                        f"{rate_text} ({row['n_simulations']} scored, "
                        f"{row['n_simulation_failures']} lost)"
                    )
            _reemit("HonestDiD.power_by_M", captured, stacklevel=3)

            if not any(row["n_simulations"] for row in rows):
                reason = (
                    max(errors, key=lambda key: errors[key]) if errors else "no finite interval"
                )
                raise ValueError(
                    "This sensitivity analysis could not be computed on any placebo "
                    f"draw, so it would not run on this design either. Most frequent "
                    f"error: {reason}"
                )
            withheld = [row for row in rows if not row["size_controlled"]]
            if withheld:
                parts = []
                for row in withheld:
                    total = row["n_simulations"] + row["n_simulation_failures"]
                    rate = row["placebo_rejection_rate"]
                    rate_text = "n/a" if np.isnan(rate) else f"{rate:.1%}"
                    parts.append(
                        f"M={row['M']:g} (excludes zero with no effect in {rate_text}; "
                        f"{row['n_simulation_failures']} of {total} replicates lost)"
                    )
                warnings.warn(
                    "No planned power or MDE is reported where the robust interval "
                    f"fails the size check at alpha={self.alpha:g} on the placebo "
                    f"draws: {'; '.join(parts)}. An interval that excludes zero too "
                    "often when no effect is present, or that could not be computed "
                    "on more than 10% of the replicates, has no meaningful power."
                    + (
                        " With declared treated units the dates are dependent and the "
                        "bound uses their effective number; a row also fails when that "
                        "bound reaches 50% (too few effective dates for the check)."
                        if window is not None
                        else ""
                    ),
                    UserWarning,
                    stacklevel=2,
                )
            columns = [
                "M",
                "placebo_rejection_rate",
                "ci_width",
                "mde",
                "power",
                "n_simulations",
                "n_simulation_failures",
                "size_controlled",
            ]
            return record.returned(pd.DataFrame(rows)[columns])

    def _first_loss(
        self,
        results: Any,
        at_zero: HonestDiDResults,
        upper: Optional[float] = None,
        tol: Optional[float] = None,
        grid: Iterable[Tuple[float, Tuple[float, float]]] = (),
    ) -> Optional[float]:
        """The M in ``[0, upper]`` where the interval first loses the verdict of M=0.

        0.0 when that verdict (``at_zero``) is already "not significant" or
        undefined, None when the search ends without a loss. Without ``upper``
        it ends after a fixed number of steps, with a warning. The search steps
        up from M=0 by a constant factor and bisects the first step that ends
        without the M=0 verdict. A change of sign is a loss: a smoothness
        interval crossed zero in between, and a combined one jumped over it
        where the fallback for non-overlapping sets ends. Smoothness takes
        smaller steps, because its interval's center moves with M and
        significance can come back. ``grid`` holds ``(M, interval)`` pairs
        already fitted.
        """

        def side(ci: Tuple[float, float]) -> int:
            """1 above zero, -1 below, 0 if the interval includes zero or is undefined."""
            return int(ci[0] > 0) - int(ci[1] < 0) if np.all(np.isfinite(ci)) else 0

        def keeps(M: float) -> bool:
            if M not in known:
                with _silenced(_WARN_COMBINED_FALLBACK, _WARN_COMBINED_COVERAGE, _WARN_LEAVES_OUT):
                    fitted = self.fit(results, M=M)
                known[M] = side((fitted.ci_lb, fitted.ci_ub))
            return known[M] == start

        start = side((at_zero.ci_lb, at_zero.ci_ub))
        if start == 0:
            return 0.0
        known = {float(M): side(ci) for M, ci in grid}
        if self.method == "smoothness":  # M is in the outcome's units
            # An interval narrower than rounding has equal endpoints. The interval
            # scales with the target weights, M does not.
            weight = 1.0 if self.l_vec is None else np.sum(np.abs(self.l_vec))
            step = 0.05 * (at_zero.ci_width or at_zero.original_se) / weight
            factor, n_steps = 1.5, 150
        else:  # M is a multiple of the largest pre-treatment change
            step, factor, n_steps = 0.05, 4.0, 25
        capped = upper is None
        end = step * factor**n_steps if upper is None else upper
        end = min([end, *(M for M in known if not keeps(M))])

        lo = 0.0
        while lo < end:
            hi = min(step, end)
            hi = max((M for M in known if lo < M <= hi), default=hi)  # reuse a grid fit
            if not keeps(hi):
                if tol is None:
                    tol = (hi - lo) / 2**20
                while hi - lo > tol:
                    mid = (lo + hi) / 2
                    if not lo < mid < hi:
                        break  # tol is below floating-point resolution
                    if keeps(mid):
                        lo = mid
                    else:
                        hi = mid
                return float((lo + hi) / 2)
            lo, step = hi, factor * hi
        if capped:
            warnings.warn(
                "HonestDiD.breakdown_value: the breakdown value was not reached. The "
                f"robust confidence interval still excludes zero at M={end:.4g}, the "
                "largest M searched, so None means 'not reached by this M', not "
                "'always significant'.",
                UserWarning,
                stacklevel=3,
            )
        return None

    def breakdown_value(self, results: Any, tol: Optional[float] = None) -> Optional[float]:
        """
        Find the breakdown value directly using binary search.

        The breakdown value is the smallest M where the robust confidence
        interval loses the significance or sign it has at M = 0. It then
        includes zero, except that a ``method="combined"`` interval can jump
        from one side of zero to the other. For ``method="smoothness"`` M is
        in the outcome's units, so rescaling the outcome rescales it.

        The search steps up from M = 0 and bisects the first step that ends
        without that significance or sign. A smoothness interval's
        center moves with M, so significance can be lost, regained and lost
        again; there each step is 1.5 times the last M. A loss that is
        regained within one step, with the same sign, can be missed, so the
        value is not a guarantee for every smaller M.

        Parameters
        ----------
        results : CallawaySantAnnaResults, ChaisemartinDHaultfoeuilleResults, or EventStudyResults
            Results from event study estimation, or the unified
            event-study container from
            ``CallawaySantAnnaResults.aggregate('event_study')``,
            ``DMLDiDResults.aggregate('event_study')``, or
            ``StackedDiDResults.aggregate('event_study')`` (Stacked
            containers require ``kappa_pre >= 2``).
        tol : float, optional
            Tolerance for binary search, in the units of M. Default 0.01. For
            ``method="smoothness"``, where M is in the outcome's units, the
            default is 1% of the standard error of the original estimate (per
            unit of ``sum(|l_vec|)``), so it does not depend on those units.

        Returns
        -------
        float or None
            Breakdown value. ``0.0`` if the interval already includes zero (or
            is undefined) at M = 0. ``None``, with a ``UserWarning`` that
            names the largest M searched, if the breakdown value was not
            reached. That includes an interval that does not widen with M,
            as when every estimated pre-treatment change is exactly zero
            under ``method="combined"``.
        """
        with _user_helper("HonestDiD.breakdown_value", locals()) as record:
            with _silenced(_WARN_COMBINED_FALLBACK):
                at_zero = self.fit(results, M=0)
            if tol is None:
                tol = 0.01
                if self.method == "smoothness":  # M is in the outcome's units
                    weight = 1.0 if self.l_vec is None else np.sum(np.abs(self.l_vec))
                    tol = 0.01 * at_zero.original_se / weight
            return record.returned(self._first_loss(results, at_zero, tol=tol))


# =============================================================================
# Design-stage planning (HonestDiD.power_by_M)
# =============================================================================


def _default_M_grid(method: str) -> List[float]:
    """The grid ``sensitivity_analysis`` and ``power_by_M`` use when none is given."""
    if method == "relative_magnitude":
        return [0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0]
    return [0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0]


def _score_planned_intervals(
    ci_lb: np.ndarray,
    ci_ub: np.ndarray,
    n_lost: int,
    alpha: float,
    power: float,
    effect_size: Optional[float],
    window: Optional[int] = None,
) -> Dict[str, Any]:
    """Score one row of ``HonestDiD.power_by_M`` from the draws' no-effect intervals.

    ``ci_lb`` / ``ci_ub`` hold one robust interval per placebo draw, computed
    with no effect present; a draw whose interval is not finite is lost.
    ``n_lost`` counts the replicates lost before any interval was computed.

    An effect that is the same across treated units moves a draw's interval by
    the value ``theta`` of the target parameter and changes nothing else, so
    the interval at ``theta`` is ``[ci_lb + theta, ci_ub + theta]``. Power is
    the share of scored draws whose interval excludes zero, on either side
    (the rule of ``HonestDiDResults.is_significant`` and of the rejection
    rates ``diagnose_design`` reports). The MDE is set from the effect's side
    alone, so the target is reached for every effect larger than it.

    ``window`` marks placebo dates of declared treated units: the dates are
    dependent, so the size rule uses the effective number of the scored dates
    (``_effective_dates``) and its ceiling on the bound.
    """
    from diff_diff.design import _effective_dates, _planned_mde, _size_controlled

    scored = np.isfinite(ci_lb) & np.isfinite(ci_ub)
    a = np.asarray(ci_lb, dtype=float)[scored]
    b = np.asarray(ci_ub, dtype=float)[scored]
    n = int(a.size)
    lost = int(n_lost) + int(scored.size - n)
    row: Dict[str, Any] = {
        "placebo_rejection_rate": np.nan,
        "ci_width": np.nan,
        "mde": np.nan,
        "power": np.nan,
        "n_simulations": n,
        "n_simulation_failures": lost,
        "size_controlled": False,
    }
    if n == 0:
        return row
    rate = float(np.mean((a > 0.0) | (b < 0.0)))
    row["placebo_rejection_rate"] = rate
    row["ci_width"] = float(np.mean(b - a))
    n_effective = None if window is None else _effective_dates(n, window)
    if not _size_controlled(rate, n, lost, alpha, n_effective=n_effective):
        return row
    row["size_controlled"] = True
    # The smallest magnitude from which the share of intervals lying on the
    # effect's side of zero is at least ``power``, for a positive effect
    # (a + theta > 0) and for a negative one (b - theta < 0); the larger of
    # the two, and never below zero. Power counts exclusions on either side,
    # so it is at least that share: the target holds above the MDE.
    row["mde"] = _planned_mde(a, b, power)
    if effect_size is not None:
        row["power"] = float(np.mean((a + effect_size > 0.0) | (b + effect_size < 0.0)))
    return row


# =============================================================================
# Convenience Functions
# =============================================================================


def compute_honest_did(
    results: Any,
    method: str = "relative_magnitude",
    M: float = 1.0,
    alpha: float = 0.05,
    l_vec: Optional[np.ndarray] = None,
    event_study: bool = False,
) -> HonestDiDResults:
    """
    Convenience function for computing Honest DiD bounds.

    Parameters
    ----------
    results : CallawaySantAnnaResults, ChaisemartinDHaultfoeuilleResults, or EventStudyResults
        Results from event study estimation, or the unified event-study
        container from ``CallawaySantAnnaResults.aggregate('event_study')``,
        ``DMLDiDResults.aggregate('event_study')``,
        or ``StackedDiDResults.aggregate('event_study')`` (Stacked
        containers require ``kappa_pre >= 2``).
    method : str
        Type of restriction ("smoothness", "relative_magnitude", "combined").
    M : float
        Restriction parameter.
    alpha : float
        Significance level.
    l_vec : np.ndarray, optional
        Weight vector defining the scalar target ``theta = l_vec' tau``
        over post-treatment horizons. Length must equal the number of
        post-treatment periods. ``None`` (default) uses equal weights
        (uniform average). To target the on-impact effect only (R's
        default), pass ``np.array([1, 0, ..., 0])``.
    event_study : bool, default=False
        Also compute bounds and a pointwise interval for each retained
        post-treatment period. Those of ``method="combined"`` have no coverage
        guarantee.

    Returns
    -------
    HonestDiDResults
        Bounds and robust confidence intervals.

    Examples
    --------
    >>> bounds = compute_honest_did(event_study_results, method='relative_magnitude', M=1.0)
    >>> print(f"Robust CI: [{bounds.ci_lb:.3f}, {bounds.ci_ub:.3f}]")
    """
    from diff_diff.fit_ledger import _user_fit

    # One FitLedger entry per call when a ledger is open (no-op otherwise),
    # including a constructor that rejects the arguments.
    params = {"method": method, "M": M, "alpha": alpha, "l_vec": l_vec}
    with _user_fit(
        "compute_honest_did",
        buffer=True,
        class_name="HonestDiD",
        params=params,
        arguments={"results": results, "event_study": event_study},
    ):
        honest = HonestDiD(method=method, M=M, alpha=alpha, l_vec=l_vec)
        return honest.fit(results, event_study=event_study)


def sensitivity_plot(
    results: Any,
    method: str = "relative_magnitude",
    M_grid: Optional[List[float]] = None,
    alpha: float = 0.05,
    ax=None,
    **kwargs,
):
    """
    Create a sensitivity analysis plot.

    Parameters
    ----------
    results : CallawaySantAnnaResults, ChaisemartinDHaultfoeuilleResults, or EventStudyResults
        Results from event study estimation, or the unified event-study
        container from ``CallawaySantAnnaResults.aggregate('event_study')``,
        ``DMLDiDResults.aggregate('event_study')``,
        or ``StackedDiDResults.aggregate('event_study')`` (Stacked
        containers require ``kappa_pre >= 2``).
    method : str
        Type of restriction.
    M_grid : list of float, optional
        Grid of M values.
    alpha : float
        Significance level.
    ax : matplotlib.axes.Axes, optional
        Axes to plot on.
    **kwargs
        Additional arguments passed to plot method.

    Returns
    -------
    ax : matplotlib.axes.Axes
        The axes with the plot.
    """
    with _user_helper(
        "sensitivity_plot", locals(), class_name="HonestDiD", varkw="kwargs", skip=("ax",)
    ) as record:
        honest = HonestDiD(method=method, alpha=alpha)
        sensitivity = honest.sensitivity_analysis(results, M_grid=M_grid)
        record.result_from(sensitivity)
        return record.returned(sensitivity.plot(ax=ax, **kwargs))
