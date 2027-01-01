"""Results of ForecastedTreatmentEffects."""

from dataclasses import dataclass, field
from typing import Any, ClassVar, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from diff_diff.aggregation import AggregationMixin, AggregationResult
from diff_diff.results import _get_significance_stars
from diff_diff.results_base import (
    _SUMMARY_ALPHA_MESSAGE,
    BaseResults,
    EventStudyResults,
    _coverage_pct,
    _require_fit_alpha,
)

_DATE_COLUMNS = ("date", "is_launch", "target", "event_time", "gap", "cross_sectional_se")


@dataclass
class ForecastedTreatmentEffectsResults(BaseResults, AggregationMixin):
    """Average effect of a launch without an untreated group.

    Attributes
    ----------
    att, se, t_stat, p_value, conf_int : float (``conf_int`` a pair)
        Average of actual minus forecast over all units and event times 0 to
        ``horizon_max``, with its inference. With ``variance_method="placebo_dates"``, all
        but ``att`` are NaN when there are fewer than 12 placebo dates.
    alpha : float
        Significance level of the intervals.
    n_obs, n_units : int
        Rows and units used. Rows after ``horizon_max`` are not counted.
    n_placebo_dates : int
        Number of earlier dates at which the calculation was repeated. They enter the
        standard error only with ``variance_method="placebo_dates"``.
    first_treat : int or float
        The launch period.
    forecast_window, trend_degree, season_length, variance_method
        The settings of the fit.
    horizon_max : int
        Last event time used.
    df_inference : int or None
        Degrees of freedom of the t distribution behind ``p_value`` and ``conf_int``:
        ``n_placebo_dates``, or None for normal inference and when inference is withheld.
    """

    att: float
    se: float
    t_stat: float
    p_value: float
    conf_int: Tuple[float, float]
    alpha: float
    n_obs: int
    n_units: int
    n_placebo_dates: int
    first_treat: Any
    forecast_window: int
    trend_degree: int
    season_length: Optional[int]
    horizon_max: int
    variance_method: str
    df_inference: Optional[int]
    _events: List[Dict[str, Any]] = field(repr=False)
    _dates: List[Dict[str, Any]] = field(repr=False)

    _AGGREGATE_SUPPORTED: ClassVar[Tuple[str, ...]] = ("simple", "event_study")
    _AGGREGATE_BALANCE_E_TYPES: ClassVar[Tuple[str, ...]] = ()

    def _aggregate_compute(
        self, level: str, *, weights: Optional[str], balance_e: Optional[int]
    ) -> Any:
        if level == "simple":
            return AggregationResult(
                level="simple",
                label=np.array(["overall"]),
                target=np.array(["att"]),
                att=np.array([self.att]),
                se=np.array([self.se]),
                t_stat=np.array([self.t_stat]),
                p_value=np.array([self.p_value]),
                conf_int_lower=np.array([self.conf_int[0]]),
                conf_int_upper=np.array([self.conf_int[1]]),
                n=np.array([self.n_units]),
                weight=np.array([1.0]),
                df=np.array([np.nan if self.df_inference is None else self.df_inference]),
                alpha=self.alpha,
                n_kind="units",
                estimator="ForecastedTreatmentEffects",
            )
        rows = self._events
        event_times = range(len(rows))
        surface = EventStudyResults(
            event_time=np.array(event_times),
            att=np.array([r["att"] for r in rows]),
            se=np.array([r["se"] for r in rows]),
            t_stat=np.array([r["t_stat"] for r in rows]),
            p_value=np.array([r["p_value"] for r in rows]),
            conf_int_lower=np.array([r["conf_int"][0] for r in rows]),
            conf_int_upper=np.array([r["conf_int"][1] for r in rows]),
            is_reference=np.zeros(len(rows), dtype=bool),
            n=np.full(len(rows), self.n_units),
            n_kind="units",
            event_time_convention="e0_first_treated",
            alpha=self.alpha,
            source=type(self).__name__,
            df=np.array([np.nan if r["df"] is None else r["df"] for r in rows], dtype=float),
            anticipation=0,
            post_periods=tuple(event_times),
        )
        if self._inference_withheld_reason is not None:
            # Too few placebo dates for one row are too few for all of them.
            surface._inference_notes = {e: self._inference_withheld_reason for e in event_times}
        return surface

    def _date_records(self) -> List[Dict[str, Any]]:
        records = []
        for entry in self._dates:
            pairs = zip(entry["gaps"], entry["cross_sectional_ses"])
            for column, (gap, se) in enumerate(pairs):
                records.append(
                    {
                        "date": entry["date"],
                        "is_launch": entry["is_launch"],
                        "target": "event_time" if column else "att",
                        "event_time": column - 1 if column else None,
                        "gap": gap,
                        "cross_sectional_se": se,
                    }
                )
        return records

    def to_dataframe(self, level: str = "event_study") -> pd.DataFrame:
        """Return one of three tables.

        Parameters
        ----------
        level : {"event_study", "simple", "placebo_dates"}, default="event_study"
            ``"event_study"`` has one row per event time and ``"simple"`` the average effect.
            ``"placebo_dates"`` shows the same calculation at the launch (``is_launch``) and
            at each earlier placebo date, for the average (``target="att"``) and for each
            event time. ``gap`` is actual minus forecast, so at a placebo date it is a pure
            miss. ``cross_sectional_se`` is the spread between units only, not the reported
            standard error.

        Returns
        -------
        pandas.DataFrame
        """
        if level in self._AGGREGATE_SUPPORTED:
            return self.aggregate(level).to_dataframe()
        if level != "placebo_dates":
            raise ValueError("level must be 'event_study', 'simple' or 'placebo_dates'")
        table = pd.DataFrame(self._date_records(), columns=list(_DATE_COLUMNS))
        return table.astype({"event_time": "Int64"})

    def to_dict(self) -> Dict[str, Any]:
        """Return the results as plain Python values, detached from this object."""
        return {
            "att": self.att,
            "se": self.se,
            "t_stat": self.t_stat,
            "p_value": self.p_value,
            "conf_int": self.conf_int,
            "alpha": self.alpha,
            "n_obs": self.n_obs,
            "n_units": self.n_units,
            "n_placebo_dates": self.n_placebo_dates,
            "first_treat": self.first_treat,
            "forecast_window": self.forecast_window,
            "trend_degree": self.trend_degree,
            "season_length": self.season_length,
            "horizon_max": self.horizon_max,
            "variance_method": self.variance_method,
            "df_inference": self.df_inference,
            "inference_withheld_reason": self._inference_withheld_reason,
            "event_study": [{"event_time": e, **row} for e, row in enumerate(self._events)],
            "placebo_dates": self._date_records(),
        }

    def summary(self, alpha: Optional[float] = None) -> str:
        """Format the fit-time results.

        Parameters
        ----------
        alpha : float, optional
            Accepted for signature uniformity. A value different from the fit-time ``alpha``
            raises ValueError; re-fit at the desired alpha.

        Returns
        -------
        str
            Formatted summary.
        """
        alpha = _require_fit_alpha(alpha, self.alpha, message=_SUMMARY_ALPHA_MESSAGE)
        rule = "-" * 85
        season = "none" if self.season_length is None else str(self.season_length)
        header = (
            f"{'':<15} {'Estimate':>12} {'Std. Err.':>12} {'t-stat':>10} {'P>|t|':>10} {'Sig.':>6}"
        )

        def line(name: str, att: float, se: float, t_stat: float, p_value: float) -> str:
            return (
                f"{name:<15} {att:>12.4f} {se:>12.4f} {t_stat:>10.3f} {p_value:>10.4f} "
                f"{_get_significance_stars(p_value):>6}"
            ).rstrip()

        lines = [
            "=" * 85,
            "Forecasted Treatment Effects Results (experimental)".center(85),
            "=" * 85,
            "",
            f"{'Observations:':<30} {self.n_obs:>16}",
            f"{'Units:':<30} {self.n_units:>16}",
            f"{'Launch period:':<30} {self.first_treat:>16}",
            f"{'Forecast window:':<30} {self.forecast_window:>16}",
            f"{'Trend degree:':<30} {self.trend_degree:>16}",
            f"{'Season length:':<30} {season:>16}",
            f"{'Variance method:':<30} {self.variance_method:>16}",
            f"{'Placebo dates:':<30} {self.n_placebo_dates:>16}",
            "",
            rule,
            f"Average Effect, Event Times 0 to {self.horizon_max}".center(85),
            rule,
            header,
            rule,
            line("ATT", self.att, self.se, self.t_stat, self.p_value),
            rule,
            "",
            f"{_coverage_pct(alpha)}% Confidence Interval: "
            f"[{self.conf_int[0]:.4f}, {self.conf_int[1]:.4f}]",
        ]
        if self._inference_withheld_reason is not None:
            lines.append(f"No standard error: {self._inference_withheld_reason}.")
        lines.extend(["", rule, "Effects by Event Time".center(85), rule, header, rule])
        for e, r in enumerate(self._events):
            lines.append(line(str(e), r["att"], r["se"], r["t_stat"], r["p_value"]))
        lines.extend(
            [
                rule,
                "No untreated group: anything else that moved the outcome from the launch on is",
                "part of the estimate.",
            ]
        )
        if self.variance_method == "cross_sectional":
            lines.append("Standard errors assume independent units and leave out shared shocks.")
        lines.extend(["Signif. codes: '***' 0.001, '**' 0.01, '*' 0.05, '.' 0.1", "=" * 85])
        return "\n".join(lines)

    def print_summary(self) -> None:
        """Print the fit-time summary."""
        print(self.summary())
