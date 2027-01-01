"""Treatment effects without an untreated group, from forecasts of each unit's own past."""

import warnings
from typing import Any, Optional, Tuple

import numpy as np
import pandas as pd

from diff_diff import _input_boundary
from diff_diff._base import BaseEstimator
from diff_diff._placebo_calibration import (
    MIN_PLACEBO_DATES,
    ShortHistoryError,
    calibrated_se,
    placebo_positions,
)
from diff_diff.forecasted_effects_results import ForecastedTreatmentEffectsResults
from diff_diff.utils import (
    RoundingScreen,
    outcome_scale,
    safe_inference,
    stacklevel_outside_package,
)

_OWNER = "ForecastedTreatmentEffects"
_VARIANCE_METHODS = ("placebo_dates", "cross_sectional")
_MAX_TREND_DEGREE = 5
#: With fewer units the normal reference of the cross-sectional standard error is poor.
_FEW_UNITS = 20
# A forecast multiplies every error in the data, rounding included, by up to the sum of its
# absolute weights.
_MAX_WEIGHT_SUM = 1e6


def _forecast_weights(window: int, degree: int, length: int) -> np.ndarray:
    """Weights of the last ``window`` periods in the forecasts of the next ``length`` ones.

    For a degree of at least 1. Degree 0 is the mean of the window, and needs no matrix.

    Row ``h`` holds the weights of the least-squares polynomial of this degree, read off
    ``h + 1`` periods after the window. Each row sums to one.
    """
    step = 2.0 / (window - 1)
    fitted = np.linspace(-1.0, 1.0, window)
    ahead = 1.0 + step * np.arange(1, length + 1)
    q, r = np.linalg.qr(np.vander(fitted, degree + 1, increasing=True))
    return np.linalg.solve(r.T, np.vander(ahead, degree + 1, increasing=True).T).T @ q.T


def _is_integer(value: Any) -> bool:
    return isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_))


def _label(value: Any) -> Any:
    """A period label as a plain Python number, an int where it is whole."""
    return int(value) if float(value).is_integer() else float(value)


class ForecastedTreatmentEffects(BaseEstimator):
    """Average effect of a launch that reached every unit at once (experimental).

    There is no untreated group. Each unit's outcome without the launch is forecast from its
    own last ``forecast_window`` periods before the launch, and the effect is the average of
    actual minus forecast (the FAT of Botosaru, Giacomini and Weidner 2027).

    Parameters
    ----------
    forecast_window : int
        Number of periods before the launch on which each forecast is fitted. At least
        ``trend_degree + 1``.
    trend_degree : int, default=0
        Degree of the polynomial trend in the forecast, 0 to 5. With 0 the forecast is the
        mean of the window.
    season_length : int or None, default=None
        Number of periods in a season, for example 52 for weekly data with a yearly pattern.
        The calculation then uses each outcome's change from the same period one season
        earlier. At least 2, and at least the number of periods from the launch to
        ``horizon_max``.
    horizon_max : int or None, default=None
        Last event time in the average; the launch period is 0. None uses every period from
        the launch on.
    variance_method : {"placebo_dates", "cross_sectional"}, default="placebo_dates"
        ``"placebo_dates"`` repeats the calculation at earlier dates, when nothing was
        launched, and builds the standard error from how far those placebo launches miss zero.
        It needs 12 of them, which takes ``forecast_window + season_length + 12 *
        (horizon_max + 1)`` periods before the launch; with fewer the estimate has no
        standard error. ``"cross_sectional"`` is the paper's standard error. It assumes
        independent units, so it leaves out every shock that units share.
    alpha : float, default=0.05
        Significance level for intervals and tests.

    Notes
    -----
    The estimate is the effect only if nothing else moved the outcome from the launch on, and
    if the launch date is unrelated to the path that the outcome would have taken without
    it. Neither can be checked with data from before the launch. Intervals from placebo
    dates also assume that the periods after the launch are about as hard to forecast as the
    earlier ones.

    The interval is for the average effect on the units in the data. Responses shared by groups of
    units, such as a region, are not in the standard error, which matters for conclusions about a
    wider population.

    All units share one launch date. A single unit, such as a national total, is enough with
    ``variance_method="placebo_dates"``.

    References
    ----------
    Botosaru, I., Giacomini, R., & Weidner, M. (2027). Forecasted treatment effects with
    short panels. *Journal of Econometrics*, 259, 106358.
    https://doi.org/10.1016/j.jeconom.2026.106358
    """

    def __init__(
        self,
        forecast_window: int,
        trend_degree: int = 0,
        season_length: Optional[int] = None,
        horizon_max: Optional[int] = None,
        variance_method: str = "placebo_dates",
        alpha: float = 0.05,
    ) -> None:
        self.forecast_window: int = forecast_window
        self.trend_degree: int = trend_degree
        self.season_length: Optional[int] = season_length
        self.horizon_max: Optional[int] = horizon_max
        self.variance_method: str = variance_method
        self.alpha: float = alpha
        self.is_fitted_: bool = False
        self.results_: Optional[ForecastedTreatmentEffectsResults] = None
        self._validate_parameters()

    def _validate_parameters(self) -> None:
        if not _is_integer(self.trend_degree) or not 0 <= self.trend_degree <= _MAX_TREND_DEGREE:
            raise ValueError(
                f"trend_degree must be an integer from 0 to {_MAX_TREND_DEGREE}, "
                f"got {self.trend_degree!r}"
            )
        if not _is_integer(self.forecast_window) or self.forecast_window < 1:
            raise ValueError(
                f"forecast_window must be a positive integer, got {self.forecast_window!r}"
            )
        if self.forecast_window < self.trend_degree + 1:
            raise ValueError(
                f"forecast_window={self.forecast_window} is too short for "
                f"trend_degree={self.trend_degree}, which needs at least "
                f"{self.trend_degree + 1} periods"
            )
        if self.season_length is not None and (
            not _is_integer(self.season_length) or self.season_length < 2
        ):
            raise ValueError(
                f"season_length must be None or an integer of at least 2, got {self.season_length!r}"
            )
        if self.horizon_max is not None and (
            not _is_integer(self.horizon_max) or self.horizon_max < 0
        ):
            raise ValueError(
                f"horizon_max must be None or a non-negative integer, got {self.horizon_max!r}"
            )
        if self.variance_method not in _VARIANCE_METHODS:
            raise ValueError(
                f"variance_method must be one of {_VARIANCE_METHODS}, got {self.variance_method!r}"
            )
        if (
            isinstance(self.alpha, (bool, np.bool_))
            or not isinstance(self.alpha, (int, float, np.integer, np.floating))
            or not 0 < float(self.alpha) < 1
        ):
            raise ValueError("alpha must be a finite number between 0 and 1")

    def fit(
        self, data: pd.DataFrame, outcome: str, unit: str, time: str, first_treat: str
    ) -> ForecastedTreatmentEffectsResults:
        """Estimate the average effect of the launch.

        Parameters
        ----------
        data : pandas.DataFrame
            Long panel with one row per unit and period. Every unit needs every period from
            the first one through the last event time used. Later rows are checked like the
            others and then left out of the calculation, so a unit that has only later rows
            is refused.
        outcome, unit, time, first_treat : str
            Column names. Periods are whole numbers, one apart. ``first_treat`` holds the
            launch period, the same for all rows.

        Returns
        -------
        ForecastedTreatmentEffectsResults

        Raises
        ------
        TypeError
            The outcome or a label column is not numeric.
        ValueError
            The data are outside what the method covers, for example untreated units, several
            launch dates, missing periods or too little history for one forecast.

        Warns
        -----
        UserWarning
            There are fewer than 12 placebo dates, so the estimate has no standard error, or
            ``variance_method="cross_sectional"`` is used.
        RuntimeWarning
            A standard error is at the rounding level of the outcome and is withheld.
        """
        self.is_fitted_, self.results_ = False, None
        self._validate_parameters()
        data = _input_boundary.check_inputs(
            data,
            owner=_OWNER,
            outcome=outcome,
            unit_time=(unit, time),
            labels=(time, first_treat),
            label_exempt=("IC-14",),
        )
        window, degree = int(self.forecast_window), int(self.trend_degree)
        season = 0 if self.season_length is None else int(self.season_length)
        y, launch, launch_period, length = self._panel(data, outcome, unit, time, first_treat)
        n_units, n_periods = y.shape
        by_placebo = self.variance_method == "placebo_dates"
        if not by_placebo and n_units < 2:
            raise ValueError(
                f"{_OWNER}: variance_method='cross_sectional' needs two or more units, and the "
                "data have one. Use variance_method='placebo_dates'."
            )
        weights = _forecast_weights(window, degree, length) if degree else None
        weight_sums = np.ones(length) if weights is None else np.abs(weights).sum(axis=1)
        if weight_sums.max() > _MAX_WEIGHT_SUM:
            raise ValueError(
                f"{_OWNER}: a trend of degree {degree} fitted on {window} periods cannot be "
                f"extended to event time {length - 1}: the forecast would multiply any error in "
                f"the data by up to {weight_sums.max():.0e}. Use a longer forecast_window, a "
                "lower trend_degree or a smaller horizon_max."
            )

        # Powers of two change no digit, and the squares below then cannot overflow.
        scale = outcome_scale([y])
        exponent = int(np.frexp(scale)[1]) if scale else 0
        z = np.ldexp(y, -exponent)
        if season:
            z = z[:, season:] - z[:, :-season]
        placebos = placebo_positions(launch, length, window + season)
        positions = np.concatenate([[launch], placebos]).astype(int)
        # One row per date, launch first; one column for the average, then one per event time.
        gaps = np.empty((len(positions), length + 1))
        variances = np.empty_like(gaps)
        for row, position in enumerate(positions - season):
            actual = z[:, position : position + length]
            past = z[:, position - window : position]
            by_event = actual - (
                past.mean(axis=1, keepdims=True) if weights is None else past @ weights.T
            )
            by_target = np.column_stack([by_event.mean(axis=1), by_event])
            gaps[row] = by_target.mean(axis=0)
            variances[row] = by_target.var(axis=0) / n_units
        reason: Optional[str] = None
        df: Optional[int] = None
        if by_placebo:
            ses, df = calibrated_se(variances[0], gaps[1:], variances[1:])
            if df < MIN_PLACEBO_DATES:
                reason = self._warn_short_history(df, launch, window + season, length)
        else:
            ses = np.sqrt(variances[0])
            few = (
                f" It also needs many units, and the data have {n_units}: with so few, the "
                "intervals are too narrow even when the units are independent."
                if n_units < _FEW_UNITS
                else ""
            )
            warnings.warn(
                f"{_OWNER}: variance_method='cross_sectional' assumes independent units. Its "
                "standard errors leave out shocks that all units share, and shocks shared by "
                "some of them, such as one region. Such shocks can make the intervals far too "
                f"narrow; variance_method='placebo_dates' measures them from earlier dates.{few}",
                UserWarning,
                stacklevel=stacklevel_outside_package(),
            )
        gaps, ses = np.ldexp(gaps, exponent), np.ldexp(ses, exponent)
        cross_sectional_ses = np.ldexp(np.sqrt(variances), exponent)

        # An error of the outcome's size times 1e-16 enters once as it is and once through the
        # forecast, and twice as often with a season.
        magnified = (1 + np.concatenate([[weight_sums.mean()], weight_sums])) * (2 if season else 1)
        screen = RoundingScreen(scale)
        labels = [("overall", None), *(("event", e) for e in range(length))]
        ses = screen.se(ses, labels, units=magnified)
        rows = []
        for estimate, se in zip(gaps[0], ses):
            t_stat, p_value, interval = safe_inference(estimate, se, self.alpha, df=df)
            rows.append(
                {
                    "att": float(estimate),
                    "se": float(se),
                    "t_stat": float(t_stat),
                    "p_value": float(p_value),
                    "conf_int": (float(interval[0]), float(interval[1])),
                    "df": df if df is not None and np.isfinite(p_value) else None,
                }
            )
        headline, *events = rows
        result = ForecastedTreatmentEffectsResults(
            att=headline["att"],
            se=headline["se"],
            t_stat=headline["t_stat"],
            p_value=headline["p_value"],
            conf_int=headline["conf_int"],
            alpha=float(self.alpha),
            n_obs=int(y.size),
            n_units=int(n_units),
            n_placebo_dates=len(placebos),
            first_treat=launch_period,
            forecast_window=window,
            trend_degree=degree,
            season_length=self.season_length if self.season_length is None else season,
            horizon_max=length - 1,
            variance_method=self.variance_method,
            df_inference=headline["df"],
            _events=events,
            _dates=[
                {
                    "date": _label(launch_period + int(position) - launch),
                    "is_launch": row == 0,
                    "gaps": gaps[row].tolist(),
                    "cross_sectional_ses": cross_sectional_ses[row].tolist(),
                }
                for row, position in enumerate(positions)
            ],
        )
        result._headline_se_withheld = reason is not None or ("overall", None) in screen.withheld
        if reason is not None:
            result._inference_withheld_reason = reason
            result._withheld_for = "history"
        screen.warn(_OWNER, ("overall", "event"))
        self.results_, self.is_fitted_ = result, True
        return result

    def _panel(
        self, data: Any, outcome: str, unit: str, time: str, first_treat: str
    ) -> Tuple[np.ndarray, int, Any, int]:
        """The outcomes used (units by periods), the launch position and label, and the number
        of periods from the launch on."""
        roles = [outcome, unit, time, first_treat]
        if not isinstance(data, pd.DataFrame) or data.empty or not data.columns.is_unique:
            raise ValueError(f"{_OWNER}: data must be a non-empty DataFrame with unique columns")
        missing = [c for c in roles if c not in data.columns]
        if missing:
            raise ValueError(f"{_OWNER}: missing columns: {missing}")
        if len(set(roles)) != len(roles):
            raise ValueError(
                f"{_OWNER}: outcome, unit, time and first_treat must be four different columns"
            )
        if data[[unit, time, first_treat]].isna().any().any():
            raise ValueError(f"{_OWNER}: {unit!r}, {time!r} and {first_treat!r} must be complete")
        launches = data[first_treat].to_numpy(dtype=float)
        never = (launches == 0) | np.isposinf(launches)
        if never.any():
            count = data.loc[never, unit].nunique()
            raise ValueError(
                f"{_OWNER}: {count} unit(s) are never treated ({first_treat!r} is 0 or inf). This "
                "estimator is for launches without an untreated group. With one, use a "
                "difference-in-differences estimator such as DifferenceInDifferences or "
                "CallawaySantAnna, or drop these units to leave them out on purpose."
            )
        dates = np.unique(launches)
        if len(dates) > 1:
            if (data.groupby(unit, observed=True)[first_treat].nunique() > 1).any():
                raise ValueError(f"{_OWNER}: {first_treat!r} must be constant within each unit")
            raise ValueError(
                f"{_OWNER}: all units must share one launch date, and the data have {len(dates)}. "
                "Staggered launches are covered by estimators such as CallawaySantAnna."
            )
        launch_period = _label(dates[0])
        periods = data[time].to_numpy(dtype=float)
        if not (periods == launch_period).any():
            raise ValueError(f"{_OWNER}: the launch period {launch_period} is not in {time!r}")
        last = _label(periods.max())
        end = last if self.horizon_max is None else launch_period + int(self.horizon_max)
        if end > last:
            raise ValueError(
                f"{_OWNER}: horizon_max={self.horizon_max} needs data through period {end}, and "
                f"the last one is {last}"
            )
        length = end - launch_period + 1
        if self.season_length is not None and self.season_length < length:
            raise ValueError(
                f"{_OWNER}: season_length={self.season_length} is shorter than the {length} "
                "periods from the launch on, so later ones would be compared with periods after "
                f"the launch. Use horizon_max={int(self.season_length) - 1} or less."
            )
        n_units = data[unit].nunique()
        used = data.loc[periods <= end, [unit, time, outcome]]
        grid = np.sort(used[time].unique().astype(float))
        if not (np.diff(grid) == 1).all() or grid[-1] != end:
            raise ValueError(
                f"{_OWNER}: periods must be one apart from the first one through {end}, because "
                "forecast windows, seasons and placebo dates count periods. Number the periods "
                "consecutively, or fill in the missing ones."
            )
        if len(used) != n_units * len(grid):
            counts = used[unit].value_counts()
            short = n_units - int((counts == len(grid)).sum())
            raise ValueError(
                f"{_OWNER}: {short} of {n_units} units do not have every period from "
                f"{_label(grid[0])} through {end}. Either supply the missing rows, or keep the "
                f"rows up to period {end} and then drop incomplete units with "
                "balance_panel(..., method='inner')."
            )
        launch = int(launch_period - grid[0])
        needed = int(self.forecast_window) + int(self.season_length or 0)
        if launch < needed:
            raise ShortHistoryError(
                f"{_OWNER}: the forecast needs {needed} periods before the launch "
                f"(forecast_window plus season_length), and the data have {launch}"
            )
        order = np.lexsort((used[time].to_numpy(dtype=float), pd.factorize(used[unit])[0]))
        y = used[outcome].to_numpy(dtype=float)[order]
        return y.reshape(n_units, len(grid)), launch, launch_period, int(length)

    def _warn_short_history(self, count: int, launch: int, lookback: int, length: int) -> str:
        """Warn that there are too few placebo dates; return the reason for the results."""
        reason = (
            f"the history before the launch has room for {count} placebo dates, and "
            f"{MIN_PLACEBO_DATES} are needed"
        )
        message = (
            f"{_OWNER}: no standard error, p-value or interval is reported, because {reason}. "
            f"That takes {lookback + MIN_PLACEBO_DATES * length} periods before the launch with "
            f"these settings; the data have {launch}."
        )
        shorter = (launch - lookback) // MIN_PLACEBO_DATES
        if shorter >= 1:
            message += f" With this history, horizon_max={shorter - 1} or less reaches the minimum."
        warnings.warn(message, UserWarning, stacklevel=stacklevel_outside_package())
        return reason
