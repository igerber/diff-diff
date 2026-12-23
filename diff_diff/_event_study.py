"""``event_study()``: one call signature for the staggered event-study estimators."""

from __future__ import annotations

import warnings
from typing import Any, Dict, List, NamedTuple, Optional, Tuple, Type
from uuid import uuid4

import numpy as np
import pandas as pd

from diff_diff._base import BaseEstimator
from diff_diff._input_boundary import _read_label
from diff_diff.design import _column_problem, _first_treat_code_problem
from diff_diff.efficient_did import EfficientDiD
from diff_diff.imputation import ImputationDiD
from diff_diff.lpdid import LPDiD
from diff_diff.results_base import EventStudyResults, build_event_study_surface
from diff_diff.stacked_did import StackedDiD
from diff_diff.staggered import CallawaySantAnna
from diff_diff.sun_abraham import SunAbraham
from diff_diff.two_stage import TwoStageDiD
from diff_diff.wooldridge import WooldridgeDiD

__all__ = ["event_study"]


class _Entry(NamedTuple):
    """One supported estimator."""

    cls: Type[BaseEstimator]
    alias: Optional[str]
    #: Constructor arguments used when the estimator is chosen by name. They
    #: only change which pre-period rows are reported.
    aligned: Dict[str, Any]
    #: Whether the fitted results need ``aggregate("event_study")``.
    aggregates: bool
    #: Whether ``aligned`` can be used with a replicate-weight survey design.
    aligns_with_replicates: bool = True


_ROSTER: Tuple[_Entry, ...] = (
    _Entry(CallawaySantAnna, "CS", {"base_period": "universal"}, True),
    _Entry(SunAbraham, "SA", {}, False),
    _Entry(ImputationDiD, "BJS", {"pretrends": True}, True, aligns_with_replicates=False),
    _Entry(TwoStageDiD, None, {"pretrends": True}, True),
    _Entry(EfficientDiD, "EDiD", {}, True),
    _Entry(WooldridgeDiD, "ETWFE", {}, True),
    _Entry(StackedDiD, None, {}, True),
    _Entry(LPDiD, None, {}, False),
)


def event_study(
    data: pd.DataFrame,
    outcome: str,
    unit: str,
    time: str,
    first_treat: str,
    estimator: Any,
    *,
    covariates: Optional[List[str]] = None,
    survey_design: Any = None,
) -> EventStudyResults:
    """
    Fit one staggered-adoption estimator and return its event study.

    Every supported estimator takes the same columns and returns the same
    table, so estimators can be compared by changing one argument. The
    estimates and standard errors are those of the estimator's own class;
    nothing is re-estimated or rescaled here.

    Parameters
    ----------
    data : pandas.DataFrame
        Panel data in long format. It is not modified.
    outcome : str
        Outcome column.
    unit : str
        Unit identifier column.
    time : str
        Period column, as whole numbers.
    first_treat : str
        First treatment period of each unit, as whole numbers, constant
        within a unit. ``0`` or ``np.inf`` marks never-treated units.
    estimator : str or estimator instance
        Which estimator to fit. Required.

        A name is ``"CallawaySantAnna"`` (or ``"CS"``), ``"SunAbraham"``
        (``"SA"``), ``"ImputationDiD"`` (``"BJS"``), ``"TwoStageDiD"``,
        ``"EfficientDiD"`` (``"EDiD"``), ``"WooldridgeDiD"`` (``"ETWFE"``),
        ``"StackedDiD"`` or ``"LPDiD"``. It uses the class defaults, except
        that pre-period rows are reported where a default leaves them out or
        measures them against a moving base: ``base_period="universal"`` for
        ``CallawaySantAnna`` and ``pretrends=True`` for ``ImputationDiD`` and
        ``TwoStageDiD``.

        An instance, such as ``LPDiD(pre_window=4, post_window=4)``, is fitted
        exactly as configured. Use one to set any other option (``alpha``,
        ``anticipation``, ``cluster``, ``control_group``, ``n_bootstrap``,
        event windows). Its ``results_`` attribute holds the class's own
        results afterwards; for ``LPDiD`` without the pooled estimates, which
        are not computed here.
    covariates : list of str, optional
        Covariate columns. Each estimator uses them in its own way.
        ``WooldridgeDiD`` has no such argument, and ``StackedDiD`` needs
        ``balance="entropy"``; both raise ``ValueError`` otherwise.
    survey_design : SurveyDesign, optional
        Survey design, passed to the estimator.

    Returns
    -------
    EventStudyResults
        One row per event time.

    Raises
    ------
    TypeError
        ``data`` is not a DataFrame, ``time`` or ``first_treat`` is not
        numeric, or ``estimator`` is neither a name nor an instance of a
        supported estimator.
    ValueError
        The name is unknown, a column is absent, or the unit, period or
        cohort labels are missing or not usable as described above. Errors of
        the estimator itself are passed on.

    Warns
    -----
    UserWarning
        ``ImputationDiD`` is chosen by name with a replicate-weight survey
        design. It cannot report pre-period rows then, so they are left out.

    Notes
    -----
    The tables share a layout, not an estimand. Estimators differ in their
    comparison group, event window, reference period and in what a pre-period
    row measures. When several are run, report all of them, not only the one
    that looks best.

    Examples
    --------
    >>> from diff_diff import LPDiD, event_study, generate_staggered_data
    >>> df = generate_staggered_data(n_units=100, n_periods=8, seed=1)
    >>> columns = dict(outcome="outcome", unit="unit", time="period",
    ...                first_treat="first_treat")
    >>> cs = event_study(df, **columns, estimator="CallawaySantAnna")
    >>> lp = event_study(df, **columns, estimator=LPDiD(post_window=2))
    >>> table = cs.to_dataframe()
    """
    from diff_diff.fit_ledger import _library_params, _user_fit

    # One FitLedger entry per call when a ledger is open (no-op otherwise). It
    # records the caller's own arguments: the frame passed on can hold an added
    # column, which would give the same data a different fingerprint.
    with _user_fit(
        "event_study",
        buffer=True,
        own_arguments=True,
        arguments={
            "data": data,
            "outcome": outcome,
            "unit": unit,
            "time": time,
            "first_treat": first_treat,
            "estimator": _estimator_label(estimator),
            "covariates": covariates,
            "survey_design": survey_design,
        },
    ) as record:
        entry, fitted, left_out = _resolve_estimator(estimator, survey_design)
        record.class_name = type(fitted).__name__
        if record.armed:
            try:
                record.params = {**_library_params(fitted), **fitted.get_params()}
            except Exception:  # noqa: BLE001 - recording must not stop the fit
                record.params = fitted
        if left_out:
            warnings.warn(
                f"{entry.cls.__name__} is fitted without pre-period rows because the "
                f"survey design has replicate weights, for which it cannot compute them. "
                f"Pass {entry.cls.__name__}(pretrends=False) to fit without this warning.",
                UserWarning,
                stacklevel=2,
            )
        _check_columns(data, unit, time, first_treat)
        _check_sparse_fill(data, unit)
        data = _with_plain_labels(data, (unit, time, first_treat))
        data = _with_numeric_labels(data, (time, first_treat))
        _check_labels(data, unit, time, first_treat)
        _check_covariates(entry, fitted, covariates)
        frame, cohort = data, first_treat
        if entry.cls is not StackedDiD:  # reads inf itself and returns the column (stacked_data)
            frame, cohort = _with_zero_never_treated(data, time, first_treat)
        columns: Dict[str, Any] = {"outcome": outcome, "unit": unit, "time": time}
        if entry.cls is LPDiD:
            _check_lpdid_timing(fitted, data, unit, time, first_treat)
            frame, columns["treatment"] = _with_treatment(frame, time, cohort)
            # The pooled estimates are not part of the event study, and a window
            # too short to pool would otherwise fail the whole fit.
            columns["only_event"] = True
        else:
            columns["first_treat"] = cohort
        if covariates is not None and entry.cls is not WooldridgeDiD:
            columns["covariates"] = covariates
        record.estimator = fitted  # from here on, its fit is this call's entry
        results = fitted.fit(frame, survey_design=survey_design, **columns)
        if entry.aggregates:
            results = results.aggregate("event_study")
        surface = build_event_study_surface(results)
        if entry.cls is LPDiD:
            _check_lpdid_estimated(fitted, surface)
        record.link(surface)
        return surface


# ---------------------------------------------------------------------------
# Estimator
# ---------------------------------------------------------------------------


def _estimator_label(estimator: Any) -> str:
    """The estimator as a short string, for the fit record."""
    if isinstance(estimator, str):
        return estimator
    return estimator.__name__ if isinstance(estimator, type) else type(estimator).__name__


def _supported() -> str:
    return ", ".join(
        repr(entry.cls.__name__) + (f" ({entry.alias!r})" if entry.alias else "")
        for entry in _ROSTER
    )


def _resolve_estimator(estimator: Any, survey_design: Any) -> Tuple[_Entry, Any, bool]:
    """The roster entry, the instance to fit, and whether alignment was skipped."""
    if isinstance(estimator, str):
        for entry in _ROSTER:
            if estimator in (entry.cls.__name__, entry.alias):
                replicates = getattr(survey_design, "replicate_weights", None) is not None
                skip = replicates and not entry.aligns_with_replicates
                return entry, entry.cls(**({} if skip else entry.aligned)), skip
        raise ValueError(f"Unknown estimator {estimator!r}. Supported names: {_supported()}.")
    if isinstance(estimator, type):
        raise TypeError(
            f"estimator must be a name or an instance, got the class "
            f"{estimator.__name__}. Pass {estimator.__name__!r} or {estimator.__name__}(...)."
        )
    for entry in _ROSTER:
        if isinstance(estimator, entry.cls):
            return entry, estimator, False
    raise TypeError(
        f"estimator must be a name or an instance of a supported estimator, got "
        f"{type(estimator).__name__}. Supported: {_supported()}."
    )


def _check_covariates(entry: _Entry, fitted: Any, covariates: Optional[List[str]]) -> None:
    """Refuse covariates an estimator cannot take, with the way out."""
    if not covariates:
        return
    if entry.cls is WooldridgeDiD:
        raise ValueError(
            "WooldridgeDiD has no covariates argument: it needs to know how each covariate "
            "enters the model. Call WooldridgeDiD().fit() with exovar=, xtvar= or xgvar=, "
            "then aggregate('event_study')."
        )
    if entry.cls is StackedDiD and fitted.balance == "none":
        raise ValueError(
            "StackedDiD uses covariates only to balance the controls. Pass "
            "estimator=StackedDiD(balance='entropy') to use them, or drop covariates."
        )


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------


def _numbers(column: pd.Series) -> np.ndarray:
    return column.to_numpy(dtype=float, na_value=np.nan)


def _check_columns(data: Any, unit: str, time: str, first_treat: str) -> None:
    """Refuse absent or repeated label columns and missing labels."""
    if not isinstance(data, pd.DataFrame):
        raise TypeError(f"data must be a pandas DataFrame, got {type(data).__name__}.")
    for name in (unit, time, first_treat):
        problem = _column_problem(data, name)
        if problem is not None:
            raise ValueError(problem[0].upper() + problem[1:] + ".")
    for name in (unit, time, first_treat):
        n_missing = int(data[name].isna().sum())
        if n_missing:
            hint = " Code never-treated units 0 or np.inf." if name == first_treat else ""
            raise ValueError(f"Column {name!r} has {n_missing} missing value(s).{hint}")


def _check_sparse_fill(data: pd.DataFrame, unit: str) -> None:
    """Refuse a Sparse unit column that dense storage would merge units in (IC-07).

    ``_with_plain_labels`` converts a Sparse unit column to dense storage, which
    writes the fill value in the column's type: a fill such as ``1.0001`` in a
    ``float16`` column becomes ``1.0`` there and merges with a unit stored as
    ``1.0``. The distinct IDs before the conversion (the stored values and, when
    some position is filled, the fill value, compared as Python objects, which
    compare integers and floats exactly) must stay distinct after it. A missing
    fill value is left to ``_check_columns``' refusal.
    """
    column = data[unit]
    dtype = column.dtype
    if not isinstance(dtype, pd.SparseDtype) or pd.isna(dtype.fill_value):
        return

    def plain(value: Any) -> Any:
        return value.item() if isinstance(value, np.generic) else value

    ids = {plain(v) for v in column.array.sp_values}
    if column.array.sp_index.npoints < len(column):
        ids.add(plain(dtype.fill_value))
    if column.sparse.to_dense().nunique(dropna=False) < len(ids):
        raise TypeError(
            f"event_study() cannot use column {unit!r} to identify units: it is a "
            f"pandas Sparse column ({dtype}) whose fill value {dtype.fill_value!r} "
            "becomes another unit's ID when the column is converted to ordinary "
            "storage, which would merge the two units. Rebuild the column in ordinary "
            "storage from your original unit IDs before fitting."
        )


def _with_plain_labels(data: pd.DataFrame, names: Tuple[str, ...]) -> pd.DataFrame:
    """``data`` with the named columns in dense native storage, values unchanged.

    The estimators group by these columns and look values up in them. pandas
    cannot group ``float16`` or the other byte order, and a lookup that misses
    the fill value of a Sparse column returns that value instead of NaN. The
    columns must have no missing value (see ``_check_columns``).
    """
    frame = data.copy(deep=False)
    for name in names:
        column = frame[name]
        if isinstance(column.dtype, pd.SparseDtype):
            column = column.sparse.to_dense()  # np.asarray would pass uint64 through float64
        if isinstance(column.dtype, np.dtype):
            native = column.dtype.newbyteorder("=")
            plain = np.dtype(np.float64) if native == np.float16 else native
            if plain != column.dtype:
                column = pd.Series(column.to_numpy().astype(plain), index=column.index)
        if column.dtype != data[name].dtype:
            frame[name] = column
    return frame


def _with_numeric_labels(data: pd.DataFrame, names: Tuple[str, ...]) -> pd.DataFrame:
    """``data`` with the named label columns read as the estimators read them.

    Every storage of numbers the input contract accepts for time and cohort
    labels (IC-10, IC-13, IC-19: ``object`` columns of plain numbers, other
    float widths, nullable, Sparse and Arrow columns, encoded or not) comes back
    as ``int64`` or ``float64`` from the shared reader. A column that does not
    hold numbers is left for :func:`_check_labels` to refuse.
    """
    frame = data
    for name in names:
        column = data[name]
        try:
            read = _read_label(column, owner="event_study", name=name, exempt=frozenset())
        except TypeError:
            continue
        if read is not None and read is not column:
            if frame is data:
                frame = data.copy(deep=False)
            frame[name] = read
    return frame


def _check_labels(data: pd.DataFrame, unit: str, time: str, first_treat: str) -> None:
    """Refuse unit, period and cohort labels the estimators read differently.

    Left to the estimators, some of these are refused by one and accepted by
    another on a different sample, so their tables would not be comparable.
    """
    for name in (time, first_treat):
        dtype = data[name].dtype
        types = pd.api.types
        if (
            not types.is_numeric_dtype(dtype)
            or types.is_bool_dtype(dtype)
            or types.is_complex_dtype(dtype)
        ):
            raise TypeError(
                f"Column {name!r} must hold numeric period labels, got dtype {dtype}. "
                f"Convert both {time!r} and {first_treat!r} to whole period numbers "
                f"(0 or np.inf for never-treated units in {first_treat!r})."
            )
    periods, cohorts = _numbers(data[time]), _numbers(data[first_treat])
    if not np.isfinite(periods).all():
        raise ValueError(f"Column {time!r} has infinite values.")
    problem = _first_treat_code_problem(data, unit, time, first_treat)
    if problem is not None:
        raise ValueError(problem)
    _check_label_range(data[time], data[first_treat][np.isfinite(cohorts) & (cohorts != 0)])
    for name, values in ((time, periods), (first_treat, cohorts[np.isfinite(cohorts)])):
        fractional = values[values != np.floor(values)]
        if fractional.size:
            raise ValueError(
                f"Column {name!r} must hold whole period numbers, but has "
                f"{fractional.size} fractional value(s), such as {float(fractional[0])!r}. "
                f"Number the periods 1, 2, 3, ... first."
            )
    codes, units = pd.factorize(data[unit])
    varying = pd.Series(cohorts).groupby(codes).nunique() > 1
    if varying.any():
        shown = units[varying.index[varying][:5]].tolist()
        raise ValueError(
            f"Column {first_treat!r} must be constant within each unit, but varies in "
            f"{int(varying.sum())} unit(s), such as {shown!r}. It holds the first treatment "
            f"period, not a 0/1 treatment indicator."
        )


def _check_label_range(periods: pd.Series, cohorts: pd.Series) -> None:
    """Refuse labels that float64 arithmetic cannot tell apart (IC-11).

    Compared as Python integers: as floats, ``2**53 + 1`` equals ``2**53``.
    """
    ends = [
        int(end)
        for labels in (periods, cohorts)
        if len(labels)
        for end in (labels.min(), labels.max())
    ]
    if not ends:
        return
    low, high = min(ends), max(ends)
    if max(-low, high, high - low) >= 2**53:
        raise ValueError(
            f"Columns {periods.name!r} and {cohorts.name!r} have labels from {low} to {high}. "
            f"Labels at or above 2**53 in size, or that far apart, cannot be compared exactly. "
            f"Number the periods 1, 2, 3, ... first."
        )


def _add_column(data: pd.DataFrame, role: str, values: np.ndarray) -> Tuple[pd.DataFrame, str]:
    """A shallow copy of ``data`` with one more column, and that column's name.

    The name has a random part, so it cannot be one the caller passed: if a
    column the caller named is absent, the estimator has to report that and not
    read this one.
    """
    name = f"_event_study_{role}_{uuid4().hex}"
    frame = data.copy(deep=False)
    frame[name] = values
    return frame, name


def _with_zero_never_treated(
    data: pd.DataFrame, time: str, first_treat: str
) -> Tuple[pd.DataFrame, str]:
    """The frame and cohort column to fit, with ``inf`` codes as ``0``.

    Every class reads ``0`` and ``inf`` alike, but a cohort column holding
    ``inf`` is float, and some classes then report float event times. The
    recoded cohorts go into a new column because the caller's may have another
    role, such as ``cluster=``. With periods below 0 a ``0`` code is refused
    (input contract IC-15), so ``inf`` is passed on as it is.
    """
    cohorts = _numbers(data[first_treat])
    never = np.isinf(cohorts)
    if not never.any() or (_numbers(data[time]) < 0).any():
        return data, first_treat
    # Integer cohorts give integer event times, as a column of 0 codes does.
    recoded = np.where(never, 0.0, cohorts).astype(np.int64)
    return _add_column(data, "first_treat", recoded)


def _with_treatment(data: pd.DataFrame, time: str, cohort: str) -> Tuple[pd.DataFrame, str]:
    """The frame with a 0/1 treatment column, and that column's name.

    Periods become integers: ``LPDiD`` looks up the outcome at period ``t + h``,
    and as floats ``2**53 + 1`` is ``2**53``, a period the panel can have.
    """
    cohorts, periods = _numbers(data[cohort]), _numbers(data[time])
    treated = (cohorts > 0) & (periods >= cohorts)
    frame, name = _add_column(data, "treatment", treated.astype(int))
    frame[time] = periods.astype(np.int64)
    return frame, name


def _check_lpdid_timing(
    fitted: Any, data: pd.DataFrame, unit: str, time: str, first_treat: str
) -> None:
    """Refuse fits that ``first_treat`` cannot describe as a 0/1 treatment column.

    ``first_treat`` says nothing about treatment ending, and ``LPDiD`` dates
    adoption at the first period a unit is observed treated.
    """
    if fitted.non_absorbing is not None:
        raise ValueError(
            f"LPDiD(non_absorbing={fitted.non_absorbing!r}) needs the treatment status in every "
            f"period, which {first_treat!r} does not hold. Call LPDiD(...).fit() with treatment=, "
            f"then to_dataframe(level='event_study')."
        )
    late_entry = fitted.pmd == "max"
    future = fitted.control_group == "never_treated"
    if not (late_entry or future):
        return
    codes, units = pd.factorize(data[unit])
    cohorts = _numbers(data[first_treat])
    treated = np.isfinite(cohorts) & (cohorts > 0)
    since = _numbers(data[time]) - cohorts

    def having(rows: np.ndarray) -> np.ndarray:
        return np.bincount(codes[rows & treated], minlength=len(units)) > 0

    before, at, after = having(since < 0), having(since == 0), having(since > 0)
    if late_entry and (before & after & ~at).any():
        found = before & after & ~at
        raise ValueError(
            f"{int(found.sum())} unit(s), such as {units[found][:5].tolist()!r}, have no row in "
            f"their first treatment period. LPDiD(pmd='max') would date their adoption too "
            f"late. Use pmd=None or an integer, or drop these units."
        )
    if future and (before & ~at & ~after).any():
        found = before & ~at & ~after
        raise ValueError(
            f"{int(found.sum())} unit(s), such as {units[found][:5].tolist()!r}, are first treated "
            f"after their last observed period. LPDiD(control_group='never_treated') would use "
            f"them as never-treated controls. Code them 0 in {first_treat!r} if that is intended, "
            f"drop them, or use control_group='clean'."
        )


def _check_lpdid_estimated(fitted: Any, surface: EventStudyResults) -> None:
    """Refuse a table with no estimate in it, as the other classes do.

    ``LPDiD`` itself raises through its pooled estimates, which are skipped here.
    """
    table = surface.to_dataframe()
    estimated = table.loc[~table["is_reference"].astype(bool), "att"].to_numpy(dtype=float)
    if not np.isfinite(estimated).any():
        # As after a fit that raised.
        fitted.results_, fitted.is_fitted_, fitted._fit_meta = None, False, None
        raise ValueError(
            "LPDiD could not estimate any event time. An estimate needs a unit with a row in "
            "its first treatment period and a row before it, and a unit not yet treated with "
            "rows in the same periods."
        )
