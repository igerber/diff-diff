"""The shared input boundary: one entry check that enforces ``docs/input-contract.md``.

Every exported estimator whose ``fit`` takes an outcome column calls
:func:`check_inputs` once, before it reads ``data``. The function never mutates the
caller's frame: it returns either ``data`` itself or a shallow copy whose checked
columns have been converted. It raises ``TypeError`` for a column dtype the contract
refuses and ``ValueError`` for values the contract refuses, naming the estimator and
the column.

This module imports no other ``diff_diff`` module, so every estimator module can
import it without cycles. Estimator modules call it through the module attribute
(``_input_boundary.check_inputs``), which lets ``tests/test_input_contract.py``
observe every call.

Clauses enforced so far: IC-01 (numeric outcomes are converted to ``float64``
exactly), IC-02 (non-numeric outcomes are refused), IC-03 (missing and infinite
outcomes are refused, except missing values in an estimator that documents its
handling of them, ``missing_outcome="unobserved"``), IC-09 (duplicate unit-time rows
are refused on fit paths that declare one row per unit and period, ``unit_time=``)
and, on the time and cohort columns a fit declares (``labels=``), IC-10 to IC-15 and
IC-19 (labels are whole numbers below ``2**53``, the never-treated markers are ``0``
and ``+inf``, and unevenly spaced periods give a warning). The unit and time columns a
fit groups by (``unit_time=`` or ``key_columns=``) are read into storage pandas can
group (IC-07, IC-10): ``float16`` becomes ``float64`` and a non-native byte order
becomes native, with the values unchanged. Fits that pass ``fe_covariates`` refuse
the fixed-effect keys as covariates (IC-25). Fits that pass ``covariates`` give one
warning when the level of a covariate is so large that estimates can lose it (IC-27)
and refuse a name that an argument lists twice (IC-28).

For the estimators exempt from IC-03, :func:`observed_rows` gives the rows that stay
in the estimation sample: units (rows) with no observed outcome leave it.
"""

import numbers
import warnings
from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
from fractions import Fraction
from typing import (
    Any,
    Callable,
    Dict,
    FrozenSet,
    Hashable,
    Iterable,
    Iterator,
    List,
    NamedTuple,
    Optional,
    Tuple,
)

import numpy as np
import pandas as pd

from diff_diff.utils import _covariate_values, stacklevel_outside_package

__all__ = [
    "check_inputs",
    "covariate_level_apart",
    "covariate_level_once",
    "joined_names",
    "level_warning_of",
    "name_list",
    "observed_rows",
    "readable_keys",
    "take_rows",
]

# Python and numpy scalar types an ``object`` outcome column may hold (IC-01).
_REAL_SCALARS = (bool, int, float, np.bool_, np.integer, np.floating)

_INT_EXACT_LIMIT = 2**53
_INT64_MAX = int(np.iinfo(np.int64).max)

# Label clauses a fit path may exempt itself from (``label_exempt=``).
_LABEL_CLAUSES = ("IC-11", "IC-12", "IC-13", "IC-14", "IC-15", "IC-19")


def check_inputs(
    data: Any,
    *,
    owner: str,
    outcome: Optional[Hashable] = None,
    missing_outcome: str = "refuse",
    out_of_sample: Any = None,
    unit_time: Optional[Tuple[Hashable, Hashable]] = None,
    labels: Iterable[Hashable] = (),
    label_exempt: Tuple[str, ...] = (),
    negative_cohorts: bool = False,
    key_columns: Iterable[Hashable] = (),
    unit: Optional[Hashable] = None,
    fe_covariates: Optional[List[str]] = None,
    covariates: Any = None,
    covariate_arguments: Optional[Dict[str, Any]] = None,
    needed: Iterable[Any] = (),
    survey_design: Any = None,
    level_note: str = "",
) -> Any:
    """Apply the input contract to ``data`` and return the frame the fit should use.

    Parameters
    ----------
    data : pandas.DataFrame
        The caller's data. Anything that is not a DataFrame is returned unchanged,
        so the estimator's own type check still reports it.
    owner : str
        Name of the estimator, used in error messages.
    outcome : hashable, optional
        Name of the outcome column. An absent column is left to the estimator's
        own missing-column check.
    missing_outcome : {"refuse", "unobserved"}, default "refuse"
        The IC-03 exception. ``"refuse"`` refuses every missing value.
        ``"unobserved"`` is only for an estimator that documents in REGISTRY.md how it
        reads a missing outcome (ChainedDiD as an unobserved unit-date; the others
        warn when they use it, see ``docs/input-contract.md``): missing values
        (``NaN``, ``pd.NA``, ``None``, ``pd.NaT``) are passed on as ``NaN``. Infinite
        values are refused under both settings. This function does not warn; the
        estimator does.
    out_of_sample : array-like of bool, optional
        Rows outside the fit's sample. A missing outcome there is not refused
        (IC-03; it is passed on as ``NaN``, and an infinite value is still refused),
        and the rows are not checked for duplicate keys (IC-09). Used by an
        estimator whose survey path treats zero-weight rows as out of sample, and by
        one that leaves some units out of the fit.
    unit_time : (hashable, hashable), optional
        The unit and time columns of a fit path that takes one row per unit and
        period (IC-09). A (unit, time) pair on more than one row is refused. Rows
        with a missing key, and rows flagged by ``out_of_sample``, are not checked;
        the outcome plays no part. Keys are compared as given (no coercion). A
        categorical unit column loses its unused categories, so a ``groupby`` that
        keeps them (pandas < 3) adds no unit without rows.
    labels : iterable of hashable, default ()
        The time column and, optionally, the cohort column the fit does label
        arithmetic on, in that order (IC-10 to IC-15, IC-19). Integer columns of any
        width become native ``int64`` (nullable ``Int64`` when they hold a missing
        value) and every other numeric form becomes ``float64``; values never change.
        Labels the clauses refuse raise, and unevenly spaced periods warn.
    label_exempt : tuple of str, default ()
        Label clauses this fit path does not follow, for an estimator whose own
        convention ``docs/input-contract.md`` describes. Exempting IC-12 and IC-13
        passes on dates, strings and ``object`` columns unread.
    negative_cohorts : bool, default False
        Accept finite cohort labels below ``0`` (IC-15). Only for an estimator whose
        results are those of the same labels shifted to positive values.
    key_columns : iterable of hashable, default ()
        Further columns the fit groups by or looks values up in, typically the unit
        and time columns of a fit path that does not pass ``unit_time``. These and
        the ``unit_time`` columns go through :func:`readable_keys`.
    unit : hashable, optional
        The column that identifies units, when the fit uses one and does not pass
        ``unit_time`` (whose first column is the unit). A unit column stored as a
        pandas Sparse column is refused (IC-07).
    fe_covariates : list of str, optional
        Covariates for a fit whose fixed effects absorb the grouping keys. Passing
        this list refuses names from ``key_columns`` or ``unit_time`` (IC-25).
    covariates : iterable of str, optional
        The covariates the fit adjusts for (IC-27). One warning names those whose mean
        is more than ``1e5`` of their standard deviations from zero, whatever
        ``rank_deficient_action`` is. A string, a one-shot iterator (see
        :func:`name_list`) and a column that does not hold real numbers are skipped:
        the estimator's own checks report them. A name listed twice is refused (IC-28).
    covariate_arguments : dict of str to iterable, optional
        The arguments that ``covariates`` joins, by name, such as ``exovar`` and ``xtvar``.
        IC-28 then checks each of them on its own.
    needed : iterable, optional
        Further columns whose missing values make the fit drop the row, such as a running
        variable. IC-27 does not read such rows; names that are ``None`` are skipped.
    survey_design : SurveyDesign, optional
        The survey design of the fit. IC-27 does not read rows with a weight of zero.
    level_note : str, optional
        A sentence to end the IC-27 warning with, for a fit to which the general advice
        does not apply as it stands.

    Returns
    -------
    pandas.DataFrame
        ``data`` itself when nothing needs converting, otherwise a shallow copy with
        the outcome column converted to ``float64``, the ``labels`` columns
        converted to ``int64`` or ``float64``, the key columns in readable storage
        and unused categories dropped from a categorical unit column.

    Raises
    ------
    TypeError
        The outcome column (IC-02) or a label column (IC-12, IC-13) is not numeric,
        or the unit column is stored as a pandas Sparse column (IC-07).
    ValueError
        An outcome value cannot be represented exactly in ``float64`` (IC-01), the
        outcome holds a missing or infinite value that is not exempt (IC-03), or a
        (unit, time) pair repeats (IC-09). A label is missing, infinite, fractional,
        too large, or a cohort code the contract refuses (IC-11, IC-15, IC-19). Also
        raised for a fixed-effect key in the covariates (IC-25), a duplicate
        covariate name (IC-28), or an unknown ``missing_outcome`` or
        ``label_exempt`` entry.

    Notes
    -----
    The order is the label clauses, IC-09, IC-25, IC-28, IC-01 to IC-03, then IC-27, so a duplicate
    row whose copy has a missing outcome is reported as a duplicate. An unhashable, absent or
    repeated column name is skipped: the estimator's own checks report it.
    """
    if missing_outcome not in ("refuse", "unobserved"):
        raise ValueError(
            f"missing_outcome must be 'refuse' or 'unobserved', got {missing_outcome!r}"
        )
    unknown = [clause for clause in label_exempt if clause not in _LABEL_CLAUSES]
    if unknown:
        raise ValueError(f"unknown label_exempt entries {unknown}; use {_LABEL_CLAUSES}")
    if not isinstance(data, pd.DataFrame):
        return data
    if unit is None and unit_time is not None:
        unit = unit_time[0]
    # Before the label clauses, which convert a Sparse label column: a column that
    # is both the unit and a label (a cohort per unit) is checked as given.
    _refuse_sparse_unit(data, unit, owner=owner)
    data = _apply_label_clauses(
        data,
        tuple(labels),
        owner=owner,
        exempt=frozenset(label_exempt),
        negative_cohorts=negative_cohorts,
    )
    keys = tuple(key_columns) + (tuple(unit_time) if unit_time is not None else ())
    if keys or unit is not None:
        data = readable_keys(data, keys, owner=owner, unit=unit)
    if unit_time is not None:
        data = _drop_unused_unit_categories(data, unit_time[0])
        _check_unique_keys(data, unit_time, owner=owner, out_of_sample=out_of_sample)
    if fe_covariates:
        overlap = [name for name in keys if name in fe_covariates]
        if overlap:
            raise ValueError(
                f"{owner}: Remove {overlap} from covariates. Unit and time fixed effects "
                "already account for these columns."
            )
    if covariate_arguments is None:
        covariate_arguments = {"covariates": covariates}
    for argument, listed in covariate_arguments.items():
        _check_unique_covariates(listed, owner=owner, argument=argument)
    if outcome is not None:
        data = _apply_outcome_clauses(
            data,
            outcome,
            owner=owner,
            allow_missing=missing_outcome == "unobserved",
            out_of_sample=out_of_sample,
        )
    names = joined_names(covariates)
    if names:
        rows = np.ones(len(data), dtype=bool)
        if out_of_sample is not None:
            rows &= ~_sample_mask(out_of_sample, len(data), owner=owner)
        for name in (outcome, *needed):
            rows &= _where(data, name, np.isfinite)
        rows &= _where(data, getattr(survey_design, "weights", None), lambda weight: weight != 0)
        _warn_covariate_level(data, names, rows, owner=owner, note=level_note)
    return data


def name_list(names: Any) -> Any:
    """``names`` as a list when it is a one-shot iterator, otherwise unchanged.

    For an estimator that accepts a generator of column names: the shared check reads
    the names too, and would leave none for the fit.
    """
    return list(names) if isinstance(names, Iterator) else names


def joined_names(*groups: Any) -> List[Any]:
    """The names of several column-list arguments of one fit, for ``covariates=``.

    Leaves out what is not a list of names (``None``, a string, a one-shot iterator):
    the estimator's own checks report it.
    """
    return [
        name
        for group in groups
        if isinstance(group, Iterable) and not isinstance(group, (str, bytes, Iterator))
        for name in group
    ]


def _apply_outcome_clauses(
    data: pd.DataFrame,
    outcome: Hashable,
    *,
    owner: str,
    allow_missing: bool,
    out_of_sample: Any,
) -> pd.DataFrame:
    """IC-01 to IC-03. Returns ``data``, or a shallow copy with the converted outcome."""
    column = _single_column(data, outcome)
    if column is None:
        return data
    dtype = column.dtype
    native = isinstance(dtype, np.dtype) and dtype.type is np.float64 and dtype.isnative
    if native:
        values = column.to_numpy()
    else:
        # Everything else is converted; that includes float64 in the other byte
        # order and an 8-byte longdouble (Apple silicon), which compares equal to
        # float64 but keeps a type numpy.linalg refuses.
        if isinstance(dtype, np.dtype) and not dtype.isnative:
            # Non-native byte order: the same values in native order (pandas and
            # most estimators cannot read a non-native buffer).
            column = pd.Series(
                column.to_numpy().astype(dtype.newbyteorder("=")), index=column.index
            )
        values = _outcome_to_float64(column, owner=owner, name=outcome)
    _check_finite(
        values,
        column,
        owner=owner,
        name=outcome,
        allow_missing=allow_missing,
        out_of_sample=out_of_sample,
    )
    if native:
        return data
    out = data.copy(deep=False)
    out[outcome] = values
    return out


#: Largest level of a covariate, ``|mean| / standard deviation``, that IC-27 covers.
#: Measured, see REGISTRY.md, "Known limitation: covariates with an extreme level or scale".
_COVARIATE_LEVEL_LIMIT = 1e5

_LEVEL_WARNED: ContextVar[Optional[List[Hashable]]] = ContextVar(
    "diff_diff_covariate_level_warned", default=None
)


@contextmanager
def covariate_level_once(warned: List[Hashable]) -> Iterator[None]:
    """While active, IC-27 names only covariates not yet in ``warned``, and adds them to it.

    For code that fits many times for one call of the user: it creates one list per call
    and passes it around each fit, so the first fit in which a covariate is too far from
    zero warns about it and the later ones do not repeat it. Inside another such block
    the outer list counts.
    """
    outer = _LEVEL_WARNED.get()
    with _level_list(warned if outer is None else outer):
        yield


@contextmanager
def covariate_level_apart() -> Iterator[None]:
    """While active, IC-27 neither reads nor extends the list of :func:`covariate_level_once`.

    For fits whose warnings are recorded and may be discarded: a covariate counts as named
    only when :func:`warn_covariate_levels` reports it.
    """
    with _level_list(None):
        yield


@contextmanager
def _level_list(warned: Optional[List[Hashable]]) -> Iterator[None]:
    token = _LEVEL_WARNED.set(warned)
    try:
        yield
    finally:
        _LEVEL_WARNED.reset(token)


def _where(data: pd.DataFrame, name: Any, test: Callable[[np.ndarray], np.ndarray]) -> Any:
    """The rows where a column of numbers passes ``test``; ``True`` if there is no such column."""
    column = None if name is None else _single_column(data, name)
    values = None if column is None else _real_values(column)
    return True if values is None else test(values)


class CovariateLevelWarning(UserWarning):
    """The IC-27 warning, with the covariates as data so that repeated fits can be merged."""

    def __init__(self, owner: str, levels: Dict[Hashable, float], note: str = "") -> None:
        super().__init__(owner, levels, note)
        self.owner, self.levels, self.note = owner, levels, note

    def __str__(self) -> str:
        listed = ", ".join(f"'{name}'" for name in self.levels)
        several = len(self.levels) > 1
        return (
            f"{self.owner}: the values of covariate{'s' if several else ''} {listed} lie "
            f"{'up to ' if several else ''}about {max(self.levels.values()):.0e} standard "
            f"deviations from zero. Above about {_COVARIATE_LEVEL_LIMIT:.0e}, estimates and "
            "standard errors can be wrong, because rounding hides the variation of the "
            f"covariate. Subtract a constant from {'each' if several else 'it'}, for example its "
            f"mean, and pass the result as a new column (docs/input-contract.md, IC-27).{self.note and ' ' + self.note}"
        )


def level_warning_of(
    records: Iterable[warnings.WarningMessage], known: Iterable[Hashable] = ()
) -> Optional[CovariateLevelWarning]:
    """The IC-27 warnings among ``records`` as one that names each covariate once.

    For code that records the warnings of many fits and reports them together. ``known``
    are covariates already reported; ``None`` when nothing is left.
    """
    merged: Dict[Hashable, float] = {}
    last: Optional[CovariateLevelWarning] = None
    notes: List[str] = []
    for record in records:
        found = record.message
        if isinstance(found, CovariateLevelWarning):
            last = found
            if found.note and found.note not in notes:
                notes.append(found.note)
            for name, level in found.levels.items():
                if name not in known:
                    merged[name] = max(level, merged.get(name, 0.0))
    if last is None or not merged:
        return None
    return CovariateLevelWarning(last.owner, merged, " ".join(notes))


def warn_covariate_levels(
    owner: str, levels: Dict[Hashable, float], note: Callable[[List[Hashable]], str]
) -> None:
    """Give the IC-27 warning for ``levels``, without the covariates this call already named.

    ``note`` gets the names that are left and returns the sentence that ends the warning.
    """
    warned = _LEVEL_WARNED.get()
    large = {name: level for name, level in levels.items() if name not in (warned or ())}
    if not large:
        return
    if warned is not None:
        warned.extend(large)
    warnings.warn(
        CovariateLevelWarning(owner, large, note(list(large))),
        stacklevel=stacklevel_outside_package(),
    )


def _warn_covariate_level(
    data: pd.DataFrame, names: List[Any], rows: np.ndarray, *, owner: str, note: str
) -> None:
    """IC-27: one warning that names the covariates with a very large level. Never raises."""
    warned = _LEVEL_WARNED.get()
    large: Dict[Hashable, float] = {}
    for name in names:
        column = _single_column(data, name)
        if column is None or name in large or name in (warned or ()):
            continue
        values = _real_values(column)
        if values is None:
            continue
        level = _level(values[rows & np.isfinite(values)])
        if level > _COVARIATE_LEVEL_LIMIT:
            large[name] = level
    warn_covariate_levels(owner, large, lambda _: note)


def _real_values(column: pd.Series) -> Optional[np.ndarray]:
    """The column as ``float64``, or ``None`` when it does not hold real numbers.

    Unlike IC-01 this rounds and never raises: it only measures the column.
    """
    try:
        with np.errstate(all="ignore"):
            if _is_encoded_arrow(column.dtype):
                column = _decode_encoded_arrow(column, owner="", name="")
            if column.dtype == object:
                held = pd.api.types.infer_dtype(column, skipna=True)
                if held not in ("integer", "floating", "mixed-integer-float", "boolean", "decimal"):
                    return None
                null = np.asarray(column.isna(), dtype=bool)
                values = np.full(len(column), np.nan, dtype=np.float64)
                values[~null] = column.to_numpy()[~null].astype(np.float64)
                return values
            if isinstance(column.dtype, pd.SparseDtype):
                column = column.sparse.to_dense()
            if not pd.api.types.is_numeric_dtype(column.dtype):
                return None
            if pd.api.types.is_complex_dtype(column.dtype):
                return None
            if isinstance(column.dtype, np.dtype):
                return column.to_numpy().astype(np.float64, copy=False)
            return column.to_numpy(dtype=np.float64, na_value=np.nan)
    except (TypeError, ValueError, OverflowError, NotImplementedError):
        return None


def _level(values: np.ndarray) -> float:
    """``|mean| / standard deviation``; ``0`` for a column that is constant up to rounding.

    Centering such a column would turn its rounding noise into a regressor.
    """
    if not values.size:
        return 0.0
    with np.errstate(all="ignore"):
        # Differences from one of the values keep the spread exact at a large level.
        centered = values - values[0]
        scale = np.abs(centered).max()
        if not scale > 0 or not np.isfinite(scale):
            return 0.0
        centered /= scale
        spread = scale * centered.std()
        mean = abs(values[0] + scale * centered.mean())
        if not spread > 8 * np.finfo(np.float64).eps * mean:
            return 0.0
        return float(mean / spread)


def _check_finite(
    values: np.ndarray,
    column: pd.Series,
    *,
    owner: str,
    name: Hashable,
    allow_missing: bool,
    out_of_sample: Any,
) -> None:
    """Refuse the missing and infinite outcome values IC-03 does not exempt."""
    bad = ~np.isfinite(values)
    if not bad.any():
        return
    infinite = np.isinf(values)
    if allow_missing:
        if infinite.any():
            first = int(np.argmax(infinite))
            count = int(np.count_nonzero(infinite))
            raise ValueError(_infinite_message(owner, name, count, column.iloc[first]))
        return
    refused = bad
    if out_of_sample is not None:
        mask = _sample_mask(out_of_sample, bad.size, owner=owner)
        refused = (bad & ~mask) | infinite
    if refused.any():
        first = int(np.argmax(refused))
        raise ValueError(
            _missing_message(owner, name, int(np.count_nonzero(refused)), column.iloc[first])
        )


def complete_covariates(
    data: Any, covariates: Optional[Iterable[Hashable]], *, owner: str
) -> Tuple[Optional[np.ndarray], List[Hashable]]:
    """A boolean mask of the rows with a value in every covariate, and what is missing.

    Returns ``(None, [])`` when no covariate value is missing, else the mask and the
    names of the covariates with missing values. Covariates are read as the fit
    reads them, in any storage. A column that is absent, repeated or does not hold
    numbers counts as complete, so that the estimator's own checks report it.

    Raises
    ------
    ValueError
        No row has a value in every covariate.
    """
    if not isinstance(data, pd.DataFrame) or covariates is None or len(data) == 0:
        return None, []
    complete = np.ones(len(data), dtype=bool)
    missing: List[Hashable] = []
    for name in dict.fromkeys(covariates):
        column = _single_column(data, name)
        values = None if column is None else _covariate_values(column)
        if (
            values is None
            and column is not None
            and isinstance(column.dtype, pd.CategoricalDtype)
            and column.cat.categories.dtype.kind in "biuf"
        ):
            # Estimation reads a categorical with number labels as those numbers.
            values = column.astype(np.float64).to_numpy()
        if values is not None and np.isnan(values).any():
            complete &= ~np.isnan(values)
            missing.append(name)
    if complete.all():
        return None, []
    if not complete.any():
        raise ValueError(
            f"{owner}: no row has a value in every covariate (missing values in "
            f"{', '.join(map(repr, missing))}); there is nothing to estimate."
        )
    return complete, missing


def observed_rows(
    data: Any,
    *,
    owner: str,
    outcome: Hashable,
    unit: Optional[Hashable] = None,
    complete: Optional[np.ndarray] = None,
) -> Optional[np.ndarray]:
    """IC-03 exempt estimators: a boolean mask of the rows to keep, or ``None``.

    With ``unit=<column>``, a row is kept when its unit has at least one observed
    (finite) outcome; rows with a missing unit ID are kept for the estimator's own
    handling. With ``unit=None``, a row is kept when its own outcome is observed.
    ``complete`` marks the rows with complete covariates (:func:`complete_covariates`):
    a unit then also needs one such row, and with ``unit=None`` the row itself has to
    be one.
    ``None`` means every row is kept, and is also returned when ``data`` is not a
    DataFrame or a named column is absent (the estimator's own checks report that).

    Raises
    ------
    ValueError
        No outcome is observed at all, or none together with complete covariates.
    """
    if not isinstance(data, pd.DataFrame):
        return None
    column = _single_column(data, outcome)
    if column is None:
        return None
    try:
        values = np.asarray(column.to_numpy(), dtype=np.float64)
    except (TypeError, ValueError):
        return None
    observed = np.isfinite(values)
    if observed.all() and complete is None:
        return None
    if not observed.any():
        raise ValueError(
            f"{owner}: outcome column {outcome!r} has no observed value; there is "
            "nothing to estimate."
        )
    if unit is None:
        keep = observed if complete is None else observed & complete
        kept = keep
    else:
        units = _single_column(data, unit)
        if units is None:
            return None
        kept = units.isin(units[observed].dropna().unique()).to_numpy(dtype=bool)
        if complete is not None:
            kept = kept & units.isin(units[complete].dropna().unique()).to_numpy(dtype=bool)
        keep = kept | units.isna().to_numpy(dtype=bool)
    if complete is not None and not kept.any():
        raise ValueError(
            f"{owner}: no {'row' if unit is None else 'unit'} has both an observed "
            f"{outcome!r} and a value in every covariate; there is nothing to estimate."
        )
    return None if keep.all() else keep


def take_rows(
    data: pd.DataFrame, keep: np.ndarray, unit: Optional[Hashable] = None
) -> pd.DataFrame:
    """``data`` restricted to the rows ``keep`` marks (positional), index unchanged.

    A categorical ``unit`` column loses the categories of the units that left, so a
    ``groupby`` that keeps unused categories (pandas < 3) does not bring them back.
    """
    out = data[np.asarray(keep, dtype=bool)]
    if unit is not None:
        units = _single_column(out, unit)
        if units is not None and isinstance(units.dtype, pd.CategoricalDtype):
            out = out.copy()
            out[unit] = units.cat.remove_unused_categories()
    return out


def readable_keys(
    data: pd.DataFrame,
    names: Iterable[Hashable],
    *,
    owner: str = "This estimator",
    unit: Optional[Hashable] = None,
) -> pd.DataFrame:
    """``data`` with the named columns in storage pandas can group and index.

    pandas cannot group or index ``float16`` or a non-native byte order (IC-07,
    IC-10), so ``float16`` becomes ``float64`` and any other numpy dtype in the
    non-native byte order becomes native. Values never change. Other storage,
    Sparse included, is passed on as it is, except that a ``unit`` column stored
    as a pandas Sparse column is refused (IC-07): a lookup of units in a Sparse
    column can return its fill value for a unit the lookup does not hold, which
    gives that unit another unit's data. Returns ``data`` itself when nothing
    needs converting, otherwise a shallow copy. An unhashable, absent or repeated
    name is skipped.

    Raises
    ------
    TypeError
        The ``unit`` column is stored as a pandas Sparse column.
    """
    _refuse_sparse_unit(data, unit, owner=owner)
    changes: Dict[Hashable, pd.Series] = {}
    for name in names:
        column = _single_column(data, name)
        if column is None or name in changes:
            continue
        dtype = column.dtype
        if not isinstance(dtype, np.dtype) or dtype.kind in ("O", "V"):
            continue
        plain = np.dtype(np.float64) if dtype.type is np.float16 else dtype
        plain = plain.newbyteorder("=")
        if plain != dtype:
            changes[name] = pd.Series(
                column.to_numpy().astype(plain), index=column.index, name=column.name
            )
    if not changes:
        return data
    out = data.copy(deep=False)
    for name, converted in changes.items():
        out[name] = converted
    return out


def _refuse_sparse_unit(data: pd.DataFrame, unit: Optional[Hashable], *, owner: str) -> None:
    """Raise ``TypeError`` when the ``unit`` column is stored as a Sparse column (IC-07)."""
    units = _single_column(data, unit) if unit is not None else None
    if units is None or not isinstance(units.dtype, pd.SparseDtype):
        return
    raise TypeError(
        f"{owner} cannot use column {unit!r} to identify units because it is stored "
        f"as a pandas Sparse column ({units.dtype}). In a Sparse column, a unit that "
        "is missing from a lookup can come back as the column's fill value instead of "
        "as missing, so one unit could be given another unit's data. Rebuild the "
        "column in ordinary storage from your original unit IDs before fitting. "
        "Converting the Sparse column itself can change IDs: in a float16 column, "
        "for example, the fill value can round onto another unit's ID."
    )


def _labels_like(labels: List[Any], index: pd.Index) -> pd.Index:
    """``labels`` in the type of ``index``, for a lookup in it (IC-07).

    As a plain list, small integers next to integers above ``2**63`` become ``float64``,
    which rounds neighbouring labels to the same number.
    """
    return pd.Index(labels, dtype=index.dtype, tupleize_cols=False)


def _drop_unused_unit_categories(data: pd.DataFrame, unit: Hashable) -> pd.DataFrame:
    """``data`` with unused categories dropped from a categorical ``unit`` column.

    On pandas < 3 a ``groupby`` over a categorical keeps unused categories, which
    would add an all-missing unit (and a missing PSU in a unit-level survey design).
    """
    units = _single_column(data, unit)
    if units is None or not isinstance(units.dtype, pd.CategoricalDtype):
        return data
    used = units.cat.remove_unused_categories()
    if len(used.cat.categories) == len(units.cat.categories):
        return data
    out = data.copy(deep=False)
    out[unit] = used
    return out


def _single_column(data: pd.DataFrame, name: Any) -> Optional[pd.Series]:
    """The column ``name`` names, or ``None`` when it is unhashable, absent or repeated.

    Those three cases are left to the estimator's own checks.
    """
    try:
        present = name in data.columns
    except TypeError:  # an unhashable label
        return None
    if not present:
        return None
    column = data[name]
    if isinstance(column, pd.DataFrame):  # a repeated label: out of contract
        return None
    return column


def needs_ic13(data: Any, name: Hashable) -> bool:
    """Whether a path that also takes dates and categories still needs IC-13 for ``name``.

    True for an ``object`` column of integers and floats, which IC-13 reads as numbers, and
    for Arrow decimals, which it refuses: pandas calls them numeric, and a cut to integers
    would merge periods.
    """
    column = _single_column(data, name) if isinstance(data, pd.DataFrame) else None
    if column is None:
        return False
    if column.dtype != object:
        arrow_dtype = getattr(column.dtype, "pyarrow_dtype", None)
        return arrow_dtype is not None and str(arrow_dtype).startswith("decimal")
    held = pd.api.types.infer_dtype(column, skipna=True)
    return held in ("integer", "floating", "mixed-integer-float")


def n_periods(data: Any, time: Hashable) -> int:
    """Distinct periods in ``data``, for a fit whose label arithmetic depends on it.

    ``0`` when there is no such column; the estimator's own checks report it.
    """
    column = _single_column(data, time) if isinstance(data, pd.DataFrame) else None
    if column is None:
        return 0
    if _is_encoded_arrow(column.dtype):  # Arrow cannot count the values of an encoded column
        column = pd.Series(column.to_numpy(dtype=object, na_value=None))
    return int(_native_order(column).nunique())


def _sample_mask(out_of_sample: Any, n_rows: int, *, owner: str) -> np.ndarray:
    mask = np.asarray(out_of_sample, dtype=bool)
    if mask.shape != (n_rows,):
        raise ValueError(f"{owner}: out_of_sample has {mask.size} entries for {n_rows} rows.")
    return mask


def _apply_label_clauses(
    data: pd.DataFrame,
    labels: Tuple[Hashable, ...],
    *,
    owner: str,
    exempt: FrozenSet[str],
    negative_cohorts: bool,
) -> pd.DataFrame:
    """IC-10 to IC-15 and IC-19 on ``labels = (time[, cohort])``.

    Returns ``data``, or a shallow copy with the converted label columns.
    """
    changes: Dict[Hashable, pd.Series] = {}
    seen: List[Optional[_LabelValues]] = [None, None]
    for position, name in enumerate(labels):
        column = _single_column(data, name)
        if column is None:
            continue
        read = _read_label(column, owner=owner, name=name, exempt=exempt)
        if read is None:  # exempt from IC-12 and IC-13: passed on unread
            continue
        if read is not column:
            changes[name] = read
        seen[position] = _label_values(read)
    time, cohort = seen
    if time is not None:
        _check_time_labels(time, labels[0], owner=owner, exempt=exempt)
    if cohort is not None:
        _check_cohort_labels(
            cohort,
            labels[1],
            time,
            labels[0],
            owner=owner,
            exempt=exempt,
            negative_cohorts=negative_cohorts,
        )
    if time is not None and "IC-11" not in exempt:
        _check_label_span(time, cohort, labels, owner=owner)
    if time is not None and "IC-14" not in exempt:
        _warn_uneven_periods(time, labels[0], owner=owner)
    if not changes:
        return data
    out = data.copy(deep=False)
    for name, converted in changes.items():
        out[name] = converted
    return out


class _LabelValues(NamedTuple):
    """What a label column holds: sorted distinct finite values, and the rest counted."""

    finite: List[Any]  # Python ints and floats, so comparisons are exact
    n_missing: int
    n_neg_inf: int
    n_pos_inf: int


def _label_values(column: pd.Series) -> _LabelValues:
    """The distinct labels of a column :func:`_read_label` returned."""
    null = np.asarray(column.isna(), dtype=bool)
    n_missing = int(np.count_nonzero(null))
    # Missing entries go first: numpy reads a nullable integer column that holds
    # one through float64, which rounds 2**53 + 1.
    present = (column[~null] if n_missing else column).to_numpy()
    if present.dtype == object:  # nullable values on older pandas
        present = present.astype(_inner_dtype(column.dtype))
    if not present.dtype.isnative:  # uint64 above the int64 range, which pandas cannot sort
        present = present.astype(present.dtype.newbyteorder("="))
    if present.dtype.kind != "f":
        return _LabelValues(np.sort(pd.unique(present)).tolist(), n_missing, 0, 0)
    n_neg, n_pos = int(np.sum(np.isneginf(present))), int(np.sum(np.isposinf(present)))
    if n_neg or n_pos:
        present = present[np.isfinite(present)]
    return _LabelValues(np.sort(pd.unique(present)).tolist(), n_missing, n_neg, n_pos)


def _read_label(
    column: pd.Series, *, owner: str, name: Hashable, exempt: FrozenSet[str]
) -> Optional[pd.Series]:
    """A label column as native ``int64``, nullable ``Int64`` or native ``float64``.

    Returns ``column`` itself when it already is one. A ``uint64`` column above the
    ``int64`` range is returned as it is, for IC-11 to refuse. A column that does not
    hold numbers raises ``TypeError`` (IC-12 for dates, IC-13 for the rest), or gives
    ``None`` when the fit path is exempt from the clause; that includes every
    ``object`` column of a path exempt from IC-13, and every non-native float
    column of a path exempt from IC-19.
    """
    dtype = column.dtype
    if isinstance(dtype, np.dtype) and dtype.kind == "O":
        if "IC-13" in exempt:
            return None
        return _object_label(column, owner=owner, name=name)
    if _is_encoded_arrow(dtype):
        try:
            column = _decode_encoded_arrow(column, owner=owner, name=name)
        except TypeError:
            _not_numeric_label(dtype, "", owner=owner, name=name, exempt=exempt)
            return None
    inner = _inner_dtype(column.dtype)
    kind = getattr(inner, "kind", "")
    if kind not in ("i", "u", "f") or _is_arrow_extension(dtype):
        _not_numeric_label(dtype, kind, owner=owner, name=name, exempt=exempt)
        return None
    sparse = isinstance(dtype, pd.SparseDtype)
    if kind != "f" and not sparse:
        converted = _label_to_int64(column)
        return column if converted is None else converted
    if isinstance(dtype, np.dtype) and dtype.type is np.float64 and dtype.isnative:
        return column
    if "IC-19" in exempt:  # the estimator reads its own clock, at its own precision
        return None
    try:
        values = _outcome_to_float64(column, owner=owner, name=name)
    except (TypeError, ValueError):
        raise ValueError(_inexact_label_message(owner, name, dtype)) from None
    if kind != "f" and np.all(np.abs(values) < _INT_EXACT_LIMIT):  # Sparse integers
        values = values.astype(np.int64)
    return pd.Series(values, index=column.index, name=column.name)


def _object_label(column: pd.Series, *, owner: str, name: Hashable) -> pd.Series:
    """An ``object`` label column of plain integers and floats as ``int64`` or ``float64``."""
    null = np.asarray(column.isna(), dtype=bool)
    items = column.to_numpy(dtype=object)[~null]
    held = pd.api.types.infer_dtype(items, skipna=False)
    if held not in ("integer", "floating", "mixed-integer-float", "empty"):
        kind = "M" if held in _OBJECT_DATES else ""
        held = "mixed" if held == "mixed-integer" else held
        _not_numeric_label(
            f"object (holding {held} values)", kind, owner=owner, name=name, exempt=frozenset()
        )
    integers = [int(item) for item in items if isinstance(item, (int, np.integer))]
    large = next((item for item in integers if abs(item) >= _INT_EXACT_LIMIT), None)
    if large is not None:
        raise ValueError(_large_label_message(owner, name, large))
    if len(integers) == len(column):
        return pd.Series(np.array(integers, dtype=np.int64), index=column.index, name=column.name)
    held_values = items.astype(np.float64)
    if np.any(held_values != items):  # an extended-precision item was rounded
        raise ValueError(_inexact_label_message(owner, name, f"object (holding {held} values)"))
    values = np.full(len(column), np.nan, dtype=np.float64)
    values[~null] = held_values
    return pd.Series(values, index=column.index, name=column.name)


# What pd.api.types.infer_dtype calls an object column of dates.
_OBJECT_DATES = ("datetime64", "datetime", "date", "timedelta64", "timedelta", "time", "period")


def _not_numeric_label(
    dtype: Any, kind: str, *, owner: str, name: Hashable, exempt: FrozenSet[str]
) -> None:
    """Refuse a label column that does not hold numbers, unless it is exempt."""
    dates = not isinstance(dtype, str) and (
        isinstance(dtype, pd.PeriodDtype) or pd.api.types.is_datetime64_any_dtype(dtype)
    )
    clause = "IC-12" if dates or kind in ("m", "M") else "IC-13"
    if clause in exempt:
        return
    if dates:
        hint = (
            f"Number the periods first, for example data['{name}'].dt.year for yearly data or "
            f"4 * data['{name}'].dt.year + data['{name}'].dt.quarter for quarterly data, and "
            "recode the time column and the treatment dates the same way."
        )
    elif clause == "IC-12" or (isinstance(dtype, pd.CategoricalDtype) and dtype.ordered):
        hint = f"{_RENUMBER}."
    else:
        hint = f"Convert it first, for example pd.to_numeric(data['{name}'])."
    raise TypeError(
        f"{owner}: label column '{name}' has dtype {dtype}; time and cohort labels must be "
        f"integers or whole-number floats. {hint} (docs/input-contract.md, {clause})."
    )


def _check_time_labels(
    time: _LabelValues, name: Hashable, *, owner: str, exempt: FrozenSet[str]
) -> None:
    if "IC-19" not in exempt:
        n_bad = time.n_missing + time.n_neg_inf + time.n_pos_inf
        if n_bad:
            raise ValueError(
                f"{owner}: time column '{name}' has {n_bad} missing or infinite value(s). "
                "Every row needs a period; drop or fix those rows before fitting "
                "(docs/input-contract.md, IC-19)."
            )
        _check_whole(time, name, owner=owner)
    if "IC-11" not in exempt:
        _check_magnitude(time, name, owner=owner)


def _check_cohort_labels(
    cohort: _LabelValues,
    name: Hashable,
    time: Optional[_LabelValues],
    time_name: Hashable,
    *,
    owner: str,
    exempt: FrozenSet[str],
    negative_cohorts: bool,
) -> None:
    if "IC-15" not in exempt:
        n_bad = cohort.n_missing + cohort.n_neg_inf
        if n_bad:
            raise ValueError(
                f"{owner}: cohort column '{name}' has {n_bad} missing or -inf value(s). "
                "Mark never-treated units 0 or inf, and drop units whose treatment "
                "date is unknown (docs/input-contract.md, IC-15)."
            )
    if "IC-19" not in exempt:
        _check_whole(cohort, name, owner=owner)
    if "IC-11" not in exempt:
        _check_magnitude(cohort, name, owner=owner)
    if "IC-15" in exempt:
        return
    if cohort.finite and cohort.finite[0] < 0 and not negative_cohorts:
        raise ValueError(
            f"{owner}: cohort column '{name}' holds the negative label "
            f"{cohort.finite[0]!r}. If it marks never-treated units, use 0 or inf instead; "
            "if it is a treatment date, add a constant to the time column and to the "
            "treatment dates so that every date is positive "
            "(docs/input-contract.md, IC-15)."
        )
    if time is not None and time.finite and time.finite[0] < 0 and 0 in cohort.finite:
        raise ValueError(
            f"{owner}: cohort column '{name}' holds 0 while the time column '{time_name}' "
            f"has labels below 0 (from {time.finite[0]!r}), so 0 could mean never treated "
            "or treated at period 0. Mark never-treated units inf; if units are treated at "
            "period 0, also add a constant to the time column and to the treatment dates "
            "so that every date is positive (docs/input-contract.md, IC-15)."
        )


def _check_whole(values: _LabelValues, name: Hashable, *, owner: str) -> None:
    fractional = next((v for v in values.finite if v != int(v)), None)
    if fractional is not None:
        raise ValueError(
            f"{owner}: label column '{name}' holds {fractional!r}; time and cohort labels "
            f"must be whole numbers. {_RENUMBER} (docs/input-contract.md, IC-19)."
        )


def _check_magnitude(values: _LabelValues, name: Hashable, *, owner: str) -> None:
    if values.finite:
        largest = max(values.finite[0], values.finite[-1], key=abs)
        if abs(largest) >= _INT_EXACT_LIMIT:
            raise ValueError(_large_label_message(owner, name, largest))


def _large_label_message(owner: str, name: Hashable, value: Any) -> str:
    if isinstance(value, int) and _bits(value) > 100:  # repr can exceed Python's digit limit
        shown = f"an integer of {_bits(value)} bits"
    else:
        shown = repr(value)
    return (
        f"{owner}: label column '{name}' holds {shown}; time and cohort labels must be "
        f"below 2**53 in magnitude. {_RENUMBER} (docs/input-contract.md, IC-11)."
    )


def _inexact_label_message(owner: str, name: Hashable, dtype: Any) -> str:
    return (
        f"{owner}: label column '{name}' (dtype {dtype}) holds a value that float64 "
        "cannot represent exactly. Time and cohort labels must be whole numbers "
        f"below 2**53 in magnitude. {_RENUMBER} (docs/input-contract.md, IC-11, IC-19)."
    )


def _check_label_span(
    time: _LabelValues, cohort: Optional[_LabelValues], labels: Tuple[Hashable, ...], *, owner: str
) -> None:
    """IC-11: differences between labels (event times) must stay exact too."""
    values = [int(v) for v in time.finite]
    if cohort is not None:
        values += [int(v) for v in cohort.finite if v != 0]
    if values and max(values) - min(values) >= _INT_EXACT_LIMIT:
        names = " and ".join(f"'{name}'" for name in labels)
        raise ValueError(
            f"{owner}: the labels in {names} span 2**53 or more "
            f"(from {min(values)} to {max(values)}). {_RENUMBER} "
            "(docs/input-contract.md, IC-11)."
        )


def _warn_uneven_periods(time: _LabelValues, name: Hashable, *, owner: str) -> None:
    steps = {later - earlier for earlier, later in zip(time.finite, time.finite[1:])}
    if len(steps) < 2:
        return
    warnings.warn(
        f"{owner}: the periods in '{name}' are {UNEVEN_PERIODS} (gaps between consecutive "
        f"periods range from {min(steps)!r} to {max(steps)!r}). Event times and "
        "anticipation are differences between labels, not counts of periods; if the labels "
        "encode dates (such as 20241), number the periods instead, for example "
        "4 * year + quarter (docs/input-contract.md, IC-14).",
        UserWarning,
        stacklevel=5,
    )


#: Text that identifies the IC-14 warning, for code that refits on a subset of the
#: caller's periods and must not repeat or invent it.
UNEVEN_PERIODS = "not evenly spaced"

_RENUMBER = (
    "Number the periods with consecutive integers, for example 4 * year + quarter for "
    "quarterly data, and recode the treatment dates the same way"
)


def _label_to_int64(column: pd.Series) -> Optional[pd.Series]:
    """One label column as native ``int64`` (``Int64`` when it holds a missing value).

    ``None`` when the column is not an integer column, is native ``int64`` already,
    or holds a ``uint64`` value above the ``int64`` range (IC-11).
    """
    dtype = column.dtype
    if isinstance(dtype, pd.SparseDtype) or not pd.api.types.is_integer_dtype(dtype):
        return None
    if isinstance(dtype, np.dtype):
        if dtype.kind == "i" and dtype.itemsize == 8 and dtype.isnative:
            return None
        values = column.to_numpy()
        if not values.dtype.isnative:
            values = values.astype(values.dtype.newbyteorder("="))
        if values.dtype.kind == "u" and values.size and int(values.max()) > _INT64_MAX:
            return None
        return pd.Series(values.astype(np.int64), index=column.index, name=column.name)
    # Nullable and Arrow integer columns.
    null = np.asarray(column.isna(), dtype=bool)
    present = column[~null]
    if len(present) and int(present.max()) > _INT64_MAX:
        return None
    if null.any():
        return column.astype("Int64")
    return pd.Series(column.to_numpy(dtype=np.int64), index=column.index, name=column.name)


def _check_unique_keys(
    data: pd.DataFrame,
    unit_time: Tuple[Hashable, Hashable],
    *,
    owner: str,
    out_of_sample: Any,
) -> None:
    """IC-09: refuse a (unit, time) pair that appears on more than one row."""
    unit, time = unit_time
    unit_column, time_column = _single_column(data, unit), _single_column(data, time)
    if unit_column is None or time_column is None:
        return
    keys = pd.DataFrame(
        {"unit": _native_order(unit_column), "time": _native_order(time_column)},
        index=data.index,
    )
    checked = keys.notna().all(axis=1).to_numpy()
    if out_of_sample is not None:
        checked = checked & ~_sample_mask(out_of_sample, len(data), owner=owner)
    keys = keys[checked]
    repeated = keys[keys.duplicated(keep=False).to_numpy()]
    if repeated.empty:
        return
    pairs = repeated.drop_duplicates()
    # Read each key from its own column: a row read (``iloc[0]``) would cast
    # both to a common dtype and could misprint a large integer label.
    u, t = _plain(pairs["unit"].iloc[0]), _plain(pairs["time"].iloc[0])
    raise ValueError(
        f"{owner}: {len(pairs)} duplicate (unit, time) pair(s) appear on more than one "
        f"row, for example {unit}={u!r} at {time}={t!r}. {owner} takes one row per unit "
        "and period; aggregate or drop the repeated rows before fitting "
        "(docs/input-contract.md, IC-09)."
    )


def _check_unique_covariates(names: Any, *, owner: str, argument: str) -> None:
    """Refuse a column name that ``names`` lists twice (IC-28)."""
    listed = joined_names(names)
    hashable = [name for name in listed if isinstance(name, Hashable)]
    duplicates = [name for name, count in Counter(hashable).items() if count > 1]
    if duplicates:
        raise ValueError(
            f"{owner}: duplicate column(s) {duplicates} in `{argument}`. "
            "Remove the duplicate(s) before fitting (docs/input-contract.md, IC-28)."
        )


def _native_order(column: pd.Series) -> pd.Series:
    """``column`` with a non-native numpy dtype read into native byte order."""
    dtype = column.dtype
    if isinstance(dtype, np.dtype) and not dtype.isnative:
        values = column.to_numpy()
        return pd.Series(values.astype(values.dtype.newbyteorder("=")), index=column.index)
    return column


def _plain(value: Any) -> Any:
    """A numpy scalar as the matching Python scalar, for messages."""
    return value.item() if isinstance(value, np.generic) else value


def _outcome_to_float64(column: pd.Series, *, owner: str, name: Hashable) -> np.ndarray:
    """Convert an outcome column to ``float64`` exactly, or raise (IC-01, IC-02).

    The decision is made on the type of the values, not on the wrapper dtype:
    a Sparse column is classified by its subtype, and a nullable or Arrow
    column by its ``numpy_dtype``. So a Sparse datetime or an Arrow decimal
    column is refused, as its dense or ``object`` form is.
    """
    dtype = column.dtype
    to_numeric = f"Convert it first, for example pd.to_numeric(data['{name}'])."
    if isinstance(dtype, (pd.CategoricalDtype, pd.PeriodDtype, pd.IntervalDtype)):
        hint = to_numeric if isinstance(dtype, pd.CategoricalDtype) else _ENCODE
        raise TypeError(_dtype_message(owner, name, dtype, hint))
    if isinstance(dtype, np.dtype) and dtype.kind == "O":
        return _object_to_float64(column, owner=owner, name=name)
    if _is_encoded_arrow(dtype):
        return _encoded_arrow_to_float64(column, owner=owner, name=name)
    if _is_arrow_extension(dtype):
        raise TypeError(_dtype_message(owner, name, dtype, _ARROW_UNSUPPORTED))
    inner = _inner_dtype(dtype)
    kind = getattr(inner, "kind", "")
    if kind == "c":
        raise TypeError(_dtype_message(owner, name, dtype, _complex_hint(name)))
    if kind in "mM" and kind:
        raise TypeError(_dtype_message(owner, name, dtype, _ENCODE))
    if isinstance(dtype, pd.SparseDtype):
        return _sparse_to_float64(column, owner=owner, name=name)
    if kind in "biuf" and kind and isinstance(inner, np.dtype):
        return _numeric_to_float64(column, inner, owner=owner, name=name)
    arrow_dtype = getattr(pd, "ArrowDtype", None)  # pandas >= 1.5
    if arrow_dtype is not None and isinstance(dtype, arrow_dtype) and "decimal" in str(dtype):
        raise TypeError(_dtype_message(owner, name, dtype, _decimal_hint(name)))
    raise TypeError(_dtype_message(owner, name, dtype, to_numeric))


def _is_encoded_arrow(dtype: Any) -> bool:
    """A run-end- or dictionary-encoded Arrow dtype (pandas reports numpy_dtype=object)."""
    arrow_dtype = getattr(pd, "ArrowDtype", None)  # pandas >= 1.5
    if arrow_dtype is None or not isinstance(dtype, arrow_dtype):
        return False
    import pyarrow as pa  # present whenever an ArrowDtype column exists

    return _is_encoding(pa, dtype.pyarrow_dtype)


def _encoded_arrow_to_float64(column: pd.Series, *, owner: str, name: Hashable) -> np.ndarray:
    """One level of run-end or dictionary encoding over a plain numeric type.

    The value type is classified first (IC-02), then the column is decoded with
    Arrow's kernels and converted like a plain Arrow column. A nested encoding
    or an extension value type is refused with a hint to decode it first.
    """
    plain = _decode_encoded_arrow(column, owner=owner, name=name)
    return _outcome_to_float64(plain, owner=owner, name=name)


def _decode_encoded_arrow(column: pd.Series, *, owner: str, name: Hashable) -> pd.Series:
    """One level of run-end or dictionary encoding, decoded to its plain Arrow type.

    The value type must be a plain integer, floating or boolean type (IC-02);
    anything else raises ``TypeError``. The values are not converted, so the
    caller can take rows first and check exactness on the rows it keeps.
    """
    import pyarrow as pa
    import pyarrow.compute as pc

    dtype = column.dtype
    value_type = dtype.pyarrow_dtype.value_type
    decode_first = _ARROW_UNSUPPORTED
    extension = getattr(pa, "BaseExtensionType", pa.ExtensionType)
    if _is_encoding(pa, value_type) or isinstance(value_type, extension):
        raise TypeError(_dtype_message(owner, name, dtype, decode_first))
    if not (
        pa.types.is_integer(value_type)
        or pa.types.is_floating(value_type)
        or pa.types.is_boolean(value_type)
    ):
        if pa.types.is_decimal(value_type):
            hint = _decimal_hint(name)
        elif pa.types.is_temporal(value_type):
            hint = _ENCODE
        else:
            hint = f"Convert it first, for example pd.to_numeric(data['{name}'])."
        raise TypeError(_dtype_message(owner, name, dtype, hint))
    data = column.array.__arrow_array__()
    if not isinstance(data, pa.ChunkedArray):
        data = pa.chunked_array([data])
    try:
        if pa.types.is_dictionary(dtype.pyarrow_dtype):
            chunks = [chunk.dictionary_decode() for chunk in data.chunks]
        else:
            chunks = [pc.run_end_decode(chunk) for chunk in data.chunks]
        decoded = pa.chunked_array(chunks, type=value_type)
    except (pa.ArrowNotImplementedError, pa.ArrowInvalid, pa.ArrowTypeError):
        raise TypeError(_dtype_message(owner, name, dtype, decode_first)) from None
    return pd.Series(pd.arrays.ArrowExtensionArray(decoded), index=column.index, name=column.name)


_ARROW_UNSUPPORTED = (
    "Nested Arrow encodings and Arrow extension types are not supported; convert "
    "it to a plain numeric or boolean column first, using the extension's own "
    "definition of its values (a generic cast can change them; for example "
    "arrow.bool8 stores true as any nonzero byte)."
)


def _is_arrow_extension(dtype: Any) -> bool:
    """A plain (unencoded) Arrow column whose type is an extension type."""
    arrow_dtype = getattr(pd, "ArrowDtype", None)  # pandas >= 1.5
    if arrow_dtype is None or not isinstance(dtype, arrow_dtype):
        return False
    import pyarrow as pa

    extension = getattr(pa, "BaseExtensionType", pa.ExtensionType)
    return isinstance(dtype.pyarrow_dtype, extension)


def _is_encoding(pa: Any, kind: Any) -> bool:
    is_ree = getattr(pa.types, "is_run_end_encoded", lambda _: False)(kind)
    return bool(is_ree or pa.types.is_dictionary(kind))


def _inner_dtype(dtype: Any) -> Any:
    """The numpy dtype of the values a pandas column holds, where there is one."""
    if isinstance(dtype, pd.SparseDtype):
        return dtype.subtype
    if isinstance(dtype, np.dtype):
        return dtype
    return getattr(dtype, "numpy_dtype", None)


def _numeric_to_float64(
    column: pd.Series, inner: np.dtype, *, owner: str, name: Hashable
) -> np.ndarray:
    dense: Optional[np.ndarray] = None
    with np.errstate(over="ignore", invalid="ignore"):
        if isinstance(column.dtype, np.dtype):
            # Read through numpy in native byte order (a Sparse column's stored
            # values can be non-native too); pandas cannot index such a buffer.
            dense = column.to_numpy()
            if not dense.dtype.isnative:
                dense = dense.astype(dense.dtype.newbyteorder("="))
            inner = dense.dtype
            # copy=False only for true float64: an 8-byte longdouble compares
            # equal to float64 and would keep its own scalar type.
            values = dense.astype(np.float64, copy=dense.dtype.type is not np.float64)
        else:
            # Nullable and Arrow columns: convert the non-null entries only, since
            # pandas < 2 casts pd.NA before applying na_value and raises.
            null = np.asarray(column.isna(), dtype=bool)
            values = np.full(len(column), np.nan, dtype=np.float64)
            values[~null] = column[~null].to_numpy(dtype="float64")
    if inner.kind in "iu":
        # A value that rounds to 2**53 may itself be 2**53 + 1, so >= is needed.
        large = np.flatnonzero(np.abs(values) >= _INT_EXACT_LIMIT)
        if large.size:
            if dense is not None:
                originals = dense[large].astype(object)
            else:
                originals = column.iloc[large].to_numpy(dtype=object)
            for original, as_float in zip(originals, values[large]):
                if not np.isfinite(as_float) or int(as_float) != int(original):
                    raise ValueError(_exactness_message(owner, name, int(original)))
    elif inner.kind == "f" and inner.itemsize > 8:
        # longdouble (80-bit on x86_64), dense or Sparse: narrowing must not
        # round any value.
        if dense is not None:
            originals = dense
        else:
            originals = np.asarray(column.to_numpy(dtype=inner, na_value=np.nan))
        with np.errstate(over="ignore", invalid="ignore"):
            back = values.astype(inner)
        changed = (back != originals) & ~np.isnan(originals)
        if changed.any():
            raise ValueError(_exactness_message(owner, name, originals[changed][0]))
    return values


def _sparse_to_float64(column: pd.Series, *, owner: str, name: Hashable) -> np.ndarray:
    """Convert a Sparse column: the stored values by dtype, the fill value by its own type.

    The fill value is a separate scalar of any type (an int above 2**53, a
    missing marker, or a string on older pandas), so it is checked the way an
    ``object`` value is.
    """
    array = column.array
    dtype = column.dtype
    subtype = dtype.subtype
    if subtype.kind not in "biuf":
        return _object_to_float64(column, owner=owner, name=name, container=str(dtype))
    values = np.full(len(array), np.nan, dtype=np.float64)
    n_fill = len(array) - array.sp_index.npoints
    if n_fill:
        fill = _scalar_to_float(array.fill_value, owner=owner, name=name, container=str(dtype))
        values[:] = np.nan if fill is None else fill
    stored = _numeric_to_float64(pd.Series(array.sp_values), subtype, owner=owner, name=name)
    values[array.sp_index.indices] = stored
    return values


def _object_to_float64(
    column: pd.Series, *, owner: str, name: Hashable, container: str = "object"
) -> np.ndarray:
    items = column.to_numpy(dtype=object)
    values = np.full(len(items), np.nan, dtype=np.float64)
    inexact: Optional[ValueError] = None
    for position, item in enumerate(items):
        if inexact is not None and (
            item is None
            or item is pd.NA
            or item is pd.NaT
            or (
                isinstance(item, (_REAL_SCALARS, numbers.Rational))
                and not isinstance(item, (np.timedelta64, np.datetime64))
            )
        ):
            continue  # already refused: only a non-numeric value can still change the error
        try:
            value = _scalar_to_float(item, owner=owner, name=name, container=container)
        except ValueError as error:
            # Keep scanning: a non-numeric value anywhere in the column takes
            # precedence (IC-02 TypeError), whatever the row order.
            inexact = inexact or error
            continue
        if value is not None:
            values[position] = value
    if inexact is not None:
        raise inexact
    return values


def _scalar_to_float(item: Any, *, owner: str, name: Hashable, container: str) -> Optional[float]:
    """One outcome value as a float; ``None`` for a missing value.

    ``None``, ``pd.NA``, ``pd.NaT`` and a float NaN are missing. Types are
    checked before NaN, so ``Decimal("NaN")`` and a complex NaN are refused
    with ``TypeError`` rather than read as missing.
    """
    if item is None or item is pd.NA or item is pd.NaT:
        return None
    if isinstance(item, (np.timedelta64, np.datetime64)):
        hint = _ENCODE
    elif type(item).__name__ == "Decimal":
        hint = _decimal_hint(name)
    elif isinstance(item, (complex, np.complexfloating)):
        hint = _complex_hint(name)
    elif isinstance(item, _REAL_SCALARS):
        if isinstance(item, (float, np.floating)) and np.isnan(item):
            return None
        return _exact_float(item, owner=owner, name=name)
    elif isinstance(item, numbers.Rational):  # e.g. fractions.Fraction
        try:
            as_float = float(item)
        except OverflowError:
            raise ValueError(_exactness_message(owner, name, item)) from None
        if Fraction(as_float) != item:
            raise ValueError(_exactness_message(owner, name, item))
        return as_float
    else:
        hint = f"Convert it first, for example pd.to_numeric(data['{name}'])."
    raise TypeError(
        _dtype_message(owner, name, f"{container} (holding {type(item).__name__} values)", hint)
    )


def _exact_float(item: Any, *, owner: str, name: Hashable) -> float:
    """``float(item)``, refusing any value the conversion would change."""
    try:
        as_float = float(item)
    except OverflowError:
        raise ValueError(_exactness_message(owner, name, item)) from None
    if isinstance(item, (bool, np.bool_)):
        return as_float
    if isinstance(item, (int, np.integer)):
        if int(as_float) != int(item):
            raise ValueError(_exactness_message(owner, name, item))
    elif isinstance(item, np.floating) and item.dtype.itemsize > 8:
        if np.isfinite(item) and type(item)(as_float) != item:
            raise ValueError(_exactness_message(owner, name, item))
    return as_float


_ENCODE = "Encode it as a number first."


def _complex_hint(name: Hashable) -> str:
    return f"Pass the real part explicitly, for example np.real(data['{name}'])."


def _decimal_hint(name: Hashable) -> str:
    return f"Convert it to float first, accepting the rounding: data['{name}'].astype(float)."


def _dtype_message(owner: str, name: Hashable, dtype: Any, hint: str) -> str:
    return (
        f"{owner}: outcome column '{name}' has dtype {dtype}; outcomes must be real "
        f"numbers. {hint}"
    )


def _missing_message(owner: str, name: Hashable, count: int, marker: Any) -> str:
    if isinstance(marker, np.floating):  # show nan, not np.longdouble('nan')
        marker = float(marker)  # always NaN or +/-inf here, so nothing is lost
    elif isinstance(marker, np.generic):
        marker = marker.item()
    return (
        f"{owner}: outcome column '{name}' has {count} missing or non-finite value(s), "
        f"such as {marker!r}. They are refused; drop or fix those rows before fitting "
        "(docs/input-contract.md, IC-03)."
    )


def _infinite_message(owner: str, name: Hashable, count: int, marker: Any) -> str:
    marker = float(marker) if isinstance(marker, (np.floating, float)) else marker
    return (
        f"{owner}: outcome column '{name}' has {count} non-finite value(s) (+/-inf), "
        f"such as {marker!r}. {owner} accepts missing values (NaN) but refuses "
        "infinite ones; drop or fix those rows before fitting "
        "(docs/input-contract.md, IC-03)."
    )


def _bits(value: Any) -> int:
    """Bit length of the larger of a rational's numerator and denominator."""
    return max(abs(int(value.numerator)).bit_length(), abs(int(value.denominator)).bit_length())


def _exactness_message(owner: str, name: Hashable, value: Any) -> str:
    if isinstance(value, numbers.Rational) and _bits(value) > 1000:
        # repr would exceed Python's integer-to-string digit limit, or be huge.
        if isinstance(value, int):
            shown = f"an integer of {_bits(value)} bits"
        else:
            shown = f"a fraction with a {_bits(value)}-bit term"
    else:
        shown = repr(value)
    if len(shown) > 40:
        shown = f"{shown[:20]}... ({len(shown)} characters)"
    return (
        f"{owner}: outcome column '{name}' holds {shown}, which float64 cannot "
        "represent exactly."
    )
