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
and IC-10 (integer time and cohort labels of any width are converted to ``int64``,
``labels=``).

For the estimators exempt from IC-03, :func:`observed_rows` gives the rows that stay
in the estimation sample: units (rows) with no observed outcome leave it.
"""

import numbers
from fractions import Fraction
from typing import Any, Hashable, Iterable, Optional, Tuple

import numpy as np
import pandas as pd

__all__ = ["check_inputs", "observed_rows", "take_rows"]

# Python and numpy scalar types an ``object`` outcome column may hold (IC-01).
_REAL_SCALARS = (bool, int, float, np.bool_, np.integer, np.floating)

_INT_EXACT_LIMIT = 2**53
_INT64_MAX = int(np.iinfo(np.int64).max)


def check_inputs(
    data: Any,
    *,
    owner: str,
    outcome: Optional[Hashable] = None,
    missing_outcome: str = "refuse",
    out_of_sample: Any = None,
    unit_time: Optional[Tuple[Hashable, Hashable]] = None,
    labels: Iterable[Hashable] = (),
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
        The time and cohort columns the fit does label arithmetic on (IC-10). A
        column with an integer dtype of any width (numpy, nullable or Arrow, in
        either byte order) is converted to native ``int64``, or to nullable
        ``Int64`` when it holds a missing value; values never change. ``uint64``
        values above the ``int64`` range, floats, dates and strings pass unchanged.

    Returns
    -------
    pandas.DataFrame
        ``data`` itself when nothing needs converting, otherwise a shallow copy with
        the outcome column converted to ``float64``, the ``labels`` columns
        converted to ``int64`` and unused categories dropped from a categorical
        unit column.

    Raises
    ------
    TypeError
        The outcome column is not numeric (IC-02).
    ValueError
        An outcome value cannot be represented exactly in ``float64`` (IC-01), the
        outcome holds a missing or infinite value that is not exempt (IC-03), or a
        (unit, time) pair repeats (IC-09). Also raised for an unknown
        ``missing_outcome``.

    Notes
    -----
    The order is IC-10, IC-09, then IC-01 to IC-03, so a duplicate row whose copy
    has a missing outcome is reported as a duplicate. An unhashable, absent or
    repeated column name is skipped: the estimator's own checks report it.
    """
    if missing_outcome not in ("refuse", "unobserved"):
        raise ValueError(
            f"missing_outcome must be 'refuse' or 'unobserved', got {missing_outcome!r}"
        )
    if not isinstance(data, pd.DataFrame):
        return data
    data = _labels_to_int64(data, labels)
    if unit_time is not None:
        data = _drop_unused_unit_categories(data, unit_time[0])
        _check_unique_keys(data, unit_time, owner=owner, out_of_sample=out_of_sample)
    if outcome is None:
        return data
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
        allow_missing=missing_outcome == "unobserved",
        out_of_sample=out_of_sample,
    )
    if native:
        return data
    out = data.copy(deep=False)
    out[outcome] = values
    return out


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


def observed_rows(
    data: Any, *, owner: str, outcome: Hashable, unit: Optional[Hashable] = None
) -> Optional[np.ndarray]:
    """IC-03 exempt estimators: a boolean mask of the rows to keep, or ``None``.

    With ``unit=<column>``, a row is kept when its unit has at least one observed
    (finite) outcome; rows with a missing unit ID are kept for the estimator's own
    handling. With ``unit=None``, a row is kept when its own outcome is observed.
    ``None`` means every row is kept, and is also returned when ``data`` is not a
    DataFrame or a named column is absent (the estimator's own checks report that).

    Raises
    ------
    ValueError
        No outcome is observed at all.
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
    if observed.all():
        return None
    if not observed.any():
        raise ValueError(
            f"{owner}: outcome column {outcome!r} has no observed value; there is "
            "nothing to estimate."
        )
    if unit is None:
        return observed
    units = _single_column(data, unit)
    if units is None:
        return None
    seen = units[observed].dropna().unique()
    keep = (units.isin(seen) | units.isna()).to_numpy(dtype=bool)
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


def _sample_mask(out_of_sample: Any, n_rows: int, *, owner: str) -> np.ndarray:
    mask = np.asarray(out_of_sample, dtype=bool)
    if mask.shape != (n_rows,):
        raise ValueError(f"{owner}: out_of_sample has {mask.size} entries for {n_rows} rows.")
    return mask


def _labels_to_int64(data: pd.DataFrame, labels: Iterable[Hashable]) -> pd.DataFrame:
    """IC-10: integer label columns of any width as ``int64`` (a shallow copy), else ``data``."""
    changes = {}
    for name in labels:
        column = _single_column(data, name)
        if column is None:
            continue
        converted = _label_to_int64(column)
        if converted is not None:
            changes[name] = converted
    if not changes:
        return data
    out = data.copy(deep=False)
    for name, converted in changes.items():
        out[name] = converted
    return out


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
