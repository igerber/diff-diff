"""Opt-in, in-memory record of the ``fit()`` calls made inside a block.

:class:`FitLedger` keeps one entry per estimator or diagnostic ``fit()`` that
user code calls while the block is open: the class, its parameters, a
fingerprint of the data, the other arguments, and the headline result. The
entries are hash-chained, so editing, deleting, reordering or truncating them
after export is detected by :meth:`FitLedger.verify`.

Nothing is recorded unless a ledger is entered. Nothing is written to disk or
sent anywhere: :meth:`FitLedger.to_json` returns a string and the caller
decides where it goes.

Mechanism. While at least one ledger is open anywhere in the process, every
:class:`~diff_diff._base.BaseEstimator` subclass's ``fit`` that is a plain
function is watched. On Python 3.12 and later its code object is enrolled with
``sys.monitoring`` (PEP 669), which adds no frame and changes no class; a user
``fit`` that a code object cannot identify on its own (decorated, or defined
inside a function) is wrapped instead, and every one is wrapped when no tool id
is free. On Python 3.9-3.11 each one is replaced by a thin wrapper. The last ledger to
close restores the originals and releases the tool, so the default path (no
ledger) is untouched. A call is recorded only when the ledger is active in the
current context (a ``ContextVar``) and the caller is user code: fits that the library makes internally (bootstrap and
jackknife refits, ``diagnose_design`` placebo draws, ``simulate_power``
replicates, sensitivity grids, placebo helpers, report diagnostics) are not
specifications and are not recorded. A few library functions that are plain
aliases for one user fit (``compute_honest_did``, ``compute_pretrends_power``,
``compute_mdv``), ``event_study`` and ``DesignLock.fit`` record explicitly
through :class:`_user_fit`.

:class:`~diff_diff.linalg.LinearRegression` is not a ``BaseEstimator`` but its
``fit`` is watched too (see ``_watched_classes``). It takes the rows themselves
as arrays, so its parameters and arguments go through ``_row_data_record``,
which never stores a value of an array or list.
"""

from __future__ import annotations

import copy
import dataclasses
import functools
import hashlib
import inspect
import json
import math
import sys
import threading
import warnings
import weakref
from contextvars import ContextVar, Token
from datetime import date, datetime, timedelta, timezone
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple

import numpy as np
import pandas as pd
from pandas.util import hash_array, hash_pandas_object

from diff_diff import _base
from diff_diff._base import BaseEstimator
from diff_diff._deprecation import NOT_SUPPLIED
from diff_diff.linalg import LinearRegression
from diff_diff.results_base import BaseResults, Diagnostic
from diff_diff.survey import ResolvedSurveyDesign, SurveyDesign

__all__ = ["FitLedger"]

_SCHEMA_VERSION = "1.0"

if sys.version_info >= (3, 14):
    import annotationlib

    def _signature(function: Callable[..., Any], **options: Any) -> inspect.Signature:
        """``inspect.signature`` with annotations read as written, never
        evaluated: annotations are deferred from Python 3.14, so evaluating one
        that names a type imported only for type checking would raise."""
        return inspect.signature(function, annotation_format=annotationlib.Format.STRING, **options)

else:

    def _signature(function: Callable[..., Any], **options: Any) -> inspect.Signature:
        """``inspect.signature`` (annotations are evaluated before 3.14)."""
        return inspect.signature(function, **options)


_FINGERPRINT_ALGORITHM = "pandas-rowhash-v1"


class _BusyMark:
    """A fit in progress in a context: recorded, library-made, or part of
    another (busy) fit.

    The fit that set the mark clears ``live`` when it ends. A fit whose end
    was never reported (see ``_sweep_stale``) has its mark cleared by the
    sweep, from any thread, which a ``ContextVar`` token reset cannot do: a
    token resets only in the context that created it.

    Marks are chained: a fit started while another is in progress links its
    mark to that one (``parent``, the nearest live mark), and the context is
    busy while any mark in the chain held by ``_BUSY`` is live. A context
    copied inside a nested fit therefore stays busy until the outermost fit
    returns, and clearing a stranded nested mark leaves its outer fit's mark
    in force. A chain is as long as the nesting depth at which the context
    was copied, plus any overlapping handoffs across copied contexts; the
    walk stops at the first live mark. ``thread`` is the thread of a
    monitored fit (None for a wrapper's mark, which its ``finally`` always
    clears): ``_live_mark`` sweeps that thread before trusting the mark.
    """

    __slots__ = ("live", "parent", "thread")

    def __init__(self, parent: Optional["_BusyMark"] = None, thread: Optional[int] = None) -> None:
        self.live = True
        self.parent = parent
        self.thread = thread


# Active ledger of the current context; the mark of the recorded or
# library-made fit in progress in this context; the pending explicit-record
# marker.
_ACTIVE: "ContextVar[Optional[FitLedger]]" = ContextVar("diff_diff_fit_ledger", default=None)
_BUSY: "ContextVar[Optional[_BusyMark]]" = ContextVar("diff_diff_fit_ledger_busy", default=None)
_MARKER: "ContextVar[Optional[_user_fit]]" = ContextVar("diff_diff_fit_ledger_marker", default=None)


def _first_live() -> Optional[_BusyMark]:
    mark = _BUSY.get()
    while mark is not None and not mark.live:
        mark = mark.parent
    return mark


def _live_mark(sweep_current: bool) -> Optional[_BusyMark]:
    """The mark of the fit in progress in this context, or None (not busy).

    Never a stale mark: a monitored fit's mark (it has a ``thread``) stays
    live when another tool hid the fit's end, so before one is trusted its
    thread is swept: this thread from the caller's frame (skipped when
    ``sweep_current`` is false, for a caller that has just swept it), any
    other thread through ``sys._current_frames()``. Each sweep runs at most
    once per call. A refused frame read keeps the mark: the fit is then
    treated as part of the one in progress and not recorded, and nothing
    raises. A wrapper's mark is never stale (its ``finally`` clears it).
    Call with no ledger lock held: recorder errors for swept fits are
    delivered here, and delivering may warn.
    """
    swept_here = not sweep_current
    swept_all = False
    deferred: List[Any] = []
    try:
        while True:
            mark = _first_live()
            if mark is None or mark.thread is None:
                return mark
            if mark.thread == threading.get_ident():
                if swept_here:
                    return mark
                swept_here = True
                try:
                    frame = sys._getframe(1)
                except Exception:  # noqa: BLE001
                    return mark
                with _MON_LOCK:
                    _sweep_stale(frame, deferred)
            else:
                if swept_all:
                    return mark
                swept_all = True
                with _MON_LOCK:
                    _sweep_stale(None, deferred)
    finally:
        _deliver(deferred)


class _Unrecordable(Exception):
    """A value with no JSON form in the ledger."""


# ---------------------------------------------------------------------------
# JSON encoding
# ---------------------------------------------------------------------------


def _to_json(value: Any) -> Any:
    """``value`` as JSON data; non-finite floats become ``{"$float": ...}``.

    Strings are never rewritten, so a column named ``"nan"`` stays a string.
    Dict keys that start with ``"$"`` are escaped with one more ``"$"`` so a
    user dict can never be mistaken for a tag. Dates and timestamps become
    ``{"$value": [type name, text]}``.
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
        if math.isnan(number):
            return {"$float": "nan"}
        return {"$float": "inf" if number > 0 else "-inf"}
    if isinstance(value, (pd.Timestamp, pd.Period, pd.Timedelta, datetime, date, timedelta)):
        return {"$value": [type(value).__name__, str(value)]}
    if isinstance(value, (np.datetime64, np.timedelta64)):
        return {"$value": [type(value).__name__, str(value)]}
    if isinstance(value, np.ndarray):
        return [_to_json(item) for item in value.tolist()]
    if isinstance(value, (list, tuple)):
        return [_to_json(item) for item in value]
    if isinstance(value, dict):
        if all(isinstance(key, str) for key in value):
            return {
                ("$" + key if key.startswith("$") else key): _to_json(item)
                for key, item in value.items()
            }
        return {"$items": [[_to_json(key), _to_json(item)] for key, item in value.items()]}
    raise _Unrecordable(type(value).__name__)


def _from_json(value: Any) -> Any:
    """Inverse of :func:`_to_json` for non-finite floats and escaped keys."""
    if isinstance(value, list):
        return [_from_json(item) for item in value]
    if isinstance(value, dict):
        if set(value) == {"$float"} and value["$float"] in ("nan", "inf", "-inf"):
            return float(value["$float"])
        return {
            (key[1:] if key.startswith("$$") else key): _from_json(item)
            for key, item in value.items()
        }
    return value


def _safe_json(value: Any) -> Any:
    """:func:`_to_json`, or a ``["<not recordable>", type]`` marker."""
    try:
        return _to_json(value)
    except (_Unrecordable, RecursionError, TypeError, ValueError):
        return _Gap(type(value).__name__)


def _canonical(value: Any) -> str:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False, ensure_ascii=True
    )


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Data fingerprint
# ---------------------------------------------------------------------------


def _object_cell_hashes(values: Any) -> np.ndarray:
    tagged = np.array(
        [type(cell).__name__ + "\x00" + repr(cell) for cell in values],
        dtype=object,
    )
    # categorize=False: pandas < 3 groups equal strings first with a step that
    # stops at the first NUL byte, so every tagged cell (and any string with
    # a NUL) would share one hash and edits would go unseen.
    return np.asarray(hash_array(tagged, categorize=False), dtype=np.uint64)


def _column_cell_hashes(series: pd.Series) -> np.ndarray:
    if series.dtype == object:
        return _object_cell_hashes(series.tolist())
    hashes = hash_pandas_object(series, index=False, categorize=False)
    return np.asarray(hashes.to_numpy(), dtype=np.uint64)


def _label_key(label: Any) -> Tuple[str, str]:
    return (type(label).__name__, str(label))


def _fingerprint(frame: pd.DataFrame) -> str:
    """Order-invariant SHA-256 of a DataFrame's rows and columns.

    Columns are ordered by label; columns that share a label keep their
    relative position. Rows, and columns with distinct labels, may be
    permuted without changing the digest; editing, adding or dropping any
    cell does, and so does reordering columns that share a label or the
    categories of a categorical column. Each column's cell hashes are folded
    into a running per-row hash, so memory is one hash array per row, not per
    cell.
    """
    n_rows = int(frame.shape[0])
    labels = [_label_key(label) for label in frame.columns]
    counts: Dict[Tuple[str, str], int] = {}
    for label in labels:
        counts[label] = counts.get(label, 0) + 1
    # A unique label sorts by name alone; a repeated label keeps its columns'
    # relative positions, whatever their dtypes.
    order = sorted(
        range(int(frame.shape[1])),
        key=lambda position: (labels[position], position if counts[labels[position]] > 1 else 0),
    )
    header: List[List[Any]] = []
    row = np.zeros(n_rows, dtype=np.uint64)
    multiplier = np.uint64(0x9E3779B97F4A7C15)
    with np.errstate(over="ignore"):
        for position in order:
            series = frame.iloc[:, position]
            column_header: List[Any] = [
                list(_label_key(frame.columns[position])),
                str(series.dtype),
            ]
            if isinstance(series.dtype, pd.CategoricalDtype):
                # Category order (e.g. an ordered time axis) is not in the
                # cell hashes, which depend on the values only.
                column_header.append(
                    [
                        bool(series.dtype.ordered),
                        [list(_label_key(category)) for category in series.dtype.categories],
                    ]
                )
            header.append(column_header)
            mixed = row * multiplier + _column_cell_hashes(series)
            row = np.asarray(hash_array(mixed), dtype=np.uint64)
    digest = hashlib.sha256()
    digest.update(_canonical(header).encode("utf-8"))
    digest.update(np.sort(row).tobytes())
    return digest.hexdigest()


def _frame_meta(value: Any) -> Optional[Dict[str, Any]]:
    """The metadata of a recorded DataFrame argument (raw, undecoded), or None."""
    if isinstance(value, dict) and set(value) == {"$frame"} and isinstance(value["$frame"], dict):
        return value["$frame"]
    return None


def _argument_frames(arguments: Any) -> List[Dict[str, Any]]:
    """Recorded DataFrame arguments: top-level values, and the elements of a
    recorded ``*args`` list. A DataFrame passed as ``data`` comes first (the
    parameter, then a ``data=`` keyword that reached ``**kwargs``), then the
    rest by name; a ``**kwargs`` name prefixed with ``**`` sorts under the
    name that was passed, after the parameter of that name."""
    found: List[Dict[str, Any]] = []
    if not isinstance(arguments, dict):
        return found

    # A fixed order, the same before and after a JSON round trip (which
    # sorts keys): a DataFrame passed as ``data`` first (not the list a
    # ``*data`` parameter records), then by the name that was passed, a
    # parameter before the ``**``-prefixed keyword of the same name.
    def passed(name: str) -> str:
        return name[2:] if name.startswith("**") else name

    def key(name: str) -> Tuple[bool, str, bool]:
        primary = passed(name) == "data" and _frame_meta(arguments[name]) is not None
        return (not primary, passed(name), name != passed(name))

    names = sorted(arguments, key=key)
    for value in (arguments[name] for name in names):
        meta = _frame_meta(value)
        if meta is not None:
            found.append(meta)
        elif isinstance(value, list):
            found.extend(item for item in map(_frame_meta, value) if item is not None)
    return found


def _series_record(series: pd.Series) -> Dict[str, Any]:
    """A Series argument by position: values and index, in order.

    A Series passed to ``fit`` is a vector (weights, a selector), not a
    panel, so its order is part of what it means.
    """
    values = _column_cell_hashes(series)
    index = _column_cell_hashes(pd.Series(series.index, dtype=series.index.dtype))
    meta: Dict[str, Any] = {
        "name": _safe_json(series.name),
        "dtype": str(series.dtype),
        "n": int(series.shape[0]),
    }
    if isinstance(series.dtype, pd.CategoricalDtype):
        meta["categories"] = [_safe_json(category) for category in series.dtype.categories]
        meta["ordered"] = bool(series.dtype.ordered)
    digest = hashlib.sha256(_canonical(meta).encode("utf-8"))
    digest.update(values.tobytes())
    digest.update(index.tobytes())
    return {"series": {**meta, "sha256": digest.hexdigest()}}


def _frame_record(frame: pd.DataFrame) -> Dict[str, Any]:
    # "$frame" is a reserved tag: a user dict key starting with "$" is
    # recorded with a second "$", so no recorded argument can look like this.
    return {
        "$frame": {
            "fingerprint": _fingerprint(frame),
            "n_rows": int(frame.shape[0]),
            "n_cols": int(frame.shape[1]),
            "columns": [_safe_json(label) for label in frame.columns],
        }
    }


# ---------------------------------------------------------------------------
# Argument and result records
# ---------------------------------------------------------------------------


def _is_results(value: Any) -> bool:
    return isinstance(value, (BaseResults, Diagnostic))


def _array_record(value: np.ndarray) -> Dict[str, Any]:
    if value.dtype == object:
        digest = hashlib.sha256(_object_cell_hashes(value.ravel().tolist()).tobytes()).hexdigest()
    else:
        digest = hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()
    return {"array": {"shape": list(value.shape), "dtype": str(value.dtype), "sha256": digest}}


_MAX_DEPTH = 4


def _init_params(value: Any) -> Optional[Dict[str, Any]]:
    """Constructor parameters read back from same-named attributes, or None.

    None unless ``__init__`` is plain Python, takes at least one named
    parameter, takes no ``*args`` / ``**kwargs`` (whose values cannot be read
    back), and every parameter is stored under its own name.
    """
    init = type(value).__init__
    if not inspect.isfunction(init):
        return None
    try:
        signature = _signature(init)
    except (TypeError, ValueError):
        return None
    params: Dict[str, Any] = {}
    for name, parameter in list(signature.parameters.items())[1:]:
        if parameter.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
            return None
        if not hasattr(value, name):
            return None
        params[name] = getattr(value, name)
    return params or None


def _library_params(estimator: Any) -> Dict[str, Any]:
    """The settings of the library class that a user subclass extends.

    ``get_params()`` lists only what the estimator's own constructor takes. A
    user subclass whose constructor takes fewer arguments still fits with the
    library class's settings. Empty for a library estimator, whose
    ``get_params()`` is complete.
    """
    if isinstance(estimator, LinearRegression):  # has no get_params()
        names = list(_signature(LinearRegression.__init__).parameters)[1:]
        aliases: Mapping[str, str] = {}
    else:
        library: Any = next(cls for cls in type(estimator).__mro__ if _is_library(cls.__module__))
        if library is type(estimator) or library is BaseEstimator:
            return {}
        names = list(library._param_names())
        aliases = estimator._PARAM_ATTR_ALIASES
    return {
        name: getattr(estimator, aliases.get(name, name))
        for name in names
        if hasattr(estimator, aliases.get(name, name))
    }


def _rng_record(value: Any) -> Optional[Dict[str, Any]]:
    """A digest of a numpy random generator's current state, or None."""
    try:
        if isinstance(value, np.random.RandomState):
            state: Any = value.get_state(legacy=False)
        elif isinstance(value, np.random.Generator):
            state = value.bit_generator.state
        else:
            return None
        return {
            "object": type(value).__name__,
            "state_sha256": _sha256(_canonical(_to_json(state))),
        }
    except Exception:  # noqa: BLE001
        return None


def _value_record(value: Any, depth: int = 0) -> Any:
    """JSON form of a parameter or argument value.

    Plain data via :func:`_to_json`; a dataclass instance as its fields; an
    object with ``get_params()`` as its parameters; any other object whose
    constructor parameters are stored under the same names (the sklearn
    convention, e.g. ``RidgeLearner(alpha=...)``) as those parameters; a
    numpy random generator as a digest of its state; else
    ``["<not recordable>", type name]``, which marks the record incomplete.
    """
    try:
        return _to_json(value)
    except (_Unrecordable, RecursionError, TypeError, ValueError):
        pass
    if depth >= _MAX_DEPTH or isinstance(value, type):
        return _Gap(type(value).__name__)
    if isinstance(value, (list, tuple)):
        return [_value_record(item, depth + 1) for item in value]
    if isinstance(value, dict) and all(isinstance(key, str) for key in value):
        return {
            ("$" + key if key.startswith("$") else key): _value_record(item, depth + 1)
            for key, item in value.items()
        }
    rng = _rng_record(value)
    if rng is not None:
        return rng
    if dataclasses.is_dataclass(value):
        fields = {
            field.name: _value_record(getattr(value, field.name, None), depth + 1)
            for field in dataclasses.fields(value)
        }
        return {"object": type(value).__name__, "fields": fields}
    params: Optional[Dict[str, Any]] = None
    get_params = getattr(value, "get_params", None)
    if callable(get_params):
        try:
            candidate = get_params()
        except Exception:  # noqa: BLE001
            candidate = None
        if isinstance(candidate, dict):
            params = candidate
    if params is None:
        params = _init_params(value)
    if params is not None:
        return {
            "object": type(value).__name__,
            "params": {str(k): _value_record(v, depth + 1) for k, v in params.items()},
        }
    return _Gap(type(value).__name__)


class _Gap(List[str]):
    """The ``["<not recordable>", type name]`` marker, made only by the ledger.

    A list subclass so it exports as the same JSON, while a user's own list
    with the same two strings is never mistaken for a recording gap.
    """

    def __init__(self, type_name: str) -> None:
        super().__init__(["<not recordable>", type_name])


def _unrecorded(record: Any, path: str, found: List[str]) -> List[str]:
    """Paths in a params/arguments record that hold a not-recordable marker.

    A value the ledger could not record (a generator, an object without
    parameters) leaves a gap in the record; reporting it as a recorder error
    makes the gap visible (entry, warning, ``summary()`` count) instead of two
    different calls looking identical.
    """
    if isinstance(record, list):
        if isinstance(record, _Gap):
            found.append(f"{path} ({record[1]}) could not be recorded")
        else:
            for index, item in enumerate(record):
                _unrecorded(item, f"{path}[{index}]", found)
    elif isinstance(record, dict):
        for key, item in record.items():
            _unrecorded(item, f"{path}.{key}", found)
    return found


def _content_record(value: Any, depth: int, seen: set) -> Any:
    """A JSON form of a results object's whole state, for its digest.

    Walks dataclass fields and instance attributes (private ones too, since
    downstream adapters read them), so fields that ``to_dict()`` leaves out
    (e.g. per-horizon placebo tables) still change the digest. Tables are
    fingerprinted with their index; arrays and Series are hashed in order.
    """
    try:
        return _to_json(value)
    except (_Unrecordable, RecursionError, TypeError, ValueError):
        pass
    if isinstance(value, pd.DataFrame):
        return {"frame": _frame_record(value.reset_index())["$frame"]}
    if isinstance(value, pd.Series):
        return _series_record(value)
    if isinstance(value, np.ndarray):
        return _array_record(value)
    if depth >= _MAX_DEPTH or id(value) in seen or isinstance(value, type):
        return ["<not walked>", type(value).__name__]
    seen = seen | {id(value)}
    if isinstance(value, (list, tuple)):
        return [_content_record(item, depth + 1, seen) for item in value]
    if isinstance(value, dict):
        pairs = [
            [_safe_json(key), _content_record(item, depth + 1, seen)] for key, item in value.items()
        ]
        return sorted(pairs, key=lambda pair: _canonical(pair[0]))
    # Declared fields and instance attributes alike: library code attaches
    # state to results that is not a declared field (e.g. the placebo
    # pretest record diagnose_design leaves for PreTrendsPower).
    names = sorted(
        {field.name for field in dataclasses.fields(value)}
        if dataclasses.is_dataclass(value)
        else set()
    )
    extra = sorted(
        name
        for name in getattr(value, "__dict__", {})
        if not name.startswith("__") and name not in names
    )
    names = names + extra
    return {
        "object": type(value).__name__,
        "state": {
            name: _content_record(getattr(value, name, None), depth + 1, seen) for name in names
        },
    }


def _argument_record(value: Any, ledger: "FitLedger") -> Any:
    if isinstance(value, pd.DataFrame):
        return _frame_record(value)
    if isinstance(value, pd.Series):
        return _series_record(value)
    if _is_results(value):
        seq = ledger._seq_for(value)
        if seq is not None:
            return {"from_entry": seq}
        record: Dict[str, Any] = {"results": type(value).__name__}
        try:
            record["content_digest"] = _sha256(_canonical(_content_record(value, 0, set())))
        except Exception:  # noqa: BLE001 - provenance is best effort
            pass
        return record
    if isinstance(value, np.ndarray):
        return _array_record(value)
    return _value_record(value)


_ROW_VALUES = (
    np.ndarray,
    list,
    tuple,
    range,
    pd.Series,
    pd.Index,
    pd.api.extensions.ExtensionArray,
)


_PLAIN_CELLS = frozenset({int, float, str, bool, type(None), np.float64, np.int64})
_PLAIN_MODULES = frozenset(
    {"builtins", "numpy", "pandas", "datetime", "decimal", "fractions", "uuid"}
)


def _is_plain(value: Any) -> bool:
    """Whether ``value``, and all it contains, is of a type that Python, numpy
    or pandas defines.

    Reading any other object can run user code (``__array__``, ``__iter__``,
    ``__float__``, ``__repr__``). The fit converts its inputs itself, so an
    object that answers differently the second time would change the fit.
    """
    if type(value).__module__.partition(".")[0] not in _PLAIN_MODULES:
        return False
    if isinstance(value, pd.DataFrame):
        return _is_plain(value.columns) and all(
            _is_plain(value.iloc[:, position]) for position in range(int(value.shape[1]))
        )
    cells: Any = ()
    if isinstance(value, (list, tuple, set, frozenset)):
        cells = value
    elif isinstance(value, dict):
        cells = [*value.keys(), *value.values()]
    elif isinstance(value, np.ndarray):
        cells = value.ravel().tolist() if value.dtype.hasobject else ()
    elif isinstance(value, (pd.Series, pd.Index, pd.api.extensions.ExtensionArray)):
        if isinstance(value, pd.Series) and not _is_plain(value.array):
            return False
        if not _is_plain(value.dtype):
            return False
        if isinstance(value.dtype, pd.SparseDtype):
            # ``array``: a sparse Index or Series holds the values there.
            stored = getattr(value, "array", value).sp_values
            return _is_plain(value.dtype.fill_value) and _is_plain(np.asarray(stored))
        if isinstance(value.dtype, pd.CategoricalDtype):
            return _is_plain(value.dtype.categories)
        cells = value.tolist() if value.dtype == object else ()
    return all(type(cell) in _PLAIN_CELLS or _is_plain(cell) for cell in cells)


def _row_data_record(value: Any) -> Any:
    """Record of a ``LinearRegression`` parameter or argument.

    These hold one value per observation (``X``, ``y``, weights, cluster ids,
    a resolved survey design), and ``_value_record`` would store an array or
    list value by value (and ``_series_record`` the categories of a
    categorical Series). Here each is recorded as a digest of its values in
    order, since ``fit`` matches rows by position and ignores any index. Only
    the library's own survey designs are recorded field by field. A value of
    any other type is marked as not recordable, and so is one that holds
    objects of other types: never stored, and never read (see ``_is_plain``).
    That holds for a single number too (a ``float`` subclass as a setting).
    """
    if value is None or isinstance(value, str):
        return value
    try:
        if type(value) in (SurveyDesign, ResolvedSurveyDesign):
            fields = {
                field.name: _row_data_record(getattr(value, field.name, None))
                for field in dataclasses.fields(value)
            }
            return {"object": type(value).__name__, "fields": fields}
        if not _is_plain(value):
            return _Gap(type(value).__name__)
        if isinstance(value, (bool, np.bool_)) or _scalar(value):
            return _to_json(value)
        if isinstance(value, pd.DataFrame):
            header = [
                [list(_label_key(label)), str(dtype)]
                for label, dtype in zip(value.columns, value.dtypes)
            ]
            digest = hashlib.sha256(_canonical([len(value), header]).encode("utf-8"))
            for position in range(int(value.shape[1])):
                digest.update(_column_cell_hashes(value.iloc[:, position]).tobytes())
            return {
                "$frame": {
                    "fingerprint": digest.hexdigest(),
                    "n_rows": int(value.shape[0]),
                    "n_cols": int(value.shape[1]),
                    "columns": [_safe_json(label) for label in value.columns],
                }
            }
        if isinstance(value, _ROW_VALUES):
            return _array_record(np.asarray(value))
    except Exception:  # noqa: BLE001 - e.g. a ragged list
        pass
    return _Gap(type(value).__name__)


def _regression_data(arguments: Any) -> Optional[Dict[str, Any]]:
    """Fingerprint and row count of a regression's recorded ``X`` and ``y``."""
    if not isinstance(arguments, dict):
        return None
    n_rows: List[int] = []
    for name in ("X", "y"):
        record = arguments.get(name)
        frame = _frame_meta(record)
        if frame is not None:
            n_rows.append(frame["n_rows"])
        elif isinstance(record, dict) and record.get("array", {}).get("shape"):
            n_rows.append(record["array"]["shape"][0])
        else:
            return None
    digest = _sha256(_canonical([arguments["X"], arguments["y"]]))
    return {"fingerprint": digest, "n_rows": n_rows[0]}


def _entry_data(entry: Dict[str, Any]) -> List[Dict[str, Any]]:
    """The data of an entry, for the read-outs: a regression's ``X`` and ``y``
    as one dataset (none if either could not be recorded), otherwise its
    DataFrame arguments."""
    if "data" in entry:
        return [entry["data"]] if isinstance(entry["data"], dict) else []
    return _argument_frames(entry.get("arguments"))


def _scalar(value: Any) -> bool:
    return isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(
        value, (bool, np.bool_)
    )


def _headline_fields(result: Any) -> Optional[Dict[str, Any]]:
    """Scalar and short numeric fields of a dataclass result (diagnostics)."""
    if not dataclasses.is_dataclass(result) or isinstance(result, type):
        return None
    fields: Dict[str, Any] = {}
    for field in dataclasses.fields(result):
        value = getattr(result, field.name, None)
        if value is None or isinstance(value, (str, bool, np.bool_)) or _scalar(value):
            fields[field.name] = _to_json(value)
        elif (
            isinstance(value, (tuple, list))
            and 0 < len(value) <= 2
            and all(_scalar(item) for item in value)
        ):
            fields[field.name] = _to_json(list(value))
    return {"fields": fields} if fields else None


def _result_record(result: Any) -> Optional[Dict[str, Any]]:
    if isinstance(result, LinearRegression):
        coefficients = result.coefficients_
        return None if coefficients is None else {"vector": True, "n": int(len(coefficients))}
    att = getattr(result, "att", None)
    if att is None:
        return _headline_fields(result)
    table = getattr(result, "event_study", None)
    if (
        _scalar(att)
        and not math.isfinite(float(att))
        and isinstance(table, pd.DataFrame)
        and len(table) > 0
    ):
        # No pooled estimate (e.g. LPDiD with only_event=True): the result
        # is its event-study table.
        return {"vector": True, "n": int(len(table))}
    if _scalar(att):
        conf_int = getattr(result, "conf_int", None)
        ci = list(conf_int) if isinstance(conf_int, (tuple, list)) and len(conf_int) == 2 else None
        return {
            "att": _to_json(att),
            "se": _safe_json(getattr(result, "se", None)),
            "t_stat": _safe_json(getattr(result, "t_stat", None)),
            "p_value": _safe_json(getattr(result, "p_value", None)),
            "conf_int": _safe_json(ci),
        }
    try:
        n = int(len(att))
    except TypeError:
        return None
    return {"vector": True, "n": n}


def _kind(result: Any) -> str:
    if isinstance(result, (BaseResults, LinearRegression)):
        return "estimator"
    if isinstance(result, Diagnostic):
        return "diagnostic"
    return "other"


def _error_text(exc: BaseException) -> str:
    try:
        return f"{type(exc).__name__}: {exc}"
    except Exception:  # noqa: BLE001
        return type(exc).__name__


def _is_library(module_name: Any) -> bool:
    return isinstance(module_name, str) and (
        module_name == "diff_diff" or module_name.startswith("diff_diff.")
    )


# ---------------------------------------------------------------------------
# Recording one call
# ---------------------------------------------------------------------------


class _Pending:
    """What is known about a recorded call before and after it runs."""

    def __init__(
        self,
        ledger: "FitLedger",
        estimator: Any,
        source: str,
        marker: "Optional[_user_fit]" = None,
    ) -> None:
        self.ledger = ledger
        # A helper that records its own arguments: those replace the call's.
        self.own = marker is not None and marker.own_arguments
        self.own_records = marker._own_records if marker is not None else None
        self.class_name = type(estimator).__name__
        self.source = source
        self.row_data = isinstance(estimator, LinearRegression)
        self.params: Any = None
        self.arguments: Any = None
        self.data: Optional[Dict[str, Any]] = None
        self.recorder_errors: List[str] = []

    def snapshot(
        self,
        estimator: Any,
        arguments: Optional[Dict[str, Any]],
        varargs: Optional[str] = None,
        varkw: Optional[str] = None,
    ) -> None:
        """Record parameters and arguments before the call (never raises).

        ``arguments`` maps each parameter of the call except the receiver to
        its value, in signature order, or is None when the call could not be
        bound. ``varargs`` and ``varkw`` name its ``*args`` and ``**kwargs``
        parameters.
        """
        params: Dict[str, Any] = {}
        try:
            params = _library_params(estimator)
            own = (_init_params(estimator) or {}) if self.row_data else estimator.get_params()
            params.update({str(k): v for k, v in own.items()})
        except Exception as exc:  # noqa: BLE001
            self.recorder_errors.append(_error_text(exc))
        try:
            record = _row_data_record if self.row_data else _value_record
            if params or not self.recorder_errors:
                self.params = {k: record(v) for k, v in params.items()}
        except Exception as exc:  # noqa: BLE001
            self.recorder_errors.append(_error_text(exc))
        if self.own:
            self.arguments = self.own_records
        elif arguments is not None:
            try:
                self.arguments = self._argument_records(arguments, varargs, varkw)
                if self.row_data:
                    self.data = _regression_data(self.arguments)
            except Exception as exc:  # noqa: BLE001
                self.recorder_errors.append(_error_text(exc))
        try:
            for label, record in (("params", self.params), ("arguments", self.arguments)):
                self.recorder_errors.extend(_unrecorded(record, label, []))
        except Exception as exc:  # noqa: BLE001
            self.recorder_errors.append(_error_text(exc))

    def _argument_records(
        self, arguments: Dict[str, Any], varargs: Optional[str], varkw: Optional[str]
    ) -> Dict[str, Any]:
        """The ``arguments`` record of a call.

        A parameter left at the ``NOT_SUPPLIED`` sentinel is omitted. Each
        ``*args`` element is recorded like an argument (a DataFrame keeps its
        fingerprint). ``**kwargs`` entries are recorded at the top level; a
        key that equals a parameter name or starts with ``"*"`` is prefixed
        with ``"**"``, so no two keys collide.
        """
        records: Dict[str, Any] = {}
        names = {name for name in arguments if name != varkw}
        extra: Dict[str, Any] = {}
        for name, value in arguments.items():
            if value is NOT_SUPPLIED:
                continue
            if name == varkw and isinstance(value, dict):
                extra = value
                continue
            if name == varargs and isinstance(value, tuple):
                records[name] = [self._record_one(f"{name}[{i}]", v) for i, v in enumerate(value)]
            else:
                records[name] = self._record_one(name, value)
        for key, value in extra.items():
            if value is NOT_SUPPLIED:
                continue
            label = str(key)
            if label in names or label.startswith("*"):
                label = "**" + label
            records[label] = self._record_one(label, value)
        return records

    def _record_one(self, label: str, value: Any) -> Any:
        try:
            if self.row_data:
                return _row_data_record(value)
            return _argument_record(value, self.ledger)
        except Exception as exc:  # noqa: BLE001
            self.recorder_errors.append(f"{label}: {_error_text(exc)}")
            return _Gap(type(value).__name__)

    def entry(self, result: Any, error: Optional[BaseException]) -> Dict[str, Any]:
        entry: Dict[str, Any] = {
            "recorded_at": datetime.now(timezone.utc).isoformat(),
            "class_name": self.class_name,
            "source": self.source,
            "status": "ok" if error is None else "error",
            "kind": "other" if error is not None else _kind(result),
            "params": self.params,
            "arguments": self.arguments,
        }
        if self.row_data:
            entry["data"] = self.data
        if error is not None:
            entry["error"] = _error_text(error)
        else:
            try:
                record = _result_record(result)
            except Exception as exc:  # noqa: BLE001
                record = None
                self.recorder_errors.append(_error_text(exc))
            if record is not None:
                entry["result"] = record
        if self.recorder_errors:
            entry["recorder_error"] = "; ".join(self.recorder_errors)
        return entry


# Marks a name absent from a binding (None is a value an argument can hold).
_UNSET = object()


def _bind(
    signature: inspect.Signature, args: Tuple[Any, ...], kwargs: Dict[str, Any]
) -> inspect.BoundArguments:
    """``signature.bind``, as Python binds the call.

    Python puts a keyword that names a positional-only parameter into
    ``**kwargs``, or rejects the call when there is none. ``Signature.bind``
    raises before Python 3.12, and from 3.12 binds the keyword to the
    parameter when an earlier positional-only parameter is left unfilled, so
    these keywords are routed here first.
    """
    parameters = signature.parameters.values()
    moved = {p.name for p in parameters if p.kind is inspect.Parameter.POSITIONAL_ONLY} & set(
        kwargs
    )
    if not moved:
        return signature.bind(*args, **kwargs)
    varkw = next((p.name for p in parameters if p.kind is inspect.Parameter.VAR_KEYWORD), None)
    if varkw is None:
        raise TypeError(
            "positional-only arguments passed as keyword arguments: " + ", ".join(sorted(moved))
        )
    bound = signature.bind(*args, **{k: v for k, v in kwargs.items() if k not in moved})
    extra = bound.arguments.get(varkw, {})
    bound.arguments[varkw] = {
        k: (kwargs[k] if k in moved else extra[k]) for k in kwargs if k in moved or k in extra
    }
    return bound


def _split_receiver(
    signature: inspect.Signature, bound: inspect.BoundArguments
) -> Optional[Tuple[Any, Dict[str, Any], Optional[str], Optional[str]]]:
    """(receiver, arguments, ``*args`` name, ``**kwargs`` name) of a binding,
    or None when it has no receiver."""
    parameters = list(signature.parameters.values())
    if not parameters:
        return None
    first = parameters[0]
    arguments = dict(bound.arguments)
    if first.kind is inspect.Parameter.VAR_POSITIONAL:
        rest = arguments.get(first.name, ())
        if not rest:
            return None
        receiver = rest[0]
        arguments[first.name] = tuple(rest[1:])
    elif first.kind is inspect.Parameter.VAR_KEYWORD or first.name not in arguments:
        return None
    else:
        receiver = arguments.pop(first.name)
    varargs = next((p.name for p in parameters if p.kind is inspect.Parameter.VAR_POSITIONAL), None)
    varkw = next((p.name for p in parameters if p.kind is inspect.Parameter.VAR_KEYWORD), None)
    return receiver, arguments, varargs, varkw


def _bind_call(
    original: Callable[..., Any], args: Tuple[Any, ...], kwargs: Dict[str, Any]
) -> Optional[Tuple[Any, Dict[str, Any], Optional[str], Optional[str]]]:
    """Bind a wrapped call: (receiver, arguments, ``*args`` name, ``**kwargs`` name).

    None when the function's own signature rejects the call (Python then
    rejects it before ``fit`` runs) or the call has no receiver. A plain
    ``fit`` is bound with its defaults filled in. A decorated one (it has
    ``__wrapped__``) is bound against its own signature, which is what
    Python does; the signature it reports (the wrapped function's) names the
    arguments instead when it accepts the call and gives every parameter the
    decorator names explicitly the same value. Only the arguments passed are
    kept, since the defaults that run are not known.
    """
    own_signature = _signature(original, follow_wrapped=False)
    try:
        own_bound = _bind(own_signature, args, kwargs)
    except TypeError:
        return None
    if not hasattr(original, "__wrapped__"):
        own_bound.apply_defaults()
        return _split_receiver(own_signature, own_bound)
    own = _split_receiver(own_signature, own_bound)
    if own is None:
        return None
    reported_signature = _signature(original)
    try:
        reported = _split_receiver(reported_signature, _bind(reported_signature, args, kwargs))
    except TypeError:
        return own
    if reported is None or reported[0] is not own[0]:
        return own
    variadic = {own[2], own[3]}
    for name, value in own[1].items():
        if name not in variadic and reported[1].get(name, _UNSET) is not value:
            return own
    return reported


def _record_call(
    ledger: "FitLedger",
    marker: Optional["_user_fit"],
    original: Callable[..., Any],
    args: Tuple[Any, ...],
    kwargs: Dict[str, Any],
) -> Any:
    bind_error: Optional[BaseException] = None
    call = None
    try:
        call = _bind_call(original, args, kwargs)
    except Exception as exc:  # noqa: BLE001
        bind_error = exc
    if bind_error is None and call is None:
        # No signature accepts the call: Python rejects it before fit runs.
        return original(*args, **kwargs)
    estimator = call[0] if call is not None else (args[0] if args else None)
    if not isinstance(estimator, (BaseEstimator, LinearRegression)):
        return original(*args, **kwargs)
    source = "fit"
    if marker is not None:
        marker.consumed = True
        source = marker.source
    pending: Optional[_Pending] = None
    # Busy from here: a fit run by user code the snapshot calls (get_params,
    # repr) is part of this one and not recorded, as under monitoring, where
    # no events are reported while a callback runs.
    mark = _BusyMark()
    token = _BUSY.set(mark)
    started = False
    try:
        try:
            pending = _Pending(ledger, estimator, source, marker)
            if call is None:
                pending.recorder_errors.append(_error_text(bind_error))
                pending.snapshot(estimator, None)
            else:
                pending.snapshot(estimator, call[1], call[2], call[3])
        except Exception:  # noqa: BLE001
            ledger._note_recorder_error()
        started = True
        result = original(*args, **kwargs)
    except BaseException as exc:
        # Includes KeyboardInterrupt: an attempt that did not finish is still
        # an attempt. One raised before fit started leaves no entry.
        mark.live = False
        _BUSY.reset(token)
        if started:
            _finish(ledger, marker, pending, None, exc)
        raise
    mark.live = False
    _BUSY.reset(token)
    _finish(ledger, marker, pending, result, None)
    return result


def _finish(
    ledger: "FitLedger",
    marker: Optional["_user_fit"],
    pending: Optional[_Pending],
    result: Any,
    error: Optional[BaseException],
) -> None:
    """Append (or hold) the entry for a finished call. Never raises."""
    try:
        if pending is None:
            return
        entry = pending.entry(result, error)
        links = [] if error is not None else [result]
        if marker is not None and marker.buffer:
            marker.held = (entry, links)
        else:
            ledger._append(entry, links)
    except Exception:  # noqa: BLE001
        ledger._note_recorder_error()


# Every wrapper this module made, mapped to the function it wraps. Ownership
# is by identity: an attribute marker would be copied by ``functools.wraps``
# onto a user's own decorated ``fit`` and mistaken for a wrapper. Both sides
# are weak: the wrapper's closure keeps its original alive while the wrapper
# is reachable, and a strong value here could keep a dead class alive (the
# original's ``super()`` cell refers to its class).
_WRAPPERS: "weakref.WeakKeyDictionary[Callable[..., Any], weakref.ref[Any]]" = (
    weakref.WeakKeyDictionary()
)


def _is_wrapper(function: Any) -> bool:
    """True only for a recording wrapper made by this module.

    Only plain functions are looked up, so no user ``__hash__``/``__eq__``
    runs (``FunctionType`` cannot be subclassed).
    """
    return inspect.isfunction(function) and function in _WRAPPERS


def _make_wrapper(original: Callable[..., Any]) -> Callable[..., Any]:
    # The receiver travels in ``args`` so the wrapper accepts every call the
    # original does (``fit(self=...)``, a positional-only receiver).
    @functools.wraps(original)
    def fit(*args: Any, **kwargs: Any) -> Any:
        if not _PATCHED and fit not in _LIVE:
            # A reference saved while a ledger was open, called after the
            # last one closed: the wrapper frame is still in the call chain.
            # (While the last close is restoring classes, wrappers not yet
            # restored are still live: a fresh lookup there is not stale.)
            # The notice never stops the fit, even when warnings are errors.
            try:
                warnings.warn(_STALE_WARNING, UserWarning, stacklevel=2)
            except Exception:  # noqa: BLE001
                pass
            return original(*args, **kwargs)
        ledger = _ACTIVE.get()
        if ledger is None or ledger._closed:
            return original(*args, **kwargs)
        outer = _live_mark(True)
        if outer is not None:
            # Part of the fit in progress. Busy for as long as this call runs,
            # even if that fit returns first (a worker in a copied context).
            mark = _BusyMark(outer)
            token = _BUSY.set(mark)
            try:
                return original(*args, **kwargs)
            finally:
                mark.live = False
                _BUSY.reset(token)
        marker = _MARKER.get()
        if marker is not None and not marker.claims(args[0] if args else None):
            marker = None
        if marker is None:
            try:
                caller = sys._getframe(1).f_globals.get("__name__", "")
            except Exception:  # noqa: BLE001
                caller = ""
            if _is_library(caller):
                mark = _BusyMark()
                token = _BUSY.set(mark)
                try:
                    return original(*args, **kwargs)
                finally:
                    mark.live = False
                    _BUSY.reset(token)
        return _record_call(ledger, marker, original, args, kwargs)

    _WRAPPERS[fit] = weakref.ref(original)
    return fit


# ---------------------------------------------------------------------------
# Installing the wrappers while any ledger is open
# ---------------------------------------------------------------------------

_ATTRIBUTION_WARNING = (
    "FitLedger is open: until the last open ledger closes, each diff-diff "
    "estimator's fit() is called through extra frames of the ledger (in "
    "every thread). A warning whose stacklevel counts up to one of them "
    "(most often stacklevel=2 inside fit()) is attributed to "
    "diff_diff/fit_ledger.py instead of your code: warning filters limited to "
    "a module (filterwarnings(..., module=...)) do not match it and an "
    "'error' filter of that kind will not stop the fit. One that counts past "
    "them lands that many frames short. Warnings that stay inside fit(), "
    "such as the default stacklevel=1, and filters on category or message "
    "are unaffected."
)

_STALE_WARNING = (
    "A fit method saved while a FitLedger was open (e.g. f = estimator.fit) "
    "was called after the last ledger closed. It still goes through the "
    "ledger's wrapper, an extra frame, so a warning whose stacklevel counts "
    "up to it (most often stacklevel=2 inside fit) is attributed to "
    "diff_diff/fit_ledger.py, one that counts past it lands a frame short, "
    "and module-scoped warning filters stop matching. Look the method up "
    "again (estimator.fit) to call the original."
)

# Wrappers currently installed on a class. Cleared only after the last close
# has restored every class, so a wrapper still in place is never "stale".
_LIVE: "set[Callable[..., Any]]" = set()

# Never held while user-reachable code runs (see _install), except a metaclass
# __setattr__ run by the fit assignments and an audit hook run by the
# sys.monitoring and frame calls; re-entrant so such a metaclass can define or
# patch classes itself.
_INSTALL_LOCK = threading.RLock()
# Ident of the thread delivering the opening notice, else None (under the lock).
_NOTICE_OWNER: Optional[int] = None
_NOTICE_IN_FLIGHT = (
    "The first FitLedger is still delivering its opening notice; no ledger can "
    "be opened until it has (open this ledger again once the first one is open)."
)
_INSTALL_COUNT = 0
# True from the start of installation until removal (guarded by the lock).
_PATCHED = False
_INSTALLED: Dict[type, Tuple[Callable[..., Any], Callable[..., Any]]] = {}


def _all_subclasses(root: type) -> List[type]:
    seen: List[type] = []
    stack = list(root.__subclasses__())
    while stack:
        cls = stack.pop()
        if cls in seen:
            continue
        seen.append(cls)
        stack.extend(cls.__subclasses__())
    return seen


def _watched_classes() -> List[type]:
    """Classes whose own ``fit`` is recorded: estimators, and LinearRegression.

    Subclasses of ``LinearRegression`` are not watched themselves; the
    ``LinearRegression.fit`` they inherit or call is.
    """
    return _all_subclasses(BaseEstimator) + [LinearRegression]


def _patch(cls: type) -> Optional[Tuple[Callable[..., Any], Callable[..., Any]]]:
    """Wrap ``cls``'s own plain-function ``fit``; None when there is none."""
    original = cls.__dict__.get("fit")
    if not inspect.isfunction(original):
        return None
    if _is_wrapper(original):
        # One of our wrappers copied into this class (e.g. by
        # @dataclass(slots=True), which rebuilds the class, or by
        # ``fit = Other.fit``): register it so removal restores the function
        # it wraps.
        wrapped = _WRAPPERS[original]()
        return (wrapped, original) if wrapped is not None else None
    wrapper = _make_wrapper(original)
    setattr(cls, "fit", wrapper)
    return original, wrapper


def _on_new_subclass(cls: type) -> None:
    """``BaseEstimator.__init_subclass__`` hook: enrol classes defined while open.

    Stays registered after the last close, to unwrap a wrapper copied into a
    class created after it (``@dataclass(slots=True)`` rebuilds its class
    after the original was wrapped, and a close can fall in between).
    """
    # With no ledger open, a class without a copied wrapper (every ordinary
    # class) returns here without taking the lock or running any of its code.
    if not _PATCHED and not _is_wrapper(cls.__dict__.get("fit")):
        return
    # Waits while an installation is scanning or a close is restoring.
    with _INSTALL_LOCK:
        try:
            if not _PATCHED:
                copied = cls.__dict__.get("fit")
                if copied is not None and _is_wrapper(copied):
                    original = _WRAPPERS[copied]()
                    if original is not None:
                        setattr(cls, "fit", original)
                return
            if cls in _INSTALLED:
                return
            pair = _enroll(cls, None)
        except Exception:  # noqa: BLE001 - never break a class definition
            return
        if pair is not None:
            _INSTALLED[cls] = pair
            _LIVE.add(pair[1])


def _install() -> bool:
    """Start recording on the first open ledger; count every open.

    Returns whether this open counts toward the monitoring path's open
    ledgers (``_remove`` takes it back). On Python 3.12 and later, with a
    ``sys.monitoring`` tool id free, the first open enrols every subclass's
    ``fit`` with ``sys.monitoring`` (see ``_setup_monitoring``): no notice, no
    wrappers on library classes. Otherwise it installs the wrappers, after
    the opening notice.

    Invariants: no user-reachable code runs while ``_INSTALL_LOCK`` is held,
    except a metaclass ``__setattr__`` on an estimator subclass, run by the
    ``fit`` assignments, and an audit hook run by the ``sys.monitoring`` and
    frame calls (both out of contract, IC-17); no open waits for the opening
    notice; and no wrapper is in place until the notice has been delivered.
    The notice goes through ``warnings.warn``, which can call warning filters,
    ``showwarning`` and logging handlers (they can take their own locks, and
    on CPython 3.14 the warnings module holds its own lock while they run), so
    it is issued with the install lock released, by the one thread that
    reserved it. While it is in flight, every other open, from any thread and
    from the notice's own handlers, raises ``RuntimeError`` at once: it
    neither waits on locks the delivery holds nor installs wrappers before
    the notice is out. If the notice raises (an "error" filter, a failing
    handler), nothing is installed, and the next first open delivers it
    again (see ``_deliver_notice``).
    """
    global _INSTALL_COUNT, _NOTICE_OWNER, _MECHANISM, _MON_OPEN
    deferred: List[Any] = []
    try:
        with _INSTALL_LOCK:
            if _NOTICE_OWNER is not None:
                raise RuntimeError(_NOTICE_IN_FLIGHT)
            if _INSTALL_COUNT > 0:
                counted = _MECHANISM == "monitoring"
                if counted:
                    with _MON_LOCK:
                        _MON_OPEN += 1
                _INSTALL_COUNT += 1
                return counted
            if _monitoring_wanted() and _setup_monitoring(deferred):
                _INSTALL_COUNT += 1
                return True
            _MECHANISM = "wrapper"
            _NOTICE_OWNER = threading.get_ident()
    finally:
        _deliver(deferred)
    try:
        _deliver_notice()
    except BaseException:
        with _INSTALL_LOCK:
            _NOTICE_OWNER = None
        raise
    with _INSTALL_LOCK:
        _NOTICE_OWNER = None
        if _INSTALL_COUNT == 0:
            _patch_all()
        _INSTALL_COUNT += 1
    return False


def _deliver_notice() -> None:
    """Issue the opening notice, attributed to the line that opened the ledger.

    ``warnings.warn`` records a warning as shown before calling any handler,
    so a delivery that raised would leave the notice marked as shown and a
    retry could be suppressed. So the text never changes (filters on it keep
    matching), every first open passes a fresh registry (the default and
    "module" actions, and "once" in CPython's C implementation, record there),
    and this notice's entry in the process-wide "once" registry (used by the
    pure-Python implementation) is cleared first. The notice is therefore
    shown on every zero-to-one transition unless a filter ignores it or turns
    it into an error.
    """
    once = getattr(warnings, "onceregistry", None)
    if isinstance(once, dict):
        once.pop((_ATTRIBUTION_WARNING, UserWarning), None)
    # Frames: _deliver_notice -> _install -> FitLedger.__enter__ -> caller.
    frame = sys._getframe(3)
    warnings.warn_explicit(
        _ATTRIBUTION_WARNING,
        UserWarning,
        frame.f_code.co_filename,
        frame.f_lineno,
        module=frame.f_globals.get("__name__", "<string>"),
        registry={},
    )


def _patch_all() -> None:
    """Wrap every subclass's ``fit`` (caller holds the lock); all or nothing.

    The subclass hook is published before the scan, so a class defined in
    another thread while the scan runs is either in the scan's snapshot or
    reaches the hook, which waits for the lock and wraps it afterwards.
    """
    global _PATCHED
    patched: Dict[type, Tuple[Callable[..., Any], Callable[..., Any]]] = {}
    _PATCHED = True
    _base._SUBCLASS_HOOK = _on_new_subclass
    try:
        for cls in _watched_classes():
            pair = _patch(cls)
            if pair is not None:
                patched[cls] = pair
    except BaseException:
        _PATCHED = False
        for cls, (original, _wrapper) in patched.items():
            setattr(cls, "fit", original)
        raise
    _INSTALLED.update(patched)
    _LIVE.update(wrapper for _original, wrapper in patched.values())


def _remove(counted: bool) -> None:
    """Count a close; the last one restores wrapped classes and stops monitoring.

    ``counted`` is what ``_install`` returned for the ledger. Monitoring stops
    once no counted ledger is open and no recorded fit is still running.
    """
    global _INSTALL_COUNT, _PATCHED, _MON_OPEN
    deferred: List[Any] = []
    try:
        with _INSTALL_LOCK:
            _INSTALL_COUNT = max(_INSTALL_COUNT - 1, 0)
            if counted:
                with _MON_LOCK:
                    _MON_OPEN = max(_MON_OPEN - 1, 0)
            if _INSTALL_COUNT == 0:
                _PATCHED = False
                # The subclass hook stays: see _on_new_subclass.
                for cls, (original, wrapper) in _INSTALLED.items():
                    # Restore only where our wrapper is still in place, so a
                    # replacement made while the ledger was open survives.
                    if cls.__dict__.get("fit") is wrapper:
                        setattr(cls, "fit", original)
                _INSTALLED.clear()
                _LIVE.clear()
            with _MON_LOCK:
                _sweep_stale(None, deferred)
                _teardown_if_idle()
    finally:
        _deliver(deferred)


# ---------------------------------------------------------------------------
# Recording through sys.monitoring (Python 3.12 and later)
# ---------------------------------------------------------------------------
#
# The first open enrols the code object of every subclass's own ``fit`` for
# PY_START and PY_RETURN events (PY_UNWIND can only be set globally). No frame
# is added to the call, so warnings raised inside ``fit`` keep their
# attribution, and library classes are not modified. A class whose ``fit``
# cannot be told apart by its code object (see ``_monitorable``) gets the
# wrapper instead. The callbacks repeat the wrapper's decisions: record a fit
# that user code calls while this context's ledger is open, mark a fit that
# the library calls as busy, ignore everything else.

_monitoring: Any = getattr(sys, "monitoring", None)
# Tests set this to False to use the wrappers on any Python.
_PREFER_MONITORING = True
# "monitoring" or "wrapper": chosen at each first open (under _INSTALL_LOCK).
_MECHANISM: Optional[str] = None
_TOOL_IDS = (3, 4)
_TOOL_NAME = "diff_diff.FitLedger"
_NOT_PLAIN = (
    inspect.CO_GENERATOR
    | inspect.CO_COROUTINE
    | inspect.CO_ASYNC_GENERATOR
    | inspect.CO_ITERABLE_COROUTINE
)

# Guards the state below. Taken after _INSTALL_LOCK, never before it. The
# callbacks take only this lock, and nothing that can warn or run user code
# runs while it is held (recorder errors found under it are delivered after).
_MON_LOCK = threading.RLock()
# The tool id held, or None.
_MON_TOOL: Optional[int] = None
# Open ledgers counted on the monitoring path (see _install).
_MON_OPEN = 0
# Reserved slots and live stack entries, in every thread.
_IN_FLIGHT = 0
# Enrolled code objects by id, held so ids are not reused (code objects
# compare by content, so membership is checked by identity).
_CODES: Dict[int, Any] = {}
# Per-thread stacks of the monitored fits in progress.
_STACKS: Dict[int, List["_Entry"]] = {}


class _Entry:
    """A monitored fit in progress: recorded (``pending``) or library-made."""

    __slots__ = ("frame", "mark", "token", "pending", "marker", "ledger")

    def __init__(
        self,
        frame: Any,
        pending: Optional[_Pending],
        marker: Optional["_user_fit"],
        ledger: "FitLedger",
        parent: Optional[_BusyMark] = None,
    ) -> None:
        self.frame = frame
        self.mark = _BusyMark(parent, threading.get_ident())
        self.token: Optional[Token] = None
        self.pending = pending
        self.marker = marker
        self.ledger = ledger


def _monitoring_wanted() -> bool:
    return sys.version_info >= (3, 12) and _monitoring is not None and _PREFER_MONITORING


def _monitorable(cls: type, function: Any) -> bool:
    """Whether ``cls``'s own ``fit`` can be recorded through its code object.

    The code object must belong to this function alone, so the ``def`` must
    sit in a class body at module level (``co_qualname`` without
    ``<locals>``). A ``def`` run inside a function (a factory, a decorator,
    a class defined in a test) makes a new function from the same code at
    each call, and those functions can be methods of classes that are not
    estimators; a frame names its code, not its function, so they cannot be
    told apart.
    """
    if sys.version_info >= (3, 12):
        if not inspect.isfunction(function) or hasattr(function, "__wrapped__"):
            return False
        code = function.__code__
        if code.co_name != "fit" or code.co_flags & _NOT_PLAIN or code.co_argcount < 1:
            return False
        if not set(code.co_freevars) <= {"__class__"}:
            return False
        return "<locals>" not in code.co_qualname
    return False


def _enroll(
    cls: type, newly: Optional[List[Any]]
) -> Optional[Tuple[Callable[..., Any], Callable[..., Any]]]:
    """Record ``cls``'s own ``fit`` (caller holds ``_INSTALL_LOCK``).

    On the monitoring path a monitorable ``fit`` is enrolled (appended to
    ``newly`` when it was not enrolled already) and None is returned; any
    other plain-function ``fit`` is wrapped, and the pair is returned.
    """
    function = cls.__dict__.get("fit")
    if not inspect.isfunction(function):
        return None
    if _MECHANISM == "monitoring" and _monitorable(cls, function):
        code = function.__code__
        with _MON_LOCK:
            if _MON_TOOL is not None and _CODES.get(id(code)) is not code:
                events = _monitoring.events
                _monitoring.set_local_events(_MON_TOOL, code, events.PY_START | events.PY_RETURN)
                _CODES[id(code)] = code
                if newly is not None:
                    newly.append(code)
        return None
    return _patch(cls)


def _setup_monitoring(deferred: List[Any]) -> bool:
    """Start monitoring at a first open (caller holds ``_INSTALL_LOCK``).

    Returns False, changing nothing, when tool ids 3 and 4 are both taken.
    The slot in ``_MON_OPEN`` is reserved before anything is registered, so
    a fit still draining from the last close cannot tear the tool down
    under this open. All or nothing: a failure undoes what this setup did.
    """
    global _MON_TOOL, _MON_OPEN, _MECHANISM, _PATCHED
    events = _monitoring.events
    with _MON_LOCK:
        _sweep_stale(None, deferred)
        fresh = False
        if _MON_TOOL is None:
            for candidate in _TOOL_IDS:
                try:
                    _monitoring.use_tool_id(candidate, _TOOL_NAME)
                except ValueError:
                    continue
                _MON_TOOL = candidate
                fresh = True
                break
            else:
                return False
        _MON_OPEN += 1
        tool = _MON_TOOL
    newly: List[Any] = []
    patched: Dict[type, Tuple[Callable[..., Any], Callable[..., Any]]] = {}
    try:
        _MECHANISM = "monitoring"
        if fresh:
            _monitoring.register_callback(tool, events.PY_START, _on_start)
            _monitoring.register_callback(tool, events.PY_RETURN, _on_return)
            _monitoring.register_callback(tool, events.PY_UNWIND, _on_unwind)
        _monitoring.set_events(tool, events.PY_UNWIND)
        _PATCHED = True
        _base._SUBCLASS_HOOK = _on_new_subclass
        for cls in _watched_classes():
            pair = _enroll(cls, newly)
            if pair is not None:
                patched[cls] = pair
    except BaseException:
        _PATCHED = False
        _MECHANISM = None
        for cls, (original, _wrapper) in patched.items():
            try:
                setattr(cls, "fit", original)
            except Exception:  # noqa: BLE001
                pass
        with _MON_LOCK:
            for code in newly:
                try:
                    _monitoring.set_local_events(tool, code, 0)
                except Exception:  # noqa: BLE001
                    pass
                _CODES.pop(id(code), None)
            _MON_OPEN = max(_MON_OPEN - 1, 0)
            _teardown_if_idle()
        raise
    _INSTALLED.update(patched)
    _LIVE.update(wrapper for _original, wrapper in patched.values())
    return True


def _teardown_if_idle() -> None:
    """Release the tool once nothing uses it (caller holds ``_MON_LOCK``).

    Each step is attempted on its own and the state is always reset, so a
    refused call cannot leave the ledger holding a tool it thinks is free.
    """
    global _MON_TOOL
    if _MON_TOOL is None or _MON_OPEN > 0 or _IN_FLIGHT > 0:
        return
    tool = _MON_TOOL
    try:
        events = _monitoring.events
        for code in list(_CODES.values()):
            try:
                _monitoring.set_local_events(tool, code, 0)
            except Exception:  # noqa: BLE001
                pass
        try:
            _monitoring.set_events(tool, 0)
        except Exception:  # noqa: BLE001
            pass
        for event in (events.PY_START, events.PY_RETURN, events.PY_UNWIND):
            try:
                _monitoring.register_callback(tool, event, None)
            except Exception:  # noqa: BLE001
                pass
        try:
            _monitoring.free_tool_id(tool)
        except Exception:  # noqa: BLE001
            pass
    finally:
        _CODES.clear()
        _STACKS.clear()
        _MON_TOOL = None


def _release_slot(count: int = 1) -> None:
    """Give back reserved slots or finished entries; tear down if idle."""
    global _IN_FLIGHT
    with _MON_LOCK:
        _IN_FLIGHT = max(_IN_FLIGHT - count, 0)
        _teardown_if_idle()


def _sweep_stale(frame: Any, deferred: List[Any]) -> None:
    """Drop stack entries whose fit is no longer running (caller holds ``_MON_LOCK``).

    Another tool can suppress a fit's PY_RETURN/PY_UNWIND event: a trace
    function that raises on the ``return`` event of a fit that is raising
    (quitting pdb at its ``--Return--`` stop does this). The entry is then
    stranded. An entry is stale when its frame is not on its thread's live
    frame chain: from ``frame`` up for the current thread, or from
    ``sys._current_frames()`` for every thread when ``frame`` is None. A
    stale entry's busy mark is cleared, its slot released, and nothing is
    appended for it (its outcome is unknown).

    The swept entries, and the snapshot of every thread's frames, go to
    ``deferred``, which ``_deliver`` empties once the locks are released: a
    swept entry holds its fit's frame, and freeing that frame frees the
    fit's estimator and arguments, which can run finalizers (``__del__``, a
    weakref callback) that must not run under the ledger's locks. A recorded
    entry also counts a recorder error there. The snapshot holds this
    frame, so it is not kept in a local past the sweep, which would make a
    reference cycle that keeps other threads' frames, and their fits'
    arguments, until cyclic garbage collection.
    """
    if not _STACKS:
        return
    swept = 0
    tops: Any = None
    try:
        current = threading.get_ident()
        if frame is not None:
            tops = {current: frame}
        else:
            tops = sys._current_frames()
            deferred.append(tops)
        for ident in list(_STACKS):
            if frame is not None and ident != current:
                continue
            live = set()
            top = tops.get(ident)
            while top is not None:
                live.add(id(top))
                top = top.f_back
            stack = _STACKS[ident]
            keep = [entry for entry in stack if id(entry.frame) in live]
            if len(keep) == len(stack):
                continue
            for entry in reversed(stack):
                if id(entry.frame) in live:
                    continue
                entry.mark.live = False
                swept += 1
                deferred.append(entry)
            if keep:
                _STACKS[ident] = keep
            else:
                del _STACKS[ident]
    except Exception:  # noqa: BLE001 - a refused frame read skips the sweep
        pass
    finally:
        tops = top = None
        if swept:
            _release_slot(swept)


def _deliver(released: List[Any]) -> None:
    """Count the recorder errors of swept fits, then free what the sweeps
    released (call with no lock held; see ``_sweep_stale``).

    Never warns. A sweep runs on a path the user did not call on that
    ledger (another fit's start or end, an open or close, a busy check, a
    thread's exit), where a warning would run warning handlers inside
    someone else's call: a handler that raised there would interrupt it,
    and one that joins a thread would wait on that thread. Each ledger warns
    for its swept fits when it closes (``FitLedger.__exit__``).
    """
    try:
        for item in released:
            if isinstance(item, _Entry) and item.pending is not None:
                try:
                    item.ledger._count_recorder_error()
                except Exception:  # noqa: BLE001
                    pass
    finally:
        released.clear()


def _frame_arguments(
    code: Any, frame: Any
) -> Tuple[Any, Dict[str, Any], Optional[str], Optional[str]]:
    """(receiver, arguments, ``*args`` name, ``**kwargs`` name) from a starting frame.

    Every parameter is a local at the start of the call, with its default
    already applied. The order is the signature's.
    """
    names = code.co_varnames
    n_positional = code.co_argcount
    n_keyword = code.co_kwonlyargcount
    index = n_positional + n_keyword
    varargs: Optional[str] = None
    varkw: Optional[str] = None
    if code.co_flags & inspect.CO_VARARGS:
        varargs = names[index]
        index += 1
    if code.co_flags & inspect.CO_VARKEYWORDS:
        varkw = names[index]
    local = frame.f_locals
    order = list(names[1:n_positional])
    if varargs is not None:
        order.append(varargs)
    order.extend(names[n_positional : n_positional + n_keyword])
    if varkw is not None:
        order.append(varkw)
    arguments = {name: local[name] for name in order if name in local}
    return local[names[0]], arguments, varargs, varkw


class _ThreadExit:
    """Sweeps stranded fits when the thread that holds it exits.

    Each thread that runs a monitored fit keeps one in ``_THREAD``. A
    thread's ``threading.local`` values are freed when it exits, in that
    thread, with none of its earlier frames left, so every fit still on its
    stack is then stale: one whose end another tool hid. Sweeping that
    thread then releases the tool held for it, instead of at the next fit
    that starts. Wherever it runs, the sweep keeps the fits on the running
    thread's frame chain. Like every sweep, it counts recorder errors and
    issues no warning (see ``_deliver``).
    """

    __slots__ = ()

    def __del__(self) -> None:
        deferred: List[Any] = []
        try:
            if threading.get_ident() not in _STACKS:
                return
            with _MON_LOCK:
                _sweep_stale(sys._getframe(), deferred)
            _deliver(deferred)
        except Exception:  # noqa: BLE001 - also at interpreter shutdown
            pass


_THREAD = threading.local()


def _push(entry: _Entry) -> None:
    # Push first: an interruption between the two steps leaves an entry
    # without a busy mark (its return pops it as usual), never a live busy
    # mark without an entry.
    if getattr(_THREAD, "exit", None) is None:
        _THREAD.exit = _ThreadExit()
    with _MON_LOCK:
        _STACKS.setdefault(threading.get_ident(), []).append(entry)
    entry.token = _BUSY.set(entry.mark)


def _start(code: Any, frame: Any, pushed: List[bool]) -> None:
    """The wrapper's decisions for a monitored fit; sets ``pushed[0]`` once an
    entry is pushed (it then owns the in-flight slot)."""
    try:
        receiver = frame.f_locals[code.co_varnames[0]]
    except Exception:  # noqa: BLE001
        return
    if not isinstance(receiver, (BaseEstimator, LinearRegression)):
        return
    ledger = _ACTIVE.get()
    if ledger is None or ledger._closed:
        return
    # _on_start has just swept this thread.
    outer = _live_mark(False)
    if outer is not None:
        # Part of the fit in progress: busy until this call ends (see
        # _make_wrapper), never recorded.
        _push(_Entry(frame, None, None, ledger, parent=outer))
        pushed[0] = True
        return
    marker = _MARKER.get()
    if marker is not None and not marker.claims(receiver):
        marker = None
    if marker is None:
        try:
            back = frame.f_back
            caller = back.f_globals.get("__name__", "") if back is not None else ""
        except Exception:  # noqa: BLE001
            caller = ""
        if _is_library(caller):
            _push(_Entry(frame, None, None, ledger))
            pushed[0] = True
            return
        source = "fit"
    else:
        marker.consumed = True
        source = marker.source
    # Pushed, so busy, before the snapshot: a fit that user code it calls
    # (get_params, repr) starts, wrapped or in a worker with a copied
    # context, is part of this one. The pending is attached only once
    # complete; an entry without one records nothing when it ends.
    entry = _Entry(frame, None, marker, ledger)
    _push(entry)
    pushed[0] = True
    pending: Optional[_Pending] = None
    try:
        pending = _Pending(ledger, receiver, source, marker)
        try:
            call = _frame_arguments(code, frame)
        except Exception as exc:  # noqa: BLE001
            pending.recorder_errors.append(_error_text(exc))
            pending.snapshot(receiver, None)
        else:
            pending.snapshot(receiver, call[1], call[2], call[3])
    except Exception:  # noqa: BLE001
        ledger._note_recorder_error()
    entry.pending = pending


def _on_start(code: Any, offset: int) -> Any:
    global _IN_FLIGHT
    if _CODES.get(id(code)) is not code:
        return None
    try:
        frame = sys._getframe(1)
    except Exception:  # noqa: BLE001
        return None
    deferred: List[Any] = []
    with _MON_LOCK:
        if _MON_OPEN == 0:
            # Only fits draining from the last close keep the tool. One
            # stranded in any thread must not keep it, so sweep them all
            # (rare: only while a drained tool is still held).
            _sweep_stale(None, deferred)
            _teardown_if_idle()
            reserved = False
        else:
            _sweep_stale(frame, deferred)
            # Reserved before any user code runs (the snapshot can), so a
            # close in the meantime cannot tear the tool down under this fit.
            _IN_FLIGHT += 1
            reserved = True
    pushed = [False]
    try:
        if reserved:
            _start(code, frame, pushed)
    finally:
        if reserved and not pushed[0]:
            _release_slot()
        _deliver(deferred)
    return None


def _end(code: Any, result: Any, error: Optional[BaseException]) -> None:
    if _CODES.get(id(code)) is not code:
        return
    ident = threading.get_ident()
    if not _STACKS.get(ident):
        return
    try:
        # _end <- _on_return / _on_unwind <- the fit's frame.
        frame = sys._getframe(2)
    except Exception:  # noqa: BLE001
        return
    deferred: List[Any] = []
    entry: Optional[_Entry] = None
    with _MON_LOCK:
        stack = _STACKS.get(ident)
        if stack and stack[-1].frame is not frame and any(e.frame is frame for e in stack):
            # Fits above this one whose end was hidden have ended (this frame
            # is returning): sweep them, then finish this one.
            _sweep_stale(frame, deferred)
            stack = _STACKS.get(ident)
        if stack and stack[-1].frame is frame:
            entry = stack.pop()
            if not stack:
                del _STACKS[ident]
    try:
        if entry is not None:
            try:
                entry.mark.live = False
                if entry.token is not None:
                    try:
                        _BUSY.reset(entry.token)
                    except Exception:  # noqa: BLE001
                        pass
            finally:
                _release_slot()
            if entry.pending is not None:
                _finish(entry.ledger, entry.marker, entry.pending, result, error)
    finally:
        _deliver(deferred)


def _on_return(code: Any, offset: int, value: Any) -> Any:
    _end(code, value, None)
    return None


def _on_unwind(code: Any, offset: int, exception: BaseException) -> Any:
    # Called for every frame an exception leaves, in every thread: return
    # before any other work unless the code is an enrolled fit.
    if _CODES.get(id(code)) is code:
        _end(code, None, exception)
    return None


# ---------------------------------------------------------------------------
# Explicit records for library entry points that are one user fit
# ---------------------------------------------------------------------------


class _user_fit:
    """Mark the next wrapped fit in this context as a user fit from ``source``.

    Arms only when the function that opens it was itself called from user
    code (the frame two above ``__init__``) and no recorded or library-made
    fit is in progress, so library code calling an alias helper records
    nothing. ``buffer=True`` holds the entry until the block ends and appends
    exactly one entry then: ``ok`` when the block returns, ``error`` with the
    block's exception otherwise (an error entry built from ``class_name`` and
    ``params`` when the block raised before any fit). :meth:`link` adds
    objects that :meth:`FitLedger.entry_for` should resolve to that entry.
    ``own_arguments=True`` (with ``buffer=True``) makes the entry hold
    ``arguments``, recorded when the block opens, instead of those of the
    ``fit()`` call: for a helper that fits a modified copy of the caller's data.
    Such a helper stores the object it fits in ``estimator`` right before
    calling ``fit()``, and the block claims no other fit. One that user code
    starts earlier (in a warning handler, say) is recorded as its own.
    """

    def __init__(
        self,
        source: str,
        *,
        buffer: bool = False,
        class_name: Optional[str] = None,
        params: Any = None,
        arguments: Optional[Dict[str, Any]] = None,
        own_arguments: bool = False,
    ) -> None:
        self.source = source
        self.arguments = arguments
        self.own_arguments = own_arguments
        self._own_records: Any = None
        self.buffer = buffer
        self.class_name = class_name
        self.params = params
        self.estimator: Any = None
        self.consumed = False
        self.held: Optional[Tuple[Dict[str, Any], List[Any]]] = None
        self.armed = False
        self._ledger: Optional[FitLedger] = None
        self._links: List[Any] = []
        self._token: Optional[Token] = None
        try:
            ledger = _ACTIVE.get()
            if ledger is not None and not ledger._closed and _live_mark(True) is None:
                caller = sys._getframe(2).f_globals.get("__name__", "")
                if not _is_library(caller):
                    self.armed = True
                    self._ledger = ledger
        except Exception:  # noqa: BLE001
            self.armed = False

    def __enter__(self) -> "_user_fit":
        if self.armed:
            if self.own_arguments and self._ledger is not None:
                self._own_records = self._argument_records(self._ledger)
            self._token = _MARKER.set(self)
        return self

    def claims(self, receiver: Any) -> bool:
        """Whether a fit on ``receiver`` is the one this block records."""
        if self.consumed:
            return False
        if not self.own_arguments:
            return True
        return self.estimator is not None and self.estimator is receiver

    def link(self, obj: Any) -> None:
        if self.armed:
            self._links.append(obj)

    def _argument_records(self, ledger: "FitLedger") -> Any:
        """The helper's own arguments, for an entry made before any fit ran."""
        if self.arguments is None:
            return None
        records: Dict[str, Any] = {}
        for name, value in self.arguments.items():
            try:
                records[str(name)] = _argument_record(value, ledger)
            except Exception:  # noqa: BLE001
                # Reported as a recorder error (see _unrecorded).
                records[str(name)] = _Gap(type(value).__name__)
        return records

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if not self.armed or self._ledger is None:
            return None
        if self._token is not None:
            _MARKER.reset(self._token)
        if not self.buffer:
            return None
        ledger = self._ledger
        try:
            entry: Optional[Dict[str, Any]] = None
            links: List[Any] = []
            if self.held is not None:
                entry, links = self.held
                if exc is not None and entry.get("status") == "ok":
                    entry["status"] = "error"
                    entry["kind"] = "other"
                    entry["error"] = _error_text(exc)
            elif isinstance(exc, Exception):
                entry = {
                    "recorded_at": datetime.now(timezone.utc).isoformat(),
                    "class_name": self.class_name or "unknown",
                    "source": self.source,
                    "status": "error",
                    "kind": "other",
                    "params": _value_record(self.params),
                    "arguments": (
                        self._own_records if self.own_arguments else self._argument_records(ledger)
                    ),
                    "error": _error_text(exc),
                }
                gaps = _unrecorded(entry["params"], "params", [])
                gaps += _unrecorded(entry["arguments"], "arguments", [])
                if gaps:
                    entry["recorder_error"] = "; ".join(gaps)
            if entry is not None:
                ledger._append(entry, links + (self._links if exc is None else []))
        except Exception:  # noqa: BLE001
            ledger._note_recorder_error()
        return None


# ---------------------------------------------------------------------------
# The ledger
# ---------------------------------------------------------------------------


def _unique_keys(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise ValueError(
                f"Not a valid FitLedger export: key {key!r} appears twice in one object."
            )
        out[key] = value
    return out


def _entry_digest(entry: Dict[str, Any]) -> str:
    body = {key: value for key, value in entry.items() if key != "digest"}
    return _sha256(_canonical(body))


def _head_digest(header: Dict[str, Any], last_digest: str) -> str:
    body = {key: value for key, value in header.items() if key != "head_digest"}
    return _sha256(_canonical(body) + "\n" + last_digest)


class FitLedger:
    """
    Opt-in, in-memory record of the ``fit()`` calls made inside a block.

    Use it as a context manager. Each estimator or diagnostic ``fit()``
    that your code calls inside the block adds one entry: the class, its
    parameters, a fingerprint of the data, the other arguments, the
    headline estimate (``att``, ``se``, ``t_stat``, ``p_value``,
    ``conf_int``; for event-study style results only the number of
    coefficients; for diagnostics their scalar fields), and whether the
    call succeeded. Entries are
    hash-chained.

    Nothing is recorded unless a ledger is entered, nothing is written to
    disk and nothing leaves the process: :meth:`to_json` returns a string.

    Examples
    --------
    >>> with FitLedger() as ledger:                       # doctest: +SKIP
    ...     cs = CallawaySantAnna().fit(df, outcome="y", unit="id",
    ...                                 time="t", first_treat="g")
    ...     twfe = TwoWayFixedEffects().fit(df, outcome="y", unit="id",
    ...                                     time="t", treatment="d")
    >>> ledger.to_dataframe()                             # doctest: +SKIP
    >>> text = ledger.to_json()                           # doctest: +SKIP
    >>> FitLedger.from_json(text).verify() is None        # doctest: +SKIP
    True

    Notes
    -----
    What is recorded:

    - ``fit()`` on any diff-diff estimator or diagnostic class called from
      your code, including ``HonestDiD.fit``, ``PreTrendsPower.fit`` and
      ``BaconDecomposition.fit``; ``compute_honest_did``,
      ``compute_pretrends_power`` and ``compute_mdv`` (one entry each);
      ``event_study`` (one entry for the estimator it fits, linked from the
      returned table, with the arguments you passed to ``event_study``); and
      ``DesignLock.fit`` (one entry for the locked estimator, linked from
      both the reconciliation and its ``results``).
    - ``LinearRegression.fit()``. Its arrays (``X``, ``y``, weights, cluster
      ids) are recorded as digests, never as values, and its result as the
      number of coefficients. It returns the object it was called on, so
      after a refit :meth:`entry_for` finds the latest entry.
    - Failed calls, with ``status="error"``. The original exception is
      re-raised unchanged.

    What is not recorded:

    - Fits the library makes internally: bootstrap and jackknife refits,
      ``diagnose_design`` and ``simulate_power`` replicates,
      ``HonestDiD.sensitivity_analysis``, ``breakdown_value`` and
      ``power_by_M``,
      ``PreTrendsPower.power_at`` / ``sensitivity_to_honest_did``,
      ``EfficientDiD.hausman_pretest``, the placebo helpers
      (``run_placebo_test``, ``run_all_placebo_tests``,
      ``placebo_timing_test``, ``placebo_group_test``, ``permutation_test``,
      ``leave_one_out_test``), ``TwoWayFixedEffects.decompose``,
      ``sensitivity_plot`` and the diagnostics ``DiagnosticReport`` and
      ``BusinessReport`` run.
    - ``SieveLearner`` fits (a utility, not a diff-diff estimator), and a
      ``fit`` that your own subclass of ``LinearRegression`` defines (a
      ``LinearRegression.fit`` it calls is recorded).
    - A ``fit`` on your own subclass that is not a plain function: a
      classmethod or staticmethod, or one a decorator turns into another
      kind of object (``functools.lru_cache``, ``functools.partialmethod``,
      a callable instance). The ledger does not watch such a ``fit`` itself.
      A diff-diff ``fit`` it calls through the class when it runs
      (``super().fit(...)``) is recorded as usual; one it captured when the
      class was defined (``partialmethod(DifferenceInDifferences.fit, ...)``)
      is recorded where ``fit`` is monitored, not where it is wrapped.
    - Where ``fit`` is wrapped (see below): a bound method captured before
      the block (``f = est.fit``).
    - A fit started from code the ledger runs while recording a fit's
      arguments (``get_params()``, ``repr()``): it is part of that fit.
    - Where ``fit`` is monitored: a fit started from a debugger or trace
      function. A fit whose end is hidden from the ledger (quitting ``pdb``
      at the return of a ``fit`` that raised) leaves no entry, and counts as
      a recorder error if it was being recorded; a fit that encloses it is
      still recorded. Its warning is issued when its ledger closes; one
      found after that shows only in :meth:`summary`.
    - A call that Python rejects before ``fit`` runs (a missing required
      argument).
    - Work done outside diff-diff (other packages, hand-written code).
    - Fits in a thread or context that does not inherit the ledger: the
      ledger is held in a ``ContextVar``. ``contextvars.copy_context()``,
      asyncio tasks and ``asyncio.to_thread`` inherit it; plain
      ``threading.Thread`` workers do not on builds where threads start
      with an empty context. Fits that finish after the block exits are
      not recorded. A context copied while a fit is running (for example
      ``copy_context()`` inside your subclass's ``fit``) inherits the
      "fit in progress" state: a fit started in it while that fit is
      running counts as part of it for as long as it runs, even after that
      fit returns. Fits started in it once both have returned are
      recorded.

    Nothing is written or sent by diff-diff's own code. To record an unusual
    argument the ledger may call its ``repr()``, which runs whatever that
    object's class defines. Python's default warning display reads the
    source line the opening notice is attributed to, to print it with the
    notice: the line that opened the ledger (your ``with`` statement), or
    the frame that called ``__enter__`` when something else did (e.g.
    ``contextlib.ExitStack``). That read is done by the ``warnings`` module;
    nothing is written.

    Integrity: each entry carries the digest of the previous one, and the
    header carries the entry count and a digest over the header and the
    last entry. :meth:`verify` detects an edited, deleted, reordered or
    truncated entry and an edited header. The chain is unkeyed: someone who
    rewrites the whole export can make it verify again. The ledger is a
    record for honest review, not a defence against a determined editor.

    The data fingerprint is invariant to row and column order and
    identifies the same set of rows within a session; it is not a
    cross-version identity. Timestamps are the local clock and show order
    within the ledger, not when anything happened.

    ``arguments`` holds every ``fit()`` parameter with its default filled
    in, except a "not passed" sentinel default; the elements of ``*args``
    as a list; and ``**kwargs`` entries by name, a name that repeats a
    parameter's or starts with ``*`` prefixed with ``**``. For a ``fit`` on
    your own subclass decorated with ``functools.wraps`` (it has
    ``__wrapped__``), only the arguments passed.

    Python 3.12 and later: ``fit`` is watched through ``sys.monitoring``
    (tool id 3, or 4), so warnings raised inside it are attributed as
    without a ledger and no notice is shown. A ``fit`` on your own subclass
    that is decorated (it has ``__wrapped__``, as ``functools.wraps`` sets,
    or the decorator returns a function defined inside it), defined inside a
    function (a factory, a class defined in a test), takes its receiver
    through ``*args``, is a function of another name assigned as ``fit``,
    or is a generator or coroutine is wrapped instead, as is every ``fit``
    that is a plain function when tool ids 3 and 4 are both taken. While
    monitoring is on, every exception that leaves a Python function costs
    about 0.1 microseconds more, in every thread.

    Python 3.9-3.11, and wrapped classes: while a ledger is open anywhere in
    the process (any thread), a wrapped ``fit`` is called through extra
    frames of this module (two while the call is recorded, one otherwise). A
    warning's ``stacklevel`` counts frames up from where it is raised, so a
    count that crosses them lands that many frames short: one that ends on
    them is attributed to this module, not to your code (warning filters
    scoped by module stop matching it and once-per-location deduplication
    merges call sites), and one that passes them names a frame below the one
    it names without a ledger. Most often
    that is ``stacklevel=2`` in a wrapped ``fit`` itself (a library ``fit``
    called through ``super().fit(...)`` included, where library classes are
    wrapped too). A count that stays below every wrapper frame, such as the
    default ``stacklevel=1``, is unaffected. Where
    every plain-function ``fit`` is wrapped, opening the first ledger warns
    once that this is so; a class wrapped on its own gets no notice. A
    generator or coroutine ``fit`` is recorded when it returns its generator
    or coroutine object; its body runs after that wrapper has returned.
    Attribution returns to normal when the last ledger closes, except for a
    ``fit`` method saved inside the block (``f = est.fit``): it keeps the
    wrapper, and calling it after the last ledger closes issues a
    ``UserWarning`` saying so.

    Not supported: estimator subclasses with a custom metaclass, and audit
    hooks that open a ledger, wait on another thread that does, or refuse
    the frame and ``sys.monitoring`` calls the ledger makes (both input
    contract IC-17); greenlet-style switching of a thread's frames while a
    fit runs; and a ``__signature__`` that does not match the function's
    real parameters.
    """

    def __init__(self) -> None:
        self._entries: List[Dict[str, Any]] = []
        self._links: List[List["weakref.ref[Any]"]] = []
        self._lock = threading.Lock()
        self._entered = False
        self._closed = False
        self._read_only = False
        self._opened = False
        self._counted = False
        self._recorder_errors = 0
        self._warned = False
        self._stored_header: Optional[Dict[str, Any]] = None
        from diff_diff import __version__

        self._static_header: Dict[str, Any] = {
            "schema_version": _SCHEMA_VERSION,
            "diff_diff_version": __version__,
            "pandas_version": pd.__version__,
            "fingerprint_algorithm": _FINGERPRINT_ALGORITHM,
        }

    # -- context ----------------------------------------------------------

    def __enter__(self) -> "FitLedger":
        if self._read_only:
            raise RuntimeError("A ledger loaded with from_json is read-only and cannot record.")
        inherited = _ACTIVE.get()
        if inherited is not None and not inherited._closed:
            raise RuntimeError("A FitLedger is already open in this context; ledgers do not nest.")
        with self._lock:
            if self._entered:
                raise RuntimeError(
                    "This FitLedger has already been entered; open a new FitLedger instead."
                )
            self._entered = True
        try:
            self._counted = _install()
        except BaseException:
            with self._lock:
                self._entered = False
            raise
        _ACTIVE.set(self)
        self._opened = True
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        # Clear this context's slot if it holds this ledger, never another open
        # one. Also on a repeated close: a ledger closed from another context
        # stays in the slot of the one it was opened in. There is no token to
        # reset, since a token would keep the previous ledger alive.
        if _ACTIVE.get() is self:
            _ACTIVE.set(None)
        with self._lock:
            if self._closed or not self._opened:
                # Already closed, or never open: counting this close would
                # stop the recording of another ledger that is still open.
                return None
            self._closed = True
        _remove(self._counted)
        # Fits whose end was hidden were counted by a sweep without a warning
        # (see _deliver): warn for them here, once teardown is done, naming
        # the line that closed the ledger. One swept after this point shows
        # only in summary().
        with self._lock:
            counted = self._recorder_errors > 0
        if counted:
            self._warn_once(stacklevel=3)
        return None

    # -- recording ----------------------------------------------------------

    def _append(self, entry: Dict[str, Any], links: List[Any]) -> None:
        with self._lock:
            if self._closed or self._read_only:
                return
            entry["seq"] = len(self._entries)
            entry["prev_digest"] = self._entries[-1]["digest"] if self._entries else ""
            entry["digest"] = _entry_digest(entry)
            self._entries.append(entry)
            refs: List["weakref.ref[Any]"] = []
            for obj in links:
                try:
                    refs.append(weakref.ref(obj))
                except TypeError:
                    pass
            self._links.append(refs)
            if "recorder_error" in entry:
                self._recorder_errors += 1
        if "recorder_error" in entry:
            self._warn_once()

    def _note_recorder_error(self) -> None:
        """Count and warn: for a failure in the call being recorded."""
        self._count_recorder_error()
        self._warn_once()

    def _count_recorder_error(self) -> None:
        with self._lock:
            self._recorder_errors += 1

    def _warn_once(self, stacklevel: int = 2) -> None:
        if self._warned:
            return
        self._warned = True
        try:
            warnings.warn(
                "FitLedger could not record part of a fit (see the entry's "
                "'recorder_error', or summary() for a fit that left no entry). "
                "The fit itself was not affected.",
                UserWarning,
                stacklevel=stacklevel,
            )
        except Exception:  # noqa: BLE001 - never replace the fit's own outcome
            pass

    def _seq_for(self, obj: Any) -> Optional[int]:
        with self._lock:
            # Latest first: LinearRegression.fit returns the object it was
            # called on, so a refit links the same object to a new entry.
            for seq in range(len(self._links) - 1, -1, -1):
                if any(ref() is obj for ref in self._links[seq]):
                    return seq
        return None

    # -- reading ------------------------------------------------------------

    def __len__(self) -> int:
        return len(self._entries)

    @property
    def entries(self) -> Tuple[Dict[str, Any], ...]:
        """Copies of the entries, in JSON form (non-finite floats tagged)."""
        with self._lock:
            return tuple(copy.deepcopy(entry) for entry in self._entries)

    def entry_for(self, obj: Any) -> Optional[Dict[str, Any]]:
        """The latest entry whose fit returned ``obj`` (a copy), or None."""
        seq = self._seq_for(obj)
        if seq is None:
            return None
        with self._lock:
            return copy.deepcopy(self._entries[seq])

    def _header(self) -> Dict[str, Any]:
        if self._stored_header is not None:
            return dict(self._stored_header)
        header = dict(self._static_header)
        header["n_entries"] = len(self._entries)
        # Includes fits that failed to record and left no entry.
        header["recorder_errors"] = self._recorder_errors
        last = self._entries[-1]["digest"] if self._entries else ""
        header["head_digest"] = _head_digest(header, last)
        return header

    def to_dict(self) -> Dict[str, Any]:
        """Header and entries as plain JSON data."""
        with self._lock:
            return {
                "header": self._header(),
                "entries": [copy.deepcopy(entry) for entry in self._entries],
            }

    def to_json(self) -> str:
        """The ledger as a JSON string. Nothing is written anywhere."""
        return json.dumps(self.to_dict(), sort_keys=True, allow_nan=False)

    @classmethod
    def from_json(cls, text: str) -> "FitLedger":
        """Load an exported ledger (read-only). Check it with :meth:`verify`."""
        # Reject repeated keys: json.loads would keep the last value silently,
        # so an edited export could verify while showing another reader a
        # different value.
        payload = json.loads(text, object_pairs_hook=_unique_keys)
        if not isinstance(payload, dict) or "header" not in payload or "entries" not in payload:
            raise ValueError("Not a FitLedger export: expected 'header' and 'entries'.")
        header = payload["header"]
        if not isinstance(header, dict) or not isinstance(payload["entries"], list):
            raise ValueError(
                "Not a FitLedger export: 'header' must be an object and 'entries' an array."
            )
        version = str(header.get("schema_version", ""))
        if version.split(".")[0] != _SCHEMA_VERSION.split(".")[0]:
            raise ValueError(
                f"This ledger has schema version {version!r}; this diff-diff reads "
                f"{_SCHEMA_VERSION!r}."
            )
        ledger = cls()
        ledger._entries = list(payload["entries"])
        ledger._links = [[] for _ in ledger._entries]
        ledger._stored_header = dict(header)
        recorder_errors = header.get("recorder_errors", 0)
        if isinstance(recorder_errors, int) and not isinstance(recorder_errors, bool):
            ledger._recorder_errors = max(recorder_errors, 0)
        ledger._read_only = True
        ledger._closed = True
        return ledger

    def verify(self) -> Optional[str]:
        """
        Check the hash chain and header.

        Returns
        -------
        str or None
            None when every entry, the entry count and the header match;
            otherwise a short reason naming the first problem.
        """
        with self._lock:
            entries = list(self._entries)
            header = self._header()
        previous = ""
        for index, entry in enumerate(entries):
            if not isinstance(entry, dict):
                return f"entry {index} is not an object"
            if entry.get("seq") != index:
                return f"entry {index} has seq {entry.get('seq')!r} (reordered or deleted)"
            if entry.get("prev_digest") != previous:
                return f"entry {index}: chain broken (an earlier entry was changed or removed)"
            try:
                digest = _entry_digest(entry)
            except (TypeError, ValueError):
                return f"entry {index} holds a value that is not JSON data"
            if digest != entry.get("digest"):
                return f"entry {index}: contents changed"
            previous = digest
        if header.get("n_entries") != len(entries):
            return (
                f"count mismatch: header says {header.get('n_entries')!r} entries, "
                f"found {len(entries)} (truncated?)"
            )
        try:
            head = _head_digest(header, previous)
        except (TypeError, ValueError):
            return "header holds a value that is not JSON data"
        if header.get("head_digest") != head:
            return "header changed, or entries truncated"
        return None

    def to_dataframe(self) -> pd.DataFrame:
        """One row per entry, with the headline result decoded to floats.

        ``data_fingerprint`` and ``n_rows`` describe one DataFrame argument:
        a DataFrame passed as ``data`` (the parameter, or a ``data=`` keyword
        that reached ``**kwargs``), otherwise the first by name. The frames
        a ``*data`` parameter collects come after a ``data=`` keyword. For
        ``LinearRegression`` they describe ``X`` and ``y`` together, with
        rows in order.

        ``result_fields`` holds a diagnostic's recorded scalar fields as a
        dict (None for estimators).
        """
        rows = []
        for entry in self.entries:
            decoded = _from_json(entry)
            result = decoded.get("result") or {}
            ci = result.get("conf_int")
            ci = ci if isinstance(ci, list) and len(ci) == 2 else [None, None]
            fingerprint = None
            n_rows = None
            frames = _entry_data(entry)
            if frames:
                fingerprint = frames[0].get("fingerprint")
                n_rows = frames[0].get("n_rows")
            rows.append(
                {
                    "seq": decoded.get("seq"),
                    "recorded_at": decoded.get("recorded_at"),
                    "class_name": decoded.get("class_name"),
                    "source": decoded.get("source"),
                    "status": decoded.get("status"),
                    "kind": decoded.get("kind"),
                    "att": result.get("att") if not result.get("vector") else None,
                    "se": result.get("se"),
                    "t_stat": result.get("t_stat"),
                    "p_value": result.get("p_value"),
                    "conf_int_lower": ci[0],
                    "conf_int_upper": ci[1],
                    "n_coefficients": result.get("n") if result.get("vector") else None,
                    "result_fields": result.get("fields"),
                    "data_fingerprint": fingerprint,
                    "n_rows": n_rows,
                    "error": decoded.get("error"),
                    "recorder_error": decoded.get("recorder_error"),
                }
            )
        columns = [
            "seq", "recorded_at", "class_name", "source", "status", "kind", "att", "se",
            "t_stat", "p_value", "conf_int_lower", "conf_int_upper", "n_coefficients",
            "result_fields",
            "data_fingerprint", "n_rows", "error", "recorder_error",
        ]  # fmt: skip
        return pd.DataFrame(rows, columns=columns)

    def summary(self) -> str:
        """A short text summary of the ledger."""
        entries = self.entries
        n_estimator = sum(1 for e in entries if e.get("kind") == "estimator")
        n_diagnostic = sum(1 for e in entries if e.get("kind") == "diagnostic")
        n_error = sum(1 for e in entries if e.get("status") == "error")
        with self._lock:
            counted = self._recorder_errors
        # The counter also covers failures that left no entry at all.
        n_recorder = max(counted, sum(1 for e in entries if "recorder_error" in e))
        n_data = len({str(meta.get("fingerprint")) for e in entries for meta in _entry_data(e)})
        status = self.verify()
        lines = [
            "FitLedger",
            f"  fits recorded:     {len(entries)}",
            f"    estimators:      {n_estimator}",
            f"    diagnostics:     {n_diagnostic}",
            f"    failed:          {n_error}",
            f"  distinct datasets: {n_data}",
            f"  recorder errors:   {n_recorder}",
            f"  chain:             {'intact' if status is None else status}",
        ]
        if not self._closed and self._entered:
            lines.append("  (still open)")
        return "\n".join(lines)

    def __repr__(self) -> str:
        state = "read-only" if self._read_only else ("closed" if self._closed else "open")
        return f"FitLedger({len(self._entries)} entries, {state})"
