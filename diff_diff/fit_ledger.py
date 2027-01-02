"""Opt-in record of ``fit()`` calls, in a block or in a whole project.

:class:`FitLedger` keeps one entry per estimator or diagnostic ``fit()`` that
user code calls while it is open: the class, its parameters, a
fingerprint of the data, the other arguments, and the headline result. The
entries are hash-chained, so editing, deleting, reordering or truncating them
after export is detected by :meth:`FitLedger.verify`.

Nothing is recorded unless a ledger is entered or the user turned recording on
for the project, and nothing is sent anywhere. A ``with`` ledger stays in
memory: :meth:`FitLedger.to_json` returns a string and the caller decides where
it goes. A project ledger is one recorder per process that appends to a file in
the project (``_ledger_files.py`` has the lookup, the writer and the reader).
It takes its own count of the instrumentation below and keeps it until the
process ends. A fit that reaches both ledgers is read once (``_targets``).

Mechanism. While at least one ledger is open anywhere in the process, every
:class:`~diff_diff._base.BaseEstimator` subclass's ``fit`` that is a plain
function is watched. On Python 3.12 and later its code object is enrolled with
``sys.monitoring`` (PEP 669), which adds no frame and changes no class; a user
``fit`` that a code object cannot identify on its own (decorated, or defined
inside a function) is wrapped instead, and every one is wrapped when no tool id
is free. On Python 3.11 each one is replaced by a thin wrapper. The last ledger to
close restores the originals and releases the tool, so the default path (no
ledger) is untouched. A call is recorded only when the ledger is active in the
current context (a ``ContextVar``) and the caller is user code: fits that the library makes internally (bootstrap and
jackknife refits, ``diagnose_design`` placebo draws, ``simulate_power``
replicates, the fits inside sensitivity grids and placebo helpers, report
diagnostics) are not specifications and are not recorded. A few library
functions that are plain aliases for one user fit (``compute_honest_did``,
``compute_pretrends_power``, ``compute_mdv``), ``event_study`` and
``DesignLock.fit`` record explicitly through :class:`_user_fit`. A robustness
helper called from user code (``HonestDiD.sensitivity_analysis``,
``run_placebo_test``, ...) records the call itself, as one entry, through
:class:`_user_helper`. The shared ``aggregate`` method is watched
the same way (enrolled for PY_RETURN only, or wrapped), so a result computed by
``aggregate()`` and passed to a later fit names the entry it came from
(``_derive``, ``_resolve_results``).

:class:`~diff_diff.linalg.LinearRegression` is not a ``BaseEstimator`` but its
``fit`` is watched too (see ``_watched_classes``). It takes the rows themselves
as arrays, so its parameters and arguments go through ``_row_data_record``,
which never stores a value of an array or list.
"""

from __future__ import annotations

import copy
import dataclasses
import fnmatch
import functools
import hashlib
import inspect
import itertools
import json
import math
import os
import sys
import threading
import warnings
import weakref
from contextvars import ContextVar, Token
from datetime import date, datetime, timedelta, timezone
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Dict,
    List,
    Mapping,
    Optional,
    Tuple,
    TypeVar,
    Union,
)

import numpy as np
import pandas as pd
from pandas.util import hash_array, hash_pandas_object

from diff_diff import _base, _ledger_files, _ledger_report
from diff_diff._base import BaseEstimator
from diff_diff._deprecation import NOT_SUPPLIED
from diff_diff._ledger_files import canonical as _canonical
from diff_diff._ledger_files import entry_digest as _entry_digest
from diff_diff._ledger_files import sha256 as _sha256
from diff_diff.linalg import LinearRegression
from diff_diff.results_base import BaseResults, Diagnostic, EventStudyResults
from diff_diff.survey import ResolvedSurveyDesign, SurveyDesign

if TYPE_CHECKING:
    from diff_diff.design import DesignLock

__all__ = ["FitLedger"]

_SCHEMA_VERSION = "1.4"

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
    ``owner`` is the thread that made the mark, for ``_after_fork``.
    """

    __slots__ = ("live", "parent", "thread", "owner", "__weakref__")

    def __init__(self, parent: Optional["_BusyMark"] = None, thread: Optional[int] = None) -> None:
        self.live = True
        self.parent = parent
        self.thread = thread
        self.owner = threading.get_ident()
        _MARKS.add(self)


# Every mark still referenced, so a forked child can clear those of threads
# that do not exist in it.
_MARKS: "weakref.WeakSet[_BusyMark]" = weakref.WeakSet()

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

    An array becomes a digest with its shape and dtype, never its values.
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
        if value.dtype.hasobject:
            _to_json(value.tolist())  # raises for an object that has no JSON form
        return _array_record(value)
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
        # Category names can be unit names: only their digest is kept.
        names = [_label_key(category) for category in series.dtype.categories]
        meta["categories"] = {"n": len(names), "sha256": _sha256(_canonical(names))}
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
    if value.dtype.hasobject:
        digest = hashlib.sha256(_object_cell_hashes(value.ravel().tolist()).tobytes()).hexdigest()
    else:
        digest = hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()
    return {"array": {"shape": list(value.shape), "dtype": str(value.dtype), "sha256": digest}}


_MAX_DEPTH = 4
# A container with more values than this is recorded as a fingerprint.
_MAX_VALUES = 200


def _is_long(value: Any) -> bool:
    """Whether a list, tuple, set or dict holds more than ``_MAX_VALUES``
    values, those of nested containers included."""
    n_values = n_containers = 0
    stack = [value]
    while stack:
        item = stack.pop()
        if isinstance(item, (list, tuple, set, frozenset, dict)):
            n_containers += 1
            stack.extend(item.values() if isinstance(item, dict) else item)
        else:
            n_values += 1
        if n_values > _MAX_VALUES or n_containers > _MAX_VALUES:
            return True
    return False


def _long_record(value: Any, depth: int) -> Any:
    """Type, length and digest of a container too long to be a setting."""
    items: Any = value
    if isinstance(value, dict):
        items = [[key, item] for key, item in value.items()]
    records = [_item_record(item, depth + 1) for item in items]
    if _unrecorded(records, "", []):
        return _Gap(type(value).__name__)
    if isinstance(value, (set, frozenset, dict)):
        records.sort(key=_canonical)  # their order is not part of the setting
    return {
        "long": {
            "type": type(value).__name__,
            "length": len(value),
            "sha256": _sha256(_canonical(records)),
        }
    }


def _item_record(value: Any, depth: int) -> Any:
    try:
        return _to_json(value)
    except (_Unrecordable, RecursionError, TypeError, ValueError):
        return _value_record(value, depth)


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
    A container with more than ``_MAX_VALUES`` values, and any array, is
    recorded as a fingerprint.
    """
    if isinstance(value, (list, tuple, set, frozenset, dict)) and _is_long(value):
        return _long_record(value, depth) if depth < _MAX_DEPTH else _Gap(type(value).__name__)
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


class _Reference:
    """An earlier results object passed to a fit, as each target names it."""

    __slots__ = ("in_ledger", "in_project")

    def __init__(self, in_ledger: Any, in_project: Any) -> None:
        self.in_ledger = in_ledger
        self.in_project = in_project


def _results_record(value: Any) -> Dict[str, Any]:
    record: Dict[str, Any] = {"results": type(value).__name__}
    try:
        record["content_digest"] = _sha256(_canonical(_content_record(value, 0, set())))
    except Exception:  # noqa: BLE001 - provenance is best effort
        pass
    return record


# ---------------------------------------------------------------------------
# Results derived by aggregate()
# ---------------------------------------------------------------------------
#
# The shared ``aggregate`` (see _aggregate_classes) returns a new object and
# leaves the fit's result as it was. When it returns while a fit here would be
# recorded, it notes where its result came from, so a fit that is passed that
# result names the entry of the fit it was computed from. The lookup happens
# when that fit is recorded, for each target on its own.
#
# ``WooldridgeDiDResults.aggregate`` instead changes the result itself and
# returns it. Such a result is named by an entry only while its content is
# what it was when that entry was recorded (_LINKED_DIGESTS); after any
# change it is recorded by digest only.

# id(object) -> (its weakref, the step, the links of the object ``aggregate``
# was called on). The links are (weakref to a target, that target's reference
# to that object), read as ``aggregate`` returned: they alone name the source,
# so the object may be collected before the result is passed on, and a fit
# recorded later never becomes the source. Holds no object alive. Written
# under _DERIVED_LOCK; read and forgotten without it.
_Links = Tuple[Tuple[Any, Dict[str, Any]], ...]
_DERIVED: Dict[int, Tuple[Any, Dict[str, Any], _Links]] = {}
# id(result) -> (its weakref, {id(target): (weakref to the target, the
# target's reference to the result, the result's content digest when that
# entry was recorded)}), for results whose class changes them in place. The
# same rules; the inner dicts are written under _DERIVED_LOCK.
_LINKED_DIGESTS: Dict[int, Tuple[Any, Dict[int, Tuple[Any, Dict[str, Any], Optional[str]]]]] = {}
_DERIVED_LOCK = threading.Lock()
# The arguments of the watched aggregate method that a step records.
_AGGREGATE_ARGUMENTS = ("type", "weights", "balance_e")


def _held(table: Dict[int, Any], obj: Any) -> Any:
    """``obj``'s row of ``table`` (rows start with a weakref), or None."""
    current = table.get(id(obj))
    if current is None or current[0]() is not obj:
        return None
    return current


def _derivation(obj: Any) -> Optional[Tuple[Dict[str, Any], _Links]]:
    """(step, the source's links) of a derived object."""
    current = _held(_DERIVED, obj)
    return None if current is None else (current[1], current[2])


def _changes_in_place(obj: Any) -> bool:
    from diff_diff.wooldridge_results import WooldridgeDiDResults

    return isinstance(obj, WooldridgeDiDResults)


def _keep(table: Dict[int, Any], obj: Any, *row: Any) -> None:
    """Store ``(weakref to obj, *row)`` under ``id(obj)``, forgotten with
    ``obj``. Raises TypeError for an object that has no weak references."""
    key = id(obj)

    def forget(reference: Any) -> None:
        current = table.get(key)
        if current is not None and current[0] is reference:
            table.pop(key, None)

    entry = (weakref.ref(obj, forget),) + row
    with _DERIVED_LOCK:
        table[key] = entry


def _source_links(receiver: Any) -> _Links:
    """The references to ``receiver`` of the ledger open in this context and
    of the project recorder while its recording is on, each with a weakref to
    its target."""
    links: List[Tuple[Any, Dict[str, Any]]] = []
    ledger = _open_ledger()
    if ledger is not None:
        seq = ledger._seq_for(receiver)
        if seq is not None:
            links.append((weakref.ref(ledger), {_ledger_files.REFERENCE: seq}))
    recorder = _current_recorder()
    if recorder is not None and recorder.recording():  # nothing kept while it is off
        link = recorder.links.get(receiver)
        if link is not None:
            links.append((weakref.ref(recorder), dict(link)))
    return tuple(links)


def _in_place_digests(results: List[Any]) -> List[Tuple[Any, Optional[str]]]:
    """(result, its content digest or None) for each result whose class
    changes it in place. Never raises."""
    found: List[Tuple[Any, Optional[str]]] = []
    for result in results:
        try:
            if not _changes_in_place(result):
                continue
            digest = _results_record(result).get("content_digest")
            found.append((result, digest if isinstance(digest, str) else None))
        except Exception:  # noqa: BLE001
            found.append((result, None))
    return found


def _note_linked(
    target: Any,
    digests: List[Tuple[Any, Optional[str]]],
    link: Dict[str, Any],
    find: Callable[[Any], Optional[Dict[str, Any]]],
) -> None:
    """Keep, for each result in ``digests`` that ``target`` (a ledger or a
    recorder) just linked as ``link``, the digest with that reference, so it
    is compared only for that entry. Kept only while ``find`` still gives
    ``link``: a link another fit published since is not given this digest.
    A result that cannot be weakly referenced is skipped."""
    target_key = id(target)
    for result, digest in digests:
        key = id(result)

        def forget(reference: Any, key: int = key) -> None:
            current = _LINKED_DIGESTS.get(key)
            if current is not None and current[0] is reference:
                _LINKED_DIGESTS.pop(key, None)

        try:
            with _DERIVED_LOCK:
                if find(result) != link:
                    continue
                current = _held(_LINKED_DIGESTS, result)
                if current is None:
                    current = (weakref.ref(result, forget), {})
                    _LINKED_DIGESTS[key] = current
                marks = current[1]

                def drop(reference: Any, marks: Dict[int, Any] = marks) -> None:
                    mark = marks.get(target_key)
                    if mark is not None and mark[0] is reference:
                        marks.pop(target_key, None)

                marks[target_key] = (weakref.ref(target, drop), dict(link), digest)
        except TypeError:
            continue


def _derive(receiver: Any, result: Any, arguments: Dict[str, Any]) -> None:
    """Note that ``result`` is ``receiver.aggregate(**arguments)``, when a
    fit that starts now would be recorded. A failure counts a recorder error
    in the open ledger and the project. Never raises."""
    try:
        if result is receiver or not _recording_now():
            return
        step = {
            "method": "aggregate",
            "arguments": {
                name: _value_record(arguments[name])
                for name in _AGGREGATE_ARGUMENTS
                if name in arguments
            },
        }
        links = _source_links(receiver)
        if not links:
            return  # its source is recorded nowhere that records now
        try:
            _keep(_DERIVED, result, step, links)
        except TypeError:
            return  # cannot be followed without keeping it alive
    except Exception:  # noqa: BLE001
        for count in (_count_ledger_error, _count_project_error):
            try:
                count()
            except Exception:  # noqa: BLE001
                pass


def _count_ledger_error() -> None:
    ledger = _open_ledger()
    if ledger is not None:
        ledger._count_recorder_error()


def _count_project_error() -> None:
    recorder = _current_recorder()
    if recorder is not None:
        recorder.count_error()


def _resolve_results(
    value: Any,
    find: Callable[[Any], Optional[Dict[str, Any]]],
    target: Any,
    digest: Callable[[], Optional[str]],
) -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
    """(link, derived_from) of a results argument for one target.

    ``find`` gives the reference of ``target`` (a ledger or a recorder) to an
    object it recorded, or None. The link is that reference to ``value``
    itself: for a result its class changes in place, only while its content
    (``digest`` gives it now) is what it was when that entry was recorded.
    ``derived_from`` names the entry ``value`` was computed from and the
    ``aggregate`` step ``via`` which; each call returns new dicts.
    """
    own = find(value)
    if own is not None:
        if not _changes_in_place(value):
            return own, None
        linked = _held(_LINKED_DIGESTS, value)
        mark = None if linked is None else linked[1].get(id(target))
        if (
            mark is None
            or mark[0]() is not target
            or mark[1] != own
            or mark[2] is None
            or digest() != mark[2]
        ):
            return None, None
        return own, None
    derivation = _derivation(value)
    if derivation is None:
        return None, None
    # Only the entry the source was linked to when ``aggregate`` ran: a fit
    # recorded later, even one that returns the source, is not where the
    # result came from.
    link = next((dict(saved) for held, saved in derivation[1] if held() is target), None)
    if link is None:
        return None, None
    return None, dict(link, via=[copy.deepcopy(derivation[0])])


def _argument_record(value: Any, targets: "Optional[_Targets]" = None) -> Any:
    if isinstance(value, pd.DataFrame):
        return _frame_record(value)
    if isinstance(value, pd.Series):
        return _series_record(value)
    if _is_results(value):
        if targets is None:
            record = _results_record(value)
            return _Reference(record, record)
        ledger, recorder = targets.ledger, targets.recorder
        held: List[Dict[str, Any]] = []

        def whole() -> Dict[str, Any]:
            # The digest reads the whole object: once, and only when needed.
            if not held:
                held.append(_results_record(value))
            return held[0]

        def digest() -> Optional[str]:
            found = whole().get("content_digest")
            return found if isinstance(found, str) else None

        in_ledger: Any = None
        in_project: Any = None
        ledger_from = project_from = None
        if ledger is not None:

            def in_this_ledger(obj: Any) -> Optional[Dict[str, Any]]:
                seq = ledger._seq_for(obj)
                return None if seq is None else {_ledger_files.REFERENCE: seq}

            in_ledger, ledger_from = _resolve_results(value, in_this_ledger, ledger, digest)
        if recorder is not None:
            in_project, project_from = _resolve_results(value, recorder.links.get, recorder, digest)
        if (ledger is not None and in_ledger is None) or (
            recorder is not None and in_project is None
        ):
            record = whole()
            if in_ledger is None:
                in_ledger = (
                    record if ledger_from is None else dict(record, derived_from=ledger_from)
                )
            if in_project is None:
                in_project = (
                    record if project_from is None else dict(record, derived_from=project_from)
                )
        return _Reference(in_ledger, in_project)
    if isinstance(value, np.ndarray):
        return _array_record(value)
    return _value_record(value)


def _named_record(name: str, value: Any, targets: "Optional[_Targets]") -> Any:
    """Record of a ``fit`` argument. ``data`` that is not a table (rows in a
    list, an object that holds them) would otherwise be stored value by value,
    so only its type is kept."""
    if name.lstrip("*") == "data" and not (
        value is None
        or isinstance(value, (str, bool, np.bool_, pd.DataFrame, pd.Series, np.ndarray))
        or _scalar(value)
        or _is_results(value)
    ):
        return _Gap(type(value).__name__)
    return _argument_record(value, targets)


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
        if field.name == "fake_group":
            # Unit labels of a placebo test: the argument that chose them is
            # recorded, as a digest when it is long.
            continue
        value = getattr(result, field.name, None)
        if field.name == "cohorts_compared" and value is not None:
            # The cohorts a Hausman pretest covers: all of them, however many,
            # since its p-value cannot be read without them.
            fields[field.name] = _to_json(list(value))
        elif field.name == "target_label" and str(value).startswith("Custom l_vec"):
            fields[field.name] = "Custom l_vec"  # HonestDiD spells out the weights
        elif value is None or isinstance(value, (str, bool, np.bool_)) or _scalar(value):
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


def _key_json(key: Any) -> Any:
    try:
        return _to_json(key)
    except (_Unrecordable, RecursionError, TypeError, ValueError):
        return str(key)


def _number_column(values: Any, n: int) -> Optional[List[Any]]:
    """``values`` as JSON numbers (NaN and inf tagged), or None when they are
    not ``n`` numbers."""
    try:
        column = np.asarray(values, dtype=float)
    except (TypeError, ValueError):
        return None
    if column.ndim != 1 or len(column) != n:
        return None
    return [_to_json(value) for value in column.tolist()]


def _coefficients(keys: Any, columns: Dict[str, Any]) -> Dict[str, Any]:
    """The columnar ``coefficients`` record: ``key`` and each number column
    that holds one number per key."""
    try:
        if isinstance(keys, np.ndarray) and keys.dtype.kind in "mM":
            labels = pd.Index(keys).tolist()  # a datetime64 stays a date, not an integer
        else:
            # Element by element: pandas < 2 gives the repeated hour of a
            # daylight-saving fall-back the earlier hour's instant when it
            # iterates an aware datetime index.
            labels = list(keys)
    except Exception:  # noqa: BLE001
        labels = list(keys)
    record: Dict[str, Any] = {"key": [_key_json(label) for label in labels]}
    for name, values in columns.items():
        if values is None:
            continue
        column = _number_column(values, len(labels))
        if column is not None:
            record[name] = column
    return record


def _coefficient_record(result: Any) -> Optional[Dict[str, Any]]:
    """Per-coefficient estimates of a vector result, or None for any other.

    An event study keeps every row. ``LinearRegression`` keeps the estimate,
    standard error, p-value and confidence interval of its first
    ``_MAX_VALUES`` coefficients, keyed by position, resolving degrees of
    freedom through the same rules as :meth:`LinearRegression.get_inference`
    without issuing warnings.
    """
    if isinstance(result, LinearRegression):
        coefficients = result.coefficients_
        if coefficients is None:
            return None
        n = min(len(coefficients), _MAX_VALUES)
        se: Optional[List[float]] = None
        p_value: Optional[List[float]] = None
        conf_int_lower: Optional[List[float]] = None
        conf_int_upper: Optional[List[float]] = None
        if result.vcov_ is not None:
            # NaN for a dropped column, and for one that is only rounding residue.
            se = [result.get_se(index) for index in range(n)]
            inferences = (
                result._screened_inference(
                    list(range(n)), alpha=None, df=None, stacklevel=2, warn=False
                )
                if n > 0
                else []
            )
            p_value = [inf.p_value for inf in inferences]
            conf_int_lower = [inf.conf_int[0] for inf in inferences]
            conf_int_upper = [inf.conf_int[1] for inf in inferences]
        return _coefficients(
            range(n),
            {
                "estimate": coefficients[:n],
                "se": se,
                "p_value": p_value,
                "conf_int_lower": conf_int_lower,
                "conf_int_upper": conf_int_upper,
            },
        )
    if isinstance(result, EventStudyResults):
        return _coefficients(
            result.event_time,
            {
                "estimate": result.att,
                "se": result.se,
                "p_value": result.p_value,
                "conf_int_lower": result.conf_int_lower,
                "conf_int_upper": result.conf_int_upper,
            },
        )
    att = getattr(result, "att", None)
    if att is None:
        return None
    event_times = getattr(result, "event_times", None)
    if event_times is not None and hasattr(result, "conf_int_low"):
        # HeterogeneousAdoptionDiDEventStudyResults
        return _coefficients(
            event_times,
            {
                "estimate": att,
                "se": getattr(result, "se", None),
                "p_value": getattr(result, "p_value", None),
                "conf_int_lower": getattr(result, "conf_int_low", None),
                "conf_int_upper": getattr(result, "conf_int_high", None),
            },
        )
    if _scalar(att):
        table = getattr(result, "event_study", None)
        if math.isfinite(float(att)) or not isinstance(table, pd.DataFrame) or len(table) == 0:
            return None
        # No pooled estimate (LPDiD with only_event=True): its event-study table.
        return _coefficients(
            table["horizon"] if "horizon" in table else range(len(table)),
            {
                name: table[column] if column in table else None
                for name, column in (
                    ("estimate", "coefficient"),
                    ("se", "se"),
                    ("p_value", "p_value"),
                    ("conf_int_lower", "conf_low"),
                    ("conf_int_upper", "conf_high"),
                )
            },
        )
    try:
        n = len(att)
    except TypeError:
        return None
    se_values = getattr(result, "se", None)
    try:
        if se_values is None or _scalar(se_values) or len(se_values) != n:
            se_values = None
    except TypeError:
        se_values = None
    return _coefficients(range(n), {"estimate": att, "se": se_values})


def _add_coefficients(record: Dict[str, Any], result: Any, notes: List[_Note]) -> None:
    """Add ``result``'s coefficients to its result ``record``; a failure is
    a recorder error and leaves the record as it was. Never raises."""
    try:
        coefficients = _coefficient_record(result)
    except Exception as exc:  # noqa: BLE001
        notes.append(_note(exc, "result.coefficients: "))
        return
    if coefficients is not None:
        record["coefficients"] = coefficients


def _grid(n: int, columns: Dict[str, List[Any]]) -> Dict[str, Any]:
    """The columnar ``grid`` record: the first ``_MAX_VALUES`` rows of each
    column, and in ``n`` how many rows there are in all."""
    return {
        "n": n,
        "columns": {
            name: [_key_json(value) for value in values[:_MAX_VALUES]]
            for name, values in columns.items()
        },
    }


def _table_grid(table: pd.DataFrame) -> Dict[str, Any]:
    """The ``grid`` record of a table: its columns as they are."""
    first = table.iloc[:_MAX_VALUES]
    return _grid(len(table), {str(name): first[name].tolist() for name in first.columns})


def _placebo_grid(tests: Dict[Any, Any]) -> Dict[str, Any]:
    """One row per test of ``run_all_placebo_tests``. A test that failed keeps
    the type of its error, not the message, which can quote data."""
    names = ("placebo_effect", "original_effect", "se", "t_stat", "p_value")
    columns: Dict[str, List[Any]] = {
        name: []
        for name in (
            *("key", "test_type", *names),
            *("conf_int_lower", "conf_int_upper", "is_significant", "error_type"),
        )
    }
    for key, test in itertools.islice(tests.items(), _MAX_VALUES):
        failed = isinstance(test, dict)
        row: Dict[str, Any] = {name: math.nan if failed else getattr(test, name) for name in names}
        row["key"] = key
        row["test_type"] = test.get("test_type") if failed else test.test_type
        lower, upper = (math.nan, math.nan) if failed else test.conf_int
        row["conf_int_lower"], row["conf_int_upper"] = lower, upper
        row["is_significant"] = None if failed else test.is_significant
        row["error_type"] = test.get("error_type") if failed else None
        for name, column in columns.items():
            column.append(row[name])
    return _grid(len(tests), columns)


def _diagnosis_record(value: Any) -> Dict[str, Any]:
    """The ``result`` record of ``diagnose_design``: the panel's own digest and
    shape, and one row per estimator. None stands for a value that does not
    exist (no ``mde`` was asked for or reported, no fit was scored)."""

    def known(number: Any) -> Any:
        return number if number is not None and math.isfinite(number) else None

    labels = list(value.estimators)
    columns: Dict[str, List[Any]] = {
        "label": labels,
        "estimator": [type(value.estimators[label]).__name__ for label in labels],
        "size_controlled": [value.size_controlled[label] for label in labels],
        "mde": [known(value.mde[label]) for label in labels],
    }
    checks = value._size_check_records()
    if checks is None:
        columns["no_effect_rejection_rate"] = [
            known(value.power_results[label][0].rejection_rate) for label in labels
        ]
    else:
        for name in ("placebo_dates", "random_units"):
            held = [checks.get(label, {}).get(name, {}) for label in labels]
            columns[f"{name}_rejection_rate"] = [known(one.get("rejection_rate")) for one in held]
            columns[f"{name}_passed"] = [one.get("passed") for one in held]
    names = ("data_sha256", "n_units", "n_periods", "n_obs", "seed", "alpha")
    return {
        "fields": {name: _to_json(getattr(value, name)) for name in names},
        "grid": _grid(len(labels), columns),
    }


def _helper_result_record(value: Any) -> Optional[Dict[str, Any]]:
    """The ``result`` record of what a robustness helper returned: ``fields``
    (a number is the field ``value``), ``grid`` for one that covers several
    values or tests, or both. None for anything else (a plot)."""
    if value is None or isinstance(value, (bool, np.bool_)) or _scalar(value):
        return {"fields": {"value": _to_json(value)}}
    if isinstance(value, pd.DataFrame):
        return {"grid": _table_grid(value)}
    if isinstance(value, dict):
        if value and all(
            isinstance(item, dict) or dataclasses.is_dataclass(item) for item in value.values()
        ):
            return {"grid": _placebo_grid(value)}
        fields = {
            str(name): _to_json(item)
            for name, item in value.items()
            if item is None or isinstance(item, (str, bool, np.bool_)) or _scalar(item)
        }
        return {"fields": fields} if fields else None
    from diff_diff.design import DesignDiagnosisResults, DesignLock

    if isinstance(value, DesignDiagnosisResults):
        return _diagnosis_record(value)
    if isinstance(value, DesignLock):
        return {
            "fields": {
                "lock_sha256": value.sha256,
                "label": value.label,
                "estimator": value.estimator_name,
                "size_controlled": value.size_controlled,
                "mde": value.mde,
                "rerun": bool(value.rerun_results),
                "estimand": value.estimand,
            }
        }
    record = _headline_fields(value)
    if record is None:
        return None
    from diff_diff.efficient_did_results import HausmanPretestResult
    from diff_diff.honest_did import SensitivityResults

    if isinstance(value, HausmanPretestResult) and value.gt_details is not None:
        # The event-time horizons the statistic is computed from.
        record["grid"] = _table_grid(value.gt_details)
    if isinstance(value, SensitivityResults):
        bounds, intervals = value.bounds[:_MAX_VALUES], value.robust_cis[:_MAX_VALUES]
        record["grid"] = _grid(
            len(value.M_values),
            {
                "M": list(value.M_values[:_MAX_VALUES]),
                "bound_lower": [bound[0] for bound in bounds],
                "bound_upper": [bound[1] for bound in bounds],
                "ci_lower": [interval[0] for interval in intervals],
                "ci_upper": [interval[1] for interval in intervals],
            },
        )
    return record


def _helper_links(value: Any) -> List[Any]:
    """The results objects in what a helper returned, for ``entry_for``."""
    if isinstance(value, pd.DataFrame):
        return [value]
    items = list(value.values()) if isinstance(value, dict) else [value]
    return [item for item in items if dataclasses.is_dataclass(item) and not isinstance(item, type)]


def _fitted_states(results: List[Any]) -> List[Any]:
    """The coefficient array of each regression in ``results``. ``fit()``
    returns the regression itself and gives it a new array, so the array tells
    one fit of it from the next."""
    return [
        result.coefficients_
        for result in results
        if isinstance(result, LinearRegression) and result.coefficients_ is not None
    ]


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


# A recorder error or a fit's error: its full text, and the text without the
# exception's message, which can quote data and is kept out of project files.
_Note = Tuple[str, str]


def _note(exc: BaseException, label: str = "") -> _Note:
    return label + _error_text(exc), label + type(exc).__name__


def _gap_notes(record: Any, path: str) -> List[_Note]:
    return [(text, text) for text in _unrecorded(record, path, [])]


def _is_library(module_name: Any) -> bool:
    return isinstance(module_name, str) and (
        module_name == "diff_diff" or module_name.startswith("diff_diff.")
    )


# ---------------------------------------------------------------------------
# Recording one call
# ---------------------------------------------------------------------------


class _Targets:
    """Where one fit is recorded: the ledger open in its context, the process's
    project recorder, or both."""

    __slots__ = ("ledger", "recorder", "pid")

    def __init__(
        self,
        ledger: "Optional[FitLedger]" = None,
        recorder: "Optional[_ledger_files.Recorder]" = None,
        pid: Optional[int] = None,
    ) -> None:
        self.ledger = ledger
        self.recorder = recorder
        self.pid = os.getpid() if pid is None else pid  # where the recorder's slot was taken

    def append(self, draft: "_Draft", results: List[Any]) -> None:
        """Give each target its own copy of the entry. Never raises."""
        digests = _in_place_digests(results)
        results = results + _fitted_states(results)
        if self.ledger is not None:
            try:
                ledger = self.ledger
                seq = ledger._append(draft.for_ledger(), results)
                if digests and seq is not None:

                    def in_ledger(obj: Any) -> Optional[Dict[str, Any]]:
                        found = ledger._seq_for(obj)
                        return None if found is None else {_ledger_files.REFERENCE: found}

                    _note_linked(ledger, digests, {_ledger_files.REFERENCE: seq}, in_ledger)
            except Exception:  # noqa: BLE001
                self.ledger._note_recorder_error()
        if self.recorder is not None:
            try:
                # A fit that was running when the process forked took its slot
                # in the parent: in the child it takes one of the child's.
                while self.pid != os.getpid():
                    self.pid = os.getpid()  # the notice reserve() prints can fork again
                    if not self.recorder.reserve():
                        return
                written = self.recorder.append(draft.for_project())
                if written is not None:
                    for result in results:
                        self.recorder.links.add(result, *written)
                    if digests:
                        run, number = written
                        _note_linked(
                            self.recorder,
                            digests,
                            {_ledger_files.REFERENCE: number, "run": run},
                            self.recorder.links.get,
                        )
            except Exception:  # noqa: BLE001
                self.recorder.count_error()

    def note_error(self) -> None:
        """A failure in the call being recorded: count it, and warn if a ledger
        is open (a project reports it in ``summary()``)."""
        if self.ledger is not None:
            self.ledger._note_recorder_error()
        if self.recorder is not None:
            self.recorder.count_error()

    def count_error(self) -> None:
        if self.ledger is not None:
            self.ledger._count_recorder_error()
        if self.recorder is not None:
            self.recorder.count_error()


# The process's project recorder (see _record_project), or None.
_RECORDER: "Optional[_ledger_files.Recorder]" = None


def _open_ledger() -> "Optional[FitLedger]":
    ledger = _ACTIVE.get()
    return None if ledger is None or ledger._closed else ledger


def _watching() -> bool:
    """Whether a fit in this context can be recorded at all. Asked as each fit
    starts, so it also writes what the fork hook held back."""
    if _ledger_files._HELD:
        _ledger_files.release()
    return _RECORDER is not None or _open_ledger() is not None


def _recording_now() -> bool:
    """Whether a fit that starts now is recorded, or counted past the limit
    (takes no slot). True when that cannot be told, so the fit goes the way
    that records."""
    try:
        if _open_ledger() is not None:
            return True
        recorder = _current_recorder()
        return recorder is not None and recorder.recording()
    except Exception:  # noqa: BLE001
        return True


def _targets() -> Optional[_Targets]:
    """The targets of a user fit that is about to start; None when there are
    none (the project's recording is off, or past its limit). Call once per
    fit, with no ledger lock held: it takes a slot and can print the notice.
    Never raises."""
    ledger = _open_ledger()
    current, recorder = _current_recorder(), None
    # Before the slot: the notice that reserve() can print may fork.
    pid = os.getpid()
    if current is not None:
        try:
            recorder = current if current.reserve() else None
        except Exception:  # noqa: BLE001 - never replace the fit's own outcome
            current.count_error()
    if ledger is None and recorder is None:
        return None
    return _Targets(ledger, recorder, pid)


class _Draft:
    """One entry, before each target gets its copy."""

    def __init__(
        self, body: Dict[str, Any], notes: List[_Note], error: Optional[BaseException] = None
    ) -> None:
        self.body = body
        self.notes = notes
        self.error = None if error is None else _note(error)

    def fail(self, error: BaseException) -> None:
        self.body.update(status="error", kind="other")
        self.error = _note(error)

    def _copy(self, part: int, slot: str) -> Dict[str, Any]:
        def resolve(record: Any) -> Any:
            if isinstance(record, _Reference):
                return getattr(record, slot)
            if type(record) is list:
                return [resolve(item) for item in record]
            return record

        entry = dict(self.body)
        # A reference is an argument, or an element of a ``*args`` list.
        if isinstance(entry.get("arguments"), dict):
            entry["arguments"] = {k: resolve(v) for k, v in entry["arguments"].items()}
        if self.error is not None:
            entry["error"] = self.error[part]
        if self.notes:
            entry["recorder_error"] = "; ".join(note[part] for note in self.notes)
        return entry

    def for_ledger(self) -> Dict[str, Any]:
        return self._copy(0, "in_ledger")

    def for_project(self) -> Dict[str, Any]:
        return self._copy(1, "in_project")


class _Pending:
    """What is known about a recorded call before and after it runs."""

    def __init__(
        self,
        targets: _Targets,
        estimator: Any,
        source: str,
        marker: "Optional[_user_fit]" = None,
        helper_class: Optional[str] = None,
    ) -> None:
        self.targets = targets
        # The class name of a robustness helper's entry (see _user_helper).
        self.helper_class = helper_class
        # A helper that records its own arguments: those replace the call's.
        self.own = marker if marker is not None and marker.own_arguments else None
        self.class_name = type(estimator).__name__ if helper_class is None else helper_class
        self.source = source
        self.row_data = isinstance(estimator, LinearRegression)
        # Set for a helper that must not read rows (see _user_helper).
        self.tables_by_type = False
        self.params: Any = None
        self.arguments: Any = None
        self.data: Optional[Dict[str, Any]] = None
        self.recorder_errors: List[_Note] = []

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
        parameters. ``estimator`` is None for a helper that has no settings
        of its own to record: ``params`` stays None.
        """
        if estimator is not None:
            self._snapshot_params(estimator)
        if self.own is not None:
            # Read when the helper started, unless no target would record then.
            records = self.own._own_records
            self.arguments = (
                records if records is not None else self.own._argument_records(self.targets)
            )
        elif arguments is not None:
            try:
                self.arguments = self._argument_records(arguments, varargs, varkw)
                if self.row_data:
                    self.data = _regression_data(self.arguments)
            except Exception as exc:  # noqa: BLE001
                self.recorder_errors.append(_note(exc))
        try:
            for label, record in (("params", self.params), ("arguments", self.arguments)):
                self.recorder_errors.extend(_gap_notes(record, label))
        except Exception as exc:  # noqa: BLE001
            self.recorder_errors.append(_note(exc))

    def _snapshot_params(self, estimator: Any) -> None:
        params: Dict[str, Any] = {}
        try:
            params = _library_params(estimator)
            own = (_init_params(estimator) or {}) if self.row_data else estimator.get_params()
            params.update({str(k): v for k, v in own.items()})
        except Exception as exc:  # noqa: BLE001
            self.recorder_errors.append(_note(exc))
        try:
            record = _row_data_record if self.row_data else _value_record
            if params or not self.recorder_errors:
                self.params = {k: record(v) for k, v in params.items()}
        except Exception as exc:  # noqa: BLE001
            self.recorder_errors.append(_note(exc))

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
            if self.tables_by_type and (
                isinstance(value, (pd.DataFrame, pd.Series))
                or (isinstance(value, np.ndarray) and value.ndim > 1)
            ):
                return _Gap(type(value).__name__)
            # What an element of ``*args`` means is unknown: it can be the data.
            name = "data" if "[" in label else label
            return _named_record(name, value, self.targets)
        except Exception as exc:  # noqa: BLE001
            self.recorder_errors.append(_note(exc, f"{label}: "))
            return _Gap(type(value).__name__)

    def draft(self, result: Any, error: Optional[BaseException]) -> _Draft:
        helper = self.helper_class is not None
        kind = "diagnostic" if helper else _kind(result)
        entry: Dict[str, Any] = {
            "recorded_at": datetime.now(timezone.utc).isoformat(),
            "class_name": self.class_name,
            "source": self.source,
            "status": "ok" if error is None else "error",
            "kind": "other" if error is not None else kind,
            "params": self.params,
            "arguments": self.arguments,
        }
        if self.row_data:
            entry["data"] = self.data
        if error is None:
            try:
                record = _helper_result_record(result) if helper else _result_record(result)
            except Exception as exc:  # noqa: BLE001
                record = None
                self.recorder_errors.append(_note(exc))
            if record is not None:
                entry["result"] = record
                if record.get("vector"):
                    _add_coefficients(record, result, self.recorder_errors)
        return _Draft(entry, self.recorder_errors, error)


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
    targets = _targets()
    pending: Optional[_Pending] = None
    # Busy from here: a fit run by user code the snapshot calls (get_params,
    # repr) is part of this one and not recorded, as under monitoring, where
    # no events are reported while a callback runs.
    mark = _BusyMark()
    token = _BUSY.set(mark)
    started = False
    try:
        if targets is not None:
            try:
                pending = _Pending(targets, estimator, source, marker)
                if bind_error is not None:
                    pending.recorder_errors.append(_note(bind_error))
                if call is None:
                    pending.snapshot(estimator, None)
                else:
                    pending.snapshot(estimator, call[1], call[2], call[3])
            except Exception:  # noqa: BLE001
                targets.note_error()
        started = True
        result = original(*args, **kwargs)
    except BaseException as exc:
        # Includes KeyboardInterrupt: an attempt that did not finish is still
        # an attempt. One raised before fit started leaves no entry.
        mark.live = False
        _BUSY.reset(token)
        if started:
            _finish(marker, pending, None, exc)
        raise
    mark.live = False
    _BUSY.reset(token)
    _finish(marker, pending, result, None)
    return result


def _finish(
    marker: Optional["_user_fit"],
    pending: Optional[_Pending],
    result: Any,
    error: Optional[BaseException],
) -> None:
    """Append (or hold) the entry for a finished call. Never raises."""
    if pending is None:
        return
    try:
        draft = pending.draft(result, error)
        results = [] if error is not None else [result]
        if marker is not None and marker.buffer:
            marker.held = (pending.targets, draft, results)
        else:
            pending.targets.append(draft, results)
    except Exception:  # noqa: BLE001
        pending.targets.note_error()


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
        if not _watching():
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
        if not _recording_now():
            # Nothing records this fit: it is called from here, one frame
            # above it, as the docs say.
            if marker is not None:
                marker.consumed = True
            return original(*args, **kwargs)
        return _record_call(marker, original, args, kwargs)

    _WRAPPERS[fit] = weakref.ref(original)
    return fit


def _aggregate_classes() -> List[type]:
    """Classes whose own ``aggregate`` is watched (see ``_derive``): the
    shared one, which returns a new object. Subclasses inherit it; one that
    defines its own is not watched."""
    from diff_diff.aggregation import AggregationMixin

    return [AggregationMixin]


def _derive_call(
    original: Callable[..., Any], args: Tuple[Any, ...], kwargs: Dict[str, Any], result: Any
) -> None:
    """``_derive`` for a wrapped ``aggregate`` call, bound with its defaults
    filled in, as the monitoring path reads them. Never raises."""
    try:
        signature = _signature(original)
        bound = _bind(signature, args, kwargs)
        bound.apply_defaults()
        call = _split_receiver(signature, bound)
    except Exception:  # noqa: BLE001
        call = None
    if call is None:
        for count in (_count_ledger_error, _count_project_error):
            try:
                count()
            except Exception:  # noqa: BLE001
                pass
        return
    _derive(call[0], result, call[1])


def _make_aggregate_wrapper(original: Callable[..., Any]) -> Callable[..., Any]:
    @functools.wraps(original)
    def aggregate(*args: Any, **kwargs: Any) -> Any:
        # A saved wrapper no longer installed derives nothing: on the
        # monitoring path the original's own return does.
        result = original(*args, **kwargs)
        if aggregate in _AGG_LIVE or (_PATCHED and _MECHANISM == "wrapper"):
            _derive_call(original, args, kwargs, result)
        return result

    return aggregate


def _patch_aggregate(cls: type) -> Optional[Tuple[Callable[..., Any], Callable[..., Any]]]:
    """Wrap ``cls``'s own plain-function ``aggregate``; None when there is none."""
    original = cls.__dict__.get("aggregate")
    if not inspect.isfunction(original):
        return None
    wrapper = _make_aggregate_wrapper(original)
    setattr(cls, "aggregate", wrapper)
    return original, wrapper


# ---------------------------------------------------------------------------
# Installing the wrappers while any ledger is open
# ---------------------------------------------------------------------------

_ATTRIBUTION_WARNING = (
    "FitLedger is open: until the last open ledger closes, each diff-diff "
    "estimator's fit() and results aggregate() is called through extra frames "
    "of the ledger (in every thread). A warning whose stacklevel counts up to "
    "one of them (most often stacklevel=2 inside fit() or aggregate()) is "
    "attributed to "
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
# The same for wrapped ``aggregate`` methods, and the wrappers in place.
_AGG_INSTALLED: Dict[type, Tuple[Callable[..., Any], Callable[..., Any]]] = {}
_AGG_LIVE: "set[Callable[..., Any]]" = set()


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


def _install(announce: Optional[Callable[[], None]] = None) -> bool:
    """Start recording on the first open ledger; count every open.

    The project recorder counts as one open that is never closed. It passes
    ``announce``, called in place of the opening notice before anything is
    wrapped.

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
        if announce is not None:
            announce()
        else:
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
    aggregates: Dict[type, Tuple[Callable[..., Any], Callable[..., Any]]] = {}
    _PATCHED = True
    _base._SUBCLASS_HOOK = _on_new_subclass
    try:
        for cls in _watched_classes():
            pair = _patch(cls)
            if pair is not None:
                patched[cls] = pair
        for cls in _aggregate_classes():
            pair = _patch_aggregate(cls)
            if pair is not None:
                aggregates[cls] = pair
    except BaseException:
        _PATCHED = False
        for cls, (original, _wrapper) in patched.items():
            setattr(cls, "fit", original)
        for cls, (original, _wrapper) in aggregates.items():
            setattr(cls, "aggregate", original)
        raise
    _INSTALLED.update(patched)
    _LIVE.update(wrapper for _original, wrapper in patched.values())
    _AGG_INSTALLED.update(aggregates)
    _AGG_LIVE.update(wrapper for _original, wrapper in aggregates.values())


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
                for cls, (original, wrapper) in _AGG_INSTALLED.items():
                    if cls.__dict__.get("aggregate") is wrapper:
                        setattr(cls, "aggregate", original)
                _INSTALLED.clear()
                _LIVE.clear()
                _AGG_INSTALLED.clear()
                _AGG_LIVE.clear()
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
# Enrolled ``aggregate`` code objects (PY_RETURN only), the same way.
_AGGREGATE_CODES: Dict[int, Any] = {}
# Per-thread stacks of the monitored fits in progress.
_STACKS: Dict[int, List["_Entry"]] = {}


class _Entry:
    """A monitored fit in progress: recorded (``pending``) or library-made."""

    __slots__ = ("frame", "mark", "token", "pending", "marker")

    def __init__(
        self,
        frame: Any,
        pending: Optional[_Pending],
        marker: Optional["_user_fit"],
        parent: Optional[_BusyMark] = None,
    ) -> None:
        self.frame = frame
        self.mark = _BusyMark(parent, threading.get_ident())
        self.token: Optional[Token] = None
        self.pending = pending
        self.marker = marker


def _monitoring_wanted() -> bool:
    return sys.version_info >= (3, 12) and _monitoring is not None and _PREFER_MONITORING


def _monitorable(cls: type, function: Any, name: str = "fit") -> bool:
    """Whether ``cls``'s own ``fit`` (or method ``name``) can be recorded
    through its code object.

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
        if code.co_name != name or code.co_flags & _NOT_PLAIN or code.co_argcount < 1:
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


def _enroll_aggregate(
    cls: type, newly: List[Any]
) -> Optional[Tuple[Callable[..., Any], Callable[..., Any]]]:
    """Watch ``cls``'s own ``aggregate`` on the monitoring path (caller holds
    ``_INSTALL_LOCK``): enrol its code for PY_RETURN (appended to ``newly``),
    or wrap one that cannot be told apart by its code and return the pair."""
    function = cls.__dict__.get("aggregate")
    if not inspect.isfunction(function):
        return None
    if _monitorable(cls, function, "aggregate"):
        code = function.__code__
        with _MON_LOCK:
            if _MON_TOOL is not None and _AGGREGATE_CODES.get(id(code)) is not code:
                _monitoring.set_local_events(_MON_TOOL, code, _monitoring.events.PY_RETURN)
                _AGGREGATE_CODES[id(code)] = code
                newly.append(code)
        return None
    return _patch_aggregate(cls)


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
    aggregates: Dict[type, Tuple[Callable[..., Any], Callable[..., Any]]] = {}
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
        for cls in _aggregate_classes():
            pair = _enroll_aggregate(cls, newly)
            if pair is not None:
                aggregates[cls] = pair
    except BaseException:
        _PATCHED = False
        _MECHANISM = None
        for name, pairs in (("fit", patched), ("aggregate", aggregates)):
            for cls, (original, _wrapper) in pairs.items():
                try:
                    setattr(cls, name, original)
                except Exception:  # noqa: BLE001
                    pass
        with _MON_LOCK:
            for code in newly:
                try:
                    _monitoring.set_local_events(tool, code, 0)
                except Exception:  # noqa: BLE001
                    pass
                _CODES.pop(id(code), None)
                _AGGREGATE_CODES.pop(id(code), None)
            _MON_OPEN = max(_MON_OPEN - 1, 0)
            _teardown_if_idle()
        raise
    _INSTALLED.update(patched)
    _LIVE.update(wrapper for _original, wrapper in patched.values())
    _AGG_INSTALLED.update(aggregates)
    _AGG_LIVE.update(wrapper for _original, wrapper in aggregates.values())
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
        for code in list(_CODES.values()) + list(_AGGREGATE_CODES.values()):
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
        _AGGREGATE_CODES.clear()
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
                    item.pending.targets.count_error()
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
    if not _watching():
        return
    # _on_start has just swept this thread.
    outer = _live_mark(False)
    if outer is not None:
        # Part of the fit in progress: busy until this call ends (see
        # _make_wrapper), never recorded.
        _push(_Entry(frame, None, None, parent=outer))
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
            _push(_Entry(frame, None, None))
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
    entry = _Entry(frame, None, marker)
    _push(entry)
    pushed[0] = True
    targets = _targets()
    if targets is None:
        return
    pending: Optional[_Pending] = None
    try:
        pending = _Pending(targets, receiver, source, marker)
        try:
            call = _frame_arguments(code, frame)
        except Exception as exc:  # noqa: BLE001
            pending.recorder_errors.append(_note(exc))
            pending.snapshot(receiver, None)
        else:
            pending.snapshot(receiver, call[1], call[2], call[3])
    except Exception:  # noqa: BLE001
        targets.note_error()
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
                _finish(entry.marker, entry.pending, result, error)
    finally:
        _deliver(deferred)


def _on_return(code: Any, offset: int, value: Any) -> Any:
    if _AGGREGATE_CODES.get(id(code)) is code:
        _aggregate_returned(code, value)
        return None
    _end(code, value, None)
    return None


def _aggregate_returned(code: Any, value: Any) -> None:
    """A watched ``aggregate`` returned ``value``: ``_derive`` with its
    receiver and arguments, read from its frame. Never raises."""
    frame: Any = None
    try:
        # _aggregate_returned <- _on_return <- the aggregate's frame.
        frame = sys._getframe(2)
        local = frame.f_locals
        receiver = local[code.co_varnames[0]]
        arguments = {name: local[name] for name in _AGGREGATE_ARGUMENTS if name in local}
    except Exception:  # noqa: BLE001
        for count in (_count_ledger_error, _count_project_error):
            try:
                count()
            except Exception:  # noqa: BLE001
                pass
        return
    finally:
        frame = None
    _derive(receiver, value, arguments)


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
    ``only_estimator=True`` makes the same claim and keeps the arguments of the
    ``fit()`` call. ``lock_sha256`` (with ``buffer=True``) names the design lock
    that runs the fit: the entry holds it under ``lock``, with the ``status`` of
    the linked reconciliation.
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
        only_estimator: bool = False,
        lock_sha256: Optional[str] = None,
    ) -> None:
        self.source = source
        self.arguments = arguments
        self.own_arguments = own_arguments
        self.only_estimator = own_arguments or only_estimator
        self.lock_sha256 = lock_sha256
        self._own_records: Any = None
        self.buffer = buffer
        self.class_name = class_name
        self.params = params
        self.estimator: Any = None
        self.consumed = False
        self.held: Optional[Tuple[_Targets, _Draft, List[Any]]] = None
        self.armed = False
        self._links: List[Any] = []
        self._token: Optional[Token] = None
        try:
            if _watching() and _live_mark(True) is None:
                caller = sys._getframe(2).f_globals.get("__name__", "")
                self.armed = not _is_library(caller)
        except Exception:  # noqa: BLE001
            self.armed = False

    def __enter__(self) -> "_user_fit":
        if self.armed:
            if self.own_arguments:
                # Each target's reference to an earlier result, as at the fit.
                # Not read when no target would record (the data can be large).
                ledger, recorder = _open_ledger(), _current_recorder()
                try:
                    if recorder is not None and not recorder.accepting():
                        recorder = None
                except Exception:  # noqa: BLE001 - never replace the helper's outcome
                    recorder = None
                if ledger is not None or recorder is not None:
                    self._own_records = self._argument_records(_Targets(ledger, recorder))
            self._token = _MARKER.set(self)
        return self

    def claims(self, receiver: Any) -> bool:
        """Whether a fit on ``receiver`` is the one this block records."""
        if self.consumed:
            return False
        if not self.only_estimator:
            return True
        return self.estimator is not None and self.estimator is receiver

    def link(self, obj: Any) -> None:
        if self.armed:
            self._links.append(obj)

    def _argument_records(self, targets: _Targets) -> Any:
        """The helper's own arguments, for an entry made before any fit ran."""
        if self.arguments is None:
            return None
        records: Dict[str, Any] = {}
        for name, value in self.arguments.items():
            try:
                records[str(name)] = _named_record(str(name), value, targets)
            except Exception:  # noqa: BLE001
                # Reported as a recorder error (see _gap_notes).
                records[str(name)] = _Gap(type(value).__name__)
        return records

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if not self.armed:
            return None
        if self._token is not None:
            _MARKER.reset(self._token)
        if not self.buffer:
            return None
        if self.held is not None:
            targets, draft, results = self.held
            if exc is not None and draft.body["status"] == "ok":
                draft.fail(exc)
            elif exc is None:
                self._add_linked_coefficients(draft)
            self._add_lock(draft)
            # The call ends here, later than the fit inside it; a project sorts by this.
            draft.body["recorded_at"] = datetime.now(timezone.utc).isoformat()
            targets.append(draft, results + (self._links if exc is None else []))
        elif isinstance(exc, Exception) and not self.consumed:
            # The helper failed before any fit. (A fit that ran and is not
            # held was not to be recorded, or its failure is counted already.)
            before_fit = _targets()
            if before_fit is not None:
                try:
                    before_fit.append(self._failed_draft(before_fit, exc), [])
                except Exception:  # noqa: BLE001
                    before_fit.note_error()
        return None

    def _add_lock(self, draft: _Draft) -> None:
        """Which design lock ran the fit, and what its checks found (None when
        the call failed). Never raises: the fit has succeeded by now."""
        if self.lock_sha256 is None:
            return
        found = self._links[0] if self._links and draft.body["status"] == "ok" else None
        record = {"sha256": self.lock_sha256, "status": getattr(found, "status", None)}
        if found is not None:
            try:
                record.update(found._ledger_record())
            except Exception as exc:  # noqa: BLE001
                draft.notes.append(_note(exc, "lock: "))
        draft.body["lock"] = record

    def _add_linked_coefficients(self, draft: _Draft) -> None:
        """An ``event_study()`` entry holds its inner fit's result, a scalar
        for most estimators: add the coefficients of the event study it
        returned (linked). Never raises."""
        record = draft.body.get("result")
        if not isinstance(record, dict) or "coefficients" in record:
            return
        for obj in self._links:
            if isinstance(obj, EventStudyResults):
                _add_coefficients(record, obj, draft.notes)
                return

    def _failed_draft(self, targets: _Targets, exc: Exception) -> _Draft:
        body = {
            "recorded_at": datetime.now(timezone.utc).isoformat(),
            "class_name": self.class_name or "unknown",
            "source": self.source,
            "status": "error",
            "kind": "other",
            "params": _value_record(self.params),
            "arguments": (
                self._own_records
                if self.own_arguments and self._own_records is not None
                else self._argument_records(targets)
            ),
        }
        notes = _gap_notes(body["params"], "params")
        notes += _gap_notes(body["arguments"], "arguments")
        draft = _Draft(body, notes, exc)
        self._add_lock(draft)
        return draft


_T = TypeVar("_T")


class _user_helper:
    """Record one call of a robustness helper as one entry.

    A helper (``HonestDiD.sensitivity_analysis``, ``run_placebo_test``, ...)
    runs its whole body in this block::

        with _user_helper("run_placebo_test", locals(), ...) as record:
            ...
            return record.returned(results)

    The entry holds the helper's name (``source``), its arguments and what it
    returned. The fits inside it are made by library code, so they are not
    recorded. Arms like :class:`_user_fit`: only when the helper was called
    from user code and no recorded or library-made fit is in progress, so a
    helper that another one, or a report, calls records nothing.

    ``call`` is ``locals()`` as the helper's first statement: its arguments,
    with the receiver as ``self`` or ``cls``. The entry's class is the
    receiver's, or ``class_name`` for a plain function. ``varkw`` names the
    ``**kwargs`` parameter and ``skip`` the arguments that are not recorded.
    ``receiver_params=False`` is for a method that ignores the settings of the
    object it is called on. ``tables_by_type=True`` is for a helper that
    promises not to read some rows of its data: it skips the data, and a table
    passed as another argument by mistake is recorded by its type, not its digest
    (one nested in an argument is not looked for).

    No fit is marked as in progress while the body runs: one that user code
    starts then (in a warning handler, say) is recorded as its own. A block
    adds no frame, so a warning's ``stacklevel`` counts as without it.
    """

    def __init__(
        self,
        source: str,
        call: Dict[str, Any],
        *,
        class_name: Optional[str] = None,
        varkw: Optional[str] = None,
        skip: Tuple[str, ...] = (),
        receiver_params: bool = True,
        tables_by_type: bool = False,
    ) -> None:
        self._value: Any = _UNSET
        self._replaced = False
        self._pending: Optional[_Pending] = None
        self._call: Optional[Tuple[Any, ...]] = None
        try:
            if _watching() and _live_mark(True) is None:
                caller = sys._getframe(2).f_globals.get("__name__", "")
                if not _is_library(caller):
                    self._call = (source, call, class_name, varkw, skip, receiver_params)
                    self._tables_by_type = tables_by_type
        except Exception:  # noqa: BLE001
            self._call = None

    def __enter__(self) -> "_user_helper":
        if self._call is None:
            return self
        source, call, class_name, varkw, skip, receiver_params = self._call
        self._call = None
        # Busy while the arguments are read: a fit run by user code the
        # snapshot calls (get_params, repr) is not recorded. Cleared here,
        # since __exit__ does not run when this raises (KeyboardInterrupt).
        mark = _BusyMark()
        token = _BUSY.set(mark)
        try:
            targets = _targets()
            if targets is None:
                return self
            try:
                receiver = call.get("self")
                if class_name is None:
                    owner = type(receiver) if receiver is not None else call["cls"]
                    class_name = owner.__name__
                arguments = {
                    name: value
                    for name, value in call.items()
                    if name not in ("self", "cls", *skip) and not name.startswith("__")
                }
                estimator = receiver if receiver_params else None
                pending = _Pending(targets, estimator, source, helper_class=class_name)
                pending.tables_by_type = self._tables_by_type
                pending.snapshot(estimator, arguments, None, varkw)
                self._pending = pending
            except Exception:  # noqa: BLE001
                targets.note_error()
        finally:
            mark.live = False
            _BUSY.reset(token)
        return self

    def returned(self, value: _T) -> _T:
        """``value``, which the helper returns and the entry records."""
        if not self._replaced:
            self._value = value
        return value

    def result_from(self, value: Any) -> None:
        """Record ``value`` instead of what the helper returns (a plot)."""
        self._value = value
        self._replaced = True

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        pending, self._pending = self._pending, None
        if pending is None:
            return None
        try:
            # KeyboardInterrupt included: an attempt that did not finish is
            # still an attempt.
            draft = pending.draft(self._value, exc)
            links = _helper_links(self._value) if exc is None else []
            pending.targets.append(draft, links)
        except Exception:  # noqa: BLE001
            pending.targets.note_error()
        return None


# ---------------------------------------------------------------------------
# The project ledger
# ---------------------------------------------------------------------------

# Guards the choice of _RECORDER together with the variable that child
# processes read (``_ledger_files.children_follow``), and a fit reads the
# recorder under it. Children are pointed at a project before this process
# records there. Calls of project_on()/project_off() in one thread while other
# threads fit or start processes are out of contract (IC-22). Never held while
# a fit is recorded, a notice is written, or anything else runs that could
# fork or wait on the user's program.
_PROJECT_LOCK = threading.Lock()


def _current_recorder() -> "Optional[_ledger_files.Recorder]":
    """The recorder a fit that starts now uses."""
    with _PROJECT_LOCK:
        return _RECORDER


# Every recorder this process used, by project folder: on a return to a project
# its limit and its process id go on.
_RECORDERS: "Dict[str, _ledger_files.Recorder]" = {}
# Whether the project recorder holds its open in _install, and what that returned.
_PROJECT_OPEN: Optional[bool] = None


def _record_project(project: "_ledger_files.Project", follow: Optional[bool] = None) -> None:
    """Record this process's fits to ``project`` from now on.

    ``follow`` (from ``project_on``: whether the folder was named) also points
    child processes there, in the same step as this process (see
    ``_ledger_files.children_follow``), so of two calls in two threads the
    last one wins for both.

    The process has one recorder at a time. It stays when recording is turned
    off (each fit checks the setting), and is replaced when another project is
    chosen. As for an opening ledger, ``RuntimeError`` is raised while another
    thread delivers the notice that comes before the first wrapper.
    """
    global _RECORDER, _PROJECT_OPEN
    from diff_diff import __version__

    with _PROJECT_LOCK:
        previous = _RECORDER
        if previous is not None and previous.project.root == project.root:
            if follow is not None:
                _follow(project, follow)
            return
        recorder = _RECORDERS.get(project.root) or _ledger_files.Recorder(
            project,
            {
                "diff_diff": __version__,
                "pandas": pd.__version__,
                "python": ".".join(map(str, sys.version_info[:3])),
                "fingerprint": _FINGERPRINT_ALGORITHM,
            },
        )
        _RECORDERS[project.root] = recorder
        needed = _PROJECT_OPEN is None
    # Without the lock: the notice can wait for a lock of the user's program.
    opened = _install(lambda: recorder.announce(wrapped=True)) if needed else None
    with _PROJECT_LOCK:
        if _PROJECT_OPEN is None:
            _PROJECT_OPEN, opened = opened, None
        # Children first: once a fit here can record to the project, a child
        # started after it records there too.
        if follow is not None:
            _follow(project, follow)
        previous, _RECORDER = _RECORDER, recorder
    if opened is not None:  # another thread was first
        _remove(opened)
    if _MECHANISM == "wrapper":
        recorder.announce(wrapped=True)
    if previous is not None and previous is not recorder:
        previous.close()


def _follow(project: "_ledger_files.Project", explicit: bool) -> None:
    """``children_follow`` under ``_PROJECT_LOCK``: a line it writes waits for
    the next line or fit, as nothing is written while the lock is held."""
    before = _ledger_files.hold(True)
    try:
        _ledger_files.children_follow(project, explicit=explicit)
    finally:
        _ledger_files.hold(before)


def _unfollow(project: "Optional[_ledger_files.Project]" = None) -> None:
    """``children_unfollow`` under ``_PROJECT_LOCK`` (see there)."""
    with _PROJECT_LOCK:
        _ledger_files.children_unfollow(project)


def _stop_project() -> None:
    """End project recording in this process (for tests; there is no public way,
    since turning the project off already stops it)."""
    global _RECORDER, _PROJECT_OPEN
    with _PROJECT_LOCK:
        recorder, opened = _RECORDER, _PROJECT_OPEN
        _RECORDER = _PROJECT_OPEN = None
        _RECORDERS.clear()
        _ledger_files.children_unfollow()
    if recorder is not None:
        recorder.close()
    if opened is not None:
        _remove(opened)


# The variable as _record_on_import last saw it (its diagnostics were given then).
_CHOSEN_WITH: Optional[str] = None


def _record_on_import() -> None:
    """Start recording if the user turned it on for the project this process
    runs in. Called at the end of ``import diff_diff``; never raises."""
    global _CHOSEN_WITH
    _CHOSEN_WITH = os.environ.get(_ledger_files.VARIABLE)
    try:
        if _ledger_files.variable_is_off():
            return
        project = _ledger_files.find()
        if project is not None and _ledger_files.read_setting(project).recording:
            # The notice comes with the first recorded fit, not under the
            # import lock (a stderr handler can wait on another thread).
            before = _ledger_files.hold(True)
            try:
                _record_project(project)
            finally:
                _ledger_files.hold(before)
            return
        named = _ledger_files.variable_folder()
        if named is not None:
            _ledger_files.say(
                f"fits are not recorded: {_ledger_files.VARIABLE} names {named}, "
                "where recording is not on"
            )
    except Exception as exc:  # noqa: BLE001 - never break the import
        detail = str(exc) if isinstance(exc, _ledger_files.LedgerFolderError) else _error_text(exc)
        _ledger_files.say(f"fits are not recorded: {detail}")


# What _new_process_choice gives when the choice failed (it is then made again,
# by _record_on_import, which reports why).
_NO_CHOICE = object()


def _new_process_choice() -> Any:
    """The project folder a process started now, here, would record to; None
    when it would record nothing. Never raises."""
    try:
        if _ledger_files.variable_is_off():
            return None
        project = _ledger_files.find()
        if project is not None and _ledger_files.read_setting(project).recording:
            return project.root
        return None
    except Exception:  # noqa: BLE001
        return _NO_CHOICE


def _after_fork() -> None:
    """Make the ledger usable in a forked child.

    Only the forking thread exists there. Locks other threads held would never
    be released, and their fits never end, so both are dropped; a fit running
    in the forking thread goes on.
    """
    global _MON_LOCK, _INSTALL_LOCK, _PROJECT_LOCK, _NOTICE_OWNER, _IN_FLIGHT, _RECORDER
    global _DERIVED_LOCK
    _MON_LOCK = threading.RLock()
    _INSTALL_LOCK = threading.RLock()
    _PROJECT_LOCK = threading.Lock()
    _DERIVED_LOCK = threading.Lock()
    current = threading.get_ident()
    if _NOTICE_OWNER != current:
        _NOTICE_OWNER = None
    own = _STACKS.get(current)
    _STACKS.clear()
    if own:
        _STACKS[current] = own
    _IN_FLIGHT = len(own or ())
    for mark in list(_MARKS):
        if mark.owner != current:
            mark.live = False
    ledger = _ACTIVE.get()
    if ledger is not None:
        ledger._lock = threading.Lock()
    _RECORDERS.clear()
    # The child records where a process started now would, whatever changed
    # since the import (the variable, project_on, project_off). It keeps the
    # parent's recorder, and so its limit, only for the same project; else a
    # fit that is running is in neither project.
    # Nothing is written here (see _ledger_files.hold): the notice comes with
    # the child's first fit.
    _ledger_files._HELD.clear()  # the forking process's own lines: it writes them
    _ledger_files.FORKED = True
    _ledger_files.hold(True)
    try:
        inherited = _RECORDER.project.root if _RECORDER is not None else None
        # Without a recorder, and with a variable changed since the parent's
        # choice, the choice is made again in full, so the child also says why
        # it records nothing, as a new process would (a worker the parent
        # already spoke for stays quiet).
        changed = os.environ.get(_ledger_files.VARIABLE) != _CHOSEN_WITH
        if (inherited is None and changed) or _new_process_choice() != inherited:
            _RECORDER = None
            _record_on_import()
        elif _RECORDER is not None:
            _RECORDER.after_fork()
            _RECORDERS[_RECORDER.project.root] = _RECORDER
    finally:
        _ledger_files.hold(False)
    # Why the child records nothing: now when that cannot wait on a lock, as
    # a child that records nothing has no fit that would write it later.
    if _ledger_files._HELD and _ledger_files.direct():
        _ledger_files.release()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork)


# ---------------------------------------------------------------------------
# The ledger
# ---------------------------------------------------------------------------


def _head_digest(header: Dict[str, Any], last_digest: str) -> str:
    body = {key: value for key, value in header.items() if key != "head_digest"}
    return _sha256(_canonical(body) + "\n" + last_digest)


class _Wanted:
    """An item of ``report(presented=...)``: a row number, the digest (and run)
    of an entry, or the references to a recorded object."""

    __slots__ = ("what", "row", "digest", "run", "links", "remark")

    def __init__(
        self,
        what: str,
        row: Optional[int] = None,
        digest: Optional[str] = None,
        run: Any = None,
        links: Optional[List[Dict[str, Any]]] = None,
        remark: str = "",
    ) -> None:
        self.what = what
        self.row = row
        self.digest = digest
        self.run = run
        self.links = links or []
        self.remark = remark


def _not_found(what: str) -> str:
    return (
        f"{what} is not recorded in this ledger, so it cannot be marked. Pass the result "
        "that fit() returned (a result object is known only to the process that recorded "
        "it, and a LinearRegression only until it is fitted again), or the row number of "
        "its entry."
    )


def _changed_since(obj: Any, target: Any, link: Dict[str, Any]) -> str:
    """A remark on a result whose class changes it in place, when its content
    is no longer what ``target`` recorded as ``link``, or cannot be compared."""
    if not _changes_in_place(obj):
        return ""
    linked = _held(_LINKED_DIGESTS, obj)
    mark = None if linked is None else linked[1].get(id(target))
    digest = _in_place_digests([obj])[0][1]
    if mark is None or mark[0]() is not target or mark[1] != link or None in (mark[2], digest):
        return "whether the result was changed since it was recorded cannot be checked"
    return "" if digest == mark[2] else "the result was changed after it was recorded"


def _marked(
    wanted: List[_Wanted],
    entries: Tuple[Dict[str, Any], ...],
    readable: Mapping[int, Any],
    unreadable: set,
    project: bool,
) -> List[Tuple[int, str]]:
    """The row of each presented item, once, with its remark."""
    found: Dict[int, str] = {}
    for item in wanted:
        if item.row is not None:
            if not 0 <= item.row < len(entries):
                raise _ledger_report.ArgumentError(
                    f"There is no row {item.row}: the ledger has {len(entries)} entries, "
                    "numbered from 0."
                )
            rows = [item.row]
        elif item.digest is not None:
            rows = [
                row
                for row, entry in enumerate(entries)
                if isinstance(entry, dict)
                and entry.get("digest") == item.digest
                and (not project or entry.get("run") == item.run)
            ]
        else:
            keys = [(link[_ledger_files.REFERENCE], link.get("run")) for link in item.links]
            rows = [
                row
                for row, entry in enumerate(entries)
                if isinstance(entry, dict) and (entry.get("seq"), entry.get("run")) in keys
            ]
        if not rows:
            raise _ledger_report.ArgumentError(_not_found(item.what))
        if len(rows) > 1:
            raise _ledger_report.ArgumentError(
                f"{item.what} matches rows {', '.join(map(str, rows))}: the records hold "
                "copies of one run that differ. Pass a row number."
            )
        row = rows[0]
        if row in unreadable:
            raise _ledger_report.ArgumentError(f"Row {row} cannot be read, so it cannot be marked.")
        if row not in readable:
            raise _ledger_report.ArgumentError(
                f"Row {row} is left out by the filters, so it cannot be marked. Widen them, "
                "or pass the row number of a listed entry."
            )
        if readable[row].group == "failed":
            raise _ledger_report.ArgumentError(
                f"Row {row} is a call that failed. Pass the row number of a fit with a result."
            )
        if readable[row].group == "design":
            raise _ledger_report.ArgumentError(
                f"Row {row} is a design step (diagnose_design or lock), which estimates no "
                "effect, so it cannot be marked. Pass the fit behind the headline, and the "
                "design lock as lock=."
            )
        found[row] = found.get(row) or item.remark
    return list(found.items())


def _check_lock(lock: Any) -> None:
    """Raise for a ``lock`` that a report cannot use."""
    from diff_diff.design import _SUPPORTED_ESTIMATORS, DesignLock

    if not isinstance(lock, DesignLock):
        raise _ledger_report.ArgumentError(
            f"lock takes a DesignLock, not a {type(lock).__name__}. Read a lock file with "
            "DesignLock.from_json(text)."
        )
    try:
        lock._verify()
    except ValueError as exc:
        raise _ledger_report.ArgumentError(str(exc)) from None
    name = lock.estimator_name
    if not isinstance(name, str) or name not in _SUPPORTED_ESTIMATORS:
        raise _ledger_report.ArgumentError(
            f"The design lock names the estimator {name!r}, which is not one of "
            f"{', '.join(_SUPPORTED_ESTIMATORS)}."
        )
    kinds = {"label": str, "sha256": str, "params": dict, "estimator_kwargs": dict}
    wrong = [key for key, kind in kinds.items() if not isinstance(getattr(lock, key), kind)]
    if wrong or not (lock.estimand is None or isinstance(lock.estimand, str)):
        raise _ledger_report.ArgumentError(
            f"The design lock holds a value of the wrong type in {', '.join(wrong) or 'estimand'}."
        )


def _relation(lock: Any, entry: Dict[str, Any]) -> "_ledger_report.Relation":
    """How a successful fit relates to ``lock``; the first rule that applies counts."""
    from diff_diff.design import _call_differences

    made_by = entry.get("lock")
    if made_by is not None:
        if made_by["sha256"] == lock.sha256:
            return _ledger_report.Relation("locked", made_by["status"] or "")
        digest = made_by["sha256"]
        if entry["class_name"] != lock.estimator_name:
            return _ledger_report.Relation("another lock", digest)
        return _ledger_report.Relation(
            "another lock",
            digest,
            *_call_differences(lock, entry["params"], entry["arguments"]),
        )
    source, class_name = entry["source"], entry["class_name"]
    # Recorded before the entry named its lock. Such a fit can still be known not to
    # be this lock's: by its estimator, or by a setting.
    unnamed = source == "DesignLock.fit"
    if source != "fit" and not unnamed:
        return _ledger_report.Relation("function", source)
    if class_name != lock.estimator_name:
        return _ledger_report.Relation("another estimator", class_name)
    differs, unknown = _call_differences(lock, entry["params"], entry["arguments"])
    if unnamed and not differs:
        return _ledger_report.Relation("unknown lock")
    kind = "differs" if differs else "not comparable" if unknown else "same settings"
    return _ledger_report.Relation(kind, "", differs, unknown)


def _patterns(name: str, given: Any) -> List[str]:
    if given is None:
        return []
    texts = [given] if isinstance(given, str) else given
    if not isinstance(texts, (list, tuple)) or not all(isinstance(text, str) for text in texts):
        raise _ledger_report.ArgumentError(f"{name} must be text or a list of texts.")
    if not texts:
        raise _ledger_report.ArgumentError(f"{name} is an empty list; leave it out instead.")
    return list(texts)


def _matches(value: Any, patterns: List[str]) -> bool:
    """Whether ``value`` matches a pattern; only ``*`` and ``?`` are special."""
    return isinstance(value, str) and any(
        fnmatch.fnmatchcase(value, pattern.replace("[", "[[]")) for pattern in patterns
    )


def _since(given: Any) -> Optional[datetime]:
    if given is None:
        return None
    if isinstance(given, datetime):
        if given.utcoffset() is None:
            raise _ledger_report.ArgumentError(
                "since is a datetime without a time zone. Use datetime.now(timezone.utc), or "
                "ISO text, which is read as UTC."
            )
        return given
    try:
        return _ledger_report.parse_time(given)
    except (TypeError, ValueError):
        raise _ledger_report.ArgumentError(
            f"since must be a time such as 2026-01-31T09:00, not {given!r}."
        ) from None


class FitLedger:
    """
    Opt-in record of ``fit()`` calls, in a block or in a whole project.

    Use it as a context manager. Each estimator or diagnostic ``fit()``
    that your code calls inside the block adds one entry: the class, its
    parameters, a fingerprint of the data, the other arguments, the
    headline estimate (``att``, ``se``, ``t_stat``, ``p_value``,
    ``conf_int``; for event-study results the number of coefficients and,
    under ``coefficients``, each one's estimate, standard error, p-value and
    interval, keyed by event time (for another result whose ``att`` is an
    array, the estimates and a matching standard error, keyed by position);
    for diagnostics their scalar
    fields), and whether the call succeeded. Entries are
    hash-chained.

    Nothing is recorded unless you open a ledger or turn recording on for a
    project, and nothing is sent anywhere. A ledger opened with ``with``
    writes nothing to disk: :meth:`to_json` returns a string.

    For a project, call :meth:`project_on` once. Every Python process that
    runs in the project and imports diff-diff then records its fits to local
    files in ``.diff-diff/records``, and :meth:`from_project` reads them all.
    :meth:`project_off`, or ``DIFF_DIFF_LEDGER=off`` for one process, stops
    it.

    :meth:`report` returns a Markdown section that lists every entry with the
    settings in which the fits differ, for a write-up. With ``lock=`` it also
    says how they relate to a :class:`DesignLock`.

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
      returned table, with the arguments you passed to ``event_study`` and
      the coefficients of that table); and
      ``DesignLock.fit`` (one entry for the locked estimator, linked from
      both the reconciliation and its ``results``; ``lock`` holds the
      ``sha256`` of the lock and the ``status`` of its checks).
    - The two design steps, one entry per call: ``diagnose_design`` (the
      diagnosis's own ``data_sha256``, its shape, seed and ``alpha``, and a
      row per estimator with the size verdict, the rejection rate and the
      ``mde``) and ``DesignDiagnosisResults.lock`` (the ``sha256`` of the
      lock, its estimator, verdict and estimand). The ledger does not read
      their ``data``: a diagnosis promises not to use the rows from the first
      real adoption on. ``treated_units`` is recorded like any argument: a
      list or dict of up to 200 values as it is, a longer one or an array as a digest.
    - Robustness helpers, one entry per call, with what the call returned:
      ``HonestDiD.sensitivity_analysis``, ``breakdown_value`` and
      ``power_by_M``, ``sensitivity_plot``, ``PreTrendsPower.power_at`` and
      ``sensitivity_to_honest_did``, ``EfficientDiD.hausman_pretest``,
      ``TwoWayFixedEffects.decompose`` and the placebo helpers
      (``run_placebo_test``, ``run_all_placebo_tests``,
      ``placebo_timing_test``, ``placebo_group_test``, ``permutation_test``,
      ``leave_one_out_test``). ``source`` names the helper, ``class_name``
      the estimator it runs, and ``kind`` is ``"diagnostic"``. ``params`` is
      None for the functions, ``hausman_pretest`` and ``decompose``. The
      result holds ``fields`` (a single number under ``value``), ``grid`` (a
      row per ``M``, placebo test or compared horizon, the first 200), or both. A test
      that failed inside ``run_all_placebo_tests`` keeps the type of its
      error, not the message. The ``ax`` of ``sensitivity_plot`` is not
      recorded.
    - ``LinearRegression.fit()``. Its arrays (``X``, ``y``, weights, cluster
      ids) are recorded as digests, never as values, and its result as the
      number of coefficients and the estimate, standard error, p-value and
      confidence interval of the first 200, keyed by position, using the fit's
      ``alpha`` and the same degrees-of-freedom rules as
      :meth:`~diff_diff.linalg.LinearRegression.get_inference` without issuing
      extra warnings. It returns the object it was called on, so after a refit
      :meth:`entry_for` finds the latest entry.
    - Where a result passed to a fit came from. A result recorded earlier is
      named by its entry (``{"$from_entry": seq}``, in a project with its
      ``run``). One computed from it by ``aggregate()`` (such as
      ``CallawaySantAnnaResults.aggregate("event_study")``) is recorded with
      its content digest and, under ``derived_from``, that entry and the
      ``aggregate`` step ``via`` which it was computed, with its ``type``,
      ``weights`` and ``balance_e``. The entry is named even when the result
      ``aggregate`` was called on is gone by then
      (``fit(...).aggregate(...)``). The source must already have been
      recorded, in the ledger open in that context or the project, when
      ``aggregate`` ran: a fit recorded later, even one that returns it, is
      not named. An ``aggregate`` called while nothing
      records (no ledger open in that context, the project's recording off)
      is not traced: its result is recorded by digest only.
      ``WooldridgeDiDResults.aggregate`` changes the result itself: such a
      result is named by the latest entry that recorded it (its fit, or a
      fit that returned it) while its content is as that entry recorded it,
      and by digest only once anything has changed it. The coefficients of a table from
      ``aggregate()`` are recorded only where a fit returns it
      (``event_study``): a direct ``CallawaySantAnna``, ``SunAbraham`` or
      ``ImputationDiD`` fit keeps its scalar headline.
    - Failed calls, with ``status="error"``. The original exception is
      re-raised unchanged.

    What is not recorded:

    - Fits the library makes internally: bootstrap and jackknife refits,
      the replicates of ``diagnose_design``, of the rerun in ``lock`` and of
      ``simulate_power``, the fits inside
      a robustness helper (above), and the diagnostics ``DiagnosticReport``
      and ``BusinessReport`` run. A helper that library code calls is
      not recorded either.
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
      the block (``f = est.fit``; for ``a = results.aggregate``, the result
      is not traced).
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
    - For a ``with`` ledger (a project ledger covers every thread), fits in
      a thread or context that does not inherit the ledger: the ledger is held in a ``ContextVar``. ``contextvars.copy_context()``,
      asyncio tasks and ``asyncio.to_thread`` inherit it; plain
      ``threading.Thread`` workers do not on builds where threads start
      with an empty context. Fits that finish after the block exits are
      not recorded. A context copied while a fit is running (for example
      ``copy_context()`` inside your subclass's ``fit``) inherits the
      "fit in progress" state: a fit started in it while that fit is
      running counts as part of it for as long as it runs, even after that
      fit returns. Fits started in it once both have returned are
      recorded.

    Nothing is sent, and for a ``with`` ledger nothing is written, by
    diff-diff's own code. To record an unusual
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

    Python 3.11, and wrapped classes: while a ledger is open anywhere in
    the process (any thread), a wrapped ``fit`` is called through extra
    frames of this module (two while the call is recorded or counted past
    the entry limit, one otherwise), and where every ``fit`` is wrapped, so
    is the ``aggregate`` method that the staggered results classes share
    (one extra frame). A
    warning's ``stacklevel`` counts frames up from where it is raised, so a
    count that crosses them lands that many frames short: one that ends on
    them is attributed to this module, not to your code (warning filters
    scoped by module stop matching it and once-per-location deduplication
    merges call sites), and one that passes them names a frame below the one
    it names without a ledger. Most often
    that is ``stacklevel=2`` in a wrapped ``fit`` itself (a library ``fit``
    called through ``super().fit(...)`` included, where library classes are
    wrapped too), or a warning that ``aggregate()`` raises for its caller
    (``stacklevel=2`` inside it, or a helper's larger count, such as the
    cluster-jackknife caveats of ``CallawaySantAnnaResults.aggregate``). A
    count that stays below every wrapper frame, such as the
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
        # A project ledger: one record per file, and no _links.
        self._runs: Optional[List[Any]] = None
        from diff_diff import __version__

        self._static_header: Dict[str, Any] = {
            "schema_version": _SCHEMA_VERSION,
            "diff_diff_version": __version__,
            "pandas_version": pd.__version__,
            "fingerprint_algorithm": _FINGERPRINT_ALGORITHM,
        }

    # -- project ------------------------------------------------------------

    @classmethod
    def project_on(
        cls, path: "Optional[Union[str, os.PathLike[str]]]" = None, shared: Optional[bool] = None
    ) -> str:
        """
        Turn recording on for a project and return its folder.

        From then on every Python process that runs in the project and imports
        diff-diff adds its fits to ``.diff-diff/records``, and this process
        does too. Nothing leaves the machine. Call it once; the setting is
        saved in ``.diff-diff/config.json``.

        Parameters
        ----------
        path : str or path-like, optional
            The project folder. By default the project that this process runs
            in, or, when there is none yet, the root of the git checkout (the
            main one for a worktree), else the working directory.
        shared : bool, optional
            False keeps the setting out of git, so a colleague's clone is not
            recorded. True lets git track the setting, never the records. By
            default an existing project keeps what it has and a new one is
            not shared.
        """
        # While another thread delivers the notice, recording cannot move here:
        # say so before the setting or the child processes' variable changes.
        with _INSTALL_LOCK:
            delivering = _NOTICE_OWNER not in (None, threading.get_ident())
        if delivering:
            raise RuntimeError(_NOTICE_IN_FLIGHT)
        undo: List[Callable[[], None]] = []
        project = _ledger_files.turn_on(path, shared, undo)
        if _ledger_files.variable_is_off():
            _ledger_files.say(
                f"recording is on for {project.root}, but not in this process "
                f"({_ledger_files.VARIABLE} is off)"
            )
        else:
            try:
                _record_project(project, follow=path is not None)
            except RuntimeError:
                # Refused (another thread, or the notice's own handler, is
                # delivering the notice): the setting goes back as it was.
                for restore in undo:
                    restore()
                raise
            if not _ledger_files._HOLDING:
                _ledger_files.release()
        return project.root

    @classmethod
    def project_off(cls, path: "Optional[Union[str, os.PathLike[str]]]" = None) -> None:
        """
        Turn recording off for a project, also in processes that are running.

        The records are kept; :meth:`from_project` still reads them. Raises
        ``FileNotFoundError`` when there is no project ledger.
        """
        project = _ledger_files.turn_off(path)
        _unfollow(project)

    @classmethod
    def from_project(cls, path: "Optional[Union[str, os.PathLike[str]]]" = None) -> "FitLedger":
        """
        Load every fit recorded in a project, from all its processes.

        The ledger is read-only and holds what was recorded up to now. Raises
        ``FileNotFoundError`` when there is no project ledger.
        """
        from diff_diff import __version__

        runs = _ledger_files.read_runs(_ledger_files.require(path))
        header: Dict[str, Any] = {
            "kind": "project",
            "schema_version": _SCHEMA_VERSION,
            "diff_diff_version": __version__,
            "n_runs": len(runs),
        }
        header["digest"] = _ledger_files.header_digest(header, runs)
        return cls._of_project(header, runs)

    @classmethod
    def _of_project(cls, header: Dict[str, Any], runs: List[Any]) -> "FitLedger":
        ledger = cls()
        ledger._runs = runs
        ledger._entries = _ledger_files.entries_of(_ledger_files.distinct_runs(runs)[0])
        ledger._stored_header = dict(header)
        ledger._read_only = True
        ledger._closed = True
        return ledger

    # -- context ----------------------------------------------------------

    def __enter__(self) -> "FitLedger":
        if self._read_only:
            raise RuntimeError(
                "A ledger loaded with from_json or from_project is read-only and cannot record."
            )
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

    def _append(self, entry: Dict[str, Any], links: List[Any]) -> Optional[int]:
        """Append ``entry`` linked to ``links``; its seq, or None if the
        ledger takes no entries."""
        with self._lock:
            if self._closed or self._read_only:
                return None
            seq = entry["seq"] = len(self._entries)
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
        return seq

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
        if obj is None:  # what a reference to a collected object gives
            return None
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
        """The latest entry whose fit or robustness helper returned ``obj`` (a
        copy), or None."""
        if isinstance(obj, np.ndarray):  # linked for report() only (_fitted_states)
            return None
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
        """Header and entries as plain JSON data (for a project: header and runs)."""
        if self._runs is not None:
            return {"header": self._header(), "runs": copy.deepcopy(self._runs)}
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
        payload = json.loads(text, object_pairs_hook=_ledger_files.unique_keys)
        header = payload.get("header") if isinstance(payload, dict) else None
        content = "runs" if isinstance(header, dict) and header.get("kind") else "entries"
        if not isinstance(payload, dict) or "header" not in payload or content not in payload:
            raise ValueError(f"Not a FitLedger export: expected 'header' and {content!r}.")
        if not isinstance(header, dict) or not isinstance(payload[content], list):
            raise ValueError(
                f"Not a FitLedger export: 'header' must be an object and {content!r} an array."
            )
        version = str(header.get("schema_version", ""))
        if version.split(".")[0] != _SCHEMA_VERSION.split(".")[0]:
            raise ValueError(
                f"This ledger has schema version {version!r}; this diff-diff reads "
                f"{_SCHEMA_VERSION!r}."
            )
        if content == "runs":
            if not all(
                isinstance(run, dict)
                and isinstance(run.get("lines"), list)
                and type(run.get("size")) is int
                for run in payload["runs"]
            ):
                raise ValueError(
                    "Not a FitLedger export: each of 'runs' must hold 'lines' and a 'size'."
                )
            return cls._of_project(header, payload["runs"])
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
            otherwise a short reason naming the first problem. For a project
            that includes a file that another one names and that is gone or
            shorter. A file without an end line is not a problem: its process
            is still running, or was killed.
        """
        if self._runs is not None:
            return _ledger_files.verify(self._header(), self._runs)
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
        dict (None for estimators). ``coefficients`` holds a vector result's
        per-coefficient columns as a dict of lists (``key``, ``estimate``,
        and where recorded ``se``, ``p_value``, ``conf_int_lower``,
        ``conf_int_upper``), else None. ``grid`` holds the rows of a
        sensitivity grid, placebo battery or Hausman pretest as a dict: ``n``, the number of
        rows, and ``columns``, a dict of lists with the first 200; else None.

        For a project, rows are in time order, ``seq`` counts within a
        ``run`` (one file), and ``process``, ``script``, ``label`` and
        ``session`` say where the fit ran; they are empty otherwise.
        """
        starts = {
            _ledger_files.run_id(run): _ledger_files.start_of(run) for run in self._runs or []
        }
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
            start = starts.get(str(entry.get("run")), {})
            session = start.get("session")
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
                    "coefficients": result.get("coefficients"),
                    "grid": result.get("grid"),
                    "data_fingerprint": fingerprint,
                    "n_rows": n_rows,
                    "error": decoded.get("error"),
                    "recorder_error": decoded.get("recorder_error"),
                    "process": start.get("process"),
                    "run": entry.get("run"),
                    "script": start.get("script"),
                    "label": start.get("label"),
                    "session": session.get("id") if isinstance(session, dict) else None,
                }
            )
        columns = [
            "seq", "recorded_at", "class_name", "source", "status", "kind", "att", "se",
            "t_stat", "p_value", "conf_int_lower", "conf_int_upper", "n_coefficients",
            "result_fields", "coefficients", "grid",
            "data_fingerprint", "n_rows", "error", "recorder_error",
            "process", "run", "script", "label", "session",
        ]  # fmt: skip
        return pd.DataFrame(rows, columns=columns)

    def report(
        self,
        presented: Any = NOT_SUPPLIED,
        derivation: Optional[str] = None,
        *,
        label: "Optional[Union[str, List[str]]]" = None,
        script: "Optional[Union[str, List[str]]]" = None,
        since: "Optional[Union[str, datetime]]" = None,
        lock: "Optional[DesignLock]" = None,
    ) -> str:
        """
        A Markdown section that lists every recorded entry, for a write-up.

        It shows the settings in which the fits differ, the data and the
        results of each, robustness checks and failed calls, and what the list
        can miss. Equal fits share one row. Nothing is written anywhere and no
        fit is recorded.

        Parameters
        ----------
        presented : result, entry, int, or list of these, optional
            The fits (or checks) behind the headline, marked in the section.
            A result object must have been recorded in this ledger, or for a
            project by this process; a result of ``aggregate()`` stands for
            the fit it came from. An entry comes from :attr:`entries`. A
            number is a row: the position in :attr:`entries`, from 0.
        derivation : str, optional
            How the headline was computed from ``presented``. Printed as the
            author's statement, which the ledger does not check.
        label, script : str or list of str, optional
            For a project: only fits whose label or script matches. ``*`` and
            ``?`` are wildcards.
        since : str or datetime, optional
            Only fits recorded at this time or later. Text is ISO format, and
            UTC when it names no offset. A ``datetime`` needs a time zone.
        lock : DesignLock, optional
            The design lock of the study. The section then says which entry is
            the locked analysis, how many other fits were recorded before and
            after the lock was made, which of them have the locked settings,
            and in which settings a presented fit differs. Settings are
            compared as recorded; data and realized design are not (see
            :meth:`DesignLock.reconcile`). An estimator is known by its class
            name, so a subclass of the same name is not told apart. The order
            of entries is not proof of when the design was fixed.

        Returns
        -------
        str
            The section. With a filter it says how many entries are left out.
            An entry that cannot be read is listed as such.

        Raises
        ------
        ValueError
            For an argument that cannot be used, such as an object that is
            not recorded here, a fit that the filters leave out, or a lock
            that was edited.
        """
        return self._report_text(presented, derivation, label, script, since, lock=lock)

    def _report_text(
        self,
        presented: Any,
        derivation: Optional[str],
        label: Any,
        script: Any,
        since: Any,
        status: Union[None, str, object] = NOT_SUPPLIED,
        lock: Any = None,
    ) -> str:
        """The section; the command line passes the result of ``verify()`` it
        already has as ``status``."""
        if lock is not None:
            _check_lock(lock)
        # Looked up before the entries are read, so that none is missing there.
        wanted = [] if presented is NOT_SUPPLIED else self._presented(presented)
        if derivation is not None:
            if not isinstance(derivation, str) or not derivation.strip():
                raise _ledger_report.ArgumentError("derivation must be a sentence, as text.")
            if not wanted:
                raise _ledger_report.ArgumentError(
                    "derivation needs presented: the fits the headline was computed from."
                )
            derivation = " ".join(derivation.splitlines()).strip()
        patterns = {"label": _patterns("label", label), "script": _patterns("script", script)}
        if self._runs is None and any(patterns.values()):
            raise _ledger_report.ArgumentError(
                "label and script select fits of a project ledger; the entries of a "
                "'with' ledger have neither."
            )
        earliest = _since(since)
        entries = self.entries
        readable: Dict[int, Any] = {}
        every: Dict[int, Any] = {}  # the readable entries, whatever the filters
        unreadable: List[int] = []
        starts: Dict[str, List[Dict[str, Any]]] = {}
        for run in self._runs or []:
            starts.setdefault(_ledger_files.run_id(run), []).append(_ledger_files.start_of(run))
        for row, entry in enumerate(entries):
            try:
                found = _ledger_report.read(entry, row)
                late = earliest is None or _ledger_report.when(entry) >= earliest
            except _ledger_report.UNREADABLE:
                unreadable.append(row)
                continue
            every[row] = found
            held = starts.get(str(entry.get("run")), [])
            if late and all(
                any(_matches(start.get(name), given) for start in held)
                for name, given in patterns.items()
                if given
            ):
                readable[row] = found
        filters = [
            f"{name} {' or '.join(_ledger_report.code(text) for text in given)}"
            for name, given in patterns.items()
            if given
        ]
        if earliest is not None:
            filters.append(f"recorded since {_ledger_report.code(earliest.isoformat())}")
        lines_unread, notes, sound = self._report_notes(status)
        return _ledger_report.section(
            entries,
            set(readable),
            unreadable,
            readable,
            lines_unread,
            _marked(wanted, entries, readable, set(unreadable), self._runs is not None),
            derivation,
            filters,
            notes,
            sound and not unreadable,
            (
                None
                if lock is None
                else _ledger_report.Locked(
                    sha256=lock.sha256,
                    estimator=lock.estimator_name,
                    label=lock.label,
                    estimand=lock.estimand,
                    every=every,
                    relations={
                        row: _relation(lock, entries[row])
                        for row, item in every.items()
                        if item.group == "fit"
                    },
                    project=self._runs is not None,
                )
            ),
        )

    def _presented(self, presented: Any) -> "List[_Wanted]":
        """What each presented item points to; no entry is read yet."""
        items = presented if isinstance(presented, (list, tuple)) else [presented]
        if not items:
            raise _ledger_report.ArgumentError("presented is an empty list; leave it out instead.")
        wanted: List[_Wanted] = []
        for item in items:
            if item is None:
                raise _ledger_report.ArgumentError(
                    "presented holds None, which is what entry_for() gives for an object it "
                    "does not know. Pass the row number of the entry instead."
                )
            if isinstance(item, (int, np.integer)) and not isinstance(item, (bool, np.bool_)):
                wanted.append(_Wanted(f"row {int(item)}", row=int(item)))
            elif isinstance(item, (str, bool, np.bool_, float, np.floating)):
                raise _ledger_report.ArgumentError(
                    f"presented takes a result, an entry or a row number, not {item!r}. For a "
                    "helper that returned a number, pass the row number of its entry."
                )
            elif isinstance(item, dict):
                if not isinstance(item.get("digest"), str) or "seq" not in item:
                    raise _ledger_report.ArgumentError(
                        "presented holds a dict that is not a ledger entry. Pass an item of "
                        "entries, its row number, or the results in the dict."
                    )
                wanted.append(_Wanted("that entry", digest=item["digest"], run=item.get("run")))
            else:
                wanted.append(self._presented_object(item))
        return wanted

    def _presented_object(self, obj: Any) -> "_Wanted":
        """The entry that recorded ``obj``, or the fit that ``aggregate()``
        computed it from."""
        what = f"the {type(obj).__name__}"
        if isinstance(obj, np.ndarray):
            raise _ledger_report.ArgumentError(_not_found(what))
        if isinstance(obj, LinearRegression):
            state = _fitted_states([obj])
            if not state:
                raise _ledger_report.ArgumentError(_not_found(what))
            obj = state[0]
        targets: List[Tuple[Any, Optional[Dict[str, Any]]]] = []
        if self._runs is None:
            seq = self._seq_for(obj)
            targets.append((self, None if seq is None else {_ledger_files.REFERENCE: seq}))
        else:
            # Every project this process recorded to: it can have moved on.
            with _PROJECT_LOCK:
                recorders = list(_RECORDERS.values())
            targets.extend((recorder, recorder.links.get(obj)) for recorder in recorders)
        links: List[Dict[str, Any]] = []
        remark = ""
        for target, link in targets:
            if link is not None:
                links.append(link)
                remark = _changed_since(obj, target, link) or remark
        if not links:
            derivation = _derivation(obj)
            if derivation is not None:
                held = [target for target, _link in targets]
                links = [
                    dict(link)
                    for reference, link in derivation[1]
                    if any(reference() is target for target in held)
                ]
                remark = f"through {_ledger_report.via_text([derivation[0]])}"
        if not links:
            raise _ledger_report.ArgumentError(_not_found(what))
        return _Wanted(what, links=links, remark=remark)

    def _report_notes(self, status: Union[None, str, object]) -> Tuple[List[str], List[str], bool]:
        """(lines of record files that are no entry, what the list can miss,
        whether every check of the records passed). Never raises: records can
        have been edited."""
        code = _ledger_report.code
        lines: List[str] = []
        sound = True
        notes = [
            "Only work done through diff-diff while recording was on is listed. Results from "
            "other packages or from other code are not."
        ]

        def damaged() -> None:
            nonlocal sound
            sound = False
            text = "Some checks of the records could not be made, because a record is damaged."
            if text not in notes:
                notes.append(text)

        def count(n: int, one: str, several: str) -> None:
            if n:
                notes.append(f"{n} {one if n == 1 else several}")

        try:
            if status is NOT_SUPPLIED:
                status = self.verify()
            if status is not None:
                sound = False
                notes.append(f"The records do not verify: {code(str(status))}.")
        except _ledger_report.UNREADABLE:
            damaged()
        if self._runs is None:
            with self._lock:
                errors = self._recorder_errors
            if not self._closed and self._entered:
                notes.append("The ledger is still open: later fits are not in this list.")
        else:
            errors = 0
            try:
                changed = []
                for run in self._runs:  # also copies that add no entry
                    name = code(str(run.get("file", "")))
                    for index, line in enumerate(run["lines"]):
                        if not isinstance(line, dict) or line.get("line") not in (
                            "start",
                            "entry",
                            "limit",
                            "end",
                        ):
                            lines.append(f"{name}, line {index + 1}")
                        elif status is not None and not _ledger_files.unchanged(line):
                            changed.append(f"{name}, line {index + 1}")
                runs = _ledger_files.distinct_runs(self._runs)[0]
                for run in runs:
                    if run.get("cut_off"):
                        sound = False
                        name = code(str(run.get("file", "")))
                        notes.append(f"The last line of {name} is incomplete.")
                if changed:
                    sound = False
                    notes.append(f"Changed after they were recorded: {'; '.join(changed)}.")
                seen = _ledger_files.overview(runs)
                errors = seen.recorder_errors
                if seen.over_limit:
                    least = "At least " if seen.over_unknown else ""
                    count_text = f"{seen.over_limit} fit{'s' * (seen.over_limit != 1)}"
                    verb = "was" if seen.over_limit == 1 else "were"
                    notes.append(
                        f"{least}{count_text} past the entry limit of a process {verb} not "
                        "recorded."
                    )
                count(
                    seen.lost,
                    "fit could not be written to the records.",
                    "fits could not be written to the records.",
                )
                count(
                    seen.not_closed,
                    "process has not closed its records: it is still running, or was stopped.",
                    "processes have not closed their records: they are still running, or were "
                    "stopped.",
                )
                sound = sound and not seen.not_started
                count(
                    seen.not_started,
                    "record file holds no readable first line.",
                    "record files hold no readable first line.",
                )
            except _ledger_report.UNREADABLE:
                damaged()
            missing = [f"Missing from the records: {code(text)}." for text in self._missing()]
            sound = sound and not missing
            notes.extend(missing)
        count(
            errors,
            "fit was recorded only in part, or left no entry (a recorder error).",
            "fits were recorded only in part, or left no entry (recorder errors).",
        )
        if self._runs is not None and len(notes) > 1:
            notes.append("These notes cover the whole project, whatever the filters.")
        return lines, notes, sound and not lines

    def summary(self) -> str:
        """A short text summary of the ledger."""
        return self._summary_text(str)

    def _summary_text(
        self, show: Callable[[str], str], status: Union[None, str, object] = NOT_SUPPLIED
    ) -> str:
        """The summary, with ``show`` applied to each text read from the record
        files (scripts, labels, missing files, the verification result); the
        command line passes one that removes control characters, and the
        result of ``verify()`` it already has as ``status``."""
        entries = self.entries
        n_estimator = sum(1 for e in entries if e.get("kind") == "estimator")
        n_design = sum(1 for e in entries if _ledger_report.is_design_step(e))
        n_diagnostic = sum(1 for e in entries if e.get("kind") == "diagnostic") - n_design
        n_error = sum(1 for e in entries if e.get("status") == "error")
        with self._lock:
            counted = self._recorder_errors
        # The counter also covers failures that left no entry at all.
        n_recorder = max(counted, sum(1 for e in entries if "recorder_error" in e))
        n_data = len({str(meta.get("fingerprint")) for e in entries for meta in _entry_data(e)})
        if status is NOT_SUPPLIED:
            status = self.verify()
        where: List[str] = []
        if self._runs is not None:
            distinct = _ledger_files.distinct_runs(self._runs)[0]
            seen = _ledger_files.overview(distinct)
            n_recorder = seen.recorder_errors
            where = [
                f"  processes:         {seen.processes} ({seen.not_closed} not closed)",
                f"  scripts:           {', '.join(show(str(s)) for s in seen.scripts) or '-'}",
                f"  labels:            {', '.join(show(str(s)) for s in seen.labels) or '-'}",
                "  not recorded:      "
                + ("at least " if seen.over_unknown else "")
                + f"{seen.over_limit} over the limit, {seen.lost} not written",
            ]
            if seen.not_started:
                where.append(f"  empty files:       {seen.not_started}")
            where.extend(f"  missing:           {show(text)}" for text in self._missing())
        lines = [
            "FitLedger" if self._runs is None else "FitLedger (project)",
            f"  entries recorded:  {len(entries)}",
            f"    estimators:      {n_estimator}",
            f"    diagnostics:     {n_diagnostic}",
            *([f"    design steps:    {n_design}"] if n_design else []),
            f"    failed:          {n_error}",
            *where,
            f"  distinct datasets: {n_data}",
            f"  recorder errors:   {n_recorder}",
            f"  chain:             {'intact' if status is None else show(str(status))}",
        ]
        if not self._closed and self._entered:
            lines.append("  (still open)")
        return "\n".join(lines)

    def _missing(self) -> List[str]:
        try:
            return _ledger_files.missing_files(self._runs or [])
        except (AttributeError, KeyError, TypeError, ValueError):
            return []  # verify() names the malformed line

    def __repr__(self) -> str:
        state = "read-only" if self._read_only else ("closed" if self._closed else "open")
        return f"FitLedger({len(self._entries)} entries, {state})"
