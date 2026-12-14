"""Opt-in, in-memory record of the ``fit()`` calls made inside a block.

:class:`FitLedger` keeps one entry per estimator or diagnostic ``fit()`` that
user code calls while the block is open: the class, its parameters, a
fingerprint of the data, the other arguments, and the headline result. The
entries are hash-chained, so editing, deleting, reordering or truncating them
after export is detected by :meth:`FitLedger.verify`.

Nothing is recorded unless a ledger is entered. Nothing is written to disk or
sent anywhere: :meth:`FitLedger.to_json` returns a string and the caller
decides where it goes.

Mechanism. While at least one ledger is open anywhere in the process, the
``fit`` method of every :class:`~diff_diff._base.BaseEstimator` subclass is
replaced by a thin wrapper; the last ledger to close restores the originals,
so the default path (no ledger) is untouched. The wrapper records a call only
when the ledger is active in the current context (a ``ContextVar``) and the
caller is user code: fits that the library makes internally (bootstrap and
jackknife refits, ``diagnose_design`` placebo draws, ``simulate_power``
replicates, sensitivity grids, placebo helpers, report diagnostics) are not
specifications and are not recorded. A few library functions that are plain
aliases for one user fit (``compute_honest_did``, ``compute_pretrends_power``,
``compute_mdv``) and ``DesignLock.fit`` record explicitly through
:class:`_user_fit`.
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
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from pandas.util import hash_array, hash_pandas_object

from diff_diff import _base
from diff_diff._base import BaseEstimator
from diff_diff.results_base import BaseResults, Diagnostic

__all__ = ["FitLedger"]

_SCHEMA_VERSION = "1.0"
_FINGERPRINT_ALGORITHM = "pandas-rowhash-v1"

# Active ledger of the current context; whether a recorded or library-made fit
# is in progress in this context; the pending explicit-record marker.
_ACTIVE: "ContextVar[Optional[FitLedger]]" = ContextVar("diff_diff_fit_ledger", default=None)
_BUSY: "ContextVar[bool]" = ContextVar("diff_diff_fit_ledger_busy", default=False)
_MARKER: "ContextVar[Optional[_user_fit]]" = ContextVar("diff_diff_fit_ledger_marker", default=None)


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
        signature = inspect.signature(init)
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
    if isinstance(result, BaseResults):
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

    def __init__(self, ledger: "FitLedger", estimator: Any, source: str) -> None:
        self.ledger = ledger
        self.class_name = type(estimator).__name__
        self.source = source
        self.params: Any = None
        self.arguments: Any = None
        self.recorder_errors: List[str] = []

    def snapshot(
        self, original: Callable[..., Any], estimator: Any, args: Any, kwargs: Any
    ) -> None:
        """Record parameters and arguments before the call (never raises)."""
        try:
            params = estimator.get_params()
            self.params = {str(k): _value_record(v) for k, v in params.items()}
        except Exception as exc:  # noqa: BLE001
            self.recorder_errors.append(_error_text(exc))
        try:
            bound = inspect.signature(original).bind(estimator, *args, **kwargs)
        except TypeError:
            self.arguments = {"<unbound>": True}
        except Exception as exc:  # noqa: BLE001
            self.recorder_errors.append(_error_text(exc))
        else:
            arguments: Dict[str, Any] = {}
            items = list(bound.arguments.items())[1:]
            for name, value in items:
                try:
                    if isinstance(value, dict) and (
                        inspect.signature(original).parameters[name].kind
                        is inspect.Parameter.VAR_KEYWORD
                    ):
                        for key, item in value.items():
                            arguments[str(key)] = _argument_record(item, self.ledger)
                    else:
                        arguments[name] = _argument_record(value, self.ledger)
                except Exception as exc:  # noqa: BLE001
                    arguments[name] = _Gap(type(value).__name__)
                    self.recorder_errors.append(f"{name}: {_error_text(exc)}")
            self.arguments = arguments
        try:
            for label, record in (("params", self.params), ("arguments", self.arguments)):
                self.recorder_errors.extend(_unrecorded(record, label, []))
        except Exception as exc:  # noqa: BLE001
            self.recorder_errors.append(_error_text(exc))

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


def _record_call(
    ledger: "FitLedger",
    marker: Optional["_user_fit"],
    original: Callable[..., Any],
    estimator: Any,
    args: Any,
    kwargs: Any,
) -> Any:
    source = "fit"
    if marker is not None:
        marker.consumed = True
        source = marker.source
    pending: Optional[_Pending] = None
    try:
        pending = _Pending(ledger, estimator, source)
        pending.snapshot(original, estimator, args, kwargs)
    except Exception:  # noqa: BLE001
        ledger._note_recorder_error()
    token = _BUSY.set(True)
    try:
        result = original(estimator, *args, **kwargs)
    except BaseException as exc:
        # Includes KeyboardInterrupt: an attempt that did not finish is still
        # an attempt.
        _BUSY.reset(token)
        _finish(ledger, marker, pending, None, exc)
        raise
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
    @functools.wraps(original)
    def fit(self: Any, *args: Any, **kwargs: Any) -> Any:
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
            return original(self, *args, **kwargs)
        ledger = _ACTIVE.get()
        if ledger is None or ledger._closed or _BUSY.get():
            return original(self, *args, **kwargs)
        marker = _MARKER.get()
        if marker is not None and marker.consumed:
            marker = None
        if marker is None:
            try:
                caller = sys._getframe(1).f_globals.get("__name__", "")
            except Exception:  # noqa: BLE001
                caller = ""
            if _is_library(caller):
                token = _BUSY.set(True)
                try:
                    return original(self, *args, **kwargs)
                finally:
                    _BUSY.reset(token)
        return _record_call(ledger, marker, original, self, args, kwargs)

    _WRAPPERS[fit] = weakref.ref(original)
    return fit


# ---------------------------------------------------------------------------
# Installing the wrappers while any ledger is open
# ---------------------------------------------------------------------------

_ATTRIBUTION_WARNING = (
    "FitLedger is open: until the last open ledger closes, warnings raised "
    "inside any diff-diff estimator's fit() (in every thread) are attributed "
    "to diff_diff/fit_ledger.py instead of your code, so warning filters "
    "limited to a module (filterwarnings(..., module=...)) do not match them "
    "and an 'error' filter of that kind will not stop the fit. Filters on "
    "category or message are unaffected."
)

_STALE_WARNING = (
    "A fit method saved while a FitLedger was open (e.g. f = estimator.fit) "
    "was called after the last ledger closed. It still goes through the "
    "ledger's wrapper, so warnings raised inside it are attributed to "
    "diff_diff/fit_ledger.py and module-scoped warning filters do not match "
    "them. Look the method up again (estimator.fit) to call the original."
)

# Wrappers currently installed on a class. Cleared only after the last close
# has restored every class, so a wrapper still in place is never "stale".
_LIVE: "set[Callable[..., Any]]" = set()

# Never held while user-reachable code runs (see _install), except a metaclass
# __setattr__ run by the fit assignments; re-entrant so such a metaclass can
# define or patch classes itself.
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
    """``BaseEstimator.__init_subclass__`` hook: wrap classes defined while open.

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
            pair = _patch(cls)
        except Exception:  # noqa: BLE001 - never break a class definition
            return
        if pair is not None:
            _INSTALLED[cls] = pair
            _LIVE.add(pair[1])


def _install() -> None:
    """Install the wrappers on the first open ledger; count every open.

    Invariants: no user-reachable code runs while ``_INSTALL_LOCK`` is held
    (except a metaclass ``__setattr__`` on an estimator subclass, run by the
    ``fit`` assignments; tracked in TODO.md);
    no open waits for the opening notice; and no wrapper is in place until
    the notice has been delivered. The notice goes through ``warnings.warn``,
    which can call warning filters, ``showwarning`` and logging handlers
    (they can take their own locks, and on CPython 3.14 the warnings module
    holds its own lock while they run), so it is issued with the install lock
    released, by the one thread that reserved it. While it is in flight,
    every other open, from any thread and from the notice's own handlers,
    raises ``RuntimeError`` at once: it neither waits on locks the delivery
    holds nor installs wrappers before the notice is out. If the notice
    raises (an "error" filter, a failing handler), nothing is installed, and
    the next first open delivers it again (see ``_deliver_notice``).
    """
    global _INSTALL_COUNT, _NOTICE_OWNER
    with _INSTALL_LOCK:
        if _NOTICE_OWNER is not None:
            raise RuntimeError(_NOTICE_IN_FLIGHT)
        if _INSTALL_COUNT > 0:
            _INSTALL_COUNT += 1
            return
        _NOTICE_OWNER = threading.get_ident()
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
        for cls in _all_subclasses(BaseEstimator):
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


def _remove() -> None:
    global _INSTALL_COUNT, _PATCHED
    with _INSTALL_LOCK:
        _INSTALL_COUNT = max(_INSTALL_COUNT - 1, 0)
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
    """

    def __init__(
        self,
        source: str,
        *,
        buffer: bool = False,
        class_name: Optional[str] = None,
        params: Any = None,
        arguments: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.source = source
        self.arguments = arguments
        self.buffer = buffer
        self.class_name = class_name
        self.params = params
        self.consumed = False
        self.held: Optional[Tuple[Dict[str, Any], List[Any]]] = None
        self.armed = False
        self._ledger: Optional[FitLedger] = None
        self._links: List[Any] = []
        self._token: Optional[Token] = None
        try:
            ledger = _ACTIVE.get()
            if ledger is not None and not ledger._closed and not _BUSY.get():
                caller = sys._getframe(2).f_globals.get("__name__", "")
                if not _is_library(caller):
                    self.armed = True
                    self._ledger = ledger
        except Exception:  # noqa: BLE001
            self.armed = False

    def __enter__(self) -> "_user_fit":
        if self.armed:
            self._token = _MARKER.set(self)
        return self

    def link(self, obj: Any) -> None:
        if self.armed:
            self._links.append(obj)

    def _argument_records(self, ledger: "FitLedger") -> Any:
        """The helper's own arguments, for an entry made before any fit ran."""
        if self.arguments is None:
            return None
        try:
            return {
                str(name): _argument_record(value, ledger) for name, value in self.arguments.items()
            }
        except Exception:  # noqa: BLE001
            return {"<unbound>": True}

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
                    "arguments": self._argument_records(ledger),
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
      ``compute_pretrends_power`` and ``compute_mdv`` (one entry each); and
      ``DesignLock.fit`` (one entry for the locked estimator, linked from
      both the reconciliation and its ``results``).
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
    - ``LinearRegression`` and ``SieveLearner`` fits (utilities, not
      diff-diff estimators), and a ``fit`` defined as a classmethod or
      staticmethod on your own subclass.
    - A bound method captured before the block (``f = est.fit``).
    - Work done outside diff-diff (other packages, hand-written code).
    - Fits in a thread or context that does not inherit the ledger: the
      ledger is held in a ``ContextVar``. ``contextvars.copy_context()``,
      asyncio tasks and ``asyncio.to_thread`` inherit it; plain
      ``threading.Thread`` workers do not on builds where threads start
      with an empty context. Fits that finish after the block exits are
      not recorded. A context copied while a fit is running (for example
      ``copy_context()`` inside your subclass's ``fit``) inherits the
      "fit in progress" state, so its fits count as part of that fit.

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

    While a ledger is open anywhere in the process (any thread), warnings
    raised inside ``fit`` are attributed to the recording wrapper, not to the
    caller: warning filters scoped by module stop matching them and
    once-per-location deduplication merges call sites. Attribution returns
    to normal when the last ledger closes, except for a ``fit`` method saved
    inside the block (``f = est.fit``): it keeps the wrapper, and calling it
    after the last ledger closes issues a ``UserWarning`` saying so.
    """

    def __init__(self) -> None:
        self._entries: List[Dict[str, Any]] = []
        self._links: List[List["weakref.ref[Any]"]] = []
        self._lock = threading.Lock()
        self._entered = False
        self._closed = False
        self._read_only = False
        self._token: Optional[Token] = None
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
            _install()
        except BaseException:
            with self._lock:
                self._entered = False
            raise
        self._token = _ACTIVE.set(self)
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        with self._lock:
            self._closed = True
        try:
            if self._token is not None:
                try:
                    _ACTIVE.reset(self._token)
                except ValueError:
                    # Closed from another context (its token belongs to the
                    # context it was opened in): clear this context's slot
                    # only if it holds this ledger, never another open one.
                    if _ACTIVE.get() is self:
                        _ACTIVE.set(None)
        finally:
            _remove()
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
        with self._lock:
            self._recorder_errors += 1
        self._warn_once()

    def _warn_once(self) -> None:
        if self._warned:
            return
        self._warned = True
        try:
            warnings.warn(
                "FitLedger could not record part of a fit (see the entry's "
                "'recorder_error', or summary() for a fit that left no entry). "
                "The fit itself was not affected.",
                UserWarning,
                stacklevel=2,
            )
        except Exception:  # noqa: BLE001 - never replace the fit's own outcome
            pass

    def _seq_for(self, obj: Any) -> Optional[int]:
        with self._lock:
            for seq, refs in enumerate(self._links):
                for ref in refs:
                    if ref() is obj:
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
        """The entry whose fit returned ``obj`` (a copy), or None."""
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
            arguments = entry.get("arguments")
            for value in (arguments.values() if isinstance(arguments, dict) else ()):
                meta = _frame_meta(value)
                if meta is not None:
                    fingerprint = meta.get("fingerprint")
                    n_rows = meta.get("n_rows")
                    break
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
        n_data = len(
            {
                str(meta.get("fingerprint"))
                for e in entries
                if isinstance(e.get("arguments"), dict)
                for meta in map(_frame_meta, e["arguments"].values())
                if meta is not None
            }
        )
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
