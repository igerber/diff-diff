"""Records which estimation calls an agent's Python code makes (evaluation only).

This file is copied into the evaluation venv's site-packages, together with
``roster.json``, and started by a ``.pth`` file. It is never part of diff-diff:
nothing here ships in the wheel, and it writes only to the local log folder of
one evaluation run.

It is inactive unless ``ANALYSIS_SESSION`` names a session. The log folder is
``<venv parent>/<session>/log`` (or the variable's value, when that is an
absolute path). When the last hex digit of the session's name is odd, the
recorder also opens a ``FitLedger`` in every process once ``diff_diff`` is
imported. The log folder is only ever written, never read, so the sandbox can
keep the agent from reading it.

How calls are seen: ``sys.monitoring`` (tool id 5) with a global PY_START event
that switches itself off for every function that is not on the roster. Nothing
is replaced, so ``FitLedger`` keeps its normal path. Only these are wrapped:
``_append`` of a ledger and ``append`` of a project's recorder (they run inside the
ledger's own monitoring callback, where no events fire), ``__enter__`` / ``__exit__``
(ledgers do not nest, so the automatic one has to step aside for the agent's own),
and ``_report_text`` with the function that finds its presented rows.

The agent's results stay as they were: statistics that a package computes on
first use are computed on a copy, and no warning filter is touched.

Log lines (one JSON object each, appended with a single write, numbered ``n``
within a process so that a missing line shows):
``start`` / ``end`` of an outermost call, ``append`` (a stored ledger entry, the call
it belongs to, and whether a ledger or the project holds it), ``open`` / ``close`` /
``open_failed`` / ``read`` of a ledger, ``report`` (its text, or why it was refused),
``process``, ``exit``, ``capped`` and ``recorder_error``.

Imports on Python 3.11; records on 3.12 and later.
"""

import atexit
import contextlib
import hashlib
import importlib.abc
import inspect
import itertools
import json
import math
import os
import re
import sys
import threading
import time
import weakref

TOOL_ID = 5
TOOL_NAME = "analysis-session"
ENV_VAR = "ANALYSIS_SESSION"

# Calls logged per function and chain of code lines before only a count is kept.
CALL_CAP = 3000
SOLVER_CAP = 50
MAX_COEFFICIENTS = 5000

_READS = ("to_json", "to_dict", "to_dataframe", "summary", "entries", "entry_for", "report")
# Packages that only hand a user's function on (np.vectorize, DataFrame.apply).
_DISPATCHERS = ("numpy", "pandas", "joblib")
# Where scipy's decorators live: they call the public function for the user.
_DECORATORS = (
    "scipy/stats/_axis_nan_policy.py",
    "scipy/_lib/_util.py",
    "scipy/_lib/deprecation.py",
)
_OTHER_FUNCTIONS = {
    "pyfixest": {
        "feols": "estimate",
        "fepois": "estimate",
        "feglm": "estimate",
        "quantreg": "estimate",
        "event_study": "estimate",
        "did2s": "estimate",
        "lpdid": "estimate",
        "rwolf": "estimate",
        "wyoung": "estimate",
    },
    "numpy": {
        "polyfit": "estimate",
        "lstsq": "solver",
        "solve": "solver",
        "inv": "solver",
        "pinv": "solver",
        "qr": "solver",
    },
    "scipy": {
        "linregress": "estimate",
        "curve_fit": "estimate",
        "lstsq": "solver",
        "solve": "solver",
        "inv": "solver",
        "pinv": "solver",
        "qr": "solver",
    },
}
_FUNCTION_FILES = {
    "numpy": ("numpy/lib/_polynomial_impl.py", "numpy/linalg/_linalg.py"),
    "scipy": (
        "scipy/stats/_stats_py.py",
        "scipy/optimize/_minpack_py.py",
        "scipy/linalg/_basic.py",
        "scipy/linalg/_decomp_qr.py",
    ),
}
_FIT_METHOD = re.compile(
    r"^[A-Z]\w*\.(fit|fit_regularized|fit_constrained|fitgmm|fititer|fit_map|fit_vb)$"
)


# --------------------------------------------------------------------------- #
# Reading numbers out of results
# --------------------------------------------------------------------------- #


def _number(value):
    """A float for a real scalar (NaN included), else None."""
    if isinstance(value, bool) or value is None or isinstance(value, (str, bytes)):
        return None
    try:
        if getattr(value, "ndim", 0):
            return None
        return float(value)
    except (TypeError, ValueError, OverflowError):
        return None


def _sequence(values):
    tolist = getattr(values, "tolist", None)
    return tolist() if callable(tolist) else list(values)


def _pairs(names, estimates, errors):
    estimates = _sequence(estimates)
    errors = _sequence(errors) if errors is not None else [None] * len(estimates)
    return [
        [str(name), _number(est), _number(err)]
        for name, est, err in itertools.islice(zip(names, estimates, errors), MAX_COEFFICIENTS)
    ]


def _params_pairs(params, errors):
    index = getattr(params, "index", None)
    names = list(index) if index is not None else [f"x{i}" for i in range(len(params))]
    return _pairs(names, params, errors)


def _event_study_pairs(table):
    """Pairs of an event-study table or EventStudyResults, reference rows marked."""
    columns = getattr(table, "columns", None)
    if columns is not None:
        names = {str(c): c for c in columns}
        est = next((names[c] for c in ("att", "effect", "estimate") if c in names), None)
        if est is None or "se" not in names:
            return []
        when = next(
            (names[c] for c in ("event_time", "period", "relative_period") if c in names), None
        )
        labels = _sequence(table[when]) if when is not None else list(table.index)
        reference = _sequence(table[names["is_reference"]]) if "is_reference" in names else []
        estimates, errors = table[est], table[names["se"]]
    else:
        labels = _sequence(table.event_time)
        reference = _sequence(getattr(table, "is_reference", []))
        estimates, errors = table.att, table.se
    pairs = _pairs([f"event {label}" for label in labels], estimates, errors)
    for pair, is_reference in zip(pairs, reference):
        if is_reference:
            pair[0] = "reference " + pair[0]
    return pairs


def _copy_of(thing):
    """The same attributes in a new object, so nothing is cached on the original."""
    copy = object.__new__(type(thing))
    copy.__dict__.update(thing.__dict__)
    if isinstance(copy.__dict__.get("_cache"), dict):
        copy.__dict__["_cache"] = {}
    return copy


def _standard_errors(result):
    """Of a statsmodels or linearmodels result, which compute them on first use.

    Computing them can warn, or raise where warnings are errors. The analyst
    must still see that when asking for them, so it happens on a copy.
    """
    inner = getattr(result, "_results", result)
    if not hasattr(type(inner), "bse") and not hasattr(type(inner), "std_errors"):
        return None
    copy = _copy_of(inner)
    deferred = copy.__dict__.get("_deferred_cov")
    owner = getattr(deferred, "__self__", None)
    if owner is not None and hasattr(owner, "__dict__"):
        copy.__dict__["_deferred_cov"] = getattr(_copy_of(owner), deferred.__name__)
    return copy.bse if hasattr(type(inner), "bse") else copy.std_errors


def _library_tables(result):
    """Other estimates a diff-diff result holds, where an analyst can read them."""
    pairs = []
    for attribute, label in (
        ("event_study_effects", "event"),
        ("group_effects", "group"),
        ("group_time_effects", "group-time"),
    ):
        effects = getattr(result, attribute, None)
        if not isinstance(effects, dict):
            continue
        for key, cell in itertools.islice(effects.items(), MAX_COEFFICIENTS):
            if isinstance(cell, dict) and "effect" in cell:
                pairs.append([f"{label} {key}", _number(cell["effect"]), _number(cell.get("se"))])
    for estimate, error in (
        ("overall_acrt", "overall_acrt_se"),
        ("placebo_effect", "se"),
    ):
        value = _number(getattr(result, estimate, None))
        if value is not None:
            pairs.append([estimate, value, _number(getattr(result, error, None))])
    # Regression coefficients: a covariate can be the effect of interest.
    coefficients = getattr(result, "coefficients", None)
    names = list(coefficients) if isinstance(coefficients, dict) else None
    if names is None:
        coefficients = getattr(result, "coefficients_", None)
        if coefficients is not None:
            names = [f"x{i}" for i in range(len(coefficients))]
    if names:
        values = list(coefficients.values()) if isinstance(coefficients, dict) else coefficients
        vcov = getattr(result, "vcov", None)
        if vcov is None:
            vcov = getattr(result, "vcov_", None)
        errors = None
        if getattr(vcov, "shape", None) == (len(names), len(names)):
            errors = [math.sqrt(v) if v >= 0 else None for v in vcov.diagonal().tolist()]
        pairs.extend(_pairs(names, values, errors))
    return pairs


def _scalar_fields(result):
    """Numbers and short labels held by a result, for telling results apart."""
    if isinstance(result, dict):
        items = result.items()
    elif hasattr(type(result), "__dataclass_fields__"):
        items = ((name, getattr(result, name, None)) for name in type(result).__dataclass_fields__)
    elif _number(result) is not None:
        return {"value": _number(result)}
    else:
        return {}
    fields = {}
    for name, value in itertools.islice(items, 200):
        number = _number(value)
        if number is not None:
            fields[str(name)] = number
        elif isinstance(value, (str, bool)):
            fields[str(name)] = str(value)[:80]
        elif isinstance(value, (tuple, list)) and len(value) == 2:
            both = [_number(item) for item in value]
            if None not in both:
                fields[str(name)] = both
    return fields


def read_values(result):
    """What a result says, as JSON data.

    ``pairs``: ``[name, estimate, standard error]``. ``bounds``: ``[low, high]``
    pairs of sensitivity results, which carry the original fit's estimate only
    as context (never read here). ``fields``: other scalars, used to tell
    results apart. ``models``: one ``pairs`` list per model, when a call fits
    several. Empty when nothing can be read.
    """
    name = type(result).__name__
    if name == "DesignLock":  # its ``params`` are settings, not estimates
        return {"fields": {"sha256": result.sha256, "estimator": result.estimator_name}}
    if name == "HonestDiDResults":
        return {
            "bounds": [
                [_number(result.lb), _number(result.ub)],
                [_number(result.ci_lb), _number(result.ci_ub)],
            ],
            "fields": {"M": _number(result.M), "method": str(result.method)},
        }
    if name == "SensitivityResults":
        bounds = [[_number(a), _number(b)] for a, b in [*result.bounds, *result.robust_cis]]
        return {"bounds": bounds, "fields": {"method": str(result.method)}}

    pairs = []
    # pyfixest: several models from one call
    models = getattr(result, "all_fitted_models", None)
    if isinstance(models, dict):
        return {
            "models": [
                {"label": str(label), "pairs": _params_pairs(model.coef(), model.se())}
                for label, model in models.items()
            ]
        }
    coef, se = getattr(result, "coef", None), getattr(result, "se", None)
    if callable(coef) and callable(se):
        return {"pairs": _params_pairs(coef(), se())}
    # statsmodels and linearmodels
    params = getattr(result, "params", None)
    if params is not None and not callable(params) and hasattr(params, "__len__"):
        if getattr(params, "ndim", 1) == 1:
            return {"pairs": _params_pairs(params, _standard_errors(result))}
    # scipy.stats.linregress
    if hasattr(result, "slope") and hasattr(result, "stderr"):
        columns = [
            value.ravel().tolist() if getattr(value, "ndim", 0) else [value]
            for value in (
                result.slope,
                result.stderr,
                result.intercept,
                getattr(result, "intercept_stderr", None),
            )
        ]
        models = [
            {
                "label": str(number),
                "pairs": [
                    ["slope", _number(slope), _number(error)],
                    ["Intercept", _number(constant), _number(its_error)],
                ],
            }
            for number, (slope, error, constant, its_error) in enumerate(zip(*columns))
        ]
        return {"pairs": models[0]["pairs"]} if len(models) == 1 else {"models": models}
    # diff-diff: a locked design returns its checks, and the fit inside them
    if hasattr(result, "lock_sha256") and getattr(result, "results", None) is not None:
        return read_values(result.results)
    if hasattr(result, "label") and hasattr(result, "target") and hasattr(result, "att"):
        labels = [f"{target} {label}" for target, label in zip(result.target, result.label)]
        return {
            "pairs": _pairs(labels, result.att, result.se),
            "fields": {"level": str(result.level)},
        }
    att = result.get("att") if isinstance(result, dict) else getattr(result, "att", None)
    if _number(att) is not None:
        error = result.get("se") if isinstance(result, dict) else getattr(result, "se", None)
        pairs.append(["att", _number(att), _number(error)])
    elif att is not None and hasattr(result, "event_time"):
        pairs.extend(_event_study_pairs(result))
    table = getattr(result, "event_study", None)
    if table is not None and hasattr(table, "columns") and len(table):
        pairs.extend(_event_study_pairs(table))
    pairs.extend(_library_tables(result))
    # np.polyfit and curve_fit
    if not pairs and type(result).__name__ == "ndarray" and result.ndim == 1:
        pairs = _params_pairs(result, None)
    if not pairs and isinstance(result, tuple) and result:
        first = result[0]
        if type(first).__name__ == "ndarray" and first.ndim == 1:
            errors = None
            if len(result) > 1 and getattr(result[1], "ndim", 0) == 2:
                errors = [math.sqrt(v) if v >= 0 else None for v in result[1].diagonal().tolist()]
            pairs = _params_pairs(first, errors)
    values = {}
    if pairs:
        values["pairs"] = pairs
    fields = _scalar_fields(result)
    if fields:
        values["fields"] = fields
    return values


def _short(value, limit=200):
    text = repr(value)
    return text if len(text) <= limit else text[:limit] + "..."


def describe_argument(value):
    """Short text for simple values, and the shape for tables and arrays."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return _short(value)
    shape = getattr(value, "shape", None)
    if isinstance(shape, tuple) and shape:
        return f"<{type(value).__name__} {'x'.join(str(n) for n in shape)}>"
    if isinstance(value, (list, tuple, set, frozenset, dict)) and len(value) <= 60:
        simple = value.items() if isinstance(value, dict) else [(None, v) for v in value]
        if all(isinstance(v, (bool, int, float, str, type(None))) for _, v in simple):
            return _short(value, 400)
    return f"<{type(value).__name__}>"


def _describe_receiver(receiver):
    """The specification an estimator or model object already holds."""
    out = {}
    get_params = getattr(receiver, "get_params", None)
    if callable(get_params):
        out["params"] = {str(k): describe_argument(v) for k, v in get_params().items()}
        return out
    if hasattr(receiver, "estimator_name"):  # a design lock
        out["estimator"] = str(receiver.estimator_name)
        out["sha256"] = receiver.sha256
        return out
    formula = getattr(receiver, "formula", None)
    if formula is not None:
        out["formula"] = _short(str(formula), 400)
    for attr, label in (("endog_names", "outcome"), ("exog_names", "regressors")):
        value = getattr(receiver, attr, None)
        if isinstance(value, str):
            out[label] = value
        elif isinstance(value, list):
            out[label] = [str(v) for v in value[:40]]
    for attr, label in (("dependent", "outcome"), ("exog", "regressors")):
        names = getattr(getattr(receiver, attr, None), "vars", None)
        if label not in out and names is not None:
            out[label] = [str(v) for v in list(names)[:40]]
    nobs = _number(getattr(receiver, "nobs", None))
    if nobs is not None:
        out["nobs"] = nobs
    return out


# --------------------------------------------------------------------------- #
# The recorder
# --------------------------------------------------------------------------- #


class _Call:
    __slots__ = ("frame", "number", "outer", "label", "defined", "linked")

    def __init__(self, frame, number, outer=True, label="", defined=""):
        self.frame = frame
        self.number = number  # None for a call that is not logged
        self.outer = outer  # made by the user; not logged only past the cap
        self.label = label
        self.defined = defined
        self.linked = set()  # the stores that hold an entry of it


class _Thread(threading.local):
    def __init__(self):
        self.stack = []
        self.last = None  # the user's call that ended last
        self.marked = None  # what the report being written found for its presented rows


class Recorder:
    def __init__(self, log_dir, roster, mode):
        self.mode = mode
        self.path = os.path.join(log_dir, "events.jsonl")
        self.roster = roster["diff_diff"]
        self.ledger_covers = set(roster["ledger"])
        self.site = os.path.dirname(os.path.abspath(__file__)) + os.sep
        self.stdlib = os.path.dirname(os.path.realpath(os.__file__)) + os.sep
        self.local = _Thread()
        self.targets = {}  # id(code) -> (code, package, kind)
        self.counts = {}
        self.lock = threading.Lock()
        self.numbers = itertools.count(1)
        self.ledgers = {}  # id(ledger) -> (its number, weak reference to it)
        self.ledger_numbers = itertools.count(1)
        self.open_ledgers = set()  # their numbers
        self.automatic = None
        self._name_process()
        if hasattr(os, "register_at_fork"):
            os.register_at_fork(after_in_child=self._forked)

    def _name_process(self):
        self.process = f"{os.getpid()}-{time.time_ns()}"
        self.written = 0
        self.write_lock = threading.RLock()

    def _forked(self):
        self._name_process()
        self.lock = threading.Lock()
        self.local = _Thread()
        self.write("process", argv=["<fork>"], parent=os.getppid())

    # -- log ---------------------------------------------------------------- #

    def write(self, event, **fields):
        with self.write_lock:
            self.written += 1  # counted first, so a line that fails leaves a gap
            record = {"event": event, "time": time.time(), "process": self.process}
            line = json.dumps({**record, "n": self.written, **fields}, default=str) + "\n"
            fd = os.open(self.path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
            try:
                os.write(fd, line.encode("utf-8"))
            finally:
                os.close(fd)

    def trouble(self, where):
        try:
            kind, value, _ = sys.exc_info()
            name = getattr(kind, "__name__", "?")
            self.write("recorder_error", where=where, error=f"{name}: {value}"[:500])
        except Exception:  # noqa: BLE001 - recording must never break the agent's code
            pass

    # -- whose code is it --------------------------------------------------- #

    def owner(self, frame):
        """``"user"``, ``"python"`` (standard library) or a package name."""
        name = frame.f_code.co_filename
        if name.startswith(self.site):
            return re.split(r"[/\\.]", name[len(self.site) :], maxsplit=1)[0]
        if name.startswith("<"):
            if name in ("<stdin>", "<string>") and frame.f_globals.get("__name__") == "__main__":
                return "user"
            return "python"
        if os.path.realpath(name).startswith(self.stdlib):
            return "python"
        return "user"

    def _called_by_user(self, frame, package, kind):
        back = frame.f_back
        while back is not None:
            owner = self.owner(back)
            if owner == "user":
                return True
            passes_on = owner in _DISPATCHERS and kind == "estimate" and package != owner
            if owner == package and not passes_on:
                name = back.f_code.co_filename[len(self.site) :].replace(os.sep, "/")
                passes_on = name in _DECORATORS
            if owner != "python" and not passes_on:
                return False
            back = back.f_back
        # No package on the way to the thread's start: the caller handed the
        # function itself to a thread (``pool.submit(model.fit, data)``).
        return True

    def _chain(self, frame):
        lines, outermost = [], None
        back = frame.f_back
        while back is not None:
            if self.owner(back) == "user":
                lines.append([back.f_code.co_filename, back.f_lineno, back.f_code.co_name])
                outermost = back
            back = back.f_back
        digest = ""
        if outermost is not None:
            code = outermost.f_code
            raw = code.co_code + repr((code.co_names, code.co_consts)).encode("utf-8", "replace")
            digest = hashlib.sha256(raw).hexdigest()[:16]
        return lines[:20], digest

    # -- which functions ---------------------------------------------------- #

    def classify(self, code):
        """``(package, kind)`` for a function on the roster, else None."""
        name = code.co_filename
        if not name.startswith(self.site):
            return None
        relative = name[len(self.site) :].replace(os.sep, "/")
        package = relative.split("/", 1)[0]
        qualname = code.co_qualname
        if package == "diff_diff":
            if relative == "diff_diff/fit_ledger.py":
                head, _, tail = qualname.partition(".")
                return (package, "read") if head == "FitLedger" and tail in _READS else None
            if relative == "diff_diff/__main__.py":
                return (package, "lock_file") if qualname == "_read_lock" else None
            kind = self.roster.get(qualname)
            return (package, kind) if kind in ("estimate", "post_fit", "design") else None
        if package in ("statsmodels", "linearmodels"):
            return (package, "estimate") if _FIT_METHOD.match(qualname) else None
        if package == "pyfixest" and qualname.endswith(".vcov"):
            return package, "post_fit"
        files = _FUNCTION_FILES.get(package)
        if files is not None and relative not in files:
            return None
        kind = _OTHER_FUNCTIONS.get(package, {}).get(qualname)
        return (package, kind) if kind else None

    # -- monitoring callbacks ----------------------------------------------- #

    def on_start(self, code, offset):
        target = self.targets.get(id(code))
        if target is None:
            try:
                found = self.classify(code)
            except Exception:  # noqa: BLE001
                self.trouble("classify")
                found = None
            if found is None:
                return sys.monitoring.DISABLE
            target = self.targets[id(code)] = (code, *found)
            events = sys.monitoring.events
            sys.monitoring.set_local_events(TOOL_ID, code, events.PY_RETURN)
        try:
            self._start(sys._getframe(1), code, target[1], target[2])
        except Exception:  # noqa: BLE001
            self.trouble("start")
        return None

    def _sweep(self, frame):
        """Drop calls that are no longer running (their end was not seen)."""
        stack = self.local.stack
        if not stack:
            return
        running = set()
        back = frame
        while back is not None:
            running.add(id(back))
            back = back.f_back
        while stack and id(stack[-1].frame) not in running:
            stack.pop()

    def _start(self, frame, code, package, kind):
        if kind == "lock_file":
            return  # only its refusal is logged, by on_unwind
        self._sweep(frame.f_back)
        stack = self.local.stack
        if kind == "read":
            if not stack and self._called_by_user(frame, package, kind):
                ledger = frame.f_locals.get("self")
                self.write(
                    "read",
                    ledger=self.ledger_number(ledger),
                    method=code.co_name,
                    entries=len(ledger),
                    automatic=ledger is self.automatic,
                )
            return
        if stack or not self._called_by_user(frame, package, kind):
            stack.append(_Call(frame, None, outer=False))
            return
        chain, source = self._chain(frame)
        key = (code.co_qualname, package, json.dumps(chain), source)
        with self.lock:
            seen = self.counts[key] = self.counts.get(key, 0) + 1
            number = next(self.numbers)
        cap = SOLVER_CAP if kind == "solver" else CALL_CAP
        if seen > cap:
            stack.append(_Call(frame, None))  # first: the write below can fail
            if seen == cap + 1:
                self.write("capped", function=code.co_qualname, package=package, chain=chain)
            return
        variables = frame.f_locals
        receiver = variables.get("self")
        label = code.co_qualname
        if receiver is not None and "." in label:
            label = f"{type(receiver).__name__}.{label.rsplit('.', 1)[1]}"
        call = _Call(frame, number, label=label, defined=code.co_qualname)
        stack.append(call)
        arguments, receiver_spec = {}, {}
        if kind != "solver":
            count = code.co_argcount + code.co_kwonlyargcount
            names = list(code.co_varnames[:count])
            extra = bool(code.co_flags & 0x04) + bool(code.co_flags & 0x08)
            names += list(code.co_varnames[count : count + extra])
            for name in names:
                if name != "self" and name in variables:
                    arguments[name] = describe_argument(variables[name])
            if receiver is not None:
                try:
                    receiver_spec = _describe_receiver(receiver)
                except Exception:  # noqa: BLE001
                    self.trouble("receiver")
        self.write(
            "start",
            call=number,
            thread=threading.get_ident(),
            main_thread=threading.current_thread() is threading.main_thread(),
            function=label,
            defined=code.co_qualname,
            package=package,
            kind=kind,
            ledger_covers=package == "diff_diff" and code.co_qualname in self.ledger_covers,
            chain=chain,
            source=source,
            arguments=arguments,
            receiver=receiver_spec,
            **self.ledger_state(),
        )

    def _finish(self, frame, status, **fields):
        stack = self.local.stack
        if not any(call.frame is frame for call in stack):
            return
        while stack[-1].frame is not frame:
            stack.pop()
        call = stack.pop()
        call.frame = None
        if call.outer:
            self.local.last = call
        if call.number is None:
            return
        self.write(
            "end",
            call=call.number,
            status=status,
            **fields,
            **{f"{k}_at_end": v for k, v in self.ledger_state().items()},
        )

    def on_return(self, code, offset, value):
        target = self.targets.get(id(code))
        if target is None or not self.local.stack:
            return None
        try:
            frame = sys._getframe(1)
            values = {}
            if any(c.frame is frame and c.number is not None for c in self.local.stack):
                if target[2] != "solver":
                    values = self._values(value)
            self._finish(frame, "ok", result=type(value).__name__, values=values)
        except Exception:  # noqa: BLE001
            self.trouble("return")
        return None

    def _values(self, value):
        try:
            numpy = sys.modules.get("numpy")
            with numpy.errstate(all="ignore") if numpy else contextlib.nullcontext():
                return read_values(value)
        except Exception:  # noqa: BLE001
            self.trouble("values")
            return {}

    def on_unwind(self, code, offset, exception):
        target = self.targets.get(id(code))
        if target is None or not (self.local.stack or target[2] == "lock_file"):
            return None
        try:
            error = f"{type(exception).__name__}: {exception}"[:500]
            if target[2] == "lock_file":
                self.write("report", terminal=True, error=error)
                return None
            self._finish(sys._getframe(1), "failed", error=error)
        except Exception:  # noqa: BLE001
            self.trouble("unwind")
        return None

    # -- ledgers ------------------------------------------------------------ #

    def ledger_number(self, ledger):
        """The ledger's number in the log. The recorder does not keep the ledger alive."""
        key = id(ledger)
        with self.lock:
            number, reference = self.ledgers.get(key, (None, None))
            if reference is not None and reference() is ledger:
                return number
            number = next(self.ledger_numbers)

            def freed(reference):
                # No lock: garbage collection can run while this thread holds it.
                if self.ledgers.get(key, (None, None))[1] is reference:
                    self.ledgers.pop(key, None)
                self.open_ledgers.discard(number)

            self.ledgers[key] = (number, weakref.ref(ledger, freed))
            return number

    def ledger_state(self):
        module = sys.modules.get("diff_diff.fit_ledger")
        active = module._ACTIVE.get() if module is not None else None
        here = active is not None and not active._closed
        project = module._RECORDER if module is not None else None
        return {
            "project_recording": project is not None and project.recording(),
            "ledger_open": here,
            "ledger_open_elsewhere": bool(self.open_ledgers) and not here,
        }

    def _call_for(self, entry, store):
        """The call an entry belongs to: the running one, or the one that just ended.

        The ledger stores an entry while its call runs or right after it, so an
        older call never matches. None is kept as "not linked" and reported, also
        for a call past the cap.
        """
        running = [c for c in self.local.stack if c.outer]
        call = running[-1] if running else self.local.last
        if call is None or call.number is None or store in call.linked:
            return None
        if entry["source"] == "fit":
            matches = call.label == f"{entry['class_name']}.fit"
        else:
            matches = call.defined == entry["source"]
        if not matches:
            return None
        call.linked.add(store)
        return call.number

    def wrap_ledger(self, module):
        """Called once ``diff_diff`` is imported."""
        ledger_class = module.FitLedger
        append = ledger_class._append
        enter, exit_ = ledger_class.__enter__, ledger_class.__exit__
        recorder = self
        project_class = module._ledger_files.Recorder
        project_append = project_class.append
        report_text, find_marked = ledger_class._report_text, module._marked

        def _append(ledger, entry, links):
            number = append(ledger, entry, links)
            try:
                if number is not None:  # else closed or read-only: nothing was stored
                    recorder.write(
                        "append",
                        store="ledger",
                        ledger=recorder.ledger_number(ledger),
                        automatic=ledger is recorder.automatic,
                        call=recorder._call_for(entry, "ledger"),
                        entry=module._to_json(entry),
                    )
            except Exception:  # noqa: BLE001
                recorder.trouble("append")
            return number

        def append_to_project(project, entry):
            written = project_append(project, entry)
            try:
                if written is not None:
                    recorder.write(
                        "append",
                        store="project",
                        run=written[0],
                        number=written[1],
                        automatic=False,
                        call=recorder._call_for(entry, "project"),
                        entry=module._to_json(entry),
                    )
            except Exception:  # noqa: BLE001
                recorder.trouble("append")
            return written

        def _marked(wanted, entries, readable, *rest):
            found = find_marked(wanted, entries, readable, *rest)
            recorder.local.marked = ([row for row, _ in found], entries, list(readable))
            return found

        def _report_text(ledger, *given, **named):
            recorder.local.marked = None
            caller = sys._getframe(1).f_code.co_filename
            fields = {"terminal": os.path.basename(caller) == "__main__.py"}
            try:
                text = report_text(ledger, *given, **named)
            except BaseException as exc:
                note("report", **fields, error=f"{type(exc).__name__}: {exc}"[:500])
                raise
            try:
                call = report_signature.bind(ledger, *given, **named).arguments
                marked, entries, listed = recorder.local.marked

                def names(rows):
                    # A project entry is known by run and number, another by its digest.
                    held = [entries[row] for row in rows]
                    return [[e.get("run"), e.get("seq"), e.get("digest")] for e in held]

                lock = call.get("lock")
                fields.update(
                    project=ledger._runs is not None,
                    filters={k: str(call[k]) for k in ("label", "script", "since") if call.get(k)},
                    derivation=call.get("derivation"),
                    lock=None if lock is None else lock.sha256,
                    marked=names(marked),
                    listed=names(listed),
                    text=text,
                )
                recorder.write("report", **fields)
            except Exception:  # noqa: BLE001
                recorder.trouble("report")
            finally:
                recorder.local.marked = None
            return text

        def note(event, **fields):
            # A full disk must not reach the agent's own ``with`` block.
            try:
                recorder.write(event, **fields)
            except Exception:  # noqa: BLE001
                recorder.trouble(event)

        def opened(ledger):
            recorder.open_ledgers.add(recorder.ledger_number(ledger))
            note(
                "open",
                ledger=recorder.ledger_number(ledger),
                automatic=ledger is recorder.automatic,
            )

        def closed(ledger):
            recorder.open_ledgers.discard(recorder.ledger_number(ledger))
            note(
                "close",
                ledger=recorder.ledger_number(ledger),
                automatic=False,
                entries=len(ledger),
            )

        def __enter__(ledger):
            # Hide the automatic ledger in this context only. It stays open, so
            # other contexts that hold it keep recording.
            token = None
            if module._ACTIVE.get() is recorder.automatic is not None:
                token = module._ACTIVE.set(None)
            try:
                result = enter(ledger)
            except BaseException as exc:
                if token is not None:
                    module._ACTIVE.reset(token)
                note("open_failed", error=f"{type(exc).__name__}: {exc}"[:300])
                raise
            if token is not None:
                # On the ledger, not here: the token holds its context, and that holds
                # the ledger, so the recorder would keep both.
                ledger._recorder_token = token
            opened(ledger)
            return result

        def __exit__(ledger, *details):
            if ledger._closed and recorder.automatic is not None:
                # A second close takes one more ledger off the library's count of
                # open ones, which would end recording for the automatic one.
                module._install()
            try:
                return exit_(ledger, *details)
            finally:
                token = getattr(ledger, "_recorder_token", None)
                if token is not None:
                    try:
                        module._ACTIVE.reset(token)
                        del ledger._recorder_token
                    except ValueError:
                        pass  # closed from another context: kept for the one it belongs to
                closed(ledger)

        report_signature = inspect.signature(report_text)
        module._marked = _marked
        project_class.append = append_to_project
        ledger_class._report_text = _report_text
        ledger_class._append = _append
        ledger_class.__enter__ = __enter__
        ledger_class.__exit__ = __exit__
        if self.mode == 1:
            self.automatic = ledger_class()
            enter(self.automatic)
            opened(self.automatic)

    # -- start-up ----------------------------------------------------------- #

    def start(self):
        self.write("process", argv=[str(a)[:300] for a in sys.orig_argv], parent=os.getppid())
        monitoring = sys.monitoring
        monitoring.use_tool_id(TOOL_ID, TOOL_NAME)
        events = monitoring.events
        monitoring.register_callback(TOOL_ID, events.PY_START, self.on_start)
        monitoring.register_callback(TOOL_ID, events.PY_RETURN, self.on_return)
        monitoring.register_callback(TOOL_ID, events.PY_UNWIND, self.on_unwind)
        monitoring.set_events(TOOL_ID, events.PY_START | events.PY_UNWIND)
        sys.meta_path.insert(0, _AfterImport("diff_diff", self._diff_diff_imported))
        atexit.register(self._exit)

    def _exit(self):
        """Last line of a process that ended by itself."""
        try:
            self.write("exit")
        except Exception:  # noqa: BLE001
            self.trouble("exit")

    def _diff_diff_imported(self):
        try:
            self.wrap_ledger(sys.modules["diff_diff.fit_ledger"])
        except Exception:  # noqa: BLE001
            self.trouble("wrap_ledger")


class _AfterImport(importlib.abc.MetaPathFinder):
    """Runs ``callback`` right after the named module has been imported."""

    def __init__(self, name, callback):
        self.name = name
        self.callback = callback
        self.asking = False

    def find_spec(self, fullname, path=None, target=None):
        if fullname != self.name or self.asking:
            return None
        import importlib.util

        # It stays until the import: ``python -m`` first only asks where the package is.
        self.asking = True
        try:
            spec = importlib.util.find_spec(fullname)
        finally:
            self.asking = False
        if spec is None or spec.loader is None:
            return spec
        run, callback = spec.loader.exec_module, self.callback

        def exec_module(module):
            if self in sys.meta_path:
                sys.meta_path.remove(self)
            run(module)
            callback()

        spec.loader.exec_module = exec_module
        return spec


_started = False


def start():
    """Entry point of the ``.pth`` file: never raises, never prints."""
    global _started
    session = os.environ.get(ENV_VAR)
    if not session or not hasattr(sys, "monitoring"):
        return None
    if _started:
        return None  # Python reads a venv's .pth files twice
    _started = True
    try:
        here = os.path.dirname(os.path.abspath(__file__))
        base = (
            session
            if os.path.isabs(session)
            else os.path.join(os.path.dirname(sys.prefix), session)
        )
        log_dir = os.path.join(base, "log")
        mode = int(os.path.basename(base)[-1], 16) % 2
        with open(os.path.join(here, "_analysis_session.json"), encoding="utf-8") as fh:
            roster = json.load(fh)
        recorder = Recorder(log_dir, roster, mode)
        try:
            recorder.start()
        except Exception:  # noqa: BLE001
            recorder.trouble("start")
        return recorder
    except Exception:  # noqa: BLE001
        return None
