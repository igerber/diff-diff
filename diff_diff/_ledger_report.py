"""The section that :meth:`FitLedger.report` returns: every recorded entry, as Markdown.

Plain functions from entries to text, without state. ``fit_ledger.py`` reads the
ledger, applies the filters, finds the entries the author marked and calls
:func:`section`. Three rules hold throughout:

- Every listed entry has one place of its own, by its row number: the position
  in ``FitLedger.entries``.
- An entry that cannot be read (an edited record) is listed as such and never
  ends in an exception.
- Text from the records stands in code spans, where Markdown and HTML have no
  effect. Error messages can quote data, so only the type of an error is shown.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

from diff_diff import _ledger_files
from diff_diff._reporting_helpers import design_difference_text
from diff_diff.results_base import _coverage_pct

_REFERENCE = _ledger_files.REFERENCE
_GAP = "<not recordable>"
_MAX_TEXT = 300  # a setting longer than this is cut, with a digest
_MAX_DEPTH = 6
_MAX_GRID = 20  # a longer grid is counted, not printed
MAX_COUNTS = 20  # a longer list of counts in a lock record is left out
# Text that needs no quotes to be told from a number, None or a recorded object.
_PLAIN = re.compile(r"[^\W\d][\w.:/-]*\Z")
_RESERVED = frozenset({"None", "True", "False", "nan", "inf"})
_HEX = re.compile(r"[0-9a-f]*")
_SURROGATE = re.compile(r"[\ud800-\udfff]")
_ERROR_TYPE = re.compile(r"[^\W\d][\w.]*")
# What an edited record can raise while it is read.
UNREADABLE = (
    AttributeError,
    IndexError,
    KeyError,
    OverflowError,
    RecursionError,
    TypeError,
    ValueError,
)
_ABSENT = object()
# The two calls that leave a design step, by ``source``.
DIAGNOSE = "diagnose_design"
LOCK = "DesignDiagnosisResults.lock"


class ArgumentError(ValueError):
    """A wrong argument of ``FitLedger.report``."""


# ---------------------------------------------------------------------------
# Text
# ---------------------------------------------------------------------------


def _short(digest: str) -> str:
    # An edited record can hold any text in place of a digest.
    return digest[:8] if _HEX.fullmatch(digest) else code(digest, _MAX_TEXT)


def _digest(text: str) -> str:
    # The JSON form: ``text`` can hold half of a surrogate pair.
    return _short(_ledger_files.sha256(_ledger_files.canonical(text)))


def printable(text: str) -> str:
    """``text`` without control characters, which can change what a terminal shows."""
    return _SURROGATE.sub("?", _ledger_files._CONTROL.sub(" ", text))


def code(text: str, limit: Optional[int] = None) -> str:
    """``text`` in a code span. Text that is cut, or holds a character a code
    span cannot, is followed by a short digest, so that two different texts
    never look the same."""
    clean = printable(text).replace("`", "'")
    if limit is not None and len(clean) > limit:
        clean = clean[:limit] + "..."
    if clean == text and text.strip() == text and text:
        return f"`{text}`"
    return f"`{clean.strip() or ' '}` ({_digest(text)})"


def number(value: Any) -> str:
    """As ``ledger show`` prints it: ``-`` for no value, ``nan`` for undefined."""
    return "-" if value is None else f"{value:.4g}"


def rows_text(rows: Sequence[int]) -> str:
    return ("row " if len(rows) == 1 else "rows ") + ", ".join(map(str, rows))


def _table(header: Sequence[str], body: Iterable[Sequence[str]]) -> List[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + " --- |" * len(header)]
    for cells in body:
        lines.append("| " + " | ".join(cell.replace("|", "\\|") for cell in cells) + " |")
    return lines


# ---------------------------------------------------------------------------
# Recorded values
# ---------------------------------------------------------------------------


def _decoded(value: Any) -> Optional[float]:
    """A recorded number, or None for one that is absent or was not recordable.
    Raises ValueError for anything the ledger does not record as a number."""
    if value is None or _is_gap(value):
        return None
    if isinstance(value, dict) and set(value) == {"$float"}:
        return float(value["$float"])
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("not a number")
    return float(value)


def _is_gap(value: Any) -> bool:
    return (
        isinstance(value, list)
        and len(value) == 2
        and value[0] == _GAP
        and isinstance(value[1], str)
    )


def _has_gap(value: Any) -> bool:
    if _is_gap(value):
        return True
    items = value if isinstance(value, list) else value.values() if isinstance(value, dict) else ()
    return any(_has_gap(item) for item in items)


def _tagged(value: Any, tag: str, *names: str) -> Optional[Dict[str, Any]]:
    """The body of ``{tag: {...}}`` when it holds each of ``names``."""
    if isinstance(value, dict) and set(value) == {tag} and isinstance(value[tag], dict):
        body: Dict[str, Any] = value[tag]
        if all(name in body for name in names):
            return body
    return None


def _value(value: Any, nested: bool = False, depth: int = 0) -> str:
    """A recorded setting as text. Never raises for JSON data."""
    if value is None or isinstance(value, (bool, int, float)):
        return repr(value)
    if isinstance(value, str):
        if not nested and _PLAIN.match(value) and value not in _RESERVED:
            return value
        return json.dumps(value, ensure_ascii=False)
    if depth >= _MAX_DEPTH:
        return f"({_digest(_ledger_files.canonical(value))})"

    def inner(item: Any) -> str:
        return _value(item, True, depth + 1)

    if _is_gap(value):
        return f"<not recorded: {value[1]}>"
    if isinstance(value, list):
        return "[" + ", ".join(inner(item) for item in value) + "]"
    if not isinstance(value, dict):
        return str(value)
    if set(value) == {"$float"}:
        return str(value["$float"])
    if set(value) == {"$value"} and isinstance(value["$value"], list) and len(value["$value"]) == 2:
        return f"{value['$value'][0]}({value['$value'][1]})"
    if set(value) == {"$items"} and isinstance(value["$items"], list):
        pairs = value["$items"]
        if all(isinstance(pair, list) and len(pair) == 2 for pair in pairs):
            return "{" + ", ".join(f"{inner(key)}: {inner(item)}" for key, item in pairs) + "}"
    found = _tagged(value, "array", "shape", "sha256")
    if found is not None and isinstance(found["shape"], list):
        return f"array {'x'.join(map(str, found['shape']))} ({_short(str(found['sha256']))})"
    found = _tagged(value, "series", "n", "sha256")
    if found is not None:
        return f"Series of {found['n']} ({_short(str(found['sha256']))})"
    found = _tagged(value, "long", "type", "length", "sha256")
    if found is not None:
        return f"{found['type']} of {found['length']} ({_short(str(found['sha256']))})"
    found = _tagged(value, "$frame", "n_rows", "fingerprint")
    if found is not None:
        return f"DataFrame of {found['n_rows']} rows ({_short(str(found['fingerprint']))})"
    if isinstance(value.get("object"), str):
        name = value["object"]
        if set(value) == {"object", "state_sha256"}:
            return f"{name} ({_short(str(value['state_sha256']))})"
        for part in ("params", "fields"):
            if set(value) == {"object", part} and isinstance(value[part], dict):
                given = [
                    f"{key}={_value(item, False, depth + 1)}"
                    for key, item in sorted(value[part].items())
                    if item is not None
                ]
                return f"{name}({', '.join(given)})"
    return (
        "{"
        + ", ".join(
            f"{json.dumps(key[1:] if key.startswith('$$') else key, ensure_ascii=False)}: "
            f"{inner(item)}"
            for key, item in sorted(value.items())
        )
        + "}"
    )


def _is_result(value: Any) -> bool:
    """Whether an argument is the record of an earlier results object."""
    if not isinstance(value, dict):
        return False
    if _REFERENCE in value:
        return True
    return isinstance(value.get("results"), str) and (
        "content_digest" in value or "derived_from" in value
    )


def _results_in(value: Any) -> List[Dict[str, Any]]:
    """The earlier results in an argument: itself, or elements of a list."""
    return [item for item in (value if isinstance(value, list) else [value]) if _is_result(item)]


def _reference(record: Dict[str, Any]) -> Optional[Tuple[Optional[str], int]]:
    """(run, seq) of the entry an earlier result came from, or None."""
    source = record if _REFERENCE in record else record.get("derived_from")
    if source is None:
        return None
    run, seq = source.get("run"), source[_REFERENCE]
    if type(seq) is not int or not (run is None or isinstance(run, str)):
        raise ValueError("not a reference")
    return run, seq


def via_text(steps: Any) -> str:
    """The ``aggregate`` call a result was computed with."""
    texts = []
    for step in steps if isinstance(steps, list) else ():
        given = ", ".join(
            f"{name}={_value(item)}"
            for name, item in sorted(step["arguments"].items())
            if item is not None
        )
        texts.append(code(f"{step['method']}({given})", _MAX_TEXT))
    return ", ".join(texts)


# ---------------------------------------------------------------------------
# Entries
# ---------------------------------------------------------------------------


@dataclass
class _Entry:
    """What the section shows of one entry (or of several equal ones)."""

    rows: List[int]
    name: str  # the class, and the function unless it was ``fit``
    group: str  # "fit", "check", "design" or "failed"
    settings: Dict[str, Any]
    results: List[Dict[str, Any]]  # what a check was run on
    data: List[Tuple[str, str, int]]  # (argument, fingerprint, rows)
    partly: bool
    alpha: Optional[float]
    result: Optional[Dict[str, Any]]
    numbers: Dict[str, Optional[float]] = field(default_factory=dict)
    interval: Optional[Tuple[Optional[float], Optional[float]]] = None
    error: str = ""


@dataclass
class Relation:
    """How a successful fit relates to the design lock. ``kind`` is "locked",
    "another lock", "unknown lock", "function", "another estimator", "differs",
    "not comparable" or "same settings"; ``text`` what goes with it (the status
    of the checks, a digest, a name). A setting is a name and a remark."""

    kind: str
    text: str = ""
    differs: Sequence[Tuple[str, str]] = ()
    unknown: Sequence[Tuple[str, str]] = ()


@dataclass
class Locked:
    """The design lock of a report, and what the records say about it."""

    sha256: str
    estimator: str
    label: str
    estimand: Optional[str]
    every: Mapping[int, _Entry]  # all readable entries, whatever the filters
    relations: Mapping[int, Relation]  # of each successful fit in ``every``
    project: bool


def is_design_step(entry: Any) -> bool:
    """Whether ``entry`` records a call of ``diagnose_design`` or ``lock`` that succeeded."""
    return entry.get("kind") == "diagnostic" and entry.get("source") in (DIAGNOSE, LOCK)


def when(entry: Mapping[str, Any]) -> datetime:
    """The time an entry was recorded; raises for one without."""
    return parse_time(entry["recorded_at"])


def parse_time(text: str) -> datetime:
    """ISO text as a time; without an offset it is UTC."""
    if not isinstance(text, str):
        raise TypeError("not text")
    if text.endswith(("Z", "z")):
        text = text[:-1] + "+00:00"
    found = datetime.fromisoformat(text)
    return found if found.utcoffset() is not None else found.replace(tzinfo=timezone.utc)


def _frame(name: str, record: Any) -> Optional[Tuple[str, str, int]]:
    found = _tagged(record, "$frame", "fingerprint", "n_rows")
    if found is None:
        return None
    if not isinstance(found["fingerprint"], str) or type(found["n_rows"]) is not int:
        raise ValueError("not a fingerprint")
    return name, found["fingerprint"], found["n_rows"]


def _settings(params: Dict[str, Any], arguments: Dict[str, Any]) -> Dict[str, Any]:
    """One dict of both. A name in both is kept once when the values are equal,
    else under two names that say where each was given."""
    found = dict(params)
    for name, value in arguments.items():
        if name not in params:
            found[name] = value
        elif _ledger_files.canonical(params[name]) != _ledger_files.canonical(value):
            del found[name]
            found[f"{name} (constructor)"] = params[name]
            found[f"{name} (fit)"] = value
    return found


def _one_by_one(arguments: Dict[str, Any]) -> Dict[str, Any]:
    """``arguments`` with a list that mixes a dataset or an earlier result with
    anything else (as ``*args`` can) as one argument per element, ``args[0]``
    and so on: each kind is shown in a place of its own."""
    found: Dict[str, Any] = {}
    for name, value in arguments.items():
        if isinstance(value, list) and not _is_gap(value):
            kinds = {
                "data" if _frame(name, item) else "result" if _is_result(item) else "value"
                for item in value
            }
            if len(kinds) > 1:
                found.update({f"{name}[{index}]": item for index, item in enumerate(value)})
                continue
        found[name] = value
    return found


_LOCK_PARTS = ("choices", "design", "differs", "not_checked")


def _check_lock_parts(made_by: Mapping[str, Any]) -> None:
    """Raise unless the ``lock`` key holds none of the parts that schema 1.4
    added, or all of them, in agreement with one another. Item names are not
    checked against a list: a later version can add some."""

    def is_count(value: Any) -> bool:
        if isinstance(value, list):
            return len(value) <= MAX_COUNTS and all(
                type(v) is int and abs(v) < 2**63 for v in value
            )
        return type(value) is bool or (type(value) is int and abs(value) < 2**63)

    def is_difference(record: Any) -> bool:
        if not isinstance(record, dict) or not isinstance(record.get("item"), str):
            return False
        if "locked" in record or "realized" in record:
            return is_count(record.get("locked")) and is_count(record.get("realized"))
        return record.get("explained", True) is True

    def names(value: Any) -> bool:
        return isinstance(value, list) and all(isinstance(item, str) for item in value)

    held = [name in made_by for name in _LOCK_PARTS]
    if not any(held):
        return
    if (
        not all(held)
        or not isinstance(made_by["differs"], dict)
        or not names(made_by["differs"].get("choices"))
        or not isinstance(made_by["differs"].get("design"), list)
        or not all(is_difference(record) for record in made_by["differs"]["design"])
        or not names(made_by["not_checked"])
        or any(made_by[p] not in ("match", "deviates", "not_checked") for p in _LOCK_PARTS[:2])
        or any(
            bool(made_by["differs"][part]) != (made_by[part] == "deviates")
            for part in _LOCK_PARTS[:2]
        )
        or (made_by["status"] == "deviates")
        != ("deviates" in (made_by["choices"], made_by["design"]))
    ):
        raise ValueError("not a design lock")


def _locked_fit(row: str, made_by: Mapping[str, Any]) -> str:
    """The line on a fit that the lock of the report ran: whether it is the
    locked analysis, and how its data and design relate to the diagnosed panel."""
    start = f"Locked analysis: row {row}, run by `DesignLock.fit`"
    if "design" not in made_by:  # an entry of schema 1.3, or one without the details
        return f"{start}; its checks against the lock: {made_by['status'] or 'not recorded'}."
    chosen = [code(item, _MAX_TEXT) for item in made_by["differs"]["choices"]]
    if chosen:
        line = f"{start}, but it differs from the lock in: {', '.join(chosen)}."
    else:
        line = f"{start} with the locked estimator, settings and columns."
    if made_by["design"] == "match":
        line += " Its data and design match the diagnosed panel on the checks that were run."
    elif made_by["design"] == "deviates":
        line += " " + design_difference_text(made_by["differs"]["design"])
    if made_by["not_checked"]:
        skipped = ", ".join(code(item, _MAX_TEXT) for item in made_by["not_checked"])
        line += f" Not checked: {skipped}."
    return line


def read(entry: Any, row: int) -> _Entry:
    """Raises one of ``UNREADABLE`` for an entry that is not as recorded."""
    _ledger_files.canonical(entry)  # JSON data, and not too deep
    when(entry)
    class_name, source, status = entry["class_name"], entry["source"], entry["status"]
    kind = entry["kind"]
    if not isinstance(class_name, str) or not isinstance(source, str):
        raise ValueError("no name")
    if status not in ("ok", "error") or kind not in ("estimator", "diagnostic", "other"):
        raise ValueError("unknown status or kind")
    if type(entry["seq"]) is not int:
        raise ValueError("no number")
    params, arguments = entry["params"], entry["arguments"]
    for held in (params, arguments):
        if held is not None and not isinstance(held, dict):
            raise ValueError("not settings")
    if status == "error":
        group = "failed"
    elif is_design_step(entry):
        group = "design"
    else:
        group = "check" if kind == "diagnostic" else "fit"
    if entry.get("lock") is not None:
        made_by = entry["lock"]
        if not isinstance(made_by["sha256"], str) or made_by["status"] not in (
            "match",
            "deviates",
            None,
        ):
            raise ValueError("not a design lock")
        _check_lock_parts(made_by)
    data: List[Tuple[str, str, int]] = []
    results: List[Dict[str, Any]] = []
    given: Dict[str, Any] = {}
    for name, value in sorted(_one_by_one(arguments or {}).items()):
        if "data" in entry and name in ("X", "y") and not _is_gap(value):
            continue  # a regression's rows: one dataset, below
        found = _frame(name, value)
        if found is not None:
            data.append(found)
            continue
        for item in _results_in(value):
            _reference(item)  # raises for one that is not as recorded
            via_text((item.get("derived_from") or {}).get("via"))
        if group in ("check", "design") and _results_in(value):
            results.extend(_results_in(value))
            continue
        if isinstance(value, list):
            frames = [_frame(name, item) for item in value]
            if value and all(frame is not None for frame in frames):
                data.extend(frame for frame in frames if frame is not None)
                continue
        given[name] = value
    if entry.get("data") is not None:
        found = _frame("data", {"$frame": entry["data"]})
        if found is None:
            raise ValueError("not a dataset")
        data.append(found)
    alpha = next(
        (
            float(held["alpha"])
            for held in (params or {}, arguments or {})
            if isinstance(held.get("alpha"), (int, float)) and 0 < held["alpha"] < 1
        ),
        None,
    )
    result = entry.get("result")
    if result is not None and not isinstance(result, dict):
        raise ValueError("not a result")
    out = _Entry(
        rows=[row],
        name=class_name if source == "fit" else f"{class_name} ({source})",
        group=group,
        settings=_settings(params or {}, given),
        results=results,
        data=data,
        partly="recorder_error" in entry,
        alpha=alpha,
        result=result,
    )
    if group == "failed":
        match = _ERROR_TYPE.match(str(entry.get("error", "")))
        out.error = match.group() if match else "unknown"
    if result is not None:
        _read_result(out, result)
    _try_out(out, entry)
    return out


def _try_out(item: _Entry, entry: Dict[str, Any]) -> None:
    """Write the entry's own lines once, as the section will: what cannot be
    written raises here, for this entry alone."""
    sources = _Sources([entry], {0})
    (alone,) = _merge([replace(item, rows=[0], results=list(item.results))], [entry], sources)
    table, data = _Settings([alone], sources), _Data()
    if alone.group in ("check", "design"):
        _checks([alone], table, data, sources, set())
    else:
        _fits([alone], table, data, set())
    table.rest()


def _read_result(out: _Entry, result: Dict[str, Any]) -> None:
    out.numbers = {name: _decoded(result.get(name)) for name in ("att", "se", "p_value")}
    interval = result.get("conf_int")
    if isinstance(interval, list) and not _is_gap(interval):
        lower, upper = interval
        out.interval = (_decoded(lower), _decoded(upper))
    elif interval is not None and not _is_gap(interval):
        raise ValueError("not an interval")
    if result.get("vector"):
        held = result.get("coefficients")
        keys = held.get("key") if isinstance(held, dict) else None
        if type(result["n"]) is not int or (isinstance(keys, list) and len(keys) > result["n"]):
            raise ValueError("not a count")
    if not isinstance(result.get("fields", {}), dict):
        raise ValueError("not fields")
    if "grid" in result:
        grid = result["grid"]
        columns = grid["columns"]
        lengths = {len(values) for values in columns.values() if isinstance(values, list)}
        if type(grid["n"]) is not int or not all(isinstance(v, list) for v in columns.values()):
            raise ValueError("not a grid")
        if grid["n"] and not columns:
            raise ValueError("not a grid")
        # As many rows as it says, or the first of them when it was cut.
        if len(lengths) > 1 or any(
            not min(grid["n"], _MAX_GRID) <= length <= grid["n"] for length in lengths
        ):
            raise ValueError("not a grid")


class _Sources:
    """Finds the row of an earlier entry: ``seq`` starts again in every run."""

    def __init__(self, entries: Sequence[Any], listed: Set[int]) -> None:
        self.listed = listed
        self.merged: Dict[int, int] = {}  # row -> the first row equal to it
        self.rows: Dict[Tuple[Optional[str], int], List[int]] = {}
        for row, entry in enumerate(entries):
            if isinstance(entry, dict) and type(entry.get("seq")) is int:
                run = entry.get("run")
                if run is None or isinstance(run, str):
                    self.rows.setdefault((run, entry["seq"]), []).append(row)

    def key(self, record: Any) -> Any:
        """``record`` with each reference to a listed entry replaced by the first
        equal one, so that a script run twice gives equal checks."""
        if isinstance(record, list):
            return [self.key(item) for item in record]
        if not _is_result(record):
            return record
        reference = _reference(record)
        rows = self.rows.get(reference, []) if reference is not None else []
        if len(rows) != 1 or rows[0] not in self.merged:
            return record
        first = {"row": self.merged[rows[0]]}
        if _REFERENCE in record:
            return first
        return dict(record, derived_from=dict(first, via=record["derived_from"].get("via")))

    def text(self, record: Dict[str, Any]) -> str:
        reference = _reference(record)
        if reference is None:
            digest = _short(str(record.get("content_digest", "")))
            return f"{code(record['results'], _MAX_TEXT)} ({digest}), whose entry is not known"
        rows = self.rows.get(reference, [])
        if not rows:
            text = "an entry that is not in the records"
        elif len(rows) > 1:
            text = f"ambiguous: {rows_text(rows)}"
        elif rows[0] not in self.listed:
            text = f"row {rows[0]}, left out by the filter"
        else:
            text = f"row {rows[0]}"
        via = via_text((record.get("derived_from") or {}).get("via"))
        return f"{text}, {via}" if via else text


def _merge(found: Sequence[_Entry], entries: Sequence[Any], sources: _Sources) -> List[_Entry]:
    """Equal entries as one, in time order. An entry without a recorded result,
    or recorded only in part, stays on its own: it may differ unseen."""
    kept: List[_Entry] = []
    place: Dict[str, _Entry] = {}
    for item in found:
        entry = entries[item.rows[0]]
        if item.result is None or item.partly:
            sources.merged[item.rows[0]] = item.rows[0]
            kept.append(item)
            continue
        arguments, made_by = entry["arguments"], entry.get("lock")
        key = _ledger_files.canonical(
            [
                entry["class_name"],
                entry["source"],
                entry["kind"],
                entry["params"],
                arguments and {name: sources.key(value) for name, value in arguments.items()},
                entry.get("data"),
                # Not its details: an entry of an older version has none.
                made_by and [made_by["sha256"], made_by["status"]],
                item.result,
            ]
        )
        first = place.setdefault(key, item)
        sources.merged[item.rows[0]] = first.rows[0]
        if first is item:
            kept.append(item)
        else:
            first.rows.extend(item.rows)
            first.results.extend(item.results)
    return kept


# ---------------------------------------------------------------------------
# The section
# ---------------------------------------------------------------------------


class _Data:
    """Letters for the datasets, in the order they are first used."""

    def __init__(self) -> None:
        self.letters: Dict[Tuple[str, int], str] = {}

    def _letter(self, fingerprint: str, n_rows: int) -> str:
        key = (fingerprint, n_rows)
        if key not in self.letters:
            position, letters = len(self.letters) + 1, ""
            while position:
                position, rest = divmod(position - 1, 26)
                letters = chr(ord("A") + rest) + letters
            self.letters[key] = letters
        return self.letters[key]

    def text(self, item: _Entry) -> str:
        texts = []
        for name, fingerprint, n_rows in item.data:
            letter = self._letter(fingerprint, n_rows)
            texts.append(letter if name == "data" else f"{letter} ({code(name, _MAX_TEXT)})")
        return ", ".join(texts) or "-"

    def legend(self) -> List[str]:
        if not self.letters:
            return []
        texts = [
            f"{letter}: {n_rows} rows ({code(_short(fingerprint))})"
            for (fingerprint, n_rows), letter in self.letters.items()
        ]
        return ["", "Data: " + "; ".join(texts) + "."]


class _Settings:
    """Which settings stand in the rows of one table, and the rest."""

    def __init__(self, items: Sequence[_Entry], sources: _Sources) -> None:
        self.sources = sources
        self.items = items
        values: Dict[str, Set[str]] = {}
        by_name: Dict[str, Dict[str, Set[str]]] = {}
        counts: Dict[str, int] = {}
        seen: Dict[str, Dict[str, int]] = {}
        self.shown: Dict[str, Set[str]] = {}
        for item in items:
            counts[item.name] = counts.get(item.name, 0) + 1
            for name, value in item.settings.items():
                key = _ledger_files.canonical(sources.key(value))
                values.setdefault(name, set()).add(key)
                by_name.setdefault(item.name, {}).setdefault(name, set()).add(key)
                times = seen.setdefault(item.name, {})
                times[name] = times.get(name, 0) + 1
                if item.partly and _has_gap(value):
                    self.shown.setdefault(item.name, set()).add(name)
        for owner, names in by_name.items():
            shown = self.shown.setdefault(owner, set())
            for name, keys in names.items():
                # "Not passed" counts as a value among the fits of one estimator.
                if len(keys) > 1 or len(values[name]) > 1 or seen[owner][name] < counts[owner]:
                    shown.add(name)

    def _one(self, name: str, value: Any) -> str:
        found = _results_in(value)
        if found:
            texts = " and ".join(self.sources.text(record) for record in found)
            return f"{code(name, _MAX_TEXT)} from {texts}"
        text = _value(value)
        if len(text) > _MAX_TEXT:
            text = f"{text[:_MAX_TEXT]}... ({_digest(_ledger_files.canonical(value))})"
        return code(f"{name}={text}")

    def row(self, item: _Entry) -> str:
        texts = []
        for name in sorted(self.shown.get(item.name, ())):
            value = item.settings.get(name, _ABSENT)
            if value is _ABSENT:
                texts.append(f"{code(name, _MAX_TEXT)} not passed")
            else:
                texts.append(self._one(name, value))
        if item.partly:
            texts.append("recorded only in part")
        return ", ".join(texts) or "-"

    def rest(self) -> List[str]:
        lines, done = [], set()
        for item in self.items:
            if item.name in done:
                continue
            done.add(item.name)
            texts = [
                self._one(name, value)
                for name, value in sorted(item.settings.items())
                if name not in self.shown.get(item.name, ()) and value is not None
            ]
            if texts:
                lines.append(f"- {code(item.name, _MAX_TEXT)}: {', '.join(texts)}")
        if not lines:
            return []
        return [
            "",
            "Other settings, the same in every row of the estimator (those that are `None` in "
            "all of them are left out):",
            "",
            *lines,
        ]


def _rows_cell(item: _Entry, marked: Set[int]) -> str:
    return ", ".join(f"**{row}**" if row in marked else str(row) for row in item.rows)


def _level(alpha: Optional[float]) -> str:
    return "level not recorded" if alpha is None else f"{_coverage_pct(alpha)}%"


def _fits(items: Sequence[_Entry], settings: _Settings, data: _Data, marked: Set[int]) -> List[str]:
    levels = {item.alpha for item in items if item.interval is not None}
    same = levels.pop() if len(levels) == 1 else None
    body = []
    for item in items:
        if item.result is None:
            numbers = ["not recorded", "-", "-", "-"]
        elif item.result.get("vector"):
            count = item.result["n"]
            held = item.result.get("coefficients")
            text = f"{count} coefficients"
            if held is not None:
                text += ', in `to_dataframe()["coefficients"]`'
                keys = held.get("key") if isinstance(held, dict) else None
                if isinstance(keys, list) and len(keys) < count:
                    text += f" (the first {len(keys)} are recorded)"
            numbers = [text, "-", "-", "-"]
        elif "fields" in item.result:
            numbers = [_fields(item.result["fields"]), "-", "-", "-"]
        else:
            interval = "-"
            if item.interval is not None:
                interval = f"[{number(item.interval[0])}, {number(item.interval[1])}]"
                if same is None:
                    interval += f" ({_level(item.alpha)})"
            numbers = [number(item.numbers[name]) for name in ("att", "se", "p_value")]
            held = item.result.get("coefficients")
            if isinstance(held, dict) and isinstance(held.get("key"), list):
                # event_study(): the call returned these, the entry also holds
                # the overall ATT of the fit behind them.
                numbers[0] += (
                    f" (overall ATT; {len(held['key'])} event-time estimates in "
                    '`to_dataframe()["coefficients"]`)'
                )
            numbers.append(interval)
        body.append(
            [
                _rows_cell(item, marked),
                code(item.name, _MAX_TEXT),
                settings.row(item),
                data.text(item),
                *numbers,
            ]
        )
    heading = "CI" if same is None else f"{_level(same)} CI"
    return _table(
        ["Row", "Estimator", "Settings that differ", "Data", "Estimate", "SE", "p-value", heading],
        body,
    )


def _cell(value: Any) -> str:
    """A recorded number or text, in a list of fields or a grid."""
    if isinstance(value, float):
        return number(value)
    if isinstance(value, dict) and set(value) == {"$float"}:
        return str(value["$float"])
    if isinstance(value, list) and len(value) <= 2:
        return "[" + ", ".join(_cell(item) for item in value) + "]"
    return _value(value)


def _fields(fields: Dict[str, Any]) -> str:
    texts = [
        code(f"{name}={_cell(value)}", _MAX_TEXT)
        for name, value in sorted(fields.items())
        if value is not None
    ]
    return ", ".join(texts) or "none"


def _test_types(item: _Entry) -> Set[str]:
    result = item.result or {}
    found = [result.get("fields", {}).get("test_type")]
    if "grid" in result:
        found.extend(result["grid"]["columns"].get("test_type", []))
    return {value for value in found if isinstance(value, str)}


def _checks(
    items: Sequence[_Entry],
    settings: _Settings,
    data: _Data,
    sources: _Sources,
    marked: Set[int],
    heading: str = "Check",
) -> List[str]:
    body, grids = [], []
    kinds: Set[str] = set()
    for item in items:
        kinds |= _test_types(item)
        result = item.result or {}
        texts = []
        if any(value is not None for value in result.get("fields", {}).values()):
            texts.append(_fields(result["fields"]))
        if "grid" in result:
            n, columns = result["grid"]["n"], result["grid"]["columns"]
            # One order for a ledger in memory and one read from JSON, which sorts names.
            first = [name for name in ("label", "estimator") if name in columns]
            columns = {name: columns[name] for name in dict.fromkeys(first + sorted(columns))}
            if n <= _MAX_GRID:
                texts.append(f"{n} rows, below")
                grids.extend(["", f"Row {item.rows[0]}, {code(item.name, _MAX_TEXT)}:", ""])
                grids.extend(
                    _table(
                        [code(name, _MAX_TEXT).replace("|", "\\|") for name in columns],
                        [
                            ["-" if v is None else code(_cell(v), _MAX_TEXT) for v in line]
                            for line in zip(*columns.values())
                        ],
                    )
                )
            else:
                held = max((len(values) for values in columns.values()), default=0)
                text = f'{n} rows, in `to_dataframe()["grid"]`'
                texts.append(text + (f" (the first {held} are recorded)" if held < n else ""))
        body.append(
            [
                _rows_cell(item, marked),
                code(item.name, _MAX_TEXT),
                _run_on(item, data, sources) or "-",
                settings.row(item),
                "; ".join(texts) or "not recorded",
            ]
        )
    lines = _table(["Row", heading, "Run on", "Settings that differ", "Recorded numbers"], body)
    if "permutation" in kinds:
        lines += [
            "",
            "For a `permutation` test, `se` and `conf_int` describe the distribution of the "
            "effect under random assignment. They are not a standard error or an interval of "
            "the effect.",
        ]
    if "leave_one_out" in kinds:
        lines += [
            "",
            "For a `leave_one_out` test, `se` and `conf_int` describe how the estimate varies "
            "over the units left out. They are not a standard error or an interval of the "
            "effect, and `t_stat` and `p_value` are heuristic.",
        ]
    return lines + grids


def _names(settings: Sequence[Tuple[str, str]]) -> str:
    return ", ".join(
        code(name, _MAX_TEXT) + (f" ({remark})" if remark else "") for name, remark in settings
    )


def _calls(n: int) -> str:
    return f"{n} {'call' if n == 1 else 'calls'} of `{DIAGNOSE}`"


def _locked_design(
    lock: Locked,
    entries: Sequence[Any],
    sources: _Sources,
    data: _Data,
    marked: Sequence[int],
    filtered: bool,
    sound: bool,
) -> List[str]:
    """How the recorded fits relate to the design lock. Each entry counts, also
    where equal ones share a row of a table."""

    def place(row: int) -> str:
        return f"{row}" if row in sources.listed else f"{row} (left out by the filter)"

    def places(rows: Sequence[int]) -> str:
        return ("row " if len(rows) == 1 else "rows ") + ", ".join(map(place, rows))

    def of_kind(kind: str) -> List[int]:
        return [row for row, relation in sorted(lock.relations.items()) if relation.kind == kind]

    def sources_of(group: str, source: str) -> List[int]:
        return [
            row
            for row, item in sorted(lock.every.items())
            if item.group == group and entries[row]["source"] == source
        ]

    made: List[int] = []
    others: Set[str] = {
        relation.text for relation in lock.relations.values() if relation.kind == "another lock"
    }
    for row in sources_of("design", LOCK):
        digest = ((lock.every[row].result or {}).get("fields") or {}).get("lock_sha256")
        if digest == lock.sha256:
            made.append(row)
        elif isinstance(digest, str):
            others.add(digest)
    for row in sources_of("failed", "DesignLock.fit"):
        digest = (entries[row].get("lock") or {}).get("sha256")
        if digest is not None and digest != lock.sha256:
            others.add(digest)
    first = made[0] if made else None

    def split(rows: Sequence[int]) -> Tuple[int, int]:
        assert first is not None
        before = sum(row < first for row in rows)
        return before, len(rows) - before

    text = f"Lock `{_short(lock.sha256)}`: " if _HEX.fullmatch(lock.sha256) else "Lock: "
    text += f"{code(lock.estimator, _MAX_TEXT)}, label {code(lock.label, _MAX_TEXT)}. "
    if lock.estimand is None:
        text += "It states no estimand."
    else:
        text += f"Estimand stated in the lock (not checked): {code(lock.estimand)}."
    out = ["", "### Locked design", "", text, ""]

    diagnosed, failed = sources_of("design", DIAGNOSE), sources_of("failed", DIAGNOSE)
    if first is None:
        line = (
            "The records do not show when the lock was made: they hold no entry for it. So nothing here is said to come before or after it. "
            f"{_calls(len(diagnosed))} {'is' if len(diagnosed) == 1 else 'are'} recorded."
        )
    else:
        line = f"Lock made: row {place(first)}"
        line += f", the first of {places(made)}. " if len(made) > 1 else ". "
        before, after = split(diagnosed)
        line += f"{_calls(before)} {'is' if before == 1 else 'are'} recorded before it"
        line += f", {after} after it." if after else "."
    if failed:
        line += f" Failed: {places(failed)}."
    out.append(f"- {line}")
    if others:
        out.append(f"- Other design locks in the records: {len(others)}.")

    locked, unknown = of_kind("locked"), of_kind("unknown lock")
    if not locked:
        line = (
            "No recorded fit names this lock."
            if unknown
            else "The locked analysis is not in the records."
        )
        out.append(f"- {line}")
    out.extend(f"- {_locked_fit(place(row), entries[row]['lock'])}" for row in locked)
    if unknown:
        out.append(
            f"- Run by a lock that the record does not name: {places(unknown)}. This can be the "
            "locked analysis, so it is not in the counts of other fits."
        )
    errors = [
        row
        for row in sources_of("failed", "DesignLock.fit")
        if (entries[row].get("lock") or {}).get("sha256") == lock.sha256
    ]
    if errors:
        out.append(f"- `DesignLock.fit` failed: {places(errors)}.")

    same = of_kind("same settings")
    if same:
        if first is None:
            line = places(same)
        else:
            line = "; ".join(
                f"{places(rows)}, {side} the lock"
                for side, rows in (
                    ("before", [row for row in same if row < first]),
                    ("after", [row for row in same if row > first]),
                )
                if rows
            )
        out.append(
            f"- Same settings, fitted outside the lock: {line}. Their data and realized design "
            "are not compared here; `DesignLock.reconcile` does that."
        )
    rest = [
        row
        for row in sorted(lock.relations)
        if lock.relations[row].kind not in ("locked", "unknown lock")
    ]
    line = "Fits recorded, the locked analysis aside: "
    if first is None:
        line += f"{len(rest)}."
    else:
        before, after = split(rest)
        line += f"{before} before the lock, {after} after it."
    line += " Each recorded call counts, also where equal ones share a row below."
    if filtered:
        line += " The counts in this part cover all readable entries, whatever the filters."
    if not sound:
        line += (
            " **The records are damaged or incomplete, so the counts in this part are not "
            "reliable.**"
        )
    out.append(f"- {line}")

    for row in marked:
        item = lock.every[row]
        name = f"Presented row {row}"
        if item.group != "fit":
            out.append(
                f"- {name} is a check, run on {_run_on(item, data, sources) or 'no result'}."
            )
            continue
        relation = lock.relations[row]
        if relation.kind == "locked":
            line = f"{name} is the locked analysis."
        elif relation.kind == "unknown lock":
            line = f"{name} was run by a lock that the record does not name."
        elif relation.kind == "same settings":
            line = f"{name} has the locked settings but was fitted outside the lock."
        else:
            line = f"{name} is not the locked analysis."
            if relation.kind == "another lock":
                line += f" It was run by another lock ({_short(relation.text)})."
                if entries[row]["class_name"] != lock.estimator:
                    line += f" It is a {code(entries[row]['class_name'], _MAX_TEXT)} fit."
                elif not (relation.differs or relation.unknown):
                    line += " Its settings are the same."
            elif relation.kind == "function":
                line += f" It was made through {code(relation.text, _MAX_TEXT)}; its settings are not compared."
            elif relation.kind == "another estimator":
                line += f" It is a {code(relation.text, _MAX_TEXT)} fit."
            if relation.differs:
                line += f" It differs in {_names(relation.differs)}."
            if relation.unknown:
                line += f" What cannot be compared: {_names(relation.unknown)}."
        out.append(f"- {line}")
    if first is not None:
        line = (
            "An entry is recorded when its call ends, and before and after mean the order of the "
            "entries. That order does not prove when the design was fixed."
        )
        if lock.project:
            line += " Between processes it comes from the local clock of each."
        out += ["", line]
    return out


def _run_on(item: _Entry, data: _Data, sources: _Sources) -> str:
    """What a check was run on: earlier entries, data, or both."""
    texts = list(dict.fromkeys(sources.text(record) for record in item.results))
    if item.data:
        texts.append("data " + data.text(item))
    return "; ".join(texts)


def section(
    entries: Sequence[Any],
    listed: Set[int],
    unreadable: Sequence[int],
    readable: Mapping[int, _Entry],
    lines_unread: Sequence[str],
    marked: Sequence[Tuple[int, str]],
    derivation: Optional[str],
    filters: Sequence[str],
    notes: Sequence[str],
    sound: bool,
    locked: Optional[Locked] = None,
) -> str:
    """The section as Markdown.

    ``listed`` holds the rows the filters keep, ``readable`` what :func:`read`
    gave for them, ``marked`` the presented rows with a remark on each, and
    ``filters`` and ``notes`` are finished text. ``sound`` is whether every
    check of the records passed: only then can the list be called complete.
    ``locked`` adds the part on the design lock.
    """
    sources = _Sources(entries, listed | set(unreadable))
    merged = _merge([readable[row] for row in sorted(listed)], entries, sources)
    fits, checks, design, failed = (
        [item for item in merged if item.group == group]
        for group in ("fit", "check", "design", "failed")
    )
    left_out = len(entries) - len(listed) - len(unreadable)
    out = ["## Recorded fits", ""]
    count = f"{len(listed)} {'entry' if len(listed) == 1 else 'entries'}"
    if not entries and not lines_unread:
        given = f"; the filter was {' and '.join(filters)}" if filters else ""
        out.append(f"No fits are recorded{given}.")
    elif filters:
        verb = "matches" if len(listed) == 1 else "match"
        out.append(
            f"{count} {verb} {' and '.join(filters)}; {left_out} of the {len(entries)} "
            "recorded are left out."
        )
    else:
        out.append(f"{count}: every one that was recorded." if sound else f"{count}.")
    if not sound:
        out[-1] += (
            " **The records are damaged or incomplete, so entries can be missing here**: see "
            "the end of this section."
        )
    rows = {row for row, _remark in marked}
    if marked:
        texts = [f"row {row}{f' ({remark})' if remark else ''}" for row, remark in marked]
        text = "Presented, as marked by the author: " + "; ".join(texts) + "."
        if derivation is not None:
            text += (
                " How the headline follows from it (author's statement, not checked): " + derivation
            )
        out += ["", text]
    elif listed:
        out += ["", "No entry is marked as the source of the headline."]

    data = _Data()
    top = len(out)
    if fits:
        table = _Settings(fits, sources)
        out += ["", "### Specifications", "", *_fits(fits, table, data, rows), *table.rest()]
    if checks:
        table = _Settings(checks, sources)
        out += ["", "### Checks", "", *_checks(checks, table, data, sources, rows), *table.rest()]
    if design:
        table = _Settings(design, sources)
        out += ["", "### Design steps", ""]
        out += [*_checks(design, table, data, sources, rows, "Step"), *table.rest()]
    if failed:
        table = _Settings(failed, sources)
        out += ["", "### Failed calls", ""]
        out += _table(
            ["Row", "Call", "Settings that differ", "Data", "Error"],
            [
                [
                    _rows_cell(item, rows),
                    code(item.name, _MAX_TEXT),
                    table.row(item),
                    data.text(item),
                    code(item.error, _MAX_TEXT),
                ]
                for item in failed
            ],
        )
        out += table.rest()
    if locked is not None:
        # Written last, so that the tables give the datasets their letters.
        order = [row for row, _remark in marked]
        filtered = bool(filters)
        out[top:top] = _locked_design(locked, entries, sources, data, order, filtered, sound)
    out += data.legend()
    if unreadable or lines_unread:
        out += ["", "### Entries that cannot be read", ""]
        out += [f"- Row {row}" for row in unreadable]
        out += [f"- {text}" for text in lines_unread]
    out += ["", "### What this list can miss", ""]
    out += [f"- {note}" for note in notes]
    return "\n".join(out)
