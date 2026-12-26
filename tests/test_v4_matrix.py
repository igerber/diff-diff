"""
Enforcement for the 4.0 deprecation ledger (``docs/v4-deprecations.yaml``).

Every ledger row records the lifecycle of one API surface in the 4.0 program
(``docs/v4-design.md`` section 11 is the normative schema). This module asserts,
on every run, that each row's ``status`` matches reality at HEAD:

- ``planned`` symbol rows: the old surface resolves and the new surface does
  NOT - so a PR that ships new surface without flipping its row fails CI (the
  tripwire that keeps the ledger honest through Phases 2-5).
- ``shimmed`` rows: both surfaces resolve and the row's dedicated behavioral
  test file exists (warning-emission itself is asserted THERE, not here - this
  module is pure introspection, no fits, no data).
- ``removed``/``done`` rows keep asserting forever (anti-resurrection guard).

FORWARD-REFERENCE NOTE: ``new`` locators on ``planned`` rows name 3.9/4.0
surface that intentionally does not exist yet; this module asserts its ABSENCE.

The release-cut sweep is AUTOMATED: ``test_due_rows_are_terminal`` fails any
version bump that reaches a row's scheduled version (``removed_in``, flip
version, ``decision_due``, or ``introduced_in``) while the row has not flipped
(spec section 9) - due rows must flip or be re-scheduled in the release PR.
The ledger header may declare an OPEN CUT WINDOW (``cut_window`` + ``cut_base``,
spec section 11): rows scheduled at the window version may go terminal EARLY
(the removals land incrementally while ``__version__`` stays at ``cut_base``),
any other version bump while early-terminal rows exist is refused, and due
enforcement itself is unchanged - at the window version every scheduled row
must be terminal.

Parsing is a purpose-built line scanner (restricted-YAML format contract in the
ledger header) because the project ships no PyYAML - same precedent as
``tests/test_doc_deps_integrity.py``. A dev-side dual-parse test keeps the file
honest as real YAML wherever PyYAML happens to be installed.
"""

import importlib
import inspect
import re
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
MATRIX = REPO_ROOT / "docs" / "v4-deprecations.yaml"
SPEC = REPO_ROOT / "docs" / "v4-design.md"

# Repo-integrity test: reads docs/ artifacts relative to the repo root. The installed-package CI
# matrix copies tests/ to a temp dir where docs/ is absent - nothing to validate there, so skip
# the whole module (same guard as tests/test_doc_deps_integrity.py).
if not MATRIX.exists():
    pytest.skip(
        f"{MATRIX} not found - v4-matrix enforcement runs only from the source tree, not against "
        "an installed package copied to a temp dir.",
        allow_module_level=True,
    )

# ---------------------------------------------------------------------------
# Schema vocabulary (normative home: docs/v4-design.md section 11)
# ---------------------------------------------------------------------------
SYMBOL_KINDS = {"param", "class", "field", "function"}
NONSYMBOL_KINDS = {
    "param-value",
    "alias",
    "default-flip",
    "env-default",
    "warning-retirement",
    "behavior",
}
KINDS = SYMBOL_KINDS | NONSYMBOL_KINDS
# param-value rows share the symbol LIFECYCLE (planned -> shimmed -> removed, test_ref at
# shim/removal, due-gated) but skip reality probes - accepted values are not introspectable;
# their behavioral enforcement lives in the row's test_ref suite.
LIFECYCLE_KINDS = SYMBOL_KINDS | {"param-value"}
SYMBOL_STATUSES = {"planned", "shimmed", "removed"}
NONSYMBOL_STATUSES = {"planned", "evaluate", "done"}
WARNING_VALUES = {"FutureWarning", "DeprecationWarning"}
KNOWN_FIELDS = {
    "id",
    "kind",
    "group",
    "old",
    "new",
    "introduced_in",
    "deprecated_in",
    "removed_in",
    "status",
    "phase",
    "warning",
    "test_ref",
    "code_refs",
    "notes",
    "old_default",
    "new_default",
    "snippet",
    "old_target",
    "new_target",
    "env_var",
    "decision_due",
    "decided_default",
}
REQUIRED_FIELDS = {
    "id",
    "kind",
    "group",
    "old",
    "new",
    "deprecated_in",
    "removed_in",
    "status",
    "phase",
}
_VERSION_RE = re.compile(r"^\d+\.\d+(\.\d+)?$")
_ID_RE = re.compile(r"^M-\d{3}$")
_ROW_START_RE = re.compile(r"^  - id:\s*(\S+)\s*$")
_FIELD_RE = re.compile(r"^    ([a-z_]+):\s*(.*?)\s*$")
_MD_TOKEN_RE = re.compile(r"\[(M-\d{3})\]")

# Row-count floor: 75 rows from the Phase 1 spec + diagnostic-family amendment,
# plus the 2 Phase 2a results-contract rows (M-092/M-093) = 77, plus the 3
# gating-completeness amendment rows (M-094..M-096) = 80, plus the 19-row
# completeness sweep over public FUNCTIONS and the dCDH results mirror
# (M-097..M-115) = 99, plus Phase 2b PR 1's two rows (M-117, M-122) = 101,
# plus the ETWFE reference-period pair (M-123, M-124) = 103, plus the
# comparison-support row (M-125) = 104, plus the clustered-CR1 K_reference
# convergence row (M-126) = 105, plus the tail-df consolidation family
# (M-127 behavior + the four M-128..M-131 default-flips) = 110, plus the
# alias-diet family (M-132..M-134 alias deprecations + the M-135 __getattr__
# warning mechanism; EDiD was initially slated but RETAINED - it is the CSX
# paper's own estimator label) = 114, plus the 2(c)-ii missed-rename
# amendments (M-136 LPDiD level value; M-137/M-138 diagnostics time->post)
# = 117, plus 2b PR-3a's EfficientDiD balance_e row (M-120, claimed from the
# reserved pool) = 118, plus 2b PR-3b's Imputation/TwoStage balance_e rows
# (M-118, M-119, claimed from the reserved pool) = 120, plus 2b PR-4's
# HAD workflow-aggregate row (M-139, next free id - the reserved pool is
# spent/earmarked) = 121; + the phase-3(b) DDD merge rows (M-140/M-141 carry
# fit-time aggregate=/balance_e= onto the surviving TripleDifference, M-142 the
# pscore_trim tightening) = 124; + the CiC results-field rename (M-143) = 125;
# + the family-wide anticipation validation row (M-144) = 126; + the DML
# review-follow-ups pair (M-145 family-wide pscore_trim validation, M-146
# family-wide summary-alpha guard) = 128; + the ETWFE unsupported-period
# policy (M-147) = 129; + the SyntheticControl inner-budget pair (M-148/M-149,
# shipped by #838 without extending this floor) = 131; + the Wooldridge
# to_dataframe level twin (M-150, 4.0-cut framing) = 132; + the LWDiD
# results-contract rows (M-151/M-152 alias deprecations, M-153 to_dataframe
# reshape; 4.0-cut PR 1) = 135; + the 7b cluster-policy pair (M-154 SpilloverDiD
# df_convention, shipped 7c; M-155 the shared cluster contract) = 137; + the
# placebo-wrapper calendar-contract pair (M-156/M-157, 4.0-cut item 9b) = 139.
# Ids are never reused and terminal rows are never deleted, so the ledger
# only grows - raise the floor when rows are added; a lower parse count
# means scanner/format drift or an illegal row deletion.
ROW_COUNT_FLOOR = 139

# Committed snapshot of the shipped id set ("ids are never deleted or reused"
# contract - a delete-one-add-one edit keeps the count above the floor but trips
# this). Extend with a NEW tuple, never edit an existing one. Ranges:
# (1,8)/(10,16)/(20,27)/(30,47)/(50,58)/(60,64)/(70,77)/(80,91) = Phase 1 + the
# diagnostic-family amendment; (92,93) = Phase 2a results-contract rows;
# (94,96) = the gating-completeness amendment (two results-field mirrors of
# existing param rows, plus the wild-bootstrap exposure policy);
# (97,115) = its completeness sweep over module-level public functions
# (twowayfeweights, three HAD pretest entry points, trim_weights) plus the
# dCDH results mirror and the fourth `robust` site; (117,117)/(122,122) =
# Phase 2b PR 1 (balance_e onto aggregate(), AggregationResult); (123,124) =
# the ETWFE reference-period fix (unidentified-cohort exclusion, and the
# fail-closed guard on a design with no estimable post-treatment cell);
# (126,126) = the clustered-CR1 K_reference convergence (D1+D2 of the 3.9
# variance-consolidation program); (127,131) = the tail-df consolidation
# (M-127 behavior row = PR C's D4 + normal-theory defect fix + the
# three-value knob extension, and M-128..M-131 = the four new standalone
# df-convention default-flips joining M-004..M-006 at 4.0); (132,135) = the
# alias diet (M-132..M-134 = the CDiD/Stacked/Gardner alias deprecations,
# M-135 = the module __getattr__ FutureWarning mechanism that carries their
# 3.9 warning, since the surviving target classes have no shim; EDiD was
# initially slated but retained - the CSX paper's own estimator label).
# (120,120) =
# 2b PR-3a's EfficientDiD balance_e move (claimed from the reserved pool);
# (118,119) = 2b PR-3b's Imputation/TwoStage balance_e moves (the first and
# second reserved slots, claimed with M-021/M-022).
# M-116 and M-121 remain reserved for the later 2b PRs, not deleted - ids
# are never reused, so a gap here is intentional.
_INITIAL_ID_RANGES = [
    (1, 8),
    (10, 16),
    (20, 27),
    (30, 47),
    (50, 58),
    (60, 64),
    (70, 77),
    (80, 91),
    (92, 93),
    (94, 96),
    (97, 115),
    (117, 117),
    (120, 120),
    (122, 124),
    (125, 125),
    (126, 126),
    (127, 131),
    (132, 135),
    (136, 138),
    (118, 119),
    (139, 139),
    (140, 142),
    (143, 143),
    (144, 144),
    (145, 146),
    (147, 147),
    (148, 149),
    (150, 150),
    (151, 155),
    (156, 157),
]
EXPECTED_INITIAL_IDS = frozenset(
    f"M-{n:03d}" for lo, hi in _INITIAL_ID_RANGES for n in range(lo, hi + 1)
)


def _parse_scalar(raw):
    """Decode one restricted-YAML scalar: quotes stripped, ``null`` -> None, flow list -> list."""
    if raw == "null" or raw == "":
        return None
    if raw.startswith("[") and raw.endswith("]"):
        inner = raw[1:-1].strip()
        return [] if not inner else [item.strip().strip("\"'") for item in inner.split(",")]
    if (raw.startswith('"') and raw.endswith('"')) or (raw.startswith("'") and raw.endswith("'")):
        return raw[1:-1]
    return raw


_HEADER_RE = re.compile(r"^([a-z_]+):\s*(.*?)\s*$")
#: Header keys the ledger may declare above ``rows:`` (spec section 11, "Cut window").
KNOWN_HEADER_KEYS = {"cut_window", "cut_base"}


def parse_header(text):
    """Parse the ledger's pre-``rows:`` header scalars; returns (header, errors).

    Today the header carries the cut-window pair ``cut_window``/``cut_base`` (spec section 11):
    both must be present together ("half-declared" is an error), each must match the ledger
    version grammar, and unknown keys are errors - the header is part of the format contract.
    An absent header is legal and returns ``({}, [])``.
    """
    header, errors = {}, []
    for lineno, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped == "rows:":
            break
        m = _HEADER_RE.match(line)
        if not m:
            errors.append(f"line {lineno}: unparseable header line: {stripped!r}")
            continue
        key, raw = m.group(1), m.group(2)
        if key not in KNOWN_HEADER_KEYS:
            errors.append(f"line {lineno}: unknown header key '{key}'")
            continue
        if key in header:
            errors.append(f"line {lineno}: duplicate header key '{key}'")
            continue
        value = _parse_scalar(raw)
        if value is None or not _VERSION_RE.match(str(value)):
            errors.append(f"line {lineno}: header '{key}' must be a version, got {raw!r}")
            continue
        header[key] = value
    declared = {k for k in KNOWN_HEADER_KEYS if k in header}
    if declared and declared != KNOWN_HEADER_KEYS:
        missing = sorted(KNOWN_HEADER_KEYS - declared)
        errors.append(
            f"half-declared cut window: {sorted(declared)} present but {missing} missing - "
            "declare both or neither"
        )
    return header, errors


def parse_matrix(text):
    """Parse the restricted-YAML ledger; returns (rows, errors).

    Format errors (unknown field, content outside a row, no ``rows:`` header) are collected
    rather than raised so schema tests can report them all at once.
    """
    rows, errors = [], []
    in_rows = False
    current = None
    for lineno, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if not in_rows:
            if stripped == "rows:":
                in_rows = True
            continue
        m = _ROW_START_RE.match(line)
        if m:
            current = {"id": m.group(1)}
            rows.append(current)
            continue
        m = _FIELD_RE.match(line)
        if m and current is not None:
            key, raw = m.group(1), m.group(2)
            if key not in KNOWN_FIELDS:
                errors.append(f"line {lineno}: unknown field '{key}' (row {current['id']})")
                continue
            if key in current and key != "id":
                errors.append(f"line {lineno}: duplicate field '{key}' in row {current['id']}")
                continue
            current[key] = _parse_scalar(raw)
            continue
        errors.append(f"line {lineno}: unparseable line inside rows block: {stripped!r}")
    if not in_rows:
        errors.append("no top-level 'rows:' key found")
    return rows, errors


def validate_schema(rows):
    """Return a list of schema-violation strings (empty = valid)."""
    errors = []
    seen_ids = set()
    for row in rows:
        rid = row.get("id", "<missing>")
        if not _ID_RE.match(rid):
            errors.append(f"{rid}: id does not match M-###")
        if rid in seen_ids:
            errors.append(f"{rid}: duplicate id")
        seen_ids.add(rid)
        missing = REQUIRED_FIELDS - set(row)
        if missing:
            errors.append(f"{rid}: missing required field(s) {sorted(missing)}")
            continue
        kind, status = row["kind"], row["status"]
        if kind not in KINDS:
            errors.append(f"{rid}: unknown kind '{kind}'")
            continue
        legal = SYMBOL_STATUSES if kind in LIFECYCLE_KINDS else NONSYMBOL_STATUSES
        if status not in legal:
            errors.append(
                f"{rid}: status '{status}' illegal for kind '{kind}' (legal: {sorted(legal)})"
            )
        for vfield in ("introduced_in", "deprecated_in", "removed_in", "decision_due"):
            val = row.get(vfield)
            if val is not None and not _VERSION_RE.match(str(val)):
                errors.append(f"{rid}: {vfield}={val!r} does not match \\d+.\\d+(.\\d+)?")
        if row.get("warning") is not None and row["warning"] not in WARNING_VALUES:
            errors.append(f"{rid}: warning={row['warning']!r} not in {sorted(WARNING_VALUES)}")
        if kind in LIFECYCLE_KINDS and status in ("shimmed", "removed") and not row.get("test_ref"):
            errors.append(
                f"{rid}: status '{status}' requires a test_ref (dedicated behavioral test)"
            )
        if not row.get("code_refs"):
            errors.append(f"{rid}: code_refs must be a non-empty list")
        if kind == "default-flip" and not (row.get("old_default") and row.get("new_default")):
            errors.append(f"{rid}: default-flip requires old_default and new_default")
        if kind == "warning-retirement" and not row.get("snippet"):
            errors.append(f"{rid}: warning-retirement requires a snippet")
        if kind == "env-default" and not row.get("env_var"):
            errors.append(f"{rid}: env-default requires env_var")
        if (
            kind == "env-default"
            and status == "done"
            and row.get("decided_default") not in ("on", "off")
        ):
            errors.append(
                f"{rid}: env-default at 'done' requires decided_default: on|off "
                "(evaluated-kept-off is a first-class outcome)"
            )
        if (
            kind in ("behavior", "default-flip", "env-default")
            and status == "done"
            and not row.get("test_ref")
        ):
            errors.append(
                f"{rid}: {kind} at 'done' requires a test_ref (semantic flips need "
                "ledger-linked behavioral evidence)"
            )
        if kind == "alias" and ("old_target" not in row or "new_target" not in row):
            errors.append(f"{rid}: alias requires old_target and new_target (nullable)")
        if kind == "alias" and row.get("warning") is not None:
            errors.append(
                f"{rid}: alias rows must not declare 'warning' - an alias is the same object "
                "as its target, so the warning rides the parent class row when the target is "
                "itself deprecated, or a behavior-row __getattr__ mechanism (M-135) when the "
                "target survives"
            )
        if (
            kind in ("class", "function")
            and row.get("removed_in") is not None
            and not str(row["old"]).startswith("diff_diff:")
        ):
            errors.append(
                f"{rid}: removable {kind} rows must use a top-level 'diff_diff:' locator "
                f"(survives module deletion), got {row['old']!r}"
            )
    return errors


# ---------------------------------------------------------------------------
# Locator resolution
# ---------------------------------------------------------------------------
_LOCATOR_RE = re.compile(r"^(?P<mod>[\w.]+)(?::(?P<attrs>[\w.]+))?(?:\[(?P<param>\w+)\])?$")


def _import_module_hard(modname, rid):
    """Module import is the typo guard: failure is ALWAYS a test failure, never a legal absence."""
    try:
        return importlib.import_module(modname)
    except ImportError as exc:  # pragma: no cover - exercised only on locator typos
        pytest.fail(f"{rid}: locator module '{modname}' failed to import ({exc}) - typo'd locator?")


def resolve_locator(locator, rid, *, removed_kind=None):
    """Resolve ``module[:Attr.chain][ [param] ]``; return (resolved: bool, detail: str).

    The module part must import (hard failure otherwise). Attribute-chain or parameter absence is
    the legal, assertable signal and returns (False, why).

    ``removed_kind`` (spec section 11, "Assertion semantics", 4.0-cut PR 2) relaxes two probes
    ONLY for a row whose status is ``removed``:

    - ``"function"``: a top-level ``diff_diff:Name`` that resolves to a MODULE object counts as
      absent. Four 3.9 wrapper functions (``trop``, ``synthetic_control``, ``stacked_did``,
      ``chaisemartin_dhaultfoeuille``) shared their submodule's name; once the function is gone
      the package attribute is the submodule, not a resurrected wrapper.
    - ``"param"``: a parameter absent from the EXPLICIT signature counts as removed even when the
      callable takes ``**kwargs``. The ``shimmed`` state proved explicit presence, so the explicit
      parameter's disappearance is the observable transition; at ``planned``/``shimmed`` the
      ``**kwargs`` case stays a hard failure (absence would be unprovable there).
    """
    m = _LOCATOR_RE.match(locator)
    if m is None or (m.group("param") and not m.group("attrs")):
        pytest.fail(f"{rid}: locator {locator!r} does not match the grammar (spec section 11)")
    obj = _import_module_hard(m.group("mod"), rid)
    attrs = (m.group("attrs") or "").split(".") if m.group("attrs") else []
    for i, attr in enumerate(attrs):
        nxt = (
            inspect.getattr_static(obj, attr, None)
            if not inspect.ismodule(obj) or i > 0
            else getattr(obj, attr, None)
        )
        if nxt is None:
            nxt = getattr(obj, attr, None)
        if nxt is None:
            return False, f"attribute '{attr}' absent on {'.'.join([m.group('mod')] + attrs[:i]) }"
        obj = nxt
    param = m.group("param")
    if param is None:
        if removed_kind == "function" and inspect.ismodule(obj):
            return False, f"resolves to the submodule {obj.__name__!r}, not a function - absent"
        return True, "resolved"
    target = obj
    if inspect.isclass(target):
        target = target.__init__
    if isinstance(target, (staticmethod, classmethod, property)):
        target = getattr(target, "__func__", getattr(target, "fget", target))
    try:
        sig = inspect.signature(target)
    except (TypeError, ValueError) as exc:
        pytest.fail(f"{rid}: cannot take signature of {locator!r} ({exc})")
    if param in sig.parameters:
        return True, "param present"
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
        if removed_kind == "param":
            return False, f"param '{param}' absent from the explicit signature (**kwargs present)"
        pytest.fail(
            f"{rid}: param '{param}' not found but {locator!r} has **kwargs - absence is "
            "unprovable; use a precise locator or a dedicated row kind (spec section 11)"
        )
    return False, f"param '{param}' absent"


def _top_level_export_name(locator):
    """Return the export name for a ``diff_diff:Name`` locator (no dots, no [param]); else None."""
    m = _LOCATOR_RE.match(locator)
    if m and m.group("mod") == "diff_diff" and m.group("attrs") and not m.group("param"):
        if "." not in m.group("attrs"):
            return m.group("attrs")
    return None


def _check_all_membership(all_names, name, expect_present):
    """Pure check: is ``name``'s presence in ``__all__`` consistent with expectation?"""
    return (name in all_names) is expect_present


def _locator_class_and_attr(locator, rid):
    """For field locators ``diff_diff:Class.attr``: return (class object, attr name)."""
    m = _LOCATOR_RE.match(locator)
    if m is None or not m.group("attrs") or m.group("param"):
        pytest.fail(f"{rid}: field locator {locator!r} must be 'module:Class.attr'")
    mod = _import_module_hard(m.group("mod"), rid)
    attrs = m.group("attrs").split(".")
    obj = mod
    for attr in attrs[:-1]:
        obj = getattr(obj, attr, None)
        if obj is None:
            pytest.fail(f"{rid}: class part of field locator {locator!r} does not resolve")
    return obj, attrs[-1]


def _signature_default(locator, rid):
    """Return repr(default) for a ``Class[param]`` / ``Class.method[param]`` locator."""
    m = _LOCATOR_RE.match(locator)
    if m is None or not m.group("param"):
        pytest.fail(f"{rid}: default-flip locator {locator!r} must carry a [param]")
    resolved, _ = resolve_locator(locator, rid)
    if not resolved:
        pytest.fail(f"{rid}: default-flip param in {locator!r} does not exist")
    mod = _import_module_hard(m.group("mod"), rid)
    obj = mod
    for attr in m.group("attrs").split("."):
        obj = getattr(obj, attr)
    if inspect.isclass(obj):
        obj = obj.__init__
    return repr(inspect.signature(obj).parameters[m.group("param")].default)


# ---------------------------------------------------------------------------
# Load the real ledger once
# ---------------------------------------------------------------------------
ROWS, _PARSE_ERRORS = parse_matrix(MATRIX.read_text())
_ROW_IDS = [r.get("id", "?") for r in ROWS]
_HEADER, _HEADER_ERRORS = parse_header(MATRIX.read_text())
#: The open cut window (spec section 11). Set ONLY from a header that parsed with zero errors
#: - a malformed or half-declared header leaves both None and fails
#: ``test_ledger_header_is_well_formed`` instead of reaching the gate.
CUT_WINDOW = _HEADER.get("cut_window") if not _HEADER_ERRORS else None
CUT_BASE = _HEADER.get("cut_base") if not _HEADER_ERRORS else None


def test_matrix_parses_cleanly():
    assert not _PARSE_ERRORS, "format errors in docs/v4-deprecations.yaml:\n" + "\n".join(
        _PARSE_ERRORS
    )


def test_matrix_parsed_nonempty():
    """Guard: a scanner/format break must not silently green the reality checks below."""
    assert len(ROWS) >= ROW_COUNT_FLOOR, (
        f"only {len(ROWS)} rows parsed (floor {ROW_COUNT_FLOOR}) - scanner/format drift? "
        "Rows are never deleted, so the ledger only grows."
    )


def test_matrix_schema_valid():
    errors = validate_schema(ROWS)
    assert not errors, "schema violations in docs/v4-deprecations.yaml:\n" + "\n".join(errors)


def test_spec_tokens_resolve():
    """Every [M-###] token in docs/v4-design.md must name a ledger row (anti-drift crossref)."""
    assert SPEC.exists(), "docs/v4-design.md missing while the ledger exists"
    tokens = set(_MD_TOKEN_RE.findall(SPEC.read_text()))
    known = set(_ROW_IDS)
    dangling = sorted(tokens - known)
    assert not dangling, f"spec cites ledger rows that do not exist: {dangling}"


@pytest.mark.parametrize("row", ROWS, ids=_ROW_IDS)
def test_code_refs_exist(row):
    """code_refs must exist for non-terminal rows; test_ref must exist at ANY status.

    Terminal rows skip only the code_refs check (the referenced code may legitimately be
    deleted); their removal-pin test file must survive forever, so a declared test_ref is
    always validated (verify-paths discipline).
    """
    tref = row.get("test_ref")
    if tref:
        assert (REPO_ROOT / tref).exists(), f"{row['id']}: test_ref '{tref}' does not exist"
    if row.get("status") in ("removed", "done"):
        return
    for ref in row.get("code_refs") or []:
        assert (REPO_ROOT / ref).exists(), f"{row['id']}: code_ref '{ref}' does not exist"


def _version_tuple(version):
    """Parse '3.9' / '4.0.0' (ignoring any local suffix) into a comparable int 3-tuple.

    Padded to exactly three components so '4.0' and '4.0.0' compare EQUAL - unpadded
    tuples would make (4, 0) < (4, 0, 0) and silently skip a due gate.
    """
    core = re.split(r"[+a-zA-Z]", str(version), maxsplit=1)[0].rstrip(".")
    parts = [int(p) for p in core.split(".")]
    return tuple(parts + [0] * (3 - len(parts)))[:3]


def _scheduled_version(row):
    """The version a row's TERMINAL transition is scheduled for (spec section 11 release gate):
    ``removed_in`` for symbol/param-value/alias kinds, the flip version (``deprecated_in``) for
    default-flip/warning-retirement/behavior rows, ``decision_due`` for env-default rows."""
    kind = row["kind"]
    if kind in ("default-flip", "warning-retirement", "behavior"):
        return row.get("deprecated_in")
    if kind == "env-default":
        return row.get("decision_due")
    return row.get("removed_in")


def collect_due_problems(rows, current, cut_window=None, cut_base=None):
    """Pure due-row sweep over parsed rows at version tuple ``current`` (unit-testable).

    Rules (spec section 11 release gate):
    - symbol rows past ``removed_in`` must be ``removed``; alias rows must be ``done``;
    - default-flip / warning-retirement / behavior rows past their flip version
      (``deprecated_in``) must be ``done``;
    - env-default rows past ``decision_due`` must be ``done`` (go/no-go recorded either way);
    - ANY row past ``introduced_in`` may no longer be ``planned`` OR ``evaluate`` (the new
      surface must have shipped - this is what gates introduce-only aliases and the Phase 2
      marker; evaluate cannot satisfy an introduction);
    - symbol rows that declare a ``warning`` and are past ``deprecated_in`` must no longer
      be ``planned`` (their shim must have shipped);
    - EARLY-REMOVAL GUARD: a row must NOT be terminal while its scheduled version
      (``removed_in``, or the flip version for non-symbol kinds) is still in the future -
      the shim window is a promise to users, not a suggestion.
    - CUT WINDOW (spec section 11): when the ledger header declares ``cut_window``/``cut_base``,
      rows scheduled at exactly ``cut_window`` are exempt from the early guard (the major's
      removals land incrementally while ``__version__`` stays at ``cut_base``), and the OFF-BASE
      guard refuses any ``current`` that is neither ``cut_base`` nor ``>= cut_window`` while such
      early-terminal rows exist (no minor/patch release may ship the removals). Due enforcement
      below is NOT relaxed by the window.
    """
    if (cut_window is None) != (cut_base is None):
        raise ValueError(
            "cut_window and cut_base must be declared together (half-declared cut window: "
            f"cut_window={cut_window!r}, cut_base={cut_base!r})"
        )
    window = _version_tuple(cut_window) if cut_window is not None else None
    base = _version_tuple(cut_base) if cut_base is not None else None
    problems = []
    for row in rows:
        rid, kind, status = row["id"], row["kind"], row["status"]
        removed_in = row.get("removed_in")
        if status in ("removed", "done"):
            early_version = _scheduled_version(row)
            if early_version and current < _version_tuple(early_version):
                if window is not None and _version_tuple(early_version) == window:
                    if current != base:
                        problems.append(
                            f"{rid}: terminal under open cut window {cut_window} but "
                            f"__version__ moved off cut_base {cut_base} - release the window "
                            f"at {cut_window} or revert the bump"
                        )
                else:
                    problems.append(
                        f"{rid}: status '{status}' but its scheduled version {early_version} is "
                        f"still in the future - early removal/flip breaks the shim window promise"
                    )
        if removed_in and current >= _version_tuple(removed_in):
            if kind in LIFECYCLE_KINDS and status != "removed":
                problems.append(f"{rid}: removed_in {removed_in} is due but status is '{status}'")
            if kind == "alias" and status != "done":
                problems.append(f"{rid}: removed_in {removed_in} is due but status is '{status}'")
        if kind in ("default-flip", "warning-retirement", "behavior"):
            flip = row.get("deprecated_in")
            if flip and current >= _version_tuple(flip) and status != "done":
                problems.append(f"{rid}: flip version {flip} is due but status is '{status}'")
        decision_due = row.get("decision_due")
        if kind == "env-default" and decision_due and current >= _version_tuple(decision_due):
            if status != "done":
                problems.append(
                    f"{rid}: decision_due {decision_due} is due but status is '{status}' "
                    "(record the go/no-go either way)"
                )
        introduced_in = row.get("introduced_in")
        if (
            introduced_in
            and current >= _version_tuple(introduced_in)
            and status
            in (
                "planned",
                "evaluate",
            )
        ):
            problems.append(
                f"{rid}: introduced_in {introduced_in} is due but status is '{status}' - the "
                "new surface must have shipped (evaluate cannot satisfy an introduction)"
            )
        if (
            kind in LIFECYCLE_KINDS
            and row.get("warning")
            and row.get("deprecated_in")
            and current >= _version_tuple(row["deprecated_in"])
            and status == "planned"
        ):
            problems.append(
                f"{rid}: deprecated_in {row['deprecated_in']} is due but status is still "
                "'planned' (shim not shipped?)"
            )
    return problems


def test_due_rows_are_terminal():
    """Release gate: the automated form of the 4.0-cut sweep (spec section 9). A release
    bump whose version reaches a row's scheduled version fails CI unless the row flipped
    or was explicitly re-scheduled in the release PR."""
    import diff_diff

    problems = collect_due_problems(
        ROWS, _version_tuple(diff_diff.__version__), cut_window=CUT_WINDOW, cut_base=CUT_BASE
    )
    assert not problems, (
        f"rows due at version {diff_diff.__version__} have not flipped "
        "(flip them or re-schedule in the release PR):\n" + "\n".join(problems)
    )


def test_initial_ids_never_deleted():
    """The shipped id set is immutable: ids are never deleted or reused (spec section 11).

    ROW_COUNT_FLOOR alone would let a delete-one-add-one edit pass; this snapshot cannot.
    Extends as rows ship (132 as of the 4.0-cut framing:
    Phase 1 + diagnostic-family + M-092/M-093 + M-094..M-096 + the
    M-097..M-115 public-function completeness sweep + M-117..M-120/M-122 +
    M-123/M-124 + M-125 + M-126 + M-127..M-131 + M-132..M-135 +
    M-136..M-138 + M-139 + M-140..M-142 + M-143 + M-144 + M-145/M-146 + M-147 +
    M-148/M-149 (shipped by #838 without extending the snapshot; added at the
    4.0-cut framing) + M-150 + M-151..M-153 (the LWDiD results-contract rows,
    4.0-cut PR 1) + M-154/M-155 (the 7b cluster-policy pair))."""
    missing = sorted(EXPECTED_INITIAL_IDS - set(_ROW_IDS))
    assert not missing, f"ledger rows deleted (ids are permanent): {missing}"
    assert len(EXPECTED_INITIAL_IDS) == 139


def test_version_tuple_pads_to_three_components():
    """'4.0' and '4.0.0' must compare EQUAL - unpadded tuples would skip due gates."""
    assert _version_tuple("4.0") == _version_tuple("4.0.0") == (4, 0, 0)
    assert _version_tuple("3.9") < _version_tuple("4.0.0")
    overdue = {
        "id": "M-905",
        "kind": "param",
        "old": "diff_diff:SyntheticDiD[lambda_reg]",
        "new": None,
        "deprecated_in": "3.0.0",
        "removed_in": "4.0.0",
        "status": "shimmed",
        "phase": 5,
    }
    # current version stated with two components, row with three: still due
    assert collect_due_problems([overdue], _version_tuple("4.0"))


def test_all_membership_helper_semantics():
    """Pure semantics of the __all__ consistency check used by the reality tests."""
    assert _check_all_membership(["A", "B"], "A", True)
    assert _check_all_membership(["A", "B"], "C", False)
    assert not _check_all_membership(["A", "B"], "Stale", True)  # missing but expected present
    assert not _check_all_membership(["A", "Stale"], "Stale", False)  # stale entry not removed


@pytest.mark.parametrize(
    ("row_overrides", "current", "expected_substring", "clean_at"),
    [
        # overdue introduce-only alias: introduced_in due but still planned
        (
            {
                "id": "M-901",
                "kind": "alias",
                "old": "SCM",
                "new": None,
                "old_target": None,
                "new_target": "diff_diff:SyntheticControl",
                "introduced_in": "3.9",
                "deprecated_in": None,
                "removed_in": None,
                "status": "planned",
                "phase": 2,
            },
            (3, 9, 0),
            "introduced_in 3.9 is due",
            (3, 8, 0),
        ),
        # overdue env-default evaluation: decision_due due but not done
        (
            {
                "id": "M-902",
                "kind": "env-default",
                "old": "diff_diff.linalg:_resolve_solve_ols_fastpath",
                "new": None,
                "deprecated_in": None,
                "removed_in": None,
                "decision_due": "4.0",
                "status": "evaluate",
                "phase": 5,
            },
            (4, 0, 0),
            "decision_due 4.0 is due",
            (3, 9, 0),
        ),
        # overdue removal: removed_in due but still shimmed
        (
            {
                "id": "M-903",
                "kind": "param",
                "old": "diff_diff:SyntheticDiD[lambda_reg]",
                "new": None,
                "deprecated_in": "3.0.0",
                "removed_in": "4.0",
                "status": "shimmed",
                "phase": 5,
            },
            (4, 0, 0),
            "removed_in 4.0 is due",
            (3, 9, 0),
        ),
        # introduced_in cannot be dodged via 'evaluate' (behavior-row bypass regression)
        (
            {
                "id": "M-907",
                "kind": "behavior",
                "old": "diff_diff:BaconDecompositionResults",
                "new": None,
                "introduced_in": "3.9",
                "deprecated_in": None,
                "removed_in": None,
                "status": "evaluate",
                "phase": 2,
            },
            (3, 9, 0),
            "evaluate cannot satisfy an introduction",
            (3, 8, 0),
        ),
        # overdue param-value removal: value migrations are due-gated like symbol rows
        (
            {
                "id": "M-906",
                "kind": "param-value",
                "old": "diff_diff:WooldridgeDiDResults.aggregate[type]=event",
                "new": "diff_diff:WooldridgeDiDResults.aggregate[type]=event_study",
                "deprecated_in": "3.9",
                "removed_in": "4.0",
                "status": "shimmed",
                "phase": 5,
            },
            (4, 0, 0),
            "removed_in 4.0 is due",
            (3, 9, 0),
        ),
        # EARLY removal: row flipped to removed while removed_in is still in the future
        (
            {
                "id": "M-904",
                "kind": "param",
                "old": "diff_diff:SyntheticDiD[lambda_reg]",
                "new": None,
                "deprecated_in": "3.0.0",
                "removed_in": "5.0",
                "status": "removed",
                "phase": 5,
            },
            (4, 0, 0),
            "still in the future",
            (5, 0, 0),
        ),
    ],
    ids=[
        "overdue-introduce-only-alias",
        "overdue-env-default-decision",
        "overdue-removal",
        "introduced-in-evaluate-bypass",
        "overdue-param-value-removal",
        "early-removal-before-schedule",
    ],
)
def test_due_gate_catches_overdue_rows(row_overrides, current, expected_substring, clean_at):
    """Negative coverage for the release gate: each bad shape must be reported at ``current``
    and clean at ``clean_at`` (the gate is version-driven, not static)."""
    problems = collect_due_problems([row_overrides], current)
    assert any(
        expected_substring in p for p in problems
    ), f"expected a due-gate problem containing {expected_substring!r}, got: {problems}"
    assert not collect_due_problems([row_overrides], clean_at)


def test_removed_probe_treats_submodule_as_absent():
    """A removed wrapper that shared its submodule's name: the package attribute is the module."""
    import diff_diff

    assert inspect.ismodule(diff_diff.bacon)  # a submodule attribute (never a wrapper's name)
    resolved, _ = resolve_locator("diff_diff:bacon", "M-9xx")
    assert resolved  # the default probe sees an attribute
    resolved, detail = resolve_locator("diff_diff:bacon", "M-9xx", removed_kind="function")
    assert not resolved and "submodule" in detail
    # a real function object still counts as a resurrection under the removed probe
    resolved, _ = resolve_locator("diff_diff:twowayfeweights", "M-9xx", removed_kind="function")
    assert resolved


def test_removed_probe_accepts_explicit_absence_despite_var_kwargs():
    """`permutation_test` takes **estimator_kwargs: absence is unprovable at planned/shimmed
    (hard failure) but the explicit parameter's disappearance is assertable at removed."""
    locator = "diff_diff.diagnostics:permutation_test[definitely_not_a_parameter]"
    with pytest.raises(pytest.fail.Exception, match="absence is unprovable"):
        resolve_locator(locator, "M-9xx")
    resolved, detail = resolve_locator(locator, "M-9xx", removed_kind="param")
    assert not resolved and "explicit signature" in detail


_WINDOW_ROW = {
    "id": "M-910",
    "kind": "param",
    "old": "diff_diff:SyntheticDiD[lambda_reg]",
    "new": None,
    "deprecated_in": "3.9",
    "removed_in": "4.0",
    "status": "removed",
    "phase": 5,
}


@pytest.mark.parametrize(
    "row, current, cut_window, cut_base, expect_clean, expected_substring",
    [
        (dict(_WINDOW_ROW), (3, 13, 0), "4.0", "3.13.0", True, None),
        (
            {
                "id": "M-911",
                "kind": "behavior",
                "old": "diff_diff:SpilloverDiD[cluster]",
                "new": None,
                "deprecated_in": "4.0",
                "removed_in": None,
                "status": "done",
                "phase": 5,
            },
            (3, 13, 0),
            "4.0",
            "3.13.0",
            True,
            None,
        ),
        (
            {
                "id": "M-912",
                "kind": "env-default",
                "old": "diff_diff.linalg:_resolve_solve_ols_fastpath",
                "new": None,
                "deprecated_in": None,
                "removed_in": None,
                "decision_due": "4.0",
                "decided_default": "off",
                "status": "done",
                "phase": 5,
            },
            (3, 13, 0),
            "4.0",
            "3.13.0",
            True,
            None,
        ),
        (
            dict(_WINDOW_ROW, removed_in="5.0"),
            (3, 13, 0),
            "4.0",
            "3.13.0",
            False,
            "still in the future",
        ),
        (dict(_WINDOW_ROW), (3, 13, 0), None, None, False, "still in the future"),
        (dict(_WINDOW_ROW), (3, 14, 0), "4.0", "3.13.0", False, "moved off cut_base"),
        (dict(_WINDOW_ROW), (3, 13, 1), "4.0", "3.13.0", False, "moved off cut_base"),
        (dict(_WINDOW_ROW), (4, 0, 0), "4.0", "3.13.0", True, None),
        (
            dict(_WINDOW_ROW, status="shimmed"),
            (4, 0, 0),
            "4.0",
            "3.13.0",
            False,
            "removed_in 4.0 is due",
        ),
    ],
    ids=[
        "early-removal-inside-open-window",
        "early-flip-behavior-inside-window",
        "early-env-default-inside-window",
        "early-removal-outside-window",
        "no-window-still-guards",
        "minor-bump-off-base-trips",
        "patch-bump-off-base-trips",
        "release-closes-window",
        "window-does-not-hide-overdue",
    ],
)
def test_cut_window_semantics(row, current, cut_window, cut_base, expect_clean, expected_substring):
    """The cut window relaxes ONLY the early guard, only for its own version, only while
    ``current`` sits at ``cut_base`` (or has reached the window); due enforcement is untouched."""
    problems = collect_due_problems([row], current, cut_window=cut_window, cut_base=cut_base)
    if expect_clean:
        assert not problems, problems
    else:
        assert any(
            expected_substring in p for p in problems
        ), f"expected a problem containing {expected_substring!r}, got: {problems}"


def test_collect_due_problems_rejects_half_declared_window():
    with pytest.raises(ValueError, match="half-declared cut window"):
        collect_due_problems([dict(_WINDOW_ROW)], (3, 13, 0), cut_window="4.0")


@pytest.mark.parametrize(
    "text, expected_header, n_errors",
    [
        ("rows:\n  - id: M-001\n", {}, 0),
        (
            'cut_window: "4.0"\ncut_base: "3.13.0"\nrows:\n',
            {"cut_window": "4.0", "cut_base": "3.13.0"},
            0,
        ),
        (
            '# comment\ncut_window: "4.0"\n\ncut_base: "3.13.0"\nrows:\n',
            {"cut_window": "4.0", "cut_base": "3.13.0"},
            0,
        ),
        ('cut_window: "4"\ncut_base: "3.13.0"\nrows:\n', {"cut_base": "3.13.0"}, 2),
        ('cut_window: "4.0"\nrows:\n', {"cut_window": "4.0"}, 1),
        (
            'cut_window: "4.0"\ncut_base: "3.13.0"\nfoo: "1.0"\nrows:\n',
            {"cut_window": "4.0", "cut_base": "3.13.0"},
            1,
        ),
    ],
    ids=[
        "no-header",
        "both-keys",
        "comments-and-blanks-ignored",
        "malformed-version-leaves-half-declared",
        "half-declared",
        "unknown-key",
    ],
)
def test_parse_header_cases(text, expected_header, n_errors):
    """The header parser is exercised on TEXT (not decoded arguments): absent header, the
    cut-window pair, malformed versions, a half-declared pair and unknown keys."""
    header, errors = parse_header(text)
    assert header == expected_header
    assert len(errors) == n_errors, errors


def test_ledger_header_is_well_formed():
    """The real ledger's header parses with zero errors (a malformed/half-declared header
    leaves CUT_WINDOW/CUT_BASE None and must fail HERE, never reach the gate silently)."""
    assert not _HEADER_ERRORS, _HEADER_ERRORS


def test_ledger_header_declares_cut_window():
    """The 4.0 cut window is declared (spec section 11): it names a version some row is
    scheduled at, and while the window is OPEN (``__version__`` below it) ``cut_base`` must equal
    the shipped ``__version__`` - the off-base guard's reference point. Once ``__version__``
    reaches the window the keys are a historical record (a row scheduled past the window would
    legitimately stay non-terminal, so nothing is asserted then; since item 9b retired the 5.0
    field-alias window no such row exists)."""
    import diff_diff

    assert CUT_WINDOW == "4.0"
    assert CUT_BASE is not None
    scheduled = {_version_tuple(v) for v in (_scheduled_version(r) for r in ROWS) if v is not None}
    assert _version_tuple(CUT_WINDOW) in scheduled, "cut_window names no scheduled version"
    if _version_tuple(diff_diff.__version__) < _version_tuple(CUT_WINDOW):
        assert _version_tuple(CUT_BASE) == _version_tuple(diff_diff.__version__), (
            f"cut window {CUT_WINDOW} is open but cut_base {CUT_BASE} != "
            f"__version__ {diff_diff.__version__}"
        )


@pytest.mark.parametrize("row", ROWS, ids=_ROW_IDS)
def test_row_matches_reality(row, monkeypatch):
    """The core enforcement: each row's status must match reality at HEAD (spec section 11)."""
    rid, kind, status = row["id"], row["kind"], row["status"]
    old, new = row["old"], row["new"]

    if kind == "param-value":
        pytest.skip(
            "no reality probe (accepted values are not introspectable); lifecycle is "
            "schema+due-gate enforced and value behavior lives in the row's test_ref suite"
        )
    if kind == "behavior":
        pytest.skip("schema-checked kind; flipped manually, swept at the cut")

    if kind in ("param", "class", "function"):
        if status == "planned":
            resolved, detail = resolve_locator(old, rid)
            assert resolved, f"{rid} planned but old {old!r} does not resolve ({detail})"
            if new is not None:
                resolved, detail = resolve_locator(new, rid)
                assert not resolved, (
                    f"{rid} planned but new {new!r} ALREADY resolves - the owning PR must flip "
                    f"this row to 'shimmed' in the same diff (docs/v4-design.md section 11)"
                )
        elif status == "shimmed":
            resolved, detail = resolve_locator(old, rid)
            assert resolved, f"{rid} shimmed but old {old!r} does not resolve ({detail})"
            if new is not None:
                resolved, detail = resolve_locator(new, rid)
                assert resolved, f"{rid} shimmed but new {new!r} does not resolve ({detail})"
        elif status == "removed":
            resolved, _ = resolve_locator(old, rid, removed_kind=kind)
            assert not resolved, f"{rid} removed but old {old!r} still resolves (resurrection?)"
            if new is not None:
                resolved, detail = resolve_locator(new, rid)
                assert resolved, f"{rid} removed but new {new!r} does not resolve ({detail})"
        if _top_level_export_name(old) is not None:
            import diff_diff

            name = _top_level_export_name(old)
            expect = status != "removed"
            assert _check_all_membership(diff_diff.__all__, name, expect), (
                f"{rid}: '{name}' should {'be' if expect else 'NOT be'} in diff_diff.__all__ at "
                f"status '{status}' (stale __all__ entries break `from diff_diff import *`)"
            )

    elif kind == "field":
        cls, old_attr = _locator_class_and_attr(old, rid)
        fields = getattr(cls, "__dataclass_fields__", {})
        if status == "planned":
            assert old_attr in fields, f"{rid} planned but '{old_attr}' is not a dataclass field"
            if new is not None:
                _, new_attr = _locator_class_and_attr(new, rid)
                assert new_attr not in fields, (
                    f"{rid} planned but '{new_attr}' is ALREADY a dataclass field - flip the row "
                    "in the storage-flip PR (a property is expected and fine at this status)"
                )
        elif status == "shimmed":
            assert (
                old_attr not in fields
            ), f"{rid} shimmed but '{old_attr}' is still a dataclass field (flip not shipped?)"
            assert (
                inspect.getattr_static(cls, old_attr, None) is not None
            ), f"{rid} shimmed but '{old_attr}' does not resolve as a descriptor"
            if new is not None:
                _, new_attr = _locator_class_and_attr(new, rid)
                assert new_attr in fields, f"{rid} shimmed but '{new_attr}' is not the native field"
        elif status == "removed":
            assert (
                inspect.getattr_static(cls, old_attr, None) is None and old_attr not in fields
            ), f"{rid} removed but '{old_attr}' still present (resurrection?)"
        # Family checks are ADDITIVE to the status branches above (a plain `if`, never part of
        # the status elif chain - review round 6 caught the base assertions being skipped).
        if row.get("group") == "field-flip":
            # The flip is a FAMILY move (spec section 5): the headline pair is the assertable
            # anchor, but the whole canonical quintet and every overall_* sibling flip together.
            quintet = ("att", "se", "t_stat", "p_value", "conf_int")
            if status == "planned":
                for name in quintet:
                    assert inspect.getattr_static(cls, name, None) is not None, (
                        f"{rid}: canonical '{name}' no longer resolves on {cls.__name__} - the "
                        "3.x property surface regressed"
                    )
            elif status in ("shimmed", "removed"):
                # Keeps asserting at 'removed' too (post-5.0): terminal rows guard forever
                # against quintet regressions or deprecated siblings resurrecting as native.
                for name in quintet:
                    assert name in fields, (
                        f"{rid} {status} but canonical '{name}' is not a native dataclass field "
                        f"on {cls.__name__} - partial quintet migration"
                    )
                # Row-specific deprecated family, NOT a broad overall_* prefix match - other
                # overall_* estimand families (e.g. ContinuousDiD's overall_acrt*) are separate
                # estimands governed by their own rows, if any. Both sibling conventions are
                # covered: CS-style (overall_att -> overall_se) and ContinuousDiD-style
                # (overall_att -> overall_att_se).
                _, new_attr = _locator_class_and_attr(new, rid)
                family = {old_attr}
                for canonical in quintet[1:]:
                    family.add(old_attr.replace(new_attr, canonical, 1))
                    family.add(f"{old_attr}_{canonical}")
                leftovers = sorted(f for f in fields if f in family)
                assert not leftovers, (
                    f"{rid} {status} but deprecated siblings remain native fields on "
                    f"{cls.__name__}: {leftovers} - the family flips together"
                )

    elif kind == "alias":
        import diff_diff

        if status in ("planned", "evaluate"):
            if row["old_target"] is None:
                assert not hasattr(diff_diff, old), (
                    f"{rid} introduce-only alias '{old}' ALREADY exists - flip the row in the "
                    "introducing PR"
                )
                alias_in_all = False
            else:
                target_resolved = _resolve_alias_target(row["old_target"], rid)
                assert (
                    getattr(diff_diff, old, None) is target_resolved
                ), f"{rid}: alias '{old}' is not identical to {row['old_target']}"
                alias_in_all = True
        else:  # done
            if row["new_target"] is None:
                assert not hasattr(diff_diff, old), f"{rid} done but alias '{old}' still exists"
                alias_in_all = False
            else:
                target_resolved = _resolve_alias_target(row["new_target"], rid)
                assert (
                    getattr(diff_diff, old, None) is target_resolved
                ), f"{rid} done but alias '{old}' does not point at {row['new_target']}"
                alias_in_all = True
        assert _check_all_membership(diff_diff.__all__, old, alias_in_all), (
            f"{rid}: alias '{old}' should {'be' if alias_in_all else 'NOT be'} in "
            f"diff_diff.__all__ at status '{status}'"
        )

    elif kind == "default-flip":
        expected = row["old_default"] if status in ("planned", "evaluate") else row["new_default"]
        actual = _signature_default(old, rid)
        assert (
            actual == expected
        ), f"{rid}: {old!r} default is {actual}, expected {expected} at status '{status}'"

    elif kind == "env-default":
        monkeypatch.delenv(row["env_var"], raising=False)
        m = _LOCATOR_RE.match(old)
        mod = _import_module_hard(m.group("mod"), rid)
        resolver = getattr(mod, m.group("attrs"), None)
        assert resolver is not None, f"{rid}: resolver {old!r} does not resolve"
        result = bool(resolver())
        if status == "done":
            # decided_default records the go/no-go outcome ("on" = flipped, "off" =
            # evaluated and kept off - both are first-class terminal states).
            expected = row.get("decided_default") == "on"
        else:
            expected = False
        assert result is expected, (
            f"{rid}: {old!r}() with {row['env_var']} unset returned {result}, expected {expected} "
            f"at status '{status}' (decided_default={row.get('decided_default')!r})"
        )

    elif kind == "warning-retirement":
        text = (REPO_ROOT / row["code_refs"][0]).read_text()
        present = row["snippet"] in text
        if status in ("planned", "evaluate"):
            assert present, (
                f"{rid}: snippet {row['snippet']!r} not found in {row['code_refs'][0]} - if the "
                "message was reworded, update this row's snippet in the same PR"
            )
        else:
            assert not present, f"{rid} done but snippet still present in {row['code_refs'][0]}"


def _resolve_alias_target(locator, rid):
    m = _LOCATOR_RE.match(locator)
    if m is None or not m.group("attrs") or m.group("param"):
        pytest.fail(f"{rid}: alias target {locator!r} must be 'module:Name'")
    mod = _import_module_hard(m.group("mod"), rid)
    obj = mod
    for attr in m.group("attrs").split("."):
        obj = getattr(obj, attr, None)
        if obj is None:
            pytest.fail(f"{rid}: alias target {locator!r} does not resolve")
    return obj


# ---------------------------------------------------------------------------
# Scanner/validator self-tests (committed negative coverage - a regression in
# the scanner must not silently green the whole matrix)
# ---------------------------------------------------------------------------
_BASE_ROW = (
    "rows:\n"
    "  - id: M-900\n"
    "    kind: param\n"
    "    group: fixture\n"
    '    old: "diff_diff:DifferenceInDifferences.fit[time]"\n'
    "    new: null\n"
    '    deprecated_in: "3.9"\n'
    '    removed_in: "4.0"\n'
    "    status: planned\n"
    "    phase: 2\n"
    "    code_refs: [diff_diff/estimators.py]\n"
)


def _schema_errors_for(text):
    rows, parse_errors = parse_matrix(text)
    return parse_errors + validate_schema(rows)


@pytest.mark.parametrize(
    ("mutation", "expected_substring"),
    [
        (lambda t: t.replace("    kind: param\n", "    kindd: param\n"), "unknown field"),
        (lambda t: t + _BASE_ROW.split("rows:\n")[1], "duplicate id"),
        (lambda t: t.replace("    status: planned\n", "    status: done\n"), "illegal for kind"),
        (lambda t: t.replace("    status: planned\n", ""), "missing required field"),
        (lambda t: t.replace('"4.0"', '"four"'), "does not match"),
        (
            lambda t: t.replace("    status: planned\n", "    status: shimmed\n"),
            "requires a test_ref",
        ),
        (
            lambda t: t.replace("    kind: param\n", "    kind: class\n").replace(
                '"diff_diff:DifferenceInDifferences.fit[time]"', '"diff_diff.estimators:Foo"'
            ),
            "top-level 'diff_diff:' locator",
        ),
        (
            lambda t: t.replace("    code_refs: [diff_diff/estimators.py]\n", ""),
            "code_refs must be a non-empty list",
        ),
        (lambda t: t.replace("    group: fixture\n", ""), "missing required field"),
        (
            lambda t: t.replace("    kind: param\n", "    kind: param-value\n").replace(
                "    status: planned\n", "    status: shimmed\n"
            ),
            "requires a test_ref",
        ),
        (
            lambda t: t.replace("    kind: param\n", "    kind: behavior\n").replace(
                "    status: planned\n", "    status: done\n"
            ),
            "ledger-linked behavioral evidence",
        ),
    ],
    ids=[
        "unknown-field",
        "duplicate-id",
        "status-illegal-for-kind",
        "missing-required",
        "bad-version",
        "shimmed-without-test-ref",
        "dotted-locator-on-removable",
        "empty-code-refs",
        "missing-group",
        "param-value-shimmed-without-test-ref",
        "behavior-done-without-test-ref",
    ],
)
def test_schema_rejects_bad_rows(mutation, expected_substring):
    errors = _schema_errors_for(mutation(_BASE_ROW))
    assert any(
        expected_substring in e for e in errors
    ), f"expected a schema error containing {expected_substring!r}, got: {errors}"


def test_base_fixture_row_is_clean():
    """The mutation baseline itself must be schema-clean, or the negative tests prove nothing."""
    assert _schema_errors_for(_BASE_ROW) == []


def test_dual_parse_against_real_yaml_when_available():
    """Dev-only: wherever PyYAML happens to be installed, the purpose-built scanner must agree
    with a real YAML load (CI does not install PyYAML - skipped there by design)."""
    yaml = pytest.importorskip("yaml")
    loaded = yaml.safe_load(MATRIX.read_text())
    assert isinstance(loaded, dict) and "rows" in loaded, "ledger is not valid YAML"
    real_ids = [r["id"] for r in loaded["rows"]]
    assert real_ids == _ROW_IDS, "scanner row ids diverge from yaml.safe_load - format drift"


# ---------------------------------------------------------------------------
# Migration-guide parity (docs/migration-4.0.md) - spec section 9 checklist item 3
# ---------------------------------------------------------------------------
GUIDE = REPO_ROOT / "docs" / "migration-4.0.md"

#: Cells that would tell a reader nothing is required of them. Asserted against the
#: `Fix` column of EVERY null-successor row (not just the 12 that are obviously
#: behavioural): `new: null` means "the ledger names no successor locator", which
#: says nothing about whether work is needed, so a no-op phrase is never safe there.
#: Matched as whole phrases, never as substrings - a bare "none" would fire on the
#: legitimate `cluster=None` / `summary(alpha=None)` that two of these cells must state.
_NO_OP_FIX_RE = re.compile(
    r"\b(nothing to do|no action (is )?(required|needed)|no change (is )?(required|needed)|n/a)\b",
    re.IGNORECASE,
)


def _at_4_0(version):
    """True when ``version`` is present and denotes 4.0 (``_version_tuple`` raises on None)."""
    return version is not None and _version_tuple(version) == (4, 0, 0)


def _changes_at_4_0(row):
    """Does this row require reader action at the 4.0 cut?

    Keyed on the two LIFECYCLE version fields only - a symbol removed at 4.0, or one
    whose deprecation warning starts firing at 4.0 (behavior rows such as the placebo-wrapper
    calendar contract M-156/M-157; the ``field-flip`` family was removed at 4.0 by item 9b and
    qualifies through ``removed_in``). 115 of the 139 rows qualify.

    The 24 that do not, and why (this enumeration is the contract - a reader of the
    guide must be able to trust that nothing 4.0-relevant was dropped):

    - 12 ``behavior`` rows with ``introduced_in: 3.9`` and no dep/rem: already shipped
      in 3.9, so there is no 4.0 action. They get their own guide section, not an
      appendix row.
    - 7 ``behavior`` rows with ``introduced_in: 4.0`` and no deprecation/removal
      fields (``M-144`` anticipation validation, ``M-145`` pscore_trim validation,
      ``M-146`` summary-alpha guard, ``M-147`` ETWFE unsupported-period policy,
      ``M-153`` LWDiD to_dataframe reshape, ``M-154`` SpilloverDiD df_convention (7c),
      ``M-155`` the shared cluster contract - the post-cut behavior changes): they land
      AT 4.0 but remove/deprecate nothing, so they appear in the guide's
      "Remaining 4.0 changes" prose, not the ledger-derived appendix.
    - ``M-062``, ``M-063``: aliases, introduce-only / all lifecycle fields null.
    - ``M-030``, ``M-031``, ``M-082``: ``deprecated_in: 3.9`` with ``removed_in: null``, because
      the NAME ``time`` survives with a new meaning. Their 4.0 enforcement rows
      (``M-158``, ``M-085`` and ``M-083`` respectively) DO qualify and carry the raise.
    - ``M-008``: ``decision_due: 4.0``, decided at the 4.0-cut framing (``status: done``,
      ``decided_default: off`` - evaluated, kept off). ``decision_due`` is deliberately NOT
      part of this predicate: a kept-off decision changes nothing a user must act on, so
      it is documented in the guide's prose rather than as an appendix row.
      ``collect_due_problems`` does gate on ``decision_due`` - that is the release sweep,
      a different question from "what must a user change".
    """
    return _at_4_0(row.get("removed_in")) or _at_4_0(row.get("deprecated_in"))


def _guide_table_rows(text, header_first_cell):
    """Parse the MyST pipe table whose header row starts with ``header_first_cell``.

    Returns a list of cell-lists (header and the ``---`` separator dropped). Tables are
    discriminated by their header, not by position, so adding prose between them is safe.
    """
    rows = []
    in_table = False
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped.startswith("|"):
            in_table = False
            continue
        cells = [c.strip() for c in stripped.strip("|").split("|")]
        if not in_table:
            if cells and cells[0] == header_first_cell:
                in_table = True
            continue
        if all(set(c) <= set("-: ") for c in cells):  # the |---|---| separator
            continue
        rows.append(cells)
    return rows


def _qualifying_rows():
    return [r for r in ROWS if _changes_at_4_0(r)]


def _appendix_rows():
    return _guide_table_rows(GUIDE.read_text(), "Row")


def _orientation_rows():
    return _guide_table_rows(GUIDE.read_text(), "Area")


def test_migration_guide_exists():
    """Spec section 9 checklist item 3. Every gate below reads this file."""
    assert GUIDE.exists(), (
        f"{GUIDE.relative_to(REPO_ROOT)} is missing - it is checklist item 3 of the 3.9-cut "
        "checklist (docs/v4-design.md section 9)."
    )


def test_migration_guide_appendix_covers_every_4_0_change():
    """The appendix has EXACTLY one row per ledger row that changes at 4.0.

    Compared as multisets, not sets: a duplicated M-id would satisfy set equality while
    breaking the appendix's stated contract that a ctrl-F on a symbol lands once.
    """
    from collections import Counter

    expected = Counter(r["id"] for r in _qualifying_rows())
    actual = Counter(cells[0] for cells in _appendix_rows())
    missing = sorted((expected - actual).elements())
    stale = sorted((actual - expected).elements())
    assert not missing and not stale, (
        f"migration guide appendix drifted from the ledger:\n"
        f"  missing rows (in ledger, absent from the guide): {missing}\n"
        f"  stale/duplicated rows (in the guide, not a qualifying ledger row): {stale}"
    )


def test_migration_guide_appendix_cells_match_the_ledger():
    """Group/Old/New are compared against the ledger literally; Fix must be substantive.

    ``New`` has exactly three legal renderings, and the gate must encode all three or it
    cannot pass its own prescribed table:
      1. the ledger's ``new`` locator verbatim;
      2. an em dash where ``new`` is null;
      3. the locator plus the unavailable marker, for successors the ledger names but
         that do not exist yet (M-140/M-141).
    """
    by_id = {r["id"]: r for r in _qualifying_rows()}
    problems = []
    for cells in _appendix_rows():
        rid, group, old, new, fix = (cells + [""] * 5)[:5]
        # The guide renders locators as inline code; the ledger stores them bare.
        old = old.strip("`")
        row = by_id.get(rid)
        if row is None:
            continue  # covered by the coverage gate above
        if group != (row.get("group") or ""):
            problems.append(f"{rid}: Group is {group!r}, ledger says {row.get('group')!r}")
        if old != (row.get("old") or ""):
            problems.append(f"{rid}: Old is {old!r}, ledger says {row.get('old')!r}")
        expected_new = row.get("new")
        if expected_new is None:
            if new != "—":
                problems.append(
                    f"{rid}: ledger has no successor; New must be an em dash, got {new!r}"
                )
        elif expected_new not in new:
            problems.append(f"{rid}: New is {new!r}, ledger says {expected_new!r}")
        if not fix.strip():
            problems.append(f"{rid}: Fix cell is empty")
        elif expected_new is None and _NO_OP_FIX_RE.search(fix):
            problems.append(
                f"{rid}: Fix reads {fix!r}. A null successor does NOT mean no action - this row "
                "is a default flip, behaviour change, translation or replacement; state it."
            )
    assert (
        not problems
    ), "migration guide appendix cells disagree with the ledger:\n  " + "\n  ".join(problems)


def test_migration_guide_appendix_is_sorted():
    """Sorted by group, then id - the appendix's stated lookup contract."""
    keys = [(cells[1], cells[0]) for cells in _appendix_rows()]
    assert keys == sorted(keys), "appendix rows are not sorted by (group, id)"


def test_migration_guide_orientation_table_covers_every_group():
    """One orientation row per group with at least one qualifying row, and no others."""
    expected = {r.get("group") for r in _qualifying_rows()}
    actual = {cells[0] for cells in _orientation_rows()}
    missing, stale = sorted(expected - actual), sorted(actual - expected)
    assert not missing and not stale, (
        f"orientation table drifted:\n  missing groups: {missing}\n"
        f"  groups with zero qualifying rows (or typos): {stale}"
    )


# --- parser unit tests: a table parser that silently matches nothing would make every
# --- gate above vacuously green, so the parser is pinned on hand-built input.
_SAMPLE_TABLE = """
Some prose that is not a table.

| Row | Group | Old | New | Fix |
|---|---|---|---|---|
| M-001 | grp-a | `diff_diff:A.b` | — | Drop it. |
| M-002 | grp-b | `diff_diff:C.d` | `diff_diff:C.e` | Rename it. |

More prose.

| Area | What changes | Rows | Where |
|---|---|---|---|
| grp-a | something | 1 | S1 |
"""


def test_table_parser_finds_rows_and_discriminates_by_header():
    appendix = _guide_table_rows(_SAMPLE_TABLE, "Row")
    assert [c[0] for c in appendix] == ["M-001", "M-002"], "appendix rows not parsed"
    assert appendix[0][3] == "—" and appendix[1][3] == "`diff_diff:C.e`"
    orientation = _guide_table_rows(_SAMPLE_TABLE, "Area")
    assert [c[0] for c in orientation] == ["grp-a"], "orientation table not discriminated by header"


def test_table_parser_returns_nothing_for_an_absent_header():
    """The vacuity guard: an unknown header yields no rows, so a gate keyed on a typo'd
    header would fail loudly rather than pass with an empty comparison set."""
    assert _guide_table_rows(_SAMPLE_TABLE, "Nonexistent") == []


def test_appendix_parser_is_not_vacuous_on_the_real_guide():
    """Pins the live parse against the ledger's own count - if the guide's table format
    drifts (a renamed header, a switch to list-tables), every other gate would compare two
    empty sets and pass."""
    assert len(_appendix_rows()) == len(_qualifying_rows()) > 100


def _guide_python_blocks(text):
    """Source of every ```python fenced block in the guide."""
    return re.findall(r"^```python\n(.*?)^```", text, re.M | re.S)


def _diff_diff_call_keywords_with(source, diff_diff):
    """(target, keyword) pairs for calls this module can resolve to a diff_diff export.

    Covers the two shapes the guide's worked examples use: ``Estimator(...)`` (constructor
    keywords) and ``Estimator(...).fit(...)`` (fit keywords). Calls on names it cannot
    resolve - ``results.aggregate("event_study")`` - are skipped rather than guessed at.
    """
    import ast

    pairs = []
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if isinstance(func, ast.Name):
            target, owner = func.id, func.id
        elif (
            isinstance(func, ast.Attribute)
            and isinstance(func.value, ast.Call)
            and isinstance(func.value.func, ast.Name)
        ):
            target, owner = f"{func.value.func.id}.{func.attr}", func.value.func.id
        else:
            continue
        if not hasattr(diff_diff, owner):
            continue
        for kw in node.keywords:
            if kw.arg:
                pairs.append((target, kw.arg))
    return pairs


def test_migration_guide_examples_bind_to_real_signatures():
    """Every keyword in the guide's worked examples must exist on the callable it targets.

    The guide is markdown, so ``tests/test_doc_snippets.py`` (RST-only) never executes it -
    a wrong keyword would otherwise ship silently. This is the targeted substitute: it binds
    the examples to real signatures without executing 4.0-only behaviour.

    It exists because the first local review of this page found EVERY merge example carrying
    an invalid keyword (``treated=`` for ``treatment=``, ``partition=`` for ``eligibility=``,
    ``post=`` for ``time=``) - each one plausible, each one wrong.
    """
    import importlib
    import inspect

    diff_diff = importlib.import_module("diff_diff")
    blocks = _guide_python_blocks(GUIDE.read_text())
    pairs = [p for b in blocks for p in _diff_diff_call_keywords_with(b, diff_diff)]

    # Vacuity floor: without it, deleting every example - or renaming the ```python
    # fence - empties the loop below and the gate passes while checking nothing.
    assert (
        len(blocks) >= 4
    ), f"expected at least 4 ```python blocks in the guide, found {len(blocks)}"
    assert len(pairs) >= 20, f"expected at least 20 resolvable keywords, found {len(pairs)}"
    # Owners whose worked example must still resolve. The 3.x-side owners of the
    # merge examples dropped out as their classes were removed
    # (StaggeredTripleDifference and QDiD at PR 4a; MultiPeriodDiD in PR 4c-ii):
    # the collector skips names diff_diff no longer exports, so only the
    # surviving side is asserted.
    for owner in (
        "TwoWayFixedEffects",
        "TripleDifference",
        "ChangesInChanges",
    ):
        assert any(
            t.split(".")[0] == owner for t, _ in pairs
        ), f"the {owner} worked example vanished from the guide"

    problems = []
    for block in blocks:
        for target, keyword in _diff_diff_call_keywords_with(block, diff_diff):
            owner, _, method = target.partition(".")
            obj = getattr(diff_diff, owner)
            if method:
                obj = getattr(obj, method, None)
                if obj is None:
                    problems.append(f"{target}: {owner} has no {method}()")
                    continue
            params = inspect.signature(obj).parameters
            if keyword not in params:
                problems.append(
                    f"{target}({keyword}=...) - not a parameter "
                    f"(accepts: {sorted(p for p in params if p != 'self')})"
                )
    assert (
        not problems
    ), "migration guide examples use keywords that do not exist:\n  " + "\n  ".join(problems)
