"""Runtime text in ``diff_diff`` carries no internal process vocabulary.

Error and warning messages, report verdicts and ``practitioner_next_steps``
guidance are read by users and AI agents at run time. Plan ledger ids,
milestone names, PR numbers, pointers to unpublished tracking files and
promises of future work mean nothing to them and go stale, so a message
says what is not supported and what to do instead. The pattern tables live
in ``tests/_internal_language.py`` (shared with the ``.rst`` and notebook
guards).

Scope: every string constant in the installed ``diff_diff`` package except
docstrings and bare expression-statement strings (those are documentation,
covered separately). Comments are not string constants and are not scanned.
Version numbers that tell users which saved results are affected ("unpickled
from a pre-3.9 release", "re-fit with diff-diff >= 4.0") are compatibility
facts and match no pattern.
"""

from __future__ import annotations

import ast
from pathlib import Path
from typing import List, Set, Tuple

import pytest

import diff_diff
from tests._internal_language import JARGON_PATTERNS, RST_EXTRA_PATTERNS

PATTERNS = JARGON_PATTERNS + RST_EXTRA_PATTERNS

# The installed package (works from a copied tests/ tree run against a wheel).
PACKAGE_ROOT = Path(diff_diff.__file__).resolve().parent


def _documentation_strings(tree: ast.AST) -> Set[int]:
    """ids of string constants that are docstrings or bare expression strings."""
    skip: Set[int] = set()
    for node in ast.walk(tree):
        body = getattr(node, "body", None)
        if not isinstance(body, list):
            continue
        for stmt in body:
            if isinstance(stmt, ast.Expr):
                value = stmt.value
                if isinstance(value, ast.Constant) and isinstance(value.value, str):
                    skip.add(id(value))
                elif isinstance(value, ast.JoinedStr):
                    skip.update(id(v) for v in ast.walk(value))
    return skip


def runtime_strings(source: str) -> List[Tuple[int, str]]:
    """``(line, text)`` for every non-documentation string constant in ``source``.

    Adjacent literals are joined by the parser, so a phrase split across
    implicitly concatenated lines is scanned as one string; an f-string is
    scanned as its literal parts joined with ``{}``.
    """
    tree = ast.parse(source)
    skip = _documentation_strings(tree)
    out: List[Tuple[int, str]] = []
    inside_fstring: Set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.JoinedStr) and id(node) not in skip:
            parts = []
            for v in node.values:
                inside_fstring.add(id(v))
                parts.append(v.value if isinstance(v, ast.Constant) else "{}")
            out.append((node.lineno, "".join(str(p) for p in parts)))
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and id(node) not in skip
            and id(node) not in inside_fstring
        ):
            out.append((node.lineno, node.value))
    return out


def find_internal_language(source: str) -> List[str]:
    """Return ``"line N: rule ('match')"`` for every pattern hit in runtime strings."""
    findings = []
    for lineno, text in runtime_strings(source):
        for label, pattern in PATTERNS:
            for m in pattern.finditer(text):
                findings.append(f"line {lineno}: {label} ({m.group(0)!r})")
    return findings


def _package_files() -> List[Path]:
    return sorted(p for p in PACKAGE_ROOT.rglob("*.py") if "__pycache__" not in p.parts)


class TestPackageRuntimeText:
    def test_scan_covers_the_package(self):
        files = _package_files()
        assert len(files) >= 100, f"only {len(files)} .py files found under {PACKAGE_ROOT}"
        names = {p.name for p in files}
        assert {"had_pretests.py", "practitioner.py", "spillover.py"} <= names

    def test_no_internal_language(self):
        failures = []
        for path in _package_files():
            source = path.read_text(encoding="utf-8")
            for finding in find_internal_language(source):
                failures.append(f"{path.relative_to(PACKAGE_ROOT.parent)} {finding}")
        assert not failures, (
            "Internal process language in runtime text (say what is not "
            "supported and what to do instead; no milestones, tracking-file "
            "pointers or promises):\n  " + "\n  ".join(failures)
        )


class TestScanner:
    @pytest.mark.parametrize(
        "source",
        [
            'def f():\n    raise NotImplementedError("not in Wave D")\n',
            'import warnings\nwarnings.warn("see DEFERRED.md for the row")\n',
            'def f(x):\n    raise ValueError(f"{x}: skipped per Phase 4.5 C0")\n',
            'def f():\n    raise ValueError("deferred to a future release")\n',
            'MSG = ("split across "\n       "PR #123 lines")\n',
            'def f():\n    return {"why": "removed at 4.0."}\n',
        ],
    )
    def test_fires(self, source):
        assert find_internal_language(source)

    @pytest.mark.parametrize(
        "source",
        [
            'def f():\n    """Shipped in Wave D (see DEFERRED.md)."""\n    return 1\n',
            'class C:\n    x = 1\n    """Attribute docstring: Phase 4.5 C0."""\n',
            "def f():\n    # Wave D: see DEFERRED.md\n    return 1\n",
            'def f():\n    raise ValueError("Since 0.25 lies inside the interval")\n',
            'import warnings\nwarnings.warn("this alias will be removed in 5.0", FutureWarning)\n',
            'def f():\n    raise ValueError("unpickled from a pre-3.9 release; re-fit")\n',
        ],
    )
    def test_quiet(self, source):
        assert find_internal_language(source) == []
