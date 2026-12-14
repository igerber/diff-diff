"""Published docstrings in ``diff_diff`` carry no internal process vocabulary.

Autodoc and autosummary render docstrings and ``#:`` attribute comments on
the API reference, and ``help()`` shows the same text. Plan ledger ids,
milestone names, PR numbers, pointers to unpublished tracking files and
release narration describe how a feature was built, not what it does, so the
text says what the code does now. The pattern tables live in
``tests/_internal_language.py`` (shared with the ``.rst``, notebook and
runtime-text guards).

Scope - the text a reader of the API reference or ``help()`` can reach:

- In a public module (no path component below the package root starts with
  ``_``, ``__init__.py`` excepted): the module docstring, and the docstrings
  of every class, function and method whose enclosing names are all public
  (dunders count as public), plus attribute docstrings (a string statement
  right after an assignment) and ``#:`` comment blocks in those scopes.
  A ``#:`` block documents the statement on the line after it; a ``#:``
  comment after code documents that line's statement. As in Sphinx, only a
  comment on a public attribute assignment is published: a module- or
  class-level assignment, or ``self.<name> = ...`` in any method (outside
  nested functions).
- In a private module: only the objects re-exported through a public
  ``__all__`` (``diff_diff.__all__``, ``diff_diff.visualization.__all__``),
  with the public members of a re-exported class.
- Private base classes and mixins of a scanned class (members rendered
  through ``:inherited-members:`` and autosummary method tables): their
  public members.

Not scanned: private helpers and plain ``#`` comments (not published), and
bare string statements that are neither docstrings nor attribute docstrings
(a known gap shared with the runtime-text guard; no hits today).

``HAD_FAMILY`` is allowlisted until its docstrings are rewritten; the
allowlist test fails once a listed file has no hits, so the entry must go.
"""

from __future__ import annotations

import ast
import importlib
import io
import sys
import textwrap
import tokenize
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import pytest

import diff_diff
from tests._internal_language import JARGON_PATTERNS, RST_EXTRA_PATTERNS

PATTERNS = JARGON_PATTERNS + RST_EXTRA_PATTERNS

# The installed package (works from a copied tests/ tree run against a wheel).
PACKAGE_ROOT = Path(diff_diff.__file__).resolve().parent
EXPORT_MODULES = ("diff_diff", "diff_diff.visualization")

# Docstrings not yet rewritten. Remove an entry once its file is clean.
HAD_FAMILY = frozenset({"had.py", "local_linear.py", "had_pretests.py"})

_DEFS = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)


def _is_public_name(name: str) -> bool:
    return not name.startswith("_") or (name.startswith("__") and name.endswith("__"))


def _module_name(path: Path, root: Path, package: str) -> str:
    parts = list(path.relative_to(root).with_suffix("").parts)
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join([package] + parts)


def _is_public_module(path: Path, root: Path) -> bool:
    parts = path.relative_to(root).parts
    return not any(p.startswith("_") and p != "__init__.py" for p in parts)


def _hits(text: str, first_line: int) -> List[Tuple[int, str]]:
    found = []
    for label, pattern in PATTERNS:
        for m in pattern.finditer(text):
            lineno = first_line + text.count("\n", 0, m.start())
            found.append((lineno, f"{label} ({m.group(0)!r})"))
    return found


def _doc_texts(body: Sequence[ast.stmt]) -> Iterable[Tuple[int, str]]:
    """Docstring (first statement) and attribute docstrings of a body."""
    for i, stmt in enumerate(body):
        if not (
            isinstance(stmt, ast.Expr)
            and isinstance(stmt.value, ast.Constant)
            and isinstance(stmt.value.value, str)
        ):
            continue
        if i == 0 or isinstance(body[i - 1], (ast.Assign, ast.AnnAssign)):
            yield stmt.lineno, stmt.value.value


def _comment_blocks(source: str) -> List[Tuple[int, int, str]]:
    """``(first_line, anchor_line, text)`` of each ``#:`` doc comment.

    Consecutive ``#:`` lines form one block documenting the statement on the
    line after it (the anchor); a ``#:`` comment after code on the same line
    stands alone and documents that line.
    """
    blocks: List[Tuple[int, int, str]] = []
    run: Optional[List[Any]] = None  # [first, last, text] of the open block
    tokens = tokenize.generate_tokens(io.StringIO(source).readline)
    for tok in tokens:
        if tok.type != tokenize.COMMENT or not tok.string.startswith("#:"):
            continue
        line = tok.start[0]
        text = tok.string[2:].strip()
        if tok.line[: tok.start[1]].strip():
            blocks.append((line, line, text))
        elif run is not None and run[1] == line - 1:
            run[1] = line
            run[2] += "\n" + text
        else:
            if run is not None:
                blocks.append((run[0], run[1] + 1, run[2]))
            run = [line, line, text]
    if run is not None:
        blocks.append((run[0], run[1] + 1, run[2]))
    return blocks


class _FileScan:
    """Scan one file: whole public scopes, or only the given target qualnames."""

    def __init__(self, path: Path, public_module: bool, targets: Set[str]):
        self.source = path.read_text(encoding="utf-8")
        self.tree = ast.parse(self.source)
        self.public_module = public_module
        self.targets = targets
        # (start, end) lines of every published attribute assignment: a
        # public name assigned at module or class level, or ``self.<name>``
        # in any method. Only these take ``#:`` doc comments (Sphinx's rule).
        self.attributes: List[Tuple[int, int]] = []
        self.hits: List[Tuple[int, str]] = []

    def run(self) -> List[Tuple[int, str]]:
        if self.public_module:
            for lineno, text in _doc_texts(self.tree.body):
                self.hits.extend(_hits(text, lineno))
            self._add_assignments(self.tree.body)
        self._walk(self.tree.body, prefix="", published=self.public_module)
        for first, anchor, text in _comment_blocks(self.source):
            if any(a <= anchor <= b for a, b in self.attributes):
                self.hits.extend(_hits(text, first))
        return sorted(set(self.hits))

    def _add_assignments(self, body: Iterable[ast.AST], in_method: bool = False) -> None:
        for stmt in body:
            if not isinstance(stmt, (ast.Assign, ast.AnnAssign)):
                continue
            targets = stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target]
            names = [_attribute_name(t, in_method) for t in targets]
            if any(name is not None and _is_public_name(name) for name in names):
                end = getattr(stmt, "end_lineno", stmt.lineno)
                self.attributes.append((stmt.lineno, end))

    def _walk(self, body: Sequence[ast.stmt], prefix: str, published: bool) -> None:
        for node in body:
            if not isinstance(node, _DEFS):
                continue
            qualname = f"{prefix}{node.name}"
            if qualname in self.targets:
                node_published = True
            else:
                node_published = published and _is_public_name(node.name)
            if not node_published:
                continue
            for lineno, text in _doc_texts(node.body):
                self.hits.extend(_hits(text, lineno))
            if isinstance(node, ast.ClassDef):
                self._add_assignments(node.body)
                # Instance attributes set in any method (private ones too),
                # outside nested functions; function-local code is not.
                for method in node.body:
                    if isinstance(method, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        self._add_assignments(_method_statements(method), in_method=True)
                self._walk(node.body, qualname + ".", True)


def _attribute_name(target: ast.AST, in_method: bool) -> Optional[str]:
    """The attribute an assignment target defines, if ``#:`` can document it."""
    if in_method:
        if (
            isinstance(target, ast.Attribute)
            and isinstance(target.value, ast.Name)
            and target.value.id == "self"
        ):
            return target.attr
        return None
    return target.id if isinstance(target, ast.Name) else None


def _method_statements(func: ast.AST) -> List[ast.stmt]:
    """Every statement in a function body, not descending into nested defs."""
    found: List[ast.stmt] = []
    stack = list(getattr(func, "body", []))
    while stack:
        stmt = stack.pop()
        if isinstance(stmt, (_DEFS, ast.Lambda)):
            continue
        found.append(stmt)
        for field in ("body", "orelse", "finalbody", "handlers"):
            stack.extend(getattr(stmt, field, []) or [])
    return found


def _locate(obj: object, package: str) -> Optional[Tuple[str, str]]:
    module = getattr(obj, "__module__", None)
    qualname = getattr(obj, "__qualname__", None)
    if not isinstance(module, str) or not isinstance(qualname, str):
        return None  # a plain constant (HAS_RUST_BACKEND, KERNELS, ...)
    if module != package and not module.startswith(package + "."):
        return None  # e.g. a typing alias reporting module 'typing'
    if "<locals>" in qualname:
        return None
    return module, qualname


def scan_package(
    root: Path, package: str, export_modules: Sequence[str]
) -> Tuple[int, Dict[str, List[str]]]:
    """Return ``(files_walked, {relative_path: ["line N: rule ('match')"]})``."""
    files = sorted(p for p in root.rglob("*.py") if "__pycache__" not in p.parts)
    by_module = {_module_name(p, root, package): p for p in files}

    targets: Dict[str, Set[str]] = {}

    def add_target(module: str, qualname: str) -> None:
        targets.setdefault(module, set()).add(qualname)

    # Objects re-exported through a public __all__.
    for modname in export_modules:
        mod = importlib.import_module(modname)
        for name in getattr(mod, "__all__", ()):
            located = _locate(getattr(mod, name, None), package)
            if located:
                add_target(*located)

    # Bases of every scanned class: public classes in public modules plus
    # re-exported classes. Private bases publish through inheritance.
    classes: List[Tuple[str, str]] = []
    for modname, path in by_module.items():
        if not _is_public_module(path, root):
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in tree.body:
            if isinstance(node, ast.ClassDef) and _is_public_name(node.name):
                classes.append((modname, node.name))
    for modname, quals in list(targets.items()):
        classes.extend((modname, q) for q in quals)
    for modname, qualname in classes:
        obj: object = importlib.import_module(modname)
        for part in qualname.split("."):
            obj = getattr(obj, part, None)
        if not isinstance(obj, type):
            continue
        for base in obj.__mro__[1:]:
            located = _locate(base, package)
            if located:
                add_target(*located)

    report: Dict[str, List[str]] = {}
    for modname, path in by_module.items():
        public = _is_public_module(path, root)
        own_targets = targets.get(modname, set())
        if not public and not own_targets:
            continue
        hits = _FileScan(path, public, own_targets).run()
        if hits:
            rel = path.relative_to(root).as_posix()
            report[rel] = [f"line {n}: {what}" for n, what in hits]
    return len(files), report


@pytest.fixture(scope="module")
def live_scan() -> Tuple[int, Dict[str, List[str]]]:
    return scan_package(PACKAGE_ROOT, "diff_diff", EXPORT_MODULES)


class TestPackageDocstrings:
    def test_scan_covers_the_package(self, live_scan):
        n_files, _ = live_scan
        assert n_files >= 100, f"only {n_files} files found under {PACKAGE_ROOT}"

    def test_reexported_private_modules_are_scanned(self):
        from diff_diff import plot_event_study

        located = _locate(plot_event_study, "diff_diff")
        assert located is not None
        assert located[0].startswith("diff_diff.visualization._")

    def test_no_internal_language(self, live_scan):
        _, report = live_scan
        problems = [
            f"diff_diff/{rel} {hit}"
            for rel, hits in sorted(report.items())
            if Path(rel).name not in HAD_FAMILY
            for hit in hits
        ]
        assert not problems, (
            "Internal process language in published docstrings (describe what "
            "the code does now; no milestones, ledger ids, tracking pointers or "
            "release narration):\n" + "\n".join(problems)
        )

    @pytest.mark.parametrize("name", sorted(HAD_FAMILY))
    def test_allowlist_entries_still_have_hits(self, live_scan, name):
        _, report = live_scan
        assert any(
            Path(rel).name == name for rel in report
        ), f"{name} has no internal-language hits left: remove it from HAD_FAMILY"


# --- Fixtures: a throwaway package exercising the scope rules ---------------

_FIXTURE_FILES = {
    "__init__.py": '''
        """Fixture package. See DEFERRED.md."""
        from ._hidden import exported_helper
        from .public import PublicResults
        from ._hidden import ExportedConfig

        __all__ = ["exported_helper", "PublicResults", "ExportedConfig"]
    ''',
    "_hidden.py": '''
        def exported_helper():
            """Phase 1 ships the re-exported helper."""

        def not_exported():
            """Phase 1 ships an unpublished helper."""

        class _Mixin:
            def inherited(self):
                """Inherited method citing ledger row M-093."""

            def _private(self):
                """Private method citing ledger row M-093."""

        class ExportedConfig:
            first = 1
            last = 2  #: Tracked in TODO.md.
    ''',
    "public.py": '''
        """Public module."""
        from dataclasses import dataclass
        from ._hidden import _Mixin

        #: Schema per spec section 6.
        SCHEMA = 1

        #: Field contract recorded in the deprecation ledger
        #: row for this field.
        WRAPPED = 2

        # A plain comment citing ledger row M-093 stays unpublished.
        PLAIN = 3


        def public_function():
            """Phase 1 ships this function."""


        def _private_function():
            """Phase 1 ships this private helper."""


        class Public:
            limit = 3
            """The cap (4.0, M-080)."""

            def __setstate__(self, state):
                """Restore objects pickled before the 4.0 cut."""

            def documented(self):
                """Stable since the release.

                .. versionchanged:: 4.0
                   Returns a frame.
                """


        @dataclass
        class PublicResults(_Mixin):
            estimand: str = "att"
            """Label (ledger row M-093)."""


        class Late:
            value = 1  #: See TODO.md for this field.

            def _helper(self):
                self.cache = 2  #: Cache tracked in TODO.md.

            def method(self):
                def local():
                    #: Local note per spec section 6.
                    x = 1
                    return x

                scratch = 1  #: Scratch tracked in TODO.md.
                #: Returned per spec section 6.
                return local, scratch


        def module_function():
            #: Local note per spec section 6.
            y = 1
            return y
    ''',
}


@pytest.fixture
def fixture_report(tmp_path, monkeypatch):
    name = "ddfixture_docstrings"
    pkg = tmp_path / name
    pkg.mkdir()
    for fname, body in _FIXTURE_FILES.items():
        (pkg / fname).write_text(textwrap.dedent(body).lstrip(), encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    try:
        _, report = scan_package(pkg, name, (name,))
    finally:
        for mod in [m for m in sys.modules if m == name or m.startswith(name + ".")]:
            del sys.modules[mod]
    return "\n".join(f"{rel} {hit}" for rel, hits in report.items() for hit in hits)


class TestScopeRules:
    # Every hit the fixture package must produce, and nothing else: the
    # unpublished copies (private module not re-exported, private function,
    # private mixin method, plain ``#`` comment) and the
    # ``.. versionchanged::`` directive stay quiet.
    EXPECTED = {
        "__init__.py line 1",  # module docstring
        "_hidden.py line 2",  # re-exported from a private module
        "_hidden.py line 9",  # public method inherited from a private mixin
        "_hidden.py line 16",  # inline #: on a re-exported class's last field
        "public.py line 5",  # #: comment
        "public.py line 8",  # #: block, match wraps across its two lines
        "public.py line 17",  # public function
        "public.py line 26",  # attribute docstring after Assign
        "public.py line 29",  # dunder method
        "public.py line 42",  # field docstring after AnnAssign
        "public.py line 46",  # inline #: right before a private method
        "public.py line 49",  # #: on a self attribute set in a private method
    }

    def test_exactly_the_published_text_fires(self, fixture_report):
        lines = {hit.split(":")[0] for hit in fixture_report.splitlines()}
        assert lines == self.EXPECTED, fixture_report

    @pytest.mark.parametrize(
        "unpublished",
        [
            "_hidden.py line 5",  # private module, not re-exported
            "_hidden.py line 12",  # private method of the mixin
            "public.py line 12",  # plain # comment
            "public.py line 21",  # private function
            "public.py line 53",  # #: inside a nested local function
            "public.py line 57",  # #: on a method-local variable
            "public.py line 58",  # #: before a return statement
            "public.py line 63",  # #: inside a module-level function body
        ],
    )
    def test_unpublished_text_is_quiet(self, fixture_report, unpublished):
        assert unpublished + ":" not in fixture_report, fixture_report

    def test_wrapped_comment_block_is_joined(self, fixture_report):
        assert "public.py line 8: ledger row ('ledger\\nrow')" in fixture_report
