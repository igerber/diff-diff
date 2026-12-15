"""Published docstrings in ``diff_diff`` carry no internal process vocabulary.

Autodoc and autosummary render docstrings and ``#:`` attribute comments on
the API reference, and ``help()`` shows the same text. Plan ledger ids,
milestone names, PR numbers, pointers to unpublished tracking files and
release narration describe how a feature was built, not what it does, so the
text says what the code does now. The pattern tables live in
``tests/_internal_language.py`` (shared with the ``.rst``, notebook and
runtime-text guards), plus one docstring-only form: pointers to repository
test files.

Scope - the text a reader of the API reference or ``help()`` can reach:

- In a public module (no path component below the package root starts with
  ``_``, ``__init__.py`` excepted): the module docstring, and the docstrings
  of every class, function and method whose enclosing names are all public
  (dunders count as public). Definitions inside module- or class-level
  control flow count too (every ``if``/``else`` branch, all ``try`` parts,
  loops, ``with``, ``match`` cases): autodoc reads the runtime ``__doc__``,
  and which branch defines a name depends on the environment.
- Attribute docstrings and ``#:`` comments follow Sphinx's attribute rules
  (``sphinx.pycode.parser.VariableCommentPicker``): a public name assigned
  in a module or class body (also inside ``if``/``for``/``while``/``with``
  blocks, ``match`` cases and a ``try`` body or ``else``), or
  ``self.<name>`` set in ``__init__``. The docstring is a string statement
  right after the assignment in the same block (it documents the names of
  the first target of a chained assignment); the ``#:`` comment either
  follows the whole statement on its last line or is a block of ``#:``
  lines ending right above it. A string after a local variable, a private
  name, or ``self.<name>`` outside ``__init__`` is not published.
- In a private module: only the objects re-exported through a public
  ``__all__`` (``diff_diff.__all__``, ``diff_diff.visualization.__all__``),
  with the public members of a re-exported class (also one defined inside
  a private class, whose own text stays unscanned).
- Private base classes and mixins of a scanned class, including the public
  classes nested in it (members rendered through ``:inherited-members:``
  and autosummary method tables): their public members.

Not scanned: private helpers and plain ``#`` comments (not published), and
bare string statements that are neither docstrings nor attribute docstrings
(a known gap shared with the runtime-text guard; no hits today). Two
narrower known gaps, also with no hits today: Sphinx also reads a string
that opens a ``try`` body or an ``else:`` block right after an assignment
(its picker tracks the last visited statement, not the next sibling).
"""

from __future__ import annotations

import ast
import bisect
import importlib
import inspect
import io
import re
import sys
import textwrap
import tokenize
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import pytest

import diff_diff
from tests._internal_language import JARGON_PATTERNS, RST_EXTRA_PATTERNS

# Pointers to repository test files: the API reference reader has no
# checkout. Docstring-only: ``docs/benchmarks.rst`` tells readers with a
# checkout which validation suites to run.
DOCSTRING_EXTRA_PATTERNS: Tuple[Tuple[str, "re.Pattern[str]"], ...] = (
    ("test-file pointer", re.compile(r"\btests/test_\w+\.py\b")),
)

PATTERNS = JARGON_PATTERNS + RST_EXTRA_PATTERNS + DOCSTRING_EXTRA_PATTERNS

# The installed package (works from a copied tests/ tree run against a wheel).
PACKAGE_ROOT = Path(diff_diff.__file__).resolve().parent
EXPORT_MODULES = ("diff_diff", "diff_diff.visualization")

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


def _docstring(body: Sequence[ast.stmt]) -> Iterable[Tuple[int, str]]:
    """The docstring of a module, class or function body (its first statement)."""
    if body and _is_string_stmt(body[0]):
        yield body[0].lineno, body[0].value.value  # type: ignore[attr-defined]


def _is_string_stmt(stmt: Optional[ast.stmt]) -> bool:
    return (
        isinstance(stmt, ast.Expr)
        and isinstance(stmt.value, ast.Constant)
        and isinstance(stmt.value.value, str)
    )


def _doc_comments(source: str) -> Tuple[List[tokenize.TokenInfo], Dict[int, str]]:
    """All tokens, and the text of every line that is only a ``#:`` comment."""
    tokens = list(tokenize.generate_tokens(io.StringIO(source).readline))
    whole_line: Dict[int, str] = {}
    for tok in tokens:
        if tok.type == tokenize.COMMENT and tok.string.startswith("#:"):
            if not tok.line[: tok.start[1]].strip():
                whole_line[tok.start[0]] = tok.string[2:].strip()
    return tokens, whole_line


def _char_col(line: str, byte_col: int) -> int:
    """Convert an AST (UTF-8 byte) column to a tokenizer (character) column."""
    return len(line.encode("utf-8")[:byte_col].decode("utf-8", errors="ignore"))


def _assignments(body: Sequence[ast.stmt]) -> List[Tuple[ast.stmt, Optional[ast.stmt]]]:
    """Assignments Sphinx's attribute picker visits in a body, each with the
    statement that follows it in the same block (``None`` at the end).

    It descends into compound statements (a ``try`` body and ``else`` only)
    but not into nested functions or classes.
    """
    found: List[Tuple[ast.stmt, Optional[ast.stmt]]] = []
    for i, stmt in enumerate(body):
        if isinstance(stmt, (ast.Assign, ast.AnnAssign)):
            found.append((stmt, body[i + 1] if i + 1 < len(body) else None))
        elif isinstance(stmt, _DEFS):
            continue
        elif isinstance(stmt, ast.Try):
            found += _assignments(stmt.body) + _assignments(stmt.orelse)
        elif isinstance(stmt, getattr(ast, "Match", ())):  # Python 3.10+
            for case in stmt.cases:  # type: ignore[attr-defined]
                found += _assignments(case.body)
        else:
            found += _assignments(getattr(stmt, "body", []) or [])
            found += _assignments(getattr(stmt, "orelse", []) or [])
    return found


def _defs(body: Sequence[ast.stmt]) -> Iterable[ast.stmt]:
    """Class and function definitions of a module or class body.

    Descends into every branch of a compound statement (``if``/``else``, all
    ``try`` parts, loops, ``with``, ``match`` cases): autodoc reads the
    runtime ``__doc__``, and which branch defines the name depends on the
    environment. Does not descend into function or class bodies.
    """
    for stmt in body:
        if isinstance(stmt, _DEFS):
            yield stmt
        elif isinstance(stmt, (ast.Try, getattr(ast, "TryStar", ast.Try))):
            parts = [stmt.body, stmt.orelse, stmt.finalbody]  # type: ignore[attr-defined]
            parts += [h.body for h in stmt.handlers]  # type: ignore[attr-defined]
            for part in parts:
                yield from _defs(part)
        elif isinstance(stmt, getattr(ast, "Match", ())):  # Python 3.10+
            for case in stmt.cases:  # type: ignore[attr-defined]
                yield from _defs(case.body)
        else:
            yield from _defs(getattr(stmt, "body", []) or [])
            yield from _defs(getattr(stmt, "orelse", []) or [])


class _FileScan:
    """Scan one file: whole public scopes, or only the given target qualnames."""

    def __init__(self, path: Path, public_module: bool, targets: Set[str]):
        self.source = path.read_text(encoding="utf-8")
        # Physical lines as the tokenizer and the AST count them (``\n``
        # only - ``str.splitlines`` would also split on form feeds).
        self.lines = io.StringIO(self.source).readlines()
        self.tree = ast.parse(self.source)
        self.public_module = public_module
        self.targets = targets
        self.tokens, self.whole_line = _doc_comments(self.source)
        self.token_starts = [tok.start for tok in self.tokens]
        self.hits: List[Tuple[int, str]] = []

    def run(self) -> List[Tuple[int, str]]:
        if self.public_module:
            for lineno, text in _docstring(self.tree.body):
                self.hits.extend(_hits(text, lineno))
            self._scan_comments(_assignments(self.tree.body), self_name=None)
        self._walk(self.tree.body, prefix="", published=self.public_module)
        return sorted(set(self.hits))

    def _scan_comments(
        self,
        assignments: List[Tuple[ast.stmt, Optional[ast.stmt]]],
        self_name: Optional[str],
    ) -> None:
        """Check the attribute docstring and ``#:`` comment of each public
        attribute assignment."""
        for stmt, following in assignments:
            if isinstance(stmt, ast.Assign):
                targets = stmt.targets
            elif isinstance(stmt, ast.AnnAssign):
                targets = [stmt.target]
            else:
                continue
            # A string right after the assignment documents the names of its
            # first target (Sphinx's ``visit_Expr``), whatever comment or
            # code shares the assignment's line.
            doc_names = _attribute_names(targets[0], self_name)
            if (
                following is not None
                and _is_string_stmt(following)
                and any(_is_public_name(name) for name in doc_names)
            ):
                self.hits.extend(_hits(following.value.value, following.lineno))  # type: ignore[attr-defined]
            # A ``#:`` comment documents the names of every target.
            names = [n for t in targets for n in _attribute_names(t, self_name)]
            if not any(_is_public_name(name) for name in names):
                continue
            end = getattr(stmt, "end_lineno", stmt.lineno)
            end_col = _char_col(self.lines[end - 1], getattr(stmt, "end_col_offset", 0))
            # Sphinx reads an inline comment only when it is the very next
            # token after the statement (not after a ``;`` and a second one).
            index = bisect.bisect_left(self.token_starts, (end, end_col))
            nxt = self.tokens[index] if index < len(self.tokens) else None
            if nxt is not None and nxt.type == tokenize.COMMENT and nxt.string.startswith("#:"):
                self.hits.extend(_hits(nxt.string[2:].strip(), nxt.start[0]))
                continue
            start_col = _char_col(self.lines[stmt.lineno - 1], stmt.col_offset)
            if self.lines[stmt.lineno - 1][:start_col].strip():
                continue  # code before the assignment on its line
            first = stmt.lineno
            while first - 1 in self.whole_line:
                first -= 1
            if first < stmt.lineno:
                block = "\n".join(self.whole_line[k] for k in range(first, stmt.lineno))
                self.hits.extend(_hits(block, first))

    def _walk(
        self,
        body: Sequence[ast.stmt],
        prefix: str,
        published: bool,
        classes_published: bool = True,
    ) -> None:
        for node in _defs(body):
            assert isinstance(node, _DEFS)
            qualname = f"{prefix}{node.name}"
            if qualname in self.targets:
                node_published = True
            else:
                node_published = published and _is_public_name(node.name)
                if isinstance(node, ast.ClassDef):
                    node_published = node_published and classes_published
            if not node_published:
                # A re-exported class may sit inside a private one: walk the
                # private ancestor without scanning its own text.
                if any(t.startswith(qualname + ".") for t in self.targets):
                    self._walk(node.body, qualname + ".", False)
                continue
            for lineno, text in _docstring(node.body):
                self.hits.extend(_hits(text, lineno))
            if isinstance(node, ast.ClassDef):
                self._scan_comments(_assignments(node.body), self_name=None)
                # Sphinx documents instance attributes set in ``__init__``.
                for method in _defs(node.body):
                    if (
                        isinstance(method, (ast.FunctionDef, ast.AsyncFunctionDef))
                        and method.name == "__init__"
                    ):
                        args = method.args.posonlyargs + method.args.args
                        if args:
                            self._scan_comments(_assignments(method.body), args[0].arg)
                # Methods of a published class publish. Its nested classes
                # publish through a public scope, or as targets: a private
                # base's nested class only when a public class resolves it by
                # attribute lookup.
                self._walk(
                    node.body,
                    qualname + ".",
                    True,
                    classes_published=published and _is_public_name(node.name),
                )


def _attribute_names(target: ast.AST, self_name: Optional[str]) -> List[str]:
    """Names an assignment target defines, as Sphinx's comment picker reads them."""
    if isinstance(target, (ast.Tuple, ast.List)):
        return [n for elt in target.elts for n in _attribute_names(elt, self_name)]
    if isinstance(target, ast.Starred):
        return _attribute_names(target.value, self_name)
    if self_name is None:
        return [target.id] if isinstance(target, ast.Name) else []
    if (
        isinstance(target, ast.Attribute)
        and isinstance(target.value, ast.Name)
        and target.value.id == self_name
    ):
        return [target.attr]
    return []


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
    # re-exported classes, and the public classes nested in either. Private
    # bases publish through inheritance.
    classes: List[Tuple[str, str]] = []
    for modname, path in by_module.items():
        if not _is_public_module(path, root):
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in _defs(tree.body):
            if isinstance(node, ast.ClassDef) and _is_public_name(node.name):
                classes.append((modname, node.name))
    for modname, quals in list(targets.items()):
        classes.extend((modname, q) for q in quals)
    pending: List[type] = []
    for modname, qualname in classes:
        obj: object = importlib.import_module(modname)
        for part in qualname.split("."):
            obj = getattr(obj, part, None)
        if isinstance(obj, type):
            pending.append(obj)
    seen: Set[type] = set()
    while pending:
        cls = pending.pop()
        if cls in seen:
            continue
        seen.add(cls)
        for base in cls.__mro__[1:]:
            located = _locate(base, package)
            if located:
                add_target(*located)
        # Classes nested in this class or a base, reached through a public
        # attribute as lookup resolves it (an override hides the base's;
        # an alias such as ``Tools = _Tools`` exposes the aliased class).
        owners = {c.__qualname__ for c in cls.__mro__}
        for name in dir(cls):
            if not _is_public_name(name):
                continue
            # Static lookup: a descriptor's ``__get__`` is never run.
            value = inspect.getattr_static(cls, name, None)
            if issubclass(type(value), type) and value.__qualname__.rpartition(".")[0] in owners:
                pending.append(value)
                located = _locate(value, package)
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
            f"diff_diff/{rel} {hit}" for rel, hits in sorted(report.items()) for hit in hits
        ]
        assert not problems, (
            "Internal process language in published docstrings (describe what "
            "the code does now; no milestones, ledger ids, tracking pointers or "
            "release narration):\n" + "\n".join(problems)
        )


# --- Fixtures: a throwaway package exercising the scope rules ---------------

_FIXTURE_FILES = {
    "__init__.py": '''
        """Fixture package. See DEFERRED.md."""
        from ._hidden import exported_helper
        from .public import PublicResults
        from ._hidden import ExportedConfig
        from ._hidden import _Namespace

        Exported = _Namespace.Exported

        __all__ = ["exported_helper", "PublicResults", "ExportedConfig", "Exported"]

        from ._hidden import ExportedOuter, GuardedExport

        __all__ += ["GuardedExport", "ExportedOuter"]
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

        class _Namespace:
            """Namespace tracked in TODO.md."""

            class Exported:
                """Exported per spec section 6."""

                def run(self):
                    """Checked by tests/test_fixture_suite.py."""

        if True:

            class GuardedExport:
                """Guarded export tracked in TODO.md."""

        class _NestedBase:
            def nested_inherited(self):
                """Nested base method per spec section 6."""

        class ExportedOuter:
            class Inner(_NestedBase):
                pass

        class _ToolBase:
            def run(self):
                """Tool run per spec section 6."""

        class _ToolsMixin:
            class Tools(_ToolBase):
                pass

        class _HiddenToolBase:
            def run(self):
                """Hidden tool run per spec section 6."""

        class _OverriddenMixin:
            class Tools(_HiddenToolBase):
                def stop(self):
                    """Hidden tool stop per spec section 6."""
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

            def __init__(self):
                self.size = 3  #: Size tracked in TODO.md.
                scratch = 1  #: Scratch tracked in TODO.md.
                del scratch

            if True:
                flag = 1  #: Flag tracked in TODO.md.

            ITEMS = [
                1,  #: Item tracked in TODO.md.
            ]

            public_first = 1; _hidden_second = 2  #: Pair tracked in TODO.md.
            größe = 4  #: Size tracked in TODO.md.
            spaced = 5 \\
                #: Spacing tracked in TODO.md.
            \x0c
            paged = 6  #: Paging tracked in TODO.md.

            def method(self):
                def local():
                    #: Local note per spec section 6.
                    x = 1
                    return x

                #: Returned per spec section 6.
                return local


        def module_function():
            #: Local note per spec section 6.
            y = 1
            return y


        class _CondMixin:
            def cond_inherited(self):
                """Inherited through a conditional class, per spec section 6."""


        if True:

            class Conditional(_CondMixin):
                pass


        try:
            import ddfixture_missing_module  # noqa: F401
        except ImportError:

            def fallback():
                """Fallback per spec section 6."""


        for _i in range(1):

            def looped():
                """Looped per spec section 6."""

            LOOP_ATTR = 1
            """Loop attribute per spec section 6."""

        while False:

            def waiting():
                """Waiting per spec section 6."""

        import contextlib

        with contextlib.nullcontext():
            WITH_ATTR = 1
            """With attribute per spec section 6."""


        class Branchy:
            if True:

                def cond_method(self):
                    """Conditional method per spec section 6."""

                cond_attr = 1
                """Conditional attribute per spec section 6."""

                def __init__(self):
                    self.size = 1
                    """Size per spec section 6."""
                    local = 2
                    """Local per spec section 6."""
                    del local

            _private_attr = 1
            """Private attribute per spec section 6."""

            inline_attr = 1  #: Inline note.
            """Inline attribute per spec section 6."""

            first = 1; second = 2
            """Second per spec section 6."""

            def method(self):
                self.later = 1
                """Later per spec section 6."""


        class Plain:
            def __init__(self):
                self.size = 1
                """Plain size per spec section 6."""


        class _OuterBase:
            def outer_inherited(self):
                """Outer base method per spec section 6."""


        class Outer:
            class Nested(_OuterBase):
                pass


        def second_function():
            x = 1
            """Local per spec section 6."""
            return x


        _internal = public_alias = 1
        """Chained per spec section 6."""

        _first, *rest = (1, 2)
        """Starred per spec section 6."""

        from ._hidden import _ToolsMixin  # noqa: E402


        class WithTools(_ToolsMixin):
            pass


        from ._hidden import _OverriddenMixin  # noqa: E402


        class OverridesTools(_OverriddenMixin):
            class Tools:
                pass


        class _InstanceOnly:
            def __get__(self, obj, owner=None):
                if obj is None:
                    raise RuntimeError("instance access only")
                return 1


        class _DescriptorBase:
            handle = _InstanceOnly()

            def describe(self):
                """Descriptor base per spec section 6."""


        class UsesDescriptor(_DescriptorBase):
            pass


        class _BadClassAttr:
            @property
            def __class__(self):
                raise RuntimeError("no class")


        class _AliasMixin:
            class _Tools:
                def run(self):
                    """Aliased tool per spec section 6."""

            Tools = _Tools
            odd = _BadClassAttr()


        class UsesAlias(_AliasMixin):
            pass
    ''',
}

# ``match`` needs Python 3.10+; the file is only written there.
_MATCH_FILE = '''
    """Match fixture."""

    match 1:
        case 1:

            def matched():
                """Matched per spec section 6."""

            MATCH_ATTR = 1
            """Match attribute per spec section 6."""
'''


@pytest.fixture
def fixture_report(tmp_path, monkeypatch):
    name = "ddfixture_docstrings"
    pkg = tmp_path / name
    pkg.mkdir()
    files = dict(_FIXTURE_FILES)
    if sys.version_info >= (3, 10):
        files["public_match.py"] = _MATCH_FILE
    for fname, body in files.items():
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
        "_hidden.py line 22",  # re-exported class nested in a private class
        "_hidden.py line 25",  # its public method, citing a test file
        "public.py line 5",  # #: comment
        "public.py line 8",  # #: block, match wraps across its two lines
        "public.py line 17",  # public function
        "public.py line 26",  # attribute docstring after Assign
        "public.py line 29",  # dunder method
        "public.py line 42",  # field docstring after AnnAssign
        "public.py line 46",  # inline #: right before a private method
        "public.py line 52",  # #: on a self attribute set in __init__
        "public.py line 57",  # #: on a class attribute inside an if block
        "public.py line 64",  # inline #: on a non-ASCII attribute name
        "public.py line 66",  # #: after an explicit line continuation
        "public.py line 68",  # inline #: after a form-feed line
        "_hidden.py line 30",  # re-exported class under a module-level if
        "_hidden.py line 34",  # private base of a class nested in a re-export
        "public.py line 88",  # private base of a class under a module-level if
        "public.py line 102",  # function defined in an except handler
        "public.py line 108",  # function defined in a for loop
        "public.py line 111",  # attribute docstring in a for loop
        "public.py line 116",  # function defined in a while loop
        "public.py line 122",  # attribute docstring in a with block
        "public.py line 129",  # method under a class-level if
        "public.py line 132",  # class attribute docstring under a class-level if
        "public.py line 136",  # self attribute in an __init__ under an if
        "public.py line 145",  # attribute docstring after an inline #: comment
        "public.py line 148",  # attribute docstring after a second assignment
        "public.py line 158",  # self attribute docstring in __init__
        "public.py line 163",  # private base of a nested public class
        "_hidden.py line 42",  # base of a class nested in an inherited mixin
        "public.py line 181",  # starred target in a tuple assignment
        "public.py line 209",  # base whose public attribute is a descriptor
        "public.py line 225",  # private nested class exposed by a public alias
    }
    if sys.version_info >= (3, 10):
        EXPECTED |= {
            "public_match.py line 7",  # function defined in a match case
            "public_match.py line 10",  # attribute docstring in a match case
        }

    def test_exactly_the_published_text_fires(self, fixture_report):
        lines = {hit.split(":")[0] for hit in fixture_report.splitlines()}
        assert lines == self.EXPECTED, fixture_report

    @pytest.mark.parametrize(
        "unpublished",
        [
            "_hidden.py line 5",  # private module, not re-exported
            "_hidden.py line 12",  # private method of the mixin
            "_hidden.py line 19",  # private class holding a re-export
            "public.py line 12",  # plain # comment
            "public.py line 21",  # private function
            "public.py line 49",  # self attribute outside __init__
            "public.py line 53",  # local variable in __init__
            "public.py line 60",  # inside a multi-line literal
            "public.py line 63",  # after a second, private assignment
            "public.py line 72",  # inside a nested local function
            "public.py line 76",  # before a return statement
            "public.py line 81",  # inside a module-level function body
            "public.py line 138",  # string after a local variable in __init__
            "public.py line 142",  # string after a private class attribute
            "public.py line 152",  # string after a self attribute outside __init__
            "public.py line 173",  # string after a local variable in a function
            "public.py line 178",  # chained assignment: first target is private
            "_hidden.py line 50",  # base of a nested class the subclass overrides
            "_hidden.py line 55",  # method of a nested class the subclass overrides
        ],
    )
    def test_unpublished_text_is_quiet(self, fixture_report, unpublished):
        assert unpublished + ":" not in fixture_report, fixture_report

    def test_wrapped_comment_block_is_joined(self, fixture_report):
        assert "public.py line 8: ledger row ('ledger\\nrow')" in fixture_report
