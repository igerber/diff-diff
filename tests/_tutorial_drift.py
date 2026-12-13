"""Shared helpers for tutorial-drift tests (T20, T21, ...).

The HAD tutorial drift tests pin numbers / verdict strings against the
locked DGP + seed. Without these helpers each drift test re-derived
numbers but never verified that the rendered notebook surface (markdown
prose + executed output cells) actually quotes those values. Because
``nbsphinx_execute = "never"`` in ``docs/conf.py``, CI cannot detect
drift between the pinned constants and the committed tutorial via
notebook re-execution; the constants and the notebook can diverge
silently. These helpers parse the .ipynb JSON directly so each
tutorial-drift test file can cross-check its pins against the
rendered surface it claims to protect.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable


def _read_notebook(nb_relpath: str) -> dict:
    """Load a notebook by repo-relative path (e.g. ``docs/tutorials/X.ipynb``).

    Skips the calling test via ``pytest.skip(...)`` when the notebook file
    is not present. The Rust-test CI job (and the isolated-install job)
    copies only ``tests/`` to ``/tmp/tests`` and runs from there, without
    ``docs/`` available. The repo convention is to skip cleanly when
    artifacts are absent rather than fail (see e.g.
    ``tests/test_notebook_md_extract.py`` and ``tests/test_nprobust_port.py``).
    """
    import pytest

    nb_path = Path(__file__).resolve().parents[1] / nb_relpath
    if not nb_path.exists():
        pytest.skip(
            f"Notebook {nb_relpath!r} not available in this CI environment "
            "(isolated-install job copies only tests/, not docs/); "
            "rendered-surface cross-check requires a full repo checkout."
        )
    return json.loads(nb_path.read_text())


def notebook_markdown(nb_relpath: str) -> str:
    """Return all markdown cells concatenated into one string."""
    nb = _read_notebook(nb_relpath)
    parts = []
    for cell in nb["cells"]:
        if cell["cell_type"] != "markdown":
            continue
        src = cell["source"]
        if isinstance(src, list):
            src = "".join(src)
        parts.append(src)
    return "\n".join(parts)


def notebook_output_text(nb_relpath: str) -> str:
    """Return all executed-output text (``stream`` and ``execute_result``
    text/plain) from every code cell, concatenated.

    Covers the rendered numeric surface that markdown alone misses —
    e.g. printed verdict strings, formatted summary tables, p-values.
    """
    nb = _read_notebook(nb_relpath)
    parts = []
    for cell in nb["cells"]:
        if cell["cell_type"] != "code":
            continue
        for out in cell.get("outputs", []):
            # stream-style outputs (print / stdout / stderr)
            text = out.get("text")
            if text is not None:
                parts.append("".join(text) if isinstance(text, list) else text)
            # execute_result / display_data with text/plain
            data = out.get("data") or {}
            plain = data.get("text/plain")
            if plain is not None:
                parts.append("".join(plain) if isinstance(plain, list) else plain)
    return "\n".join(parts)


def notebook_rendered_text(nb_relpath: str) -> str:
    """Return markdown + executed-output text together — the full
    rendered surface a reader sees on RTD."""
    return notebook_markdown(nb_relpath) + "\n" + notebook_output_text(nb_relpath)


def assert_quotes_in_rendered(
    nb_relpath: str,
    expected_quotes: Iterable[str],
    *,
    surface: str = "rendered",
) -> None:
    """Assert each expected substring appears in the chosen rendered surface.

    Parameters
    ----------
    nb_relpath
        Notebook path relative to repo root (e.g.
        ``"docs/tutorials/21_had_pretest_workflow.ipynb"``).
    expected_quotes
        Iterable of substrings that MUST appear in the chosen rendered
        surface. Each is checked independently; the assertion message
        lists every missing quote so a single failure surfaces all of
        them.
    surface
        Which slice of the notebook to check: ``"markdown"`` (prose
        only), ``"output"`` (executed output cells only), or
        ``"rendered"`` (both — default; matches what a reader sees
        on RTD).
    """
    if surface == "markdown":
        text = notebook_markdown(nb_relpath)
    elif surface == "output":
        text = notebook_output_text(nb_relpath)
    elif surface == "rendered":
        text = notebook_rendered_text(nb_relpath)
    else:
        raise ValueError(f"surface must be 'markdown' / 'output' / 'rendered'; got {surface!r}")
    missing = [q for q in expected_quotes if q not in text]
    assert not missing, (
        f"Tutorial {nb_relpath!r} ({surface=}) is missing load-bearing "
        f"quoted values that the pinned drift constants assume are "
        f"rendered verbatim. Either the notebook drifted from the "
        f"locked DGP output (rerun the tutorial against the pinned "
        f"seed) or the drift-test constants were updated without "
        f"updating the tutorial. Missing: {missing}"
    )


def notebook_calls(nb_relpath: str, func_name: str) -> list:
    """Return the keyword arguments of every call to ``func_name`` in the notebook's code.

    Lets a drift test check that the notebook still builds its data the way the test
    does: the test re-derives the numbers from its own call, so a changed generator
    argument in the notebook (say ``dynamic_effects=True``) would otherwise pass while
    the committed outputs went stale. Arguments are resolved statically: literals,
    names bound to a literal (or a ``dict(...)`` of literals) earlier in the notebook,
    ``**name`` for such a dict, and loop variables, reported as their iterable
    (``"<range(12)>"``). Anything else is returned as its
    source text in angle brackets, which no literal compares equal to.
    """
    import ast

    nb = _read_notebook(nb_relpath)
    trees = []
    for cell in nb["cells"]:
        if cell["cell_type"] != "code":
            continue
        src = cell["source"]
        src = "".join(src) if isinstance(src, list) else src
        trees.append(ast.parse(src))

    constants: dict = {}
    calls: list = []

    def value(node):
        if isinstance(node, ast.Name) and node.id in constants:
            return constants[node.id]
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "dict"
            and not node.args
        ):
            return {kw.arg: value(kw.value) for kw in node.keywords}
        try:
            return ast.literal_eval(node)
        except ValueError:
            return f"<{ast.unparse(node)}>"

    class Visitor(ast.NodeVisitor):
        # Visits statements in order, so each call sees the bindings made before it.
        def visit_Assign(self, node):
            self.visit(node.value)
            if len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                resolved = value(node.value)
                if isinstance(resolved, str) and resolved.startswith("<"):
                    constants.pop(node.targets[0].id, None)
                else:
                    constants[node.targets[0].id] = resolved

        def visit_AnnAssign(self, node):
            if node.value is not None:
                self.visit_Assign(ast.Assign(targets=[node.target], value=node.value))

        def visit_For(self, node):
            # A loop variable is reported as its iterable, e.g. "<range(12)>".
            self.visit(node.iter)
            if isinstance(node.target, ast.Name):
                constants[node.target.id] = f"<{ast.unparse(node.iter)}>"
            for stmt in node.body + node.orelse:
                self.visit(stmt)

        def visit_Call(self, node):
            name = getattr(node.func, "id", None) or getattr(node.func, "attr", None)
            if name == func_name:
                kwargs: dict = {}
                for kw in node.keywords:
                    if kw.arg is None:
                        expanded = value(kw.value)
                        if isinstance(expanded, dict):
                            kwargs.update(expanded)
                        else:
                            kwargs["**"] = expanded
                    else:
                        kwargs[kw.arg] = value(kw.value)
                calls.append(kwargs)
            self.generic_visit(node)

    for tree in trees:
        Visitor().visit(tree)
    return calls
