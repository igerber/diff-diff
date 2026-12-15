"""No networking in the library code.

Scope, stated plainly: this scans the import statements of every
``diff_diff/**/*.py`` for networking modules (only ``datasets.py`` may import
them; it downloads on an explicit ``load_*`` call) and the direct
``[dependencies]`` of ``rust/Cargo.toml`` for networking crates. It does not
see transitive crates in ``Cargo.lock``, Rust ``std::net``, or URLs a user
passes to pandas readers. The Cargo check parses the manifest as TOML
(``tomllib``, or ``tomli`` when installed) and is skipped on Python 3.9-3.10
without ``tomli``; the other CI legs run it. The behavioral guarantees for the fit ledger are
``tests/test_fit_ledger.py::TestNoIOInProcess`` (recording and export, on both
mechanisms) and ``tests/test_fit_ledger.py::TestNoIO`` (a first open in a fresh
process, audited, on both mechanisms).
"""

import ast
from pathlib import Path

import pytest

import diff_diff

PACKAGE = Path(diff_diff.__file__).resolve().parent
CARGO = PACKAGE.parent / "rust" / "Cargo.toml"

NETWORK_MODULES = {
    "urllib",
    "http",
    "socket",
    "ssl",
    "requests",
    "httpx",
    "aiohttp",
    "urllib3",
    "ftplib",
    "smtplib",
    "xmlrpc",
}
ALLOWED = {"datasets.py"}
NETWORK_CRATES = ("reqwest", "hyper", "ureq", "curl", "tokio")


def _imported_roots(tree):
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield alias.name.split(".")[0]
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            yield node.module.split(".")[0]


def test_no_networking_imports_outside_datasets():
    offenders = []
    for path in sorted(PACKAGE.rglob("*.py")):
        relative = path.relative_to(PACKAGE).as_posix()
        if relative in ALLOWED:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        found = sorted(set(_imported_roots(tree)) & NETWORK_MODULES)
        if found:
            offenders.append(f"{relative}: {', '.join(found)}")
    assert offenders == [], "networking imports in library code:\n" + "\n".join(offenders)


def test_scan_sees_the_datasets_module():
    tree = ast.parse((PACKAGE / "datasets.py").read_text(encoding="utf-8"))
    assert set(_imported_roots(tree)) & NETWORK_MODULES, "scan would miss a real import"


def _toml_module():
    """tomllib (Python 3.11+) or tomli; skips the calling test when neither exists."""
    try:
        import tomllib

        return tomllib
    except ImportError:
        return pytest.importorskip("tomli", reason="no TOML parser on this Python")


def _toml_dependencies(text):
    """Crate names of every direct dependency (an alias resolves to its package)."""
    manifest = _toml_module().loads(text)
    tables = [manifest.get("dependencies", {}), manifest.get("build-dependencies", {})]
    for target in manifest.get("target", {}).values():
        tables.append(target.get("dependencies", {}))
        tables.append(target.get("build-dependencies", {}))
    names = []
    for table in tables:
        for key, spec in table.items():
            package = spec.get("package") if isinstance(spec, dict) else None
            names.append(package or key)
    return names


def test_toml_parser_resolves_aliases():
    text = """
[dependencies]
pyo3 = "0.22"
'net' = { package = 'reqwest' }
web = { 'package' = "hyper" }
curl = { package = "serde" }

[target.'cfg(unix)'.dependencies]
dl = { package = "ureq" }
"""
    names = set(_toml_dependencies(text))
    assert {"pyo3", "reqwest", "hyper", "serde", "ureq"} <= names
    assert "curl" not in names and "net" not in names


def test_no_networking_crates():
    if not CARGO.exists():
        pytest.skip("rust/Cargo.toml not present (installed-package test run)")
    names = _toml_dependencies(CARGO.read_text(encoding="utf-8"))
    assert "pyo3" in names, "Cargo.toml parse found no dependencies"
    assert sorted(set(names) & set(NETWORK_CRATES)) == []
