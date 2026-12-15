"""Published ``.rst`` pages carry no internal process vocabulary.

The Read the Docs pages are versioned through the site's version menu, so
their bodies describe current behaviour only. Plan ledger ids, milestone
names, PR numbers, pointers to unpublished tracking files or paper reviews,
promises of future work and source line references mean nothing to a
reader and go stale; this guard keeps them from growing back. The pattern
tables live in ``tests/_internal_language.py`` (shared with the notebook
guard in ``tests/test_tutorial_conventions.py``).

Scope: ``docs/*.rst``, ``docs/api/*.rst`` and ``docs/tutorials/index.rst``. ``docs/methodology/REGISTRY.md``
(an internal methodology record) and ``docs/migration-4.0.md`` (version
specific by design) are markdown and out of scope. Version history that a
reader needs belongs in ``.. versionchanged::`` / ``.. deprecated::`` boxes.
"""

from __future__ import annotations

from pathlib import Path
from typing import List

import pytest

from tests._internal_language import JARGON_PATTERNS, RST_EXTRA_PATTERNS

REPO_ROOT = Path(__file__).resolve().parents[1]
DOCS = REPO_ROOT / "docs"

PATTERNS = JARGON_PATTERNS + RST_EXTRA_PATTERNS


def _rst_pages() -> List[Path]:
    return (
        sorted(DOCS.glob("*.rst"))
        + sorted((DOCS / "api").glob("*.rst"))
        + [DOCS / "tutorials" / "index.rst"]
    )


def find_internal_language(text: str) -> List[str]:
    """Return ``"line N: rule ('match')"`` for every pattern hit in ``text``.

    Patterns run over the whole text, so a phrase wrapped across lines
    (``PR`` at a line end, ``#397`` on the next) still matches.
    """
    findings = []
    for label, pattern in PATTERNS:
        for m in pattern.finditer(text):
            lineno = text.count("\n", 0, m.start()) + 1
            findings.append(f"line {lineno}: {label} ({m.group(0)!r})")
    return findings


class TestPublishedPages:
    # Isolated-install CI runs from a wheel install with no docs/ tree; the
    # scan only makes sense against a full checkout.
    pytestmark = pytest.mark.skipif(
        not (DOCS / "index.rst").exists(),
        reason="docs tree not present (isolated-install CI)",
    )

    def test_scan_covers_the_published_pages(self):
        pages = _rst_pages()
        assert len(pages) > 20, f"only {len(pages)} .rst pages found under docs/"
        assert DOCS / "index.rst" in pages
        assert any(p.parent.name == "api" for p in pages)
        assert DOCS / "tutorials" / "index.rst" in pages
        assert all(p.exists() for p in pages)

    def test_no_internal_language(self):
        failures = []
        for page in _rst_pages():
            for finding in find_internal_language(page.read_text(encoding="utf-8")):
                failures.append(f"{page.relative_to(REPO_ROOT)} {finding}")
        assert not failures, (
            "Internal process language in published .rst pages (describe current "
            "behaviour instead; version history goes in a versionchanged box):\n  "
            + "\n  ".join(failures)
        )


class TestPatterns:
    @pytest.mark.parametrize(
        "text",
        [
            "(3.9, row M-021)",
            "shipped in PR #397",
            "HAD Phase 1c",
            "Wave E.2 stratified-Conley",
            "tracked in ``DEFERRED.md``",
            "see TODO.md",
            "see ``docs/survey-roadmap.md``",
            "review at ``docs/methodology/papers/chang-2020-review.md``",
            "the class removed at the 4.0 cut",
            "per ``feedback_no_silent_failures``",
            "the panel-block path at L949-965",
            "documented at ``spillover.py:2400``",
            "Not in this PR.",
            "queued for a follow-up PR",
            "the count form is queued",
            "shipped in PR\n   #397",
            "the Phase\n1c contract",
            "exit-event dynamics remain planned follow-ups",
            "a planned extension",
            "Since 4.0 the default is cluster",
            "the sole entry as of the 3.7.0 removal",
            "since\n3.9 this class serves both designs",
            "As of 4.0, cluster defaults to unit",
            "As of v2.0.2, analytical SEs match",
            "Since ``4.0`` the default is cluster",
            "As of 4.0 cluster defaults to unit",
            "as of the ``4.0`` release",
            "the default as of 4.0, is unit",
            "The default as of 4.0 is unit",
            "the default as of 3.7.0 is unit",
            "the default as of `3.7.0` is unit",
            "Since `4.0` the default is cluster",
            "the class was removed in 4.0",
            "removed in ``4.0``",
            "removed in `4.0`",
            "removed at the 3.7 release",
            "the standard errors are the 4.0 default",
            "CR1 at unit (4.0 default)",
            "see ROADMAP.md",
            "deferred to a future release",
            "planned for a later release",
            "or wait for the deferred follow-up",
            "is deferred to a follow-up",
            "propensity influence functions are a follow-up",
            "the fit-time keyword was removed at 4.0.",
            "(the alias was removed at 4.0)",
            "this keyword was removed at 4.0",
            "planned for the Bootstrap + Survey Interaction phase",
            "Phase-3 configuration: covariates",
            "SpilloverDiD Wave-D GMM meat",
            "requires a balanced panel in the MVP",
            "see the ledger row",
            "see docs/dev-status.md",
            "``docs/methodology/variance-conventions.md``, defect D2",
            "see ``docs/v4-design.md`` section 5",
            "(spec section 6)",
            "the specification\n    section on aggregation",
            "the 4.0 program aggregation surface",
            "shipped in 4.0 PR 3c",
            "the pre-cut amendment",
            "row M-093 item 8a",
            "item 6 of the cut sequence",
            "(4.0, item 6)",
            "``residual`` (the 3.x default)",
            "the pre-PR-B shipped numerical output",
            "per PR-B",
            "(silent-failure audit PR, axis-A finding #18)",
            "round-21 review: plots must render",
            "fixed in round 3 review",
            "see the Note at L517",
        ],
    )
    def test_fires(self, text):
        assert find_internal_language(text)

    @pytest.mark.parametrize(
        "text",
        [
            "the M-estimator and ATT-012 are fine",
            "M-0211 and PM-021 are not ledger ids",
            "a two-phase rollout; phase 2 of the study; a wave of adoption",
            "rdrobust-4.0.0-parity inference",
            "the rdrobust 4.0.0 default bandwidth",
            "outliers removed in the first step; removed at random",
            "Outliers were removed at 3.5 standard deviations",
            "this alias will be removed in 5.0",
            "this alias will be\n    removed in 5.0",
            "a follow-up regression on the residuals",
            "unpickled from a pre-3.9 release carries no kit",
            "Group effects are not stored on 4.0 fits",
            "re-fit with diff-diff >= 4.0",
            "Since 0.25 lies inside the interval, the test does not reject",
            "run ``python script.py`` and read model.py",
            "a follow-up survey wave; planned adoption dates",
            "Lumley (2010) §2.5; the L2 norm; L1-penalized",
            ".. versionchanged:: 4.0",
            "(0.0% difference) as of v2.0.2.",
            "since the 2020 paper; rddensity 3.0 and rdrobust 4.0.0",
            "validated against did 2.1.2 and fixest 0.12.1 as of v2.0.2.",
            "the R package as of version 2.3.3 of DIDmultiplegtDYN",
            "Results reproduce the R estimates as of 2.3.3 using the example.",
            "the design specification; see Section 5 of the paper",
            "a 4.0 release; the 4.0.1 patch; the cut point",
            "the first item in the list; item 3 of the output",
            "the 3.x series; pre-processing; a PR curve",
            "the first round of estimation; round 2 of the bootstrap",
            "the L1 and L2 norms; L_max horizons",
        ],
    )
    def test_quiet(self, text):
        assert find_internal_language(text) == []

    @pytest.mark.parametrize(
        "text, label",
        [
            ("the default preserves backcompat", "compatibility narration"),
            ("bit-exact back-compat with earlier fits", "compatibility narration"),
            ("(post-2026-05-15: per-path parity)", "dated milestone tag"),
        ],
    )
    def test_fires_on_its_own(self, text, label):
        # Only this pattern matches, so the fixture proves it works by itself.
        hits = find_internal_language(text)
        assert hits and all(label in hit for hit in hits), hits

    @pytest.mark.parametrize(
        "text",
        [
            "backward compatible with pandas 1.x; compatibility layer",
            "observations dated 2026-05-15 or later; post-treatment periods",
            "the post-2020 sample",
            "the post-2026-05-15 sample",
        ],
    )
    def test_new_patterns_quiet(self, text):
        assert find_internal_language(text) == []


class TestWorkflowPins:
    """``docs/**``-only diffs trigger only docs-tests.yml (rust-test.yml fires on
    ``tests/**`` / ``diff_diff/**``), so this guard must run there; pin the wiring
    so a workflow edit cannot silently de-wire it."""

    @staticmethod
    def _text():
        path = REPO_ROOT / ".github" / "workflows" / "docs-tests.yml"
        if not path.exists():
            pytest.skip("docs-tests.yml not present")
        return path.read_text(encoding="utf-8")

    @staticmethod
    def _trigger_block(text, trigger):
        on_block = text[: text.index("\njobs:")]
        start = on_block.index(trigger)
        later = [
            on_block.index(t)
            for t in ("push:", "pull_request:", "schedule:", "workflow_dispatch:")
            if t != trigger and t in on_block and on_block.index(t) > start
        ]
        return on_block[start : min(later)] if later else on_block[start:]

    @pytest.mark.parametrize("trigger", ["push:", "pull_request:"])
    def test_triggers_on_docs_and_guard_files(self, trigger):
        block = self._trigger_block(self._text(), trigger)
        for entry in (
            "docs/**",
            "tests/test_docs_internal_language.py",
            "tests/_internal_language.py",
        ):
            assert f"'{entry}'" in block, (
                f"docs-tests.yml {trigger} paths filter is missing {entry!r} - "
                "a diff touching only it would not run the internal-language guard"
            )

    def test_runs_this_guard(self):
        text = self._text()
        jobs = text[text.index("\njobs:") :]
        assert (
            "pytest tests/test_docs_internal_language.py" in jobs
        ), "docs-tests.yml no longer runs the internal-language guard"
