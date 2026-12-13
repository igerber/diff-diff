"""Internal process vocabulary that must not appear in published docs.

One pattern table, shared by the guards that scan published surfaces:

- ``JARGON_PATTERNS`` - the base vocabulary: plan ledger ids, PR numbers,
  milestone names, scratch paths, ``file.py:123`` references, pointers to
  unpublished tracking files and pages, and release narration ("since 3.9",
  "removed in 4.0"). Used by ``tests/test_tutorial_conventions.py``
  (notebooks) and ``tests/test_docs_internal_language.py`` (``.rst`` pages).
- ``RST_EXTRA_PATTERNS`` - forms checked on the ``.rst`` pages only: pointers
  to paper reviews and memory files, line-range references, promises of
  future work, and "the 4.0 default". "The 4.0 default" stays ``.rst``-only
  while tutorial 23's code builds a "CR1 at unit (4.0 default)" label that
  ``tests/test_t23_spillover_tva_drift.py`` pins in the cell source; the
  other rows here have hits in notebooks that are not yet rewritten.

A reader of the docs cannot resolve any of these: the ledger, the tracking
files and the paper reviews are not published, and milestone names and PR
numbers describe how a feature was built, not what it does. Multi-word
patterns match across line wraps.
"""

from __future__ import annotations

import re
from typing import Tuple

# A release number: major >= 1, so a decimal like 0.25 is not read as one.
_VERSION = r"(?:``|`)?v?[1-9]\d*\.\d+"

JARGON_PATTERNS: Tuple[Tuple[str, "re.Pattern[str]"], ...] = (
    ("deprecation-ledger id", re.compile(r"(?<![\w-])M-\d{3}(?!\d)")),
    ("PR number", re.compile(r"\bPR\s+#\d+")),
    ("phase name", re.compile(r"\bPhase\s+\d")),
    ("wave name", re.compile(r"\bWave\s+[A-Z]\b")),
    ("scratch path", re.compile(r"_scratch/")),
    ("file:line reference", re.compile(r"\.py:\d+")),
    ("tracking-file pointer", re.compile(r"\b(?:TODO|DEFERRED)\.md\b")),
    ("unpublished roadmap pointer", re.compile(r"survey-roadmap")),
    ("unpublished page", re.compile(r"\b(?:variance-conventions|dev-status)\.md\b")),
    ("release-program name", re.compile(r"\b4\.0\s+cut\b")),
    (
        "inline release history",
        re.compile(
            r"\b(?:[Ss]ince\s+"
            + _VERSION
            + r"|[Aa]s\s+of\s+the\s+"
            + _VERSION
            + r"|As\s+of\s+"
            + _VERSION
            + r"|as\s+of\s+"
            + _VERSION
            + r"(?:\.\d+)?(?:``|`)?,"
            + r"|as\s+of\s+"
            + _VERSION
            + r"(?![.\d])(?:``|`)?\s+[a-z]"
            + r"|as\s+of\s+"
            + _VERSION
            + r"(?:\.\d+)?(?:``|`)?\s+(?:is|are|was|were)\b)"
        ),
    ),
    (
        "removal history",
        re.compile(
            r"\bremoved\s+(?:in\s+(?:the\s+)?"
            + _VERSION
            + r"|at\s+(?:the\s+)?"
            + _VERSION
            + r"(?:\.\d+)?(?:``|`)?\s+release)"
        ),
    ),
)

RST_EXTRA_PATTERNS: Tuple[Tuple[str, "re.Pattern[str]"], ...] = (
    ("unpublished paper-review pointer", re.compile(r"methodology/papers/")),
    ("memory-file name", re.compile(r"\bfeedback_[a-z_]+")),
    ("line-range reference", re.compile(r"\bL\d{2,}-\d+\b")),
    ("PR scoping", re.compile(r"\bNot\s+in\s+this\s+PR\b")),
    ("future-PR promise", re.compile(r"\bfollow-up\s+PR\b")),
    ("queued-work promise", re.compile(r"\bqueued\b")),
    ("planned-work promise", re.compile(r"\bplanned\s+(?:follow-ups?|extensions?)\b")),
    ("version default", re.compile(r"(?<![\d.])\b(?:the\s+)?\d+\.\d+\s+default\b")),
)
