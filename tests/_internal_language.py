"""Internal process vocabulary that must not appear in published docs.

One pattern table, shared by the guards that scan published surfaces:

- ``JARGON_PATTERNS`` - the base vocabulary (plan ledger ids, PR numbers,
  milestone names, scratch paths, ``file.py:123`` references). Used by
  ``tests/test_tutorial_conventions.py`` (notebooks) and
  ``tests/test_docs_internal_language.py`` (``.rst`` pages).
- ``RST_EXTRA_PATTERNS`` - forms removed from the ``.rst`` pages: pointers
  to unpublished tracking files and paper reviews, release narration, and
  line-range references. Used by ``tests/test_docs_internal_language.py``.

A reader of the docs cannot resolve any of these: the ledger, the tracking
files and the paper reviews are not published, and milestone names and PR
numbers describe how a feature was built, not what it does. Multi-word
patterns match across line wraps.
"""

from __future__ import annotations

import re
from typing import Tuple

JARGON_PATTERNS: Tuple[Tuple[str, "re.Pattern[str]"], ...] = (
    ("deprecation-ledger id", re.compile(r"(?<![\w-])M-\d{3}(?!\d)")),
    ("PR number", re.compile(r"\bPR\s+#\d+")),
    ("phase name", re.compile(r"\bPhase\s+\d")),
    ("wave name", re.compile(r"\bWave\s+[A-Z]\b")),
    ("scratch path", re.compile(r"_scratch/")),
    ("file:line reference", re.compile(r"\.py:\d+")),
)

RST_EXTRA_PATTERNS: Tuple[Tuple[str, "re.Pattern[str]"], ...] = (
    ("tracking-file pointer", re.compile(r"\b(?:TODO|DEFERRED)\.md\b")),
    ("unpublished roadmap pointer", re.compile(r"survey-roadmap")),
    ("unpublished paper-review pointer", re.compile(r"methodology/papers/")),
    ("release-program name", re.compile(r"\b4\.0\s+cut\b")),
    ("memory-file name", re.compile(r"\bfeedback_[a-z_]+")),
    ("line-range reference", re.compile(r"\bL\d{2,}-\d+\b")),
    ("PR scoping", re.compile(r"\bNot\s+in\s+this\s+PR\b")),
    ("future-PR promise", re.compile(r"\bfollow-up\s+PR\b")),
    ("queued-work promise", re.compile(r"\bqueued\b")),
    (
        "inline release history",
        re.compile(
            r"\b(?:[Ss]ince\s+(?:``)?v?\d+\.\d+|[Aa]s\s+of\s+the\s+(?:``)?v?\d+\.\d+|As\s+of\s+(?:``)?v?\d+\.\d+|as\s+of\s+(?:``)?v?\d+\.\d+(?:\.\d+)?(?:``)?,|as\s+of\s+(?:``)?v?\d+\.\d+(?![.\d])(?:``)?\s+[a-z])"
        ),
    ),
    ("planned-work promise", re.compile(r"\bplanned\s+(?:follow-ups?|extensions?)\b")),
)
