"""Internal process vocabulary that must not appear in published docs.

One pattern table, shared by the guards that scan published surfaces:

- ``JARGON_PATTERNS`` - the base vocabulary: plan ledger ids, PR numbers,
  milestone and release-program names, internal PR labels and review-round
  markers, scratch paths, ``file.py:123`` and ``L123`` references, pointers to
  unpublished tracking files, pages and the design spec, release narration
  ("since 3.9", "removed in 4.0", "the 4.0 default"), compatibility narration
  ("backcompat"), dated milestone tags ("post-2026-05-15:"), and promises of
  work in a later release or follow-up. Used by ``tests/test_tutorial_conventions.py``
  (notebooks), ``tests/test_docs_internal_language.py`` (``.rst`` pages),
  ``tests/test_runtime_text_internal_language.py`` (error, warning and
  guidance strings in ``diff_diff``) and
  ``tests/test_docstring_internal_language.py`` (published docstrings and
  ``#:`` attribute comments in ``diff_diff``).
- ``RST_EXTRA_PATTERNS`` - forms checked on the ``.rst`` pages, the runtime
  strings and the docstrings, not the notebooks: pointers to paper reviews and memory
  files, line-range references, and promises of future work. These rows
  have hits in notebooks that are not yet rewritten.
- ``GUIDE_EXTRA_PATTERNS`` and ``UPGRADE_NOTE`` - used only for the AI-agent
  guides (``diff_diff/guides/*.txt``, the repo-root ``llms.txt``) and
  ``README.md`` in ``tests/test_docs_internal_language.py``: extra forms
  (test-suite pointers, "SHIPPED", "in this release", bare PR numbers), and the
  single upgrade-note form those surfaces keep ("`X` was removed in 4.0 - use
  `Y`"), which agents trained on 3.x code need next to the API.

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

# "will be removed in 5.0" is a forward-looking deprecation notice, also when a
# line wrap puts indentation between "be" and "removed". ``re`` lookbehinds are
# fixed-width, so one lookbehind per gap width (1-24 whitespace characters).
_NOT_AFTER_BE = "".join(r"(?<!\bbe\s{%d})" % n for n in range(1, 25))

JARGON_PATTERNS: Tuple[Tuple[str, "re.Pattern[str]"], ...] = (
    ("deprecation-ledger id", re.compile(r"(?<![\w-])M-\d{3}(?!\d)")),
    ("PR number", re.compile(r"\bPR\s+#\d+")),
    ("phase name", re.compile(r"\bPhase[\s-]+\d")),
    ("wave name", re.compile(r"\bWave[\s-]+[A-Z]\b")),
    ("scratch path", re.compile(r"_scratch/")),
    ("file:line reference", re.compile(r"\.py:\d+")),
    ("tracking-file pointer", re.compile(r"\b(?:TODO|DEFERRED|ROADMAP)\.md\b")),
    ("ledger row", re.compile(r"\bledger\s+row\b")),
    ("milestone scope", re.compile(r"\bMVP\b")),
    ("unpublished roadmap pointer", re.compile(r"survey-roadmap")),
    ("unpublished page", re.compile(r"\b(?:variance-conventions|dev-status)\.md\b")),
    ("release-program name", re.compile(r"\b4\.0\s+(?:cut|program|PR)\b|\bpre-cut\b")),
    ("unpublished design doc", re.compile(r"\bv4-design\b")),
    ("design-spec pointer", re.compile(r"\bspec(?:ification)?\s+section\b")),
    (
        "cut-sequence item",
        re.compile(r"\bitem\s+\d+[a-z]\b|\bitem\s+\d+\s+of\s+the\s+cut\b|\b4\.0,\s+item\s+\d"),
    ),
    (
        "internal PR label",
        re.compile(r"\bpre-PR\b|\bPR-[A-Z]\b|\baudit\s+PR\b|\baxis-[A-Z]\s+finding\b"),
    ),
    (
        "review-round marker",
        re.compile(r"\bround[\s-]+\d+\s+(?:review|finding|fix)|\bround-\d+\b"),
    ),
    ("line reference", re.compile(r"\bL\d{3,}\b")),
    ("compatibility narration", re.compile(r"\bback-?compat\b")),
    ("dated milestone tag", re.compile(r"\bpost-20\d\d-\d\d-\d\d:")),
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
        # "removed in V" (but not "will be removed in V", a forward-looking
        # deprecation notice), or "removed at V" when V ends the clause
        # ("removed at 4.0.", "removed at the 3.7 release"), so a quantity
        # such as "removed at 3.5 standard deviations" stays quiet.
        re.compile(
            _NOT_AFTER_BE
            + r"\bremoved\s+(?:in\s+(?:the\s+)?"
            + _VERSION
            + r"|at\s+(?:the\s+)?"
            + _VERSION
            + r"(?:\.\d+)?(?:``|`)?(?=\s*[.,;:)]|\s+release|\s*$))"
        ),
    ),
    ("version default", re.compile(r"(?<![\d.])\b(?:the\s+)?\d+\.(?:\d+|x)\s+default\b")),
    (
        "future-release promise",
        re.compile(
            r"\b(?:deferred|planned)\s+(?:to|for)\s+a\s+(?:future|later)\s+release\b"
            r"|\bplanned\s+for\s+the\s+[\w+ ]+?\s+phase\b"
        ),
    ),
    (
        "follow-up promise",
        re.compile(r"\bdeferred\s+(?:to\s+a\s+)?follow-up\b|\b(?:is|are)\s+a\s+follow-up\b"),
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
)

# Forms checked on the AI-agent guides (``diff_diff/guides/*.txt``, the
# repo-root ``llms.txt``) and ``README.md`` only: test-suite and fixture
# pointers, release-status words, and removal narration the shared
# removal-history row does not catch ("removed at 4.0 (AttributeError)").
# Whitespace inside an upgrade note: spaces, or one line break (optionally into a
# "# " code-comment continuation), never a blank line.
_W = r"(?:[ \t]+|[ \t]*\n[ \t]*(?:#[ \t]*)?)"

GUIDE_EXTRA_PATTERNS: Tuple[Tuple[str, "re.Pattern[str]"], ...] = (
    ("test-suite pointer", re.compile(r"\btests/test_\w+\.py\b")),
    ("release-status word", re.compile(r"\bSHIPPED\b")),
    ("release scoping", re.compile(r"\bin\s+this\s+release\b")),
    ("follow-up promise", re.compile(r"\bdeferred\s+to\s+follow-up|\bdocumented\s+follow-ups?\b")),
    ("future-work promise", re.compile(r"\bdeferred\s+to\s+future\b")),
    ("fixture pointer", re.compile(r"golden\.json\b")),
    ("removal history", re.compile(r"\bremoved\s+at\s+4\.0\s*\(|\b(?:GONE|retired)\s+at\s+4\.0\b")),
    ("bare PR number", re.compile(r"(?<![\w&/])#\d{2,4}\b")),
    ("release-status word", re.compile(r"(?i)\bshipped\s+(?:in|at|with)\s+v?\d+\.\d")),
    # The canonical default note names the old value: "the default changed in
    # 4.0 from `A`" (a closed, non-empty code span or quoted value, or a plain
    # value such as "observation-level HC1"; not "the prior setting"). Any other
    # default-history sentence fires.
    (
        "default history",
        re.compile(
            rf"(?i)\bdefault{_W}(?:was{_W})?changed{_W}in{_W}4\.0\b"
            rf"(?!{_W}from{_W}(?:`[^`\s][^`]*`|\"[^\"\s][^\"]*\""
            r"|(?!(?:the|a|an|its|their)\b)[a-z][\w-]*))"
        ),
    ),
)

# The one upgrade-note form the guides keep: "`X` was removed in 4.0 - use `Y`".
# Only the "was/were removed in 4.0" phrase is blanked before matching, and only
# when a backticked replacement follows and a backticked old name precedes it in
# the same sentence (checked in the scan), so the removal-history row stays quiet
# on canonical notes while every other pattern still sees the named symbols.
UPGRADE_NOTE = re.compile(rf"\b(?:was|were){_W}removed{_W}in{_W}4\.0(?={_W}-{_W}use{_W}`[^`\s]+`)")
