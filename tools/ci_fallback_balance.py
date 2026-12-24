"""Check that the two halves of the pure Python fallback take about the same time.

The fallback in ``.github/workflows/rust-test.yml`` runs in two halves side by side, and
``tests/conftest.py`` assigns each test to a half by its name. Wall time is what the
split is for, so each half is measured by its JUnit ``<testsuite time>`` (elapsed). The
5 slowest tests of each half are listed, because a few heavy tests decide the balance.

    python tools/ci_fallback_balance.py fallback-1.xml fallback-2.xml --max-share 0.65

Exit 0 when the larger half's share of the combined time is at most ``--max-share``,
1 when it is above, or when a file is missing, unreadable or has no usable times.
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import xml.etree.ElementTree as ET
from dataclasses import dataclass

FIX = (
    "Change _SHARD_SALT in tests/conftest.py (every test is then assigned afresh), "
    "or shorten the heavy tests listed above. Mark one slow only if another CI job still "
    "runs it: slow-marked tests never run in the fallback, and the Rust jobs run without "
    "the checkout's reference data."
)


class BalanceError(Exception):
    """A report that cannot be measured."""


@dataclass
class Half:
    path: str
    elapsed: float
    test_total: float
    slowest: list[tuple[str, float]]


def _seconds(value: str | None, what: str) -> float:
    try:
        seconds = float(value) if value is not None else math.nan
    except ValueError:
        seconds = math.nan
    if not math.isfinite(seconds) or seconds < 0:
        raise BalanceError(f"{what}: time {value!r} is not a finite, non-negative number")
    return seconds


def read_half(path: str, top: int = 5) -> Half:
    """Elapsed time, summed test time and the slowest tests of one JUnit file."""
    try:
        root = ET.parse(path).getroot()
    except FileNotFoundError:
        raise BalanceError(f"{path}: file not found") from None
    except (ET.ParseError, OSError) as exc:
        raise BalanceError(f"{path}: cannot read the JUnit report ({exc})") from None
    suites = [root] if root.tag == "testsuite" else root.findall("testsuite")
    if not suites:
        raise BalanceError(f"{path}: no <testsuite> element")
    elapsed = sum(_seconds(s.get("time"), f"{path} <testsuite>") for s in suites)
    tests = []
    for case in root.iter("testcase"):
        name = f"{case.get('classname', '')}::{case.get('name', '')}"
        tests.append((name, _seconds(case.get("time"), f"{path} {name}")))
    tests.sort(key=lambda item: item[1], reverse=True)
    return Half(path, elapsed, sum(t for _, t in tests), tests[:top])


def larger_share(halves: list[Half]) -> float:
    total = sum(h.elapsed for h in halves)
    if total <= 0:
        raise BalanceError("the halves report no elapsed time")
    return max(h.elapsed for h in halves) / total


def report(halves: list[Half], share: float, max_share: float) -> str:
    lines = [
        "## Pure Python fallback: balance of the halves",
        "",
        f"Larger half: {share:.1%} of the combined time (limit {max_share:.0%}).",
        "",
        "| Half | Elapsed | Sum of test times |",
        "|---|---|---|",
    ]
    for number, half in enumerate(halves, 1):
        lines.append(f"| {number} | {half.elapsed / 60:.1f} min | {half.test_total / 60:.1f} min |")
    for number, half in enumerate(halves, 1):
        lines += ["", f"Slowest tests in half {number}:", ""]
        lines += [f"- {seconds:.0f} s `{name}`" for name, seconds in half.slowest]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Check that the two fallback halves take about the same time."
    )
    parser.add_argument("reports", nargs=2, help="the JUnit files of the two halves")
    parser.add_argument("--max-share", type=float, default=0.65)
    args = parser.parse_args(argv)
    if not 0.5 <= args.max_share <= 1:  # also false for NaN
        parser.error(f"--max-share must be between 0.5 and 1, not {args.max_share}")
    try:
        halves = [read_half(path) for path in args.reports]
        share = larger_share(halves)
    except BalanceError as exc:
        print(f"::error::Fallback balance: {exc}")
        return 1
    text = report(halves, share, args.max_share)
    print(text)
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as handle:
            handle.write(text)
    # The margin keeps float rounding from failing a split exactly at the limit.
    if share > args.max_share + 1e-9:
        print(
            f"::error::Fallback balance: the larger half takes {share:.1%} of the time, "
            f"over the {args.max_share:.0%} limit. {FIX}"
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
