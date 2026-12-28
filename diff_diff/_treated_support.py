"""How many treated and comparison units stand behind each event time.

Joint pre-trend tests and ``HonestDiD`` smoothness intervals use the inverse
of an estimated event-study covariance. With few independent units for each
pre-period that covariance is badly estimated and both reject far too often
(``docs/methodology/REPORTING.md``, "Small-sample pre-trend policy";
``docs/methodology/REGISTRY.md``, HonestDiD). Each staggered estimator counts
the units where it builds its event study, from the influence functions or the
regression rows of the coefficients themselves, so every sample restriction of
the fit is already applied. Only the counts are kept.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional

import numpy as np
import pandas as pd

__all__: List[str] = []

#: Attribute that carries an :class:`EventSupport` on an event-study container,
#: and on a results object whose event study is computed at fit.
SUPPORT_ATTR = "_event_support"

#: Attribute that carries the adoption periods with a weight in the estimate, on
#: the results of estimators that do not list effects per adoption period.
ESTIMATED_COHORTS_ATTR = "_estimated_cohorts"

#: Treated (or comparison) units needed per pre-period for a joint test or a
#: smoothness interval at ``M = 0``: a library rule, set from
#: ``benchmarks/data/pretrend_small_sample.json``.
UNITS_PER_PRE_PERIOD = 10


@dataclass(frozen=True)
class EventSupport:
    """``counts`` maps an event time to the size of the smallest group of
    independent units (``kind``: ``"units"`` or ``"clusters"``) behind its
    coefficient."""

    counts: Dict[Any, int]
    kind: str


def too_few_for(support: Any, event_times: Iterable[Any], n_pre: int) -> Optional[int]:
    """The smallest count behind ``event_times`` when it is below
    ``UNITS_PER_PRE_PERIOD`` per pre-period, else None (also without a record).
    An event time that the record does not hold has no unit behind it."""
    if not isinstance(support, EventSupport):
        return None
    smallest = min((support.counts.get(e, 0) for e in event_times), default=None)
    if smallest is None or smallest >= UNITS_PER_PRE_PERIOD * n_pre:
        return None
    return smallest


def smallest_group(cells: List[List[np.ndarray]]) -> int:
    """The size of the smallest group behind an average of contrasts.

    Each cell lists the distinct codes of its groups (treated first, then its
    comparison groups). A group is the union over the cells, and all cells
    together bring no more than the sum of their own smallest groups: two
    cohorts of 50 and 8 that are each other's comparison have 16, not 58.
    """
    unions = [np.unique(np.concatenate(group)).size for group in zip(*cells)]
    return int(min(sum(min(map(len, cell)) for cell in cells), *unions))


def support_from_rows(
    event_time: np.ndarray,
    period: np.ndarray,
    cohort: np.ndarray,
    used: np.ndarray,
    treated: np.ndarray,
    untreated: np.ndarray,
    anchors: np.ndarray,
    codes: np.ndarray,
    units: np.ndarray,
) -> EventSupport:
    """Support of a regression on relative-time dummies with unit and time effects.

    ``treated`` marks the rows that carry a dummy, ``untreated`` the rows that
    estimate the time effects and ``anchors`` the rows that estimate the unit
    effects; only the ``used`` ones enter. A treated row counts when its unit
    has another anchor, else the unit effect absorbs it. A cohort's cell at a
    period is compared with the units of other cohorts that have an untreated
    row in that period and in another one. This counts observed units, not
    regression weights, so it can be too high when many units are observed in a
    few scattered periods (REPORTING.md).
    """
    _, at = np.unique(units, return_inverse=True)
    treated, untreated, anchors = used & treated, used & untreated, used & anchors
    treated = treated & (np.bincount(at, weights=anchors)[at] - anchors > 0)
    untreated = untreated & (np.bincount(at, weights=untreated)[at] > 1)
    free = {t: rows for t, rows in pd.Series(np.flatnonzero(untreated)).groupby(period[untreated])}
    cells: Dict[Any, List[List[np.ndarray]]] = {}
    rows = pd.Series(np.flatnonzero(treated))
    for (e, t, g), own in rows.groupby([event_time[treated], period[treated], cohort[treated]]):
        others = free[t].to_numpy() if t in free else np.empty(0, dtype=np.int64)
        others = others[cohort[others] != g]
        cells.setdefault(e, []).append([np.unique(codes[own]), np.unique(codes[others])])
    n_codes, n_units = np.unique(codes).size, int(at.max(initial=-1)) + 1
    return EventSupport(
        {e: smallest_group(c) for e, c in cells.items()},
        "units" if n_codes >= n_units else "clusters",
    )


def record_no_influence(info: Dict[str, Any], in_cell: np.ndarray) -> None:
    """Note the units of a cell that its influence lists omit.

    ``control_idx`` holds the comparison units with a nonzero influence. The
    others stand behind the estimate too, and only they are stored.
    """
    listed = np.zeros(len(in_cell), dtype=bool)
    listed[info["treated_idx"]] = True
    listed[info["control_idx"]] = True
    omitted = np.flatnonzero(in_cell & ~listed)
    if omitted.size:
        info["no_influence_idx"] = omitted


def support_from_influence(
    cells: Dict[Any, List[Any]], influence: Dict[Any, Any], bookkeeping: Dict[str, Any]
) -> Optional[EventSupport]:
    """Support of an event study aggregated from group-time effects.

    ``cells`` lists the estimated ``(g, t)`` cells behind each event time. The
    influence function of a cell names its treated and its comparison units,
    with those of zero influence apart (``record_no_influence``). A triple
    difference has three comparison groups, told apart by ``"ddd_groups"`` (the
    cohort and the eligibility of each unit). On a repeated cross-section each
    group is two samples, and the smaller counts.
    """
    n = int(bookkeeping.get("canonical_size") or len(bookkeeping["all_units"]))
    psu = getattr(bookkeeping.get("resolved_survey_unit"), "psu", None)
    codes = np.arange(n) if psu is None else np.asarray(psu)
    is_panel = bookkeeping.get("is_panel", True)
    period = bookkeeping.get("obs_time")
    if len(codes) != n or (not is_panel and period is None):
        return None
    weights = bookkeeping.get("survey_weights")
    per_unit = bookkeeping.get("obs_per_unit")
    n_units = n if per_unit is None else int(round(float(np.sum(1.0 / per_unit))))
    kind = "units" if np.unique(codes).size >= n_units else "clusters"

    def group(rows: Any, t: Any) -> np.ndarray:
        rows = np.asarray(rows, dtype=np.int64)
        if weights is not None:
            rows = rows[np.asarray(weights)[rows] > 0]
        if is_panel:
            return np.unique(codes[rows])
        now = np.asarray(period)[rows] == t
        return min(np.unique(codes[rows[now]]), np.unique(codes[rows[~now]]), key=len)

    ddd = bookkeeping.get("ddd_groups")
    counts: Dict[Any, int] = {}
    for e, pairs in cells.items():
        found = []
        for g, t in pairs:
            info = influence[(g, t)]
            rest = info["control_idx"]
            if "no_influence_idx" in info:
                rest = np.concatenate([rest, info["no_influence_idx"]])
            groups = [info["treated_idx"], rest]
            if ddd is not None:
                own, eligible = ddd[0][rest] == g, ddd[1][rest] == 1
                groups[1:] = [rest[own], rest[~own & eligible], rest[~own & ~eligible]]
            found.append([group(rows, t) for rows in groups])
        if found:
            counts[e] = smallest_group(found)
    return EventSupport(counts, kind)
