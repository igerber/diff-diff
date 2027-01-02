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

from dataclasses import dataclass, replace
from typing import (
    Any,
    Dict,
    FrozenSet,
    Iterable,
    List,
    Mapping,
    NamedTuple,
    Optional,
    Sequence,
    Tuple,
)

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

#: With fewer units behind a pre-period the pre-trend check of the reports compares it
#: with a t distribution: a library rule (``benchmarks/data/pretrend_few_units.json``).
FEW_UNITS = 12


@dataclass(frozen=True)
class EventSupport:
    """``counts`` maps an event time to the size of the smallest group of
    independent units (``kind``: ``"units"`` or ``"clusters"``) behind its
    coefficient. ``lone`` holds the event times whose standard error the fit
    withheld because a side rests on exactly one unit or cluster. ``no_variance``
    holds those with a side, in at least one cohort, of which the survey variance
    uses no PSU, because it leaves them out: they are never ``lone``."""

    counts: Dict[Any, int]
    kind: str
    lone: FrozenSet[Any] = frozenset()
    no_variance: FrozenSet[Any] = frozenset()

    def with_lone(self, labels: Iterable[Tuple[str, Any]]) -> "EventSupport":
        """The same with the event times among ``labels``, as in ``RoundingScreen``.

        A fit may withhold for "one PSU or none". Those with none, or with a number that
        is not known, are left out here if the labels map to ``LoneSide`` records.
        """
        if isinstance(labels, Mapping):
            labels = [label for label, side in labels.items() if side.one]
        events = frozenset(key for kind, key in labels if kind == "event")
        return replace(self, lone=events - self.no_variance)


def variance_use(design: Any, kept: Optional[np.ndarray] = None) -> Optional[np.ndarray]:
    """``survey.variance_status`` by row, ``None`` if the variance uses every PSU.

    ``kept`` picks the rows of the design that the fit uses (default: all).
    """
    from diff_diff.survey import SAMPLED, variance_status

    if design is None or design.uses_replicate_variance:
        return None
    use = variance_status(design)
    use = use if kept is None else use[kept]
    return None if (use == SAMPLED).all() else use


class Side(NamedTuple):
    """One group of a contrast: the distinct codes of its units or clusters that count."""

    codes: np.ndarray
    fixed: bool = False  #: the design fixes them all, so they have no sampling variance
    left_out: bool = False  #: none counts, because the variance leaves them out
    copies: Optional[np.ndarray] = None  #: units each code stands for (default: one)


def side_of_contrast(
    codes: np.ndarray,
    rows: np.ndarray,
    use: Optional[np.ndarray],
    copies: Optional[np.ndarray] = None,
) -> Side:
    """The group in these rows (positions). Of the PSUs of a survey design those count that
    its variance uses (:func:`variance_use`); of a group that the design fixes, all do.
    ``copies`` is ``psu_copies`` of the design, by row."""
    from diff_diff.survey import FIXED, SAMPLED

    fixed = use is not None and len(rows) > 0 and bool((use[rows] == FIXED).all())
    if use is not None and not fixed:
        counting = rows[use[rows] == SAMPLED]
    else:
        counting = rows
    counted, first = np.unique(codes[counting], return_index=True)
    left_out = use is not None and len(rows) > 0 and len(counted) == 0
    return Side(counted, fixed, left_out, None if copies is None else copies[counting][first])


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


def smallest_group(cells: Sequence[Sequence[Side]]) -> int:
    """The size of the smallest group behind an average of contrasts.

    Each cell lists its groups (treated first, then its comparison groups). A
    group is the union over the cells, and all cells together bring no more
    than the sum of their own smallest groups: two cohorts of 50 and 8 that are
    each other's comparison have 16, not 58. A group that the survey design
    fixes adds no sampling error, so it sets no count beside one that varies.
    """

    def size(sides: Sequence[Side]) -> int:
        codes, first = np.unique(np.concatenate([s.codes for s in sides]), return_index=True)
        if sides[0].copies is None:
            return len(codes)
        return int(np.concatenate([s.copies for s in sides if s.copies is not None])[first].sum())

    all_fixed = all(side.fixed for cell in cells for side in cell)

    def counting(sides: Iterable[Side]) -> List[Side]:
        return [side for side in sides if all_fixed or not side.fixed]

    of_cells = [min(size([side]) for side in cell) for cell in map(counting, cells) if cell]
    of_groups = [size(group) for group in map(counting, zip(*cells)) if group]
    return int(min(sum(of_cells), *of_groups))


def without_variance(cells: Dict[Any, List[List[Side]]]) -> FrozenSet[Any]:
    """The event times with a side, in at least one cell, that ``left_out`` marks."""
    return frozenset(
        e for e, c in cells.items() if any(side.left_out for cell in c for side in cell)
    )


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
    use: Optional[np.ndarray] = None,
    conley: bool = False,
    copies: Optional[np.ndarray] = None,
    absorbed: Optional[np.ndarray] = None,
) -> EventSupport:
    """Support of a regression on relative-time dummies with unit and time effects.

    ``treated`` marks the rows that carry a dummy, ``untreated`` the rows that
    estimate the time effects and ``anchors`` the rows that estimate the unit
    effects; only the ``used`` ones enter. A treated row counts when its unit
    has another anchor, else the unit effect absorbs it. A cohort's cell at a
    period is compared with the units of other cohorts that have an untreated
    row in that period and in another one. This counts observed units, not
    regression weights, so it can be too high when many units are observed in a
    few scattered periods (REPORTING.md). ``use`` is :func:`variance_use` of the
    survey design, for the same rows, and ``copies`` its ``psu_copies``: under frequency
    weights without a PSU a unit counts once for each copy. ``absorbed`` names what has an
    effect of its own if that is not the unit, as the cohorts of a fit with cohort effects:
    there a unit seen once counts too.
    """
    n_units = np.unique(units).size
    _, at = np.unique(units if absorbed is None else absorbed, return_inverse=True)
    if conley and np.unique(codes).size == 1:  # one label for all rows limits no pair
        codes = units
    treated, untreated, anchors = used & treated, used & untreated, used & anchors
    treated = treated & (np.bincount(at, weights=anchors)[at] - anchors > 0)
    # Rows of another period: many units can share an absorbed effect
    periods = pd.Series(period[untreated]).groupby(at[untreated]).nunique()
    n_periods = np.zeros(int(at.max(initial=-1)) + 1)
    n_periods[periods.index.to_numpy(dtype=np.int64)] = periods.to_numpy()
    untreated = untreated & (n_periods[at] > 1)
    free = {t: rows for t, rows in pd.Series(np.flatnonzero(untreated)).groupby(period[untreated])}
    cells: Dict[Any, List[List[Side]]] = {}
    rows = pd.Series(np.flatnonzero(treated))
    for (e, t, g), own in rows.groupby([event_time[treated], period[treated], cohort[treated]]):
        others = free[t].to_numpy() if t in free else np.empty(0, dtype=np.int64)
        others = others[cohort[others] != g]
        sides = [side_of_contrast(codes, side, use, copies) for side in (own.to_numpy(), others)]
        cells.setdefault(e, []).append(sides)
    n_codes = np.unique(codes).size
    return EventSupport(
        {e: smallest_group(c) for e, c in cells.items()},
        "units" if n_codes >= n_units else "clusters",
        no_variance=without_variance(cells),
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

    use = variance_use(bookkeeping.get("resolved_survey_unit"))

    def samples(rows: Any, t: Any) -> List[np.ndarray]:
        rows = np.asarray(rows, dtype=np.int64)
        if weights is not None:
            rows = rows[np.asarray(weights)[rows] > 0]
        if is_panel:
            return [rows]
        now = np.asarray(period)[rows] == t
        return [rows[now], rows[~now]]

    ddd = bookkeeping.get("ddd_groups")
    found: Dict[Any, List[List[Side]]] = {}
    for e, pairs in cells.items():
        for g, t in pairs:
            info = influence[(g, t)]
            rest = info["control_idx"]
            if "no_influence_idx" in info:
                rest = np.concatenate([rest, info["no_influence_idx"]])
            groups = [info["treated_idx"], rest]
            if ddd is not None:
                own, eligible = ddd[0][rest] == g, ddd[1][rest] == 1
                groups[1:] = [rest[own], rest[~own & eligible], rest[~own & ~eligible]]
            of_samples = (
                [side_of_contrast(codes, s, use) for s in samples(rows, t)] for rows in groups
            )
            sides = [min(of, key=lambda s: (s.fixed, len(s.codes))) for of in of_samples]
            found.setdefault(e, []).append(sides)
    counts = {e: smallest_group(c) for e, c in found.items()}
    return EventSupport(counts, kind, no_variance=without_variance(found))
