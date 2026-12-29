"""Estimates whose treated or comparison side rests on one cluster or unit.

The data then do not show how that side varies: the fit absorbs its mean, and the
standard error misses its variance. REGISTRY.md, "Numerical conventions (all
estimators)", Note "one cluster or unit on a side", states the rule and its limits.
"""

import warnings
from dataclasses import dataclass
from itertools import chain
from typing import TYPE_CHECKING, Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import lsmr

from diff_diff.utils import stacklevel_outside_package

if TYPE_CHECKING:
    from diff_diff.survey import ResolvedSurveyDesign


@dataclass(frozen=True)
class LoneSide:
    """One side of a comparison that rests on a single cluster, unit or row."""

    side: str  #: "treated", "comparison", or "treated and comparison" for a cluster with both
    level: str  #: what there is only one of, e.g. "unit" or "'state' cluster"
    part: str = ""  #: the kind of part ("period") in which that is so, if not overall
    net_of_effects: bool = False  #: only the fixed effects of the fit make it so

    @property
    def on(self) -> str:
        """What the side rests on."""
        where = f" in at least one {self.part}" if self.part else ""
        effects = " once the fixed effects are taken out" if self.net_of_effects else ""
        return f"a single {self.level}{where}{effects}"

    @property
    def reason(self) -> str:
        """Why the estimate has no inference, as a clause."""
        return f"the {self.side} side rests on {self.on}"


def enough_rows(
    unit: np.ndarray,
    labels: Sequence[Any],
    design: Optional["ResolvedSurveyDesign"] = None,
) -> np.ndarray:
    """Positions of the rows of at most two units of each kind.

    Units are of one kind if their rows agree in all ``labels`` (cohort, period, cluster,
    whether the weight is positive, ...). A check asks only whether a side has one unit or
    cluster or several, so two units of a kind tell as much as all of them.
    """
    columns = [_codes(column) for column in labels]
    if design is not None:
        from diff_diff.survey import rows_that_vary

        columns.append(rows_that_vary(design).astype(np.int64))
    kind_of_row = pd.DataFrame(dict(enumerate(columns))).groupby(list(range(len(columns))))
    units = _codes(unit)
    rows = pd.Series(kind_of_row.ngroup().to_numpy()).sort_values(kind="stable")
    kind_of_unit = rows.groupby(units[rows.index]).agg(tuple)
    few = kind_of_unit.index[kind_of_unit.groupby(kind_of_unit).cumcount() < 2]
    return np.flatnonzero(np.isin(units, few))


def _codes(labels: Any) -> np.ndarray:
    """Labels as codes 0, 1, ...; every missing label is its own."""
    codes = pd.factorize(np.asarray(labels))[0].astype(np.int64)
    missing = codes < 0
    codes[missing] = codes.max(initial=-1) + 1 + np.arange(int(missing.sum()))
    return codes


def _present(codes: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """By code: whether any of these rows (a mask) has it."""
    return np.bincount(codes[rows], minlength=int(codes.max(initial=-1)) + 1) > 0


class LoneSides:
    """Finds the estimates of one fit that rest on a single cluster or unit.

    Parameters
    ----------
    treated : np.ndarray
        Boolean by row of the fitted sample: the row belongs to the treated side.
    levels : mapping of str to np.ndarray
        Labels by row, by the name used in the warning. A side is withheld when it has a
        single label on any level. Empty: each row is its own sampling unit.
    weights : np.ndarray, optional
        Rows without a positive weight do not count.
    unit_effects : np.ndarray, optional
        Unit labels by row, for a fit with unit effects. A unit then counts only if it has
        both a target and a baseline row; otherwise its own effect absorbs it. Labels of a
        coarser effect (a state) work too: one with rows of both sides always counts.
    design : ResolvedSurveyDesign, optional
        A cluster that this design fixes (a fully enumerated stratum, for example)
        withholds nothing.
    rows : np.ndarray, optional
        Positions of the rows to look at (:func:`enough_rows`). The arguments above still
        cover the whole sample; the masks given to the checks cover only these rows.
    """

    def __init__(
        self,
        treated: np.ndarray,
        levels: Mapping[str, Any],
        *,
        weights: Optional[np.ndarray] = None,
        unit_effects: Optional[Any] = None,
        design: Optional["ResolvedSurveyDesign"] = None,
        rows: Optional[np.ndarray] = None,
    ) -> None:
        looked_at = slice(None) if rows is None else rows
        self._treated = np.asarray(treated, dtype=bool)[looked_at]
        n = len(self._treated)
        self._used = (
            np.ones(n, dtype=bool)
            if weights is None
            else np.asarray(weights, dtype=float)[looked_at] > 0
        )
        self._levels: Dict[str, np.ndarray] = {
            name: _codes(np.asarray(labels)[looked_at]) for name, labels in levels.items()
        } or {"row": np.arange(n)}
        # The codes, and which of them have both sides inside. Such an effect is coarser
        # than the unit and absorbs neither side.
        self._effects: Optional[Tuple[np.ndarray, np.ndarray]] = None
        if unit_effects is not None:
            codes = _codes(np.asarray(unit_effects)[looked_at])
            arms = [_present(codes, self._used & (self._treated == arm)) for arm in (True, False)]
            self._effects = (codes, arms[0] & arms[1])
        self._design = design
        self._looked_at = looked_at
        self._varies: Optional[np.ndarray] = None  # by row, once a side needs it
        self.withheld: Dict[Any, LoneSide] = {}

    def check(
        self,
        label: Any,
        target: np.ndarray,
        baseline: Optional[np.ndarray] = None,
        *,
        reference: Optional[np.ndarray] = None,
        periods: Optional[np.ndarray] = None,
        part: str = "period",
    ) -> bool:
        """Whether the inference of one estimate has to be withheld.

        ``target`` and ``baseline`` are boolean by row and cover both sides.
        ``reference`` marks the rows of a common reference period, when the baseline is
        wider than that. ``periods`` (codes by row) judges the comparison side separately
        in every target period with treated rows, for estimates that average effects
        identified period by period. ``part`` is what the warning calls such a period.
        """
        lone = self.check_side(label, "treated", self._treated, target, baseline, reference)
        return lone or self.check_side(
            label,
            "comparison",
            ~self._treated,
            target,
            baseline,
            reference,
            None if periods is None else (periods, np.unique(periods[target & self._rows(True)])),
            part,
        )

    def _rows(self, treated: bool) -> np.ndarray:
        return self._used & (self._treated == treated)

    def check_side(
        self,
        label: Any,
        side: str,
        rows: np.ndarray,
        target: np.ndarray,
        baseline: Optional[np.ndarray] = None,
        reference: Optional[np.ndarray] = None,
        periods: Optional[Tuple[np.ndarray, np.ndarray]] = None,
        part: str = "period",
    ) -> bool:
        """:meth:`check` for the one side that ``rows`` marks.

        ``periods`` holds the codes by row and the ones to judge separately.
        """
        groups = self._groups(rows & self._used, target, baseline, reference)
        by_part: List[np.ndarray] = []
        if periods is not None:
            codes, wanted = periods
            inside = np.flatnonzero(groups[0] & np.isin(codes, wanted))
            inside = inside[np.argsort(codes[inside], kind="stable")]
            by_part = np.split(inside, np.flatnonzero(np.diff(codes[inside])) + 1)
        for group, where in chain(((g, "") for g in groups), ((g, part) for g in by_part)):
            level = self._single(group)
            if level is not None:
                self.withheld[label] = LoneSide(side, level, where)
                return True
        return False

    def _groups(
        self,
        rows: np.ndarray,
        target: np.ndarray,
        baseline: Optional[np.ndarray],
        reference: Optional[np.ndarray],
    ) -> List[np.ndarray]:
        at_target = rows & target
        if baseline is None:
            return [at_target]
        before = rows & baseline
        if self._effects is None:
            return [at_target, before if reference is None else rows & reference]
        codes, mixed = self._effects
        both = _present(codes, at_target) & _present(codes, before) | mixed
        if reference is None:
            return [at_target & both[codes], before & both[codes]]
        elsewhere = _present(codes, rows & ~reference) | mixed
        return [at_target & both[codes], rows & reference & elsewhere[codes]]

    def _is_fixed(self, rows: np.ndarray) -> bool:
        """Whether the survey design fixes all of these rows (mask or positions)."""
        return self._design is not None and not self._rows_that_vary(self._design)[rows].any()

    def _rows_that_vary(self, design: "ResolvedSurveyDesign") -> np.ndarray:
        if self._varies is None:
            from diff_diff.survey import rows_that_vary

            self._varies = rows_that_vary(design)[self._looked_at]
        return self._varies

    def _single(self, rows: np.ndarray) -> Optional[str]:
        """The name of a level on which these rows (mask or positions) have one label.

        ``None`` if there is no such level, or if the survey design fixes that label.
        """
        for name, codes in self._levels.items():
            of_rows = codes[rows]
            if len(of_rows) == 0 or (of_rows != of_rows[0]).any():
                continue
            if not self._is_fixed(rows):
                return name
        return None

    def links(self, means: np.ndarray, own: np.ndarray, n_means: int) -> "Links":
        """What the rows of a saturated fit compare with each other, and what they no longer
        compare without one cluster or unit.

        ``means`` holds a code by row: which period or cell effect the row has next to its
        ``unit_effects``. ``own`` is the cohort by row: for an effect on a cohort its own rows
        are the treated side and all others the comparison side, and each is left out on its
        own. Rows that the survey design fixes always stay.
        """
        assert self._effects is not None
        at = np.flatnonzero(self._used)
        mean, cohort, n = means[at], own[at], n_means
        group = _codes(self._effects[0][at])
        found = Links(_linked(group, mean, n))
        for level, codes in self._levels.items():
            label = codes[at]
            if self._design is not None:
                label = np.where(
                    self._rows_that_vary(self._design)[at], label, codes.max(initial=-1) + 1
                )
            set_of, labels, open_rows = _linking(group, mean, label, n)
            for one in labels:
                if one > codes.max(initial=-1):
                    continue  # the rows that always stay
                rows = label == one
                whole = _linked(group[open_rows & ~rows], set_of[mean[open_rows & ~rows]], n)
                found.whole.append((level, one, whole[set_of]))
                members = np.unique(cohort[rows])
                for g in members if len(members) > 1 else ():
                    for side, gone in (("treated", cohort == g), ("comparison", cohort != g)):
                        left = open_rows & ~(rows & gone)
                        linked = _linked(group[left], set_of[mean[left]], n)[set_of]
                        found.part[side, len(found.whole) - 1, g] = linked
                found.cohorts.append(set(members))
        return found

    def check_effects(
        self, label: Any, treated: np.ndarray, post: np.ndarray, effects: Sequence[Any]
    ) -> bool:
        """Whether an effect of ``treated * post`` rests on one cluster or unit once these
        fixed effects (labels by row) are taken out: without it the data do not identify the
        effect, although both sides may have several. Rows that the survey design fixes
        always stay."""
        switched_on = np.asarray(treated, dtype=float) != 0
        interaction = switched_on & (np.asarray(post, dtype=float) != 0)
        columns = [_codes(c) for c in (post, *effects)]
        if (switched_on & ~interaction)[self._used].any():
            columns.append(_codes(switched_on))  # otherwise it is the effect itself
        fixed = np.zeros(len(interaction), dtype=bool)
        if self._design is not None:
            fixed = ~self._rows_that_vary(self._design)
        for name, codes in self._levels.items():
            rows = pd.DataFrame(
                dict(enumerate([np.where(fixed, _ALWAYS_IN, codes), interaction, *columns]))
            )
            rows = rows[self._used].drop_duplicates()
            for code in _needed(rows):
                of_code = self._used & ~fixed & (codes == code)
                side = "treated" if interaction[of_code].any() else "comparison"
                self.withheld[label] = LoneSide(side, name, net_of_effects=True)
                return True
        return False

    def warn(self, estimator: str, names: Mapping[Any, str]) -> None:
        """:func:`warn_lone_sides` for the estimates withheld here."""
        warn_lone_sides(estimator, self.withheld, names)


class Links:
    """Which effects of a saturated fit are identified, and by which single cluster or unit.

    Every row is the sum of a unit effect and a mean: that of its period, or of its cell of
    cohort and period if it has one. A unit compares all means in which it has a row, so the
    data identify the difference of two means if, and only if, a chain of units leads from
    one to the other. An effect is the difference of the mean of its cell and its period.
    """

    def __init__(self, linked: np.ndarray) -> None:
        self._linked = linked  #: by mean: the number of the set that is linked with it
        self.whole: List[Tuple[str, int, np.ndarray]] = []  #: level, label, sets without it
        self.cohorts: List[Set[Any]] = []  #: the cohorts of each of these labels
        #: side, label, cohort: the sets without its rows on this side of the cohort's effects
        self.part: Dict[Tuple[str, int, Any], np.ndarray] = {}

    def needed(self, side: str, cell: int, period: int, cohort: Any) -> Set[Tuple[str, int]]:
        """Level and label of all without whose rows on this side the effect is lost.

        ``side`` "treated and comparison": the labels with rows on both, of which neither
        side alone is needed, but one of the two is.
        """
        found: Set[Tuple[str, int]] = set()
        if self._linked[cell] != self._linked[period]:
            return found  # not identified in the first place
        for i, (level, label, linked) in enumerate(self.whole):
            if side == "treated and comparison":
                parts = [self.part.get((one, i, cohort)) for one in ("treated", "comparison")]
                if any(p is None or p[cell] != p[period] for p in parts):
                    continue
            elif (side, i, cohort) in self.part:
                linked = self.part[side, i, cohort]
            elif (cohort in self.cohorts[i]) != (side == "treated"):
                continue  # no row on this side
            if linked[cell] != linked[period]:
                found.add((level, label))
        return found

    def identified(self, cell: int, period: int) -> bool:
        return bool(self._linked[cell] == self._linked[period])


def _linked(group: np.ndarray, mean: np.ndarray, n_means: int) -> np.ndarray:
    """By mean: the number of its component in the graph of groups and means."""
    nodes = n_means + int(group.max(initial=-1)) + 1
    edges = sparse.coo_matrix((np.ones(len(group)), (mean, n_means + group)), (nodes, nodes))
    return connected_components(edges, directed=False)[1][:n_means]


def _linking(
    group: np.ndarray, mean: np.ndarray, label: np.ndarray, n_means: int
) -> Tuple[np.ndarray, List[int], np.ndarray]:
    """What to look at when one label at a time is left out.

    Links that two labels give separately hold without any one of them. Returns the sets of
    means linked like this (by mean), the labels that may be needed to link these sets, and
    the rows (a mask) of the groups that do.
    """
    n_groups, top = int(group.max(initial=-1)) + 1, int(label.max(initial=-1)) + 1
    low = np.full((n_means, n_groups), top)
    high = np.full((n_means, n_groups), -1)
    np.minimum.at(low, (mean, group), label)
    np.maximum.at(high, (mean, group), label)
    several, present = low < high, high >= 0
    set_of = np.full(n_means, -1)
    for start in range(n_means):
        if set_of[start] >= 0:
            continue
        set_of[start], waiting = start, [start]
        while waiting:
            here = waiting.pop()
            who = np.flatnonzero(present[here])
            free = np.flatnonzero(set_of < 0)
            free = free[present[np.ix_(free, who)].any(axis=1)]
            if len(free) == 0:
                continue
            at = np.ix_(free, who)
            # a group with several labels at both ends keeps a row at each
            robust = (several[at] & several[here, who]).any(axis=1)
            same = present[at] & ~several[at] & ~several[here, who] & (low[at] == low[here, who])
            first = np.where(same, low[at], top).min(axis=1)
            last = np.where(same, low[at], -1).max(axis=1)
            robust |= first < last
            set_of[free[robust]] = start
            waiting.extend(free[robust].tolist())
    first = np.where(present, set_of[:, None], n_means).min(axis=0)
    last = np.where(present, set_of[:, None], -1).max(axis=0)
    open_rows = (first != last)[group]
    alone = ~several[mean, group]
    return set_of, np.unique(label[open_rows & alone]).tolist(), open_rows


_ALWAYS_IN = -1  # the cluster code of rows that no check leaves out
_DENSE = 20_000_000  # cells of the largest design solved directly (160 MB)


def _identified(rows: pd.DataFrame) -> bool:
    """Whether column 1 (the effect) is no combination of the dummies of columns 2, 3, ...

    The iterative solve proves it when it ends at a least-squares solution (2 or 5) that
    leaves a residual. If it stops early, a direct solve decides; a design too large for
    that counts as identified, so the check then withholds nothing.
    """
    effect = rows[1].to_numpy(dtype=float)
    size = float(np.linalg.norm(effect))
    if size == 0:
        return False
    n = len(rows)
    dummies = [
        sparse.csr_matrix((np.ones(n), (np.arange(n), pd.factorize(rows[c])[0])))
        for c in rows.columns[2:]
    ]
    design = sparse.hstack(dummies).tocsr()
    # conlim=0: do not stop because the design is badly conditioned.
    solved = lsmr(design, effect, atol=1e-12, btol=1e-12, conlim=0, maxiter=min(10 * n, 5000))
    stop, rest = solved[1], solved[3]
    if rest > 1e-6 * size and stop not in (2, 5) and design.shape[0] * design.shape[1] <= _DENSE:
        dense = design.toarray()
        rest = np.linalg.norm(effect - dense @ np.linalg.lstsq(dense, effect, rcond=None)[0])
    return bool(rest > 1e-6 * size)


def _needed(rows: pd.DataFrame) -> List[int]:
    """The clusters (column 0) without which the effect is not identified.

    Fewer rows never identify more. If the effect is identified without a whole set of
    clusters, none of them is needed, so most sets are settled by one or two solves.
    """
    if not _identified(rows):
        return []
    treated = rows[rows[0] != _ALWAYS_IN].groupby(0)[1].max()
    order = treated.sort_values(kind="stable").index.to_numpy()
    needed: List[int] = []
    sets = [order[::2], order[1::2]]  # each with clusters of both sides
    while sets:
        members = sets.pop()
        if len(members) == 0 or _identified(rows[~rows[0].isin(members)]):
            continue
        if len(members) == 1:
            needed.append(int(members[0]))
        else:
            sets += [members[::2], members[1::2]]
    return needed


def warn_lone_sides(
    estimator: str,
    withheld: Mapping[Any, LoneSide],
    names: Mapping[Any, str],
    advice: Optional[str] = None,
) -> None:
    """One warning for the fit; ``names`` says how to call each estimate.

    ``advice`` replaces the pointer to methods built for one treated unit.
    """
    if not withheld:
        return
    by_reason: Dict[LoneSide, List[str]] = {}
    for label, found in withheld.items():
        by_reason.setdefault(found, []).append(names[label])
    parts = []
    for found, labels in by_reason.items():
        shown = ", ".join(labels[:5])
        if len(labels) > 5:
            shown += f" and {len(labels) - 5} more"
        parts.append(f"the {found.side} side of {shown} rests on {found.on}")
    text = (
        f"{estimator}: {'; '.join(parts)}, so the data do not show how that side varies. "
        "Standard errors, t-statistics, p-values and confidence intervals are NaN; the "
        "estimates are unaffected."
    )
    if advice is not None:
        text += advice
    elif any(found.side == "treated" for found in by_reason):
        text += (
            " Methods built for one treated unit: SyntheticControl (placebo tests), "
            "SyntheticDiD (placebo variance) and LWDiD(vcov_type='classical', n_bootstrap=0)."
        )
    warnings.warn(text, UserWarning, stacklevel=stacklevel_outside_package())


def lone_arm(treated: np.ndarray, cluster: Optional[Tuple[str, Any]] = None) -> Optional[LoneSide]:
    """The arm of a cross-section (one row per unit) that is one unit or cluster, if any."""
    units = np.arange(len(treated))
    lone = LoneSides(np.asarray(treated) != 0, sampling_levels(unit=(None, units), cluster=cluster))
    lone.check("it", np.ones(len(units), dtype=bool))
    return lone.withheld.get("it")


def two_by_two(
    treated: np.ndarray,
    post: np.ndarray,
    levels: Mapping[str, Any],
    *,
    weights: Optional[np.ndarray] = None,
    unit_effects: Optional[Any] = None,
    effects: Sequence[Any] = (),
    design: Optional["ResolvedSurveyDesign"] = None,
) -> LoneSides:
    """The check of a single treated-by-post effect, under the label ``"overall"``.

    A treatment column that switches on over time (no treated row at baseline) is read as
    well as a group indicator: with unit effects its treated side is then every unit that is
    ever treated. ``post`` may
    have any two values; the lower one is the baseline. ``effects`` are the fixed effects of a
    fit whose user chooses them (:meth:`LoneSides.check_effects`).
    """
    target = np.asarray(post) != np.min(post)
    effect = (np.asarray(treated, dtype=float) != 0) & target
    used = np.ones(len(effect), dtype=bool) if weights is None else np.asarray(weights) > 0
    side = np.asarray(treated, dtype=float) != 0
    if unit_effects is not None and not (side & used & ~target).any():
        codes = _codes(unit_effects)
        side = _present(codes, effect & used)[codes]
    lone = LoneSides(side, levels, weights=weights, unit_effects=unit_effects, design=design)
    if not lone.check("overall", target, ~target) and effects:
        lone.check_effects("overall", side, target, effects)
    return lone


def sampling_levels(
    *,
    unit: Optional[Tuple[Optional[str], Any]] = None,
    cluster: Optional[Tuple[str, Any]] = None,
    psu: Optional[Any] = None,
    survey: bool = False,
    conley: bool = False,
) -> Dict[str, Any]:
    """The ``levels`` of :class:`LoneSides` for a fit.

    Under a survey design the PSU alone counts, or the unit when there is none.
    ``unit`` and ``cluster`` are (column name, labels). A Conley variance (``conley``) uses
    the cluster only to limit which pairs count, so one label for all rows changes nothing.
    """
    if conley and cluster is not None and pd.Series(cluster[1]).nunique(dropna=False) == 1:
        cluster = None
    if survey and psu is not None:
        return {"sampled cluster (PSU)": psu}
    levels: Dict[str, Any] = {}
    if cluster is not None and not survey and (unit is None or cluster[0] != unit[0]):
        levels[f"{cluster[0]!r} cluster"] = cluster[1]
    if unit is not None:
        levels["unit"] = unit[1]
    return levels
