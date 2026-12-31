"""Estimates whose treated or comparison side rests on one cluster or unit.

The data then do not show how that side varies: the fit absorbs its mean, and the
standard error misses its variance. REGISTRY.md, "Numerical conventions (all
estimators)", Note "one cluster or unit on a side", states the rule and its limits.
"""

import warnings
from dataclasses import dataclass
from itertools import chain
from typing import TYPE_CHECKING, Any, Dict, Iterator, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import lsmr

from diff_diff._imputation_rounding import clear_bootstrap
from diff_diff.utils import stacklevel_outside_package

if TYPE_CHECKING:
    from diff_diff.survey import ResolvedSurveyDesign

#: What a warning says when a treated side is lone.
ONE_TREATED_UNIT = (
    " Methods built for one treated unit: SyntheticControl (placebo tests), "
    "SyntheticDiD (placebo variance) and LWDiD(vcov_type='classical', n_bootstrap=0)."
)

#: What it adds when other cells have more treated clusters (CallawaySantAnna and ChainedDiD).
#: Which averages then have a standard error also depends on rounding and the cohort shares.
AVERAGES_THAT_KEEP_THEIR_SE = (
    " If an average that also uses a cell with two or more treated clusters (units without "
    "clustering) has a standard error, it misses the variance of these single ones: "
    "it is usually too small when few other treated clusters remain, and can err in either "
    "direction when a single one is on the comparison side too."
)


@dataclass(frozen=True)
class LoneSide:
    """One side of a comparison that rests on a single cluster, unit or row."""

    side: str  #: "treated", "comparison", or "treated and comparison" for a cluster with both
    level: str  #: what there is only one of, e.g. "unit" or "'state' cluster"
    #: the kind of part ("period") in which that is so, if not overall, or "baseline"
    part: str = ""
    net_of_effects: bool = False  #: only the fixed effects of the fit make it so
    covariates: str = ""  #: the clause that says how the covariates make it so

    @property
    def on(self) -> str:
        """What the side rests on."""
        where = f" in at least one {self.part}" if self.part else ""
        if self.part == "baseline":
            where = " in the periods before treatment"
        effects = " once the fixed effects are taken out" if self.net_of_effects else ""
        covariates = f" {self.covariates}" if self.covariates else ""
        return f"a single {self.level}{covariates}{where}{effects}"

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
    # The pairs of a mean and a group that have rows, sorted by mean: a table of all pairs
    # would be far larger than the data when units have rows in few of many periods.
    pairs, of_row = np.unique(mean * n_groups + group, return_inverse=True)
    of_mean, of_group = pairs // max(n_groups, 1), pairs % max(n_groups, 1)
    low, high = np.full(len(pairs), top), np.full(len(pairs), -1)
    np.minimum.at(low, of_row, label)
    np.maximum.at(high, of_row, label)
    several = low < high
    mean_starts = np.searchsorted(of_mean, np.arange(n_means + 1))
    by_group = np.argsort(of_group, kind="stable")
    group_starts = np.searchsorted(of_group[by_group], np.arange(n_groups + 1))
    size = np.diff(group_starts)

    set_of = np.full(n_means, -1)
    unassigned = n_means
    rest = np.arange(len(pairs))  # holds all pairs whose mean has no set yet
    # For the mean that is looked at: its groups, and its low and several by group
    seen, low_here = np.full(n_groups, -1), np.empty(n_groups, dtype=np.int64)
    several_here = np.empty(n_groups, dtype=bool)
    for start in range(n_means):
        if set_of[start] >= 0:
            continue
        set_of[start], waiting = start, [start]
        unassigned -= 1
        while waiting and unassigned:
            here = waiting.pop()
            of_here = slice(mean_starts[here], mean_starts[here + 1])
            who = of_group[of_here]
            seen[who], low_here[who], several_here[who] = here, low[of_here], several[of_here]
            # The pairs of these groups with means that have no set, found the shorter way
            n_pairs = size[who]
            if len(rest) <= n_pairs.sum():
                rest = rest[set_of[of_mean[rest]] < 0]
                at = rest[seen[of_group[rest]] == here]
            else:
                skip = np.repeat(group_starts[who] - (np.cumsum(n_pairs) - n_pairs), n_pairs)
                at = by_group[skip + np.arange(len(skip))]
                at = at[set_of[of_mean[at]] < 0]
            if len(at) == 0:
                continue
            free, which = np.unique(of_mean[at], return_inverse=True)
            both = several[at] & several_here[of_group[at]]
            same = ~several[at] & ~several_here[of_group[at]] & (low[at] == low_here[of_group[at]])
            first, last = np.full(len(free), top), np.full(len(free), -1)
            np.minimum.at(first, which[same], low[at][same])
            np.maximum.at(last, which[same], low[at][same])
            # a group with several labels at both ends keeps a row at each
            robust = (np.bincount(which[both], minlength=len(free)) > 0) | (first < last)
            set_of[free[robust]] = start
            unassigned -= int(robust.sum())
            waiting.extend(free[robust].tolist())
    first, last = np.full(n_groups, n_means), np.full(n_groups, -1)
    np.minimum.at(first, of_group, set_of[of_mean])
    np.maximum.at(last, of_group, set_of[of_mean])
    open_rows = (first != last)[group]
    alone = ~several[of_row]
    return set_of, np.unique(label[open_rows & alone]).tolist(), open_rows


def _between(
    group: np.ndarray, mean: np.ndarray, rows: np.ndarray, ends: np.ndarray, n_means: int
) -> np.ndarray:
    """The part of ``rows`` (a mask) that can lie on a path between two of the means ``ends``.

    Without the parts of the graph that hold none of them, and without dead ends.
    """
    is_end = np.zeros(n_means, dtype=bool)
    is_end[ends] = True
    linked = _linked(group[rows], mean[rows], n_means)
    rows = rows & _present(linked, is_end)[linked[mean]]
    at = np.flatnonzero(rows)
    pairs, of_row = np.unique(
        mean[at] * (int(group.max(initial=-1)) + 1) + group[at], return_inverse=True
    )
    first = np.zeros(len(pairs), dtype=np.int64)
    first[of_row] = at
    left = np.ones(len(pairs), dtype=bool)
    of_mean, of_group = mean[first], group[first]
    while True:
        n_groups = np.bincount(of_mean[left], minlength=n_means)
        n_of_group = np.bincount(of_group[left], minlength=int(group.max(initial=-1)) + 1)
        dead = left & (((n_groups[of_mean] < 2) & ~is_end[of_mean]) | (n_of_group[of_group] < 2))
        if not dead.any():
            break
        left &= ~dead
    out = np.zeros(len(rows), dtype=bool)
    out[at] = left[of_row]
    return out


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


class ImputedSides:
    """Finds the estimates of an imputation fit that rest on a single cluster or unit.

    The fit takes the unit and period effects from the untreated rows and imputes the
    treated ones. An average of imputed effects rests on one of the comparison side if,
    without its untreated rows, a unit and a period of the average are no longer linked
    (``utils._linked_through_untreated``). The unit always keeps its own untreated rows
    here: they belong to the treated side. That side rests on a single one if, without all
    its rows, no effect of the average could be imputed.

    Parameters
    ----------
    unit, period, cohort : np.ndarray
        Labels by row. ``cohort`` only helps to find a small part of the units to look at.
    untreated : np.ndarray
        Boolean by row: the first step uses the row.
    imputed : np.ndarray
        Boolean by row: the row is treated and has a finite imputed effect.
    levels, weights
        As in :class:`LoneSides`.
    varies : np.ndarray, optional
        Boolean by row, for a survey fit: ``survey.rows_that_vary``.
    """

    def __init__(
        self,
        *,
        unit: Any,
        period: Any,
        cohort: Any,
        untreated: np.ndarray,
        imputed: np.ndarray,
        levels: Mapping[str, Any],
        weights: Optional[np.ndarray] = None,
        varies: Optional[np.ndarray] = None,
    ) -> None:
        used = np.ones(len(untreated), dtype=bool) if weights is None else np.asarray(weights) > 0
        self._imputed = np.asarray(imputed, dtype=bool) & used
        self._untreated = np.asarray(untreated, dtype=bool)
        #: positions in the untreated rows of those with a positive weight
        self._first_step = np.flatnonzero(used[self._untreated])
        self._first_rows = np.flatnonzero(self._untreated & used)  #: the same, in all rows
        self._unit, self._period = _codes(unit), _codes(period)
        # Never-treated units (missing cohort) are one group here
        self._cohort = pd.factorize(np.asarray(cohort))[0]
        self._levels = {name: _codes(labels) for name, labels in levels.items()}
        self._varies = np.ones(len(used), dtype=bool) if varies is None else np.asarray(varies)
        self._lost: List[Tuple[str, np.ndarray]] = []
        self._search = self._lost_links()
        self._parts: Dict[str, np.ndarray] = {}
        self.withheld: Dict[Tuple[str, Any], LoneSide] = {}
        self.absorbed: Dict[Tuple[str, Any], str] = {}  #: leads that no data identify

    def _at(self, by_row: np.ndarray) -> np.ndarray:
        """The entries of the untreated rows with a positive weight."""
        return by_row[self._untreated][self._first_step]

    def check(self, label: Tuple[str, Any], rows: np.ndarray) -> bool:
        """Whether the average of the imputed effects of ``rows`` (a mask) is withheld."""
        rows = np.asarray(rows, dtype=bool) & self._imputed
        if not rows.any():
            return False
        for name, codes in self._levels.items():
            labels = codes[rows]
            if (labels == labels[0]).all() and self._varies[rows].any():
                self.withheld[label] = LoneSide("treated", name)
                return True
            part = self._needed_by_all(name, rows)
            if part is not None:
                self.withheld[label] = LoneSide("treated", name, part)
                return True
        for name, lost in self._each_lost():
            found = np.count_nonzero(rows[lost])
            if found:
                part = "" if found == np.count_nonzero(rows) else "period"
                self.withheld[label] = LoneSide("comparison", name, part)
                return True
        return False

    def _needed_by_all(self, level: str, rows: np.ndarray) -> Optional[str]:
        """Whether one cluster holds something that every effect of ``rows`` needs: "baseline"
        if it holds none of these rows themselves, else "", and ``None`` without such a cluster.

        Every unit of the average then has rows in it, which few clusters do, if any. (Where
        a unit has none, the cluster can only take its comparison, which is judged by row.)
        """
        codes, at = self._levels[level], np.flatnonzero(rows)
        of_units = _present(self._unit, rows)
        own = self._first_rows[of_units[self._unit[self._first_rows]]]
        own = np.concatenate([at, own])
        own = own[self._varies[own]]
        first = own[self._unit[own] == self._unit[at[0]]]
        own = own[np.isin(codes[own], codes[first])]
        pairs = np.unique(np.stack([codes[own], self._unit[own]]), axis=1)
        labels, n_units = np.unique(pairs[0], return_counts=True)
        for one in labels[n_units == of_units.sum()]:
            gone = (codes == one) & self._varies
            left, keep = at[~gone[at]], ~self._at(gone)
            # Effects that a part of the units still gives need no look at the others
            if not any(
                self._linked(left, keep & part, keep).any() for part in (self._few(level), True)
            ):
                return "baseline" if len(left) == len(at) else ""
        return None

    def _linked(self, at: np.ndarray, keep: np.ndarray, own: np.ndarray) -> np.ndarray:
        """For each row in ``at``: do the rows ``keep`` of the first step link its period to
        one in which its unit has rows (those in ``own``)?"""
        unit, period = self._at(self._unit), self._at(self._period)
        n_periods = int(self._period.max(initial=-1)) + 1
        set_of = _linked(unit[keep], period[keep], n_periods)
        return np.isin(
            self._unit[at] * n_periods + set_of[self._period[at]],
            np.unique(unit[own] * n_periods + set_of[period[own]]),
        )

    def _each_lost(self) -> Iterator[Tuple[str, np.ndarray]]:
        """:meth:`_lost_links`, searched only as far as a check needs and kept for the next."""
        n = len(self._imputed)
        for name, kept in self._lost:
            packed = kept.dtype == np.uint8
            yield name, np.flatnonzero(np.unpackbits(kept, count=n)) if packed else kept
        for name, lost in self._search:
            kept = lost
            if lost.nbytes > n // 8:  # many rows: one bit for each row of the panel is less
                mask = np.zeros(n, dtype=bool)
                mask[lost] = True
                kept = np.packbits(mask)
            self._lost.append((name, kept))
            yield name, lost

    def _lost_links(self) -> Iterator[Tuple[str, np.ndarray]]:
        """For each cluster or unit that some imputed effect needs: its level, and the rows
        (positions) of these effects."""
        unit, period = self._at(self._unit), self._at(self._period)
        varies = self._at(self._varies)
        n_periods = int(self._period.max(initial=-1)) + 1
        everything = _linked(unit, period, n_periods)
        at = np.flatnonzero(self._imputed)
        # The effects compare these periods: theirs, and those in which their units have rows
        compared = np.zeros(n_periods, dtype=bool)
        compared[self._period[at]] = True
        compared[period[_present(self._unit, self._imputed)[unit]]] = True

        for name, codes in self._levels.items():
            label = self._at(codes)
            few = self._few(name)
            if not _same_sets(_linked(unit[few], period[few], n_periods), everything):
                few = np.ones(len(unit), dtype=bool)
            # Rows that the design fixes stay in: they get a label that is never left out
            labels = np.where(varies, label, _ALWAYS_IN)
            some_units, some_labels = _codes(unit[few]), _codes(labels[few])
            names = pd.unique(labels[few])  # in the order of these codes
            set_of, needed, open_rows = _linking(some_units, period[few], some_labels, n_periods)
            means = set_of[period[few]]
            between = _between(some_units, means, open_rows, set_of[compared], n_periods)
            between = _present(some_labels, between)
            for one in needed:  # one at a time: with many, all the sets would fill the memory
                if names[one] == _ALWAYS_IN or not between[one]:
                    continue
                left = open_rows & (some_labels != one)
                if _same_sets(
                    _linked(some_units[left], means[left], n_periods)[set_of], everything
                ):
                    continue
                lost = at[~self._linked(at, labels != names[one], np.ones(len(unit), dtype=bool))]
                if len(lost):
                    yield name, lost

    def _few(self, level: str) -> np.ndarray:
        """A small part of the units, as a mask over the rows of the first step.

        Each cohort and period has units of two labels in it, or two units, if there are
        any. A cluster without which all rows lose something is also needed in every part
        that identifies the same, so the search can start here.
        """
        if level not in self._parts:
            rows = pd.DataFrame(
                {
                    "cohort": self._at(self._cohort),
                    "period": self._at(self._period),
                    "unit": self._at(self._unit),
                    "label": self._at(self._levels[level]),
                }
            )
            units: List[np.ndarray] = []
            for column in ("label", "unit"):
                each = rows.drop_duplicates(["cohort", "period", column])
                each = each[each.groupby(["cohort", "period"]).cumcount() < 2]
                units.append(each["unit"].to_numpy())
            self._parts[level] = np.isin(rows["unit"].to_numpy(), np.concatenate(units))
        return self._parts[level]

    def check_lead(
        self,
        label: Tuple[str, Any],
        lead: np.ndarray,
        others: Optional[np.ndarray] = None,
        *,
        absorbed: bool = False,
    ) -> bool:
        """Whether a coefficient of the untreated rows is withheld.

        ``lead`` is its indicator, given unit and period effects and the categories in
        ``others`` (the other leads of the regression); both are by untreated row. It is
        withheld if the data do not identify it without some single cluster or unit.
        ``absorbed``: also if they do not identify it at all.
        """
        lead = np.asarray(lead, dtype=bool)[self._first_step]
        if not lead.any():
            return False
        unit, period = self._at(self._unit), self._at(self._period)
        columns = [unit, period]
        if others is not None:
            columns.append(_codes(np.asarray(others)[self._first_step]))
        varies = self._at(self._varies)
        of_lead = np.isin(unit, unit[lead])

        # Units with rows in the same places say the same, so one of each kind is enough
        place = lead.astype(np.int64)
        for column in columns[1:]:
            place = place * (int(column.max()) + 1) + column
        place = _codes(place)

        def identified(keep: np.ndarray) -> bool:
            keep = keep & _one_of_each_kind(unit, place, keep)
            return _identified(_distinct([np.zeros(len(lead)), lead, *columns], keep))

        for name, codes in self._levels.items():
            cluster = np.where(varies, self._at(codes), _ALWAYS_IN)
            few = self._few(name)
            if not identified(few):
                few = np.ones(len(lead), dtype=bool)
                if not identified(few):
                    if absorbed:
                        self.absorbed[label] = "absorbed by the unit and period effects"
                    return absorbed
            for one in _needed(_distinct([cluster, lead, *columns], few)):
                rows = cluster == one
                if identified(~rows):
                    continue
                side = "treated and comparison"
                if not identified(~(rows & of_lead)):
                    side = "treated"
                elif not identified(~(rows & ~of_lead)):
                    side = "comparison"
                self.withheld[label] = LoneSide(side, name)
                return True
        return False

    def __contains__(self, label: Tuple[str, Any]) -> bool:
        return label in self.withheld or label in self.absorbed

    def withhold(self, kind: str, rows: Optional[Mapping[Any, Dict[str, Any]]]) -> None:
        """Remove the inference of the withheld result rows of one kind, in place."""
        nan = float("nan")
        for key, row in (rows or {}).items():
            if (kind, key) in self:
                row.update(se=nan, t_stat=nan, p_value=nan, conf_int=(nan, nan))

    def withhold_bootstrap(self, results: Any) -> None:
        """The same in the ``bootstrap_results`` of a fit; the draws are of the overall ATT."""
        clear_bootstrap(results, {*self.withheld, *self.absorbed})

    def finish_fit(self, results: Any, estimator: str) -> None:
        """Withhold in the results of a fit what they hold, and warn about it.

        A bootstrapped fit stores its event times and cohorts; ``aggregate()`` computes and
        judges those of other fits.
        """
        kinds = ["overall"]
        if ("overall", None) in self:
            nan = float("nan")
            results.se = results.t_stat = results.p_value = nan
            results.conf_int = (nan, nan)
            results._headline_se_withheld = True
            results._inference_withheld_reason = self.withheld["overall", None].reason
        for kind, rows in (
            ("event", results.event_study_effects),
            ("group", results.group_effects),
        ):
            if rows:
                kinds.append(kind)
                self.withhold(kind, rows)
        if results.bootstrap_results is not None:
            self.withhold_bootstrap(results.bootstrap_results)
        self.warn(estimator, kinds)

    def warn(self, estimator: str, kinds: Sequence[str], advice: Optional[str] = None) -> None:
        """One warning about the withheld estimates of these kinds."""
        names = {
            (kind, key): {"overall": "the overall ATT", "event": f"event time {key}"}.get(
                kind, f"{kind} {key}"
            )
            for kind, key in (*self.withheld, *self.absorbed)
            if kind in kinds
        }
        lone = {label: side for label, side in self.withheld.items() if label in names}
        absorbed = ", ".join(names[label] for label in self.absorbed if label in names)
        if absorbed:
            absorbed = (
                f"the unit and period effects absorb {absorbed}, so the estimate is zero by "
                "construction and says nothing about the outcome"
            )
        if lone:
            warn_lone_sides(estimator, lone, names, advice, also=absorbed)
        elif absorbed:
            warnings.warn(
                f"{estimator}: {absorbed}. Standard errors, t-statistics, p-values and "
                "confidence intervals are NaN.",
                UserWarning,
                stacklevel=stacklevel_outside_package(),
            )


def imputed_sides(
    fit: Mapping[str, Any], effect: str, default_cols: Mapping[str, str]
) -> Optional[ImputedSides]:
    """:class:`ImputedSides` for the working frame of a fit, or of its aggregation kit.

    ``effect`` is the working column with the imputed effects. ``fit["lone_levels"]`` maps
    the names of :func:`sampling_levels` to columns. ``None`` without them: replicate
    weights, or a result pickled before the check existed. ``fit["keep_mask"]`` marks the
    rows of the survey design that the frame still has. ``default_cols`` names the working
    columns if the fit does not store ``working_cols``.
    """
    if fit.get("lone_levels") is None:
        return None
    df, columns = fit["df"], fit.get("working_cols") or default_cols
    varies = None
    if fit["resolved_survey"] is not None:
        from diff_diff.survey import rows_that_vary

        varies = rows_that_vary(fit["resolved_survey"])
        if fit.get("keep_mask") is not None:
            varies = varies[fit["keep_mask"].to_numpy(dtype=bool)]
    untreated = fit["omega_0_mask"].to_numpy(dtype=bool)
    never = df[columns["never_treated"]].to_numpy(dtype=bool)
    return ImputedSides(
        unit=df[fit["unit"]].to_numpy(),
        period=df[fit["time"]].to_numpy(),
        cohort=df[fit["first_treat"]].where(~never).to_numpy(),
        untreated=untreated,
        imputed=~untreated & np.isfinite(df[columns[effect]].to_numpy(dtype=float)),
        levels={name: df[column].to_numpy() for name, column in fit["lone_levels"].items()},
        weights=fit["survey_weights"],
        varies=varies,
    )


def _same_sets(a: np.ndarray, b: np.ndarray) -> bool:
    """Whether two numberings divide the same things into the same sets."""
    pairs = np.unique(np.stack([a, b]), axis=1).shape[1]
    return bool(pairs == len(np.unique(a)) == len(np.unique(b)))


def _one_of_each_kind(unit: np.ndarray, place: np.ndarray, keep: np.ndarray) -> np.ndarray:
    """The rows (a mask) of one unit for every set of places in which units have rows to keep.

    The sets are compared by two sums of random numbers, which are exact in floating point.
    """
    numbers = np.random.default_rng(0).integers(1, 2**40, size=(2, int(place.max()) + 1))
    n_units = int(unit.max()) + 1
    sums = [np.bincount(unit[keep], n[place[keep]], n_units) for n in numbers.astype(float)]
    first = ~pd.DataFrame(dict(enumerate(sums))).duplicated().to_numpy()
    return first[unit]


def _distinct(columns: Sequence[np.ndarray], keep: np.ndarray) -> pd.DataFrame:
    """The distinct rows of these columns among the ones to keep."""
    return pd.DataFrame({i: column[keep] for i, column in enumerate(columns)}).drop_duplicates()


def warn_lone_sides(
    estimator: str,
    withheld: Mapping[Any, LoneSide],
    names: Mapping[Any, str],
    advice: Optional[str] = None,
    also: str = "",
) -> None:
    """One warning for the fit; ``names`` says how to call each estimate.

    ``advice`` replaces the pointer to methods built for one treated unit. ``also`` is
    another reason why estimates have no inference, as a clause.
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
        f"{estimator}: {'; '.join(parts)}, so the data do not show how that side "
        f"varies{'; ' + also if also else ''}. "
        "Standard errors, t-statistics, p-values and confidence intervals are NaN; the "
        "estimates are unaffected."
    )
    if advice is not None:
        text += advice
    elif any(found.side == "treated" for found in by_reason):
        text += ONE_TREATED_UNIT
    if any(found.covariates for found in by_reason):
        text += (
            " For a category with one comparison unit or cluster, merge it with another category "
            "or leave out the covariate."
        )
    warnings.warn(text, UserWarning, stacklevel=stacklevel_outside_package())


def lone_average(cells: Mapping[Any, Tuple[str, Any]]) -> LoneSide:
    """The treated side of an average over ATT(g,t) cells with one treated unit or cluster.

    ``cells`` gives the level ("unit") and the label of that unit or cluster by (g, t).
    """
    level = " or ".join(sorted({name for name, _ in cells.values()}, reverse=True))
    by_cohort: Dict[Any, Set[Any]] = {}
    for (g, _), (_, label) in cells.items():
        by_cohort.setdefault(g, set()).add(label)
    if any(len(labels) > 1 for labels in by_cohort.values()):
        level += " in each cell"
    elif len(by_cohort) > 1:
        level += " in each cohort"
    return LoneSide("treated", level)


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
