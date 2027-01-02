"""Estimates whose treated or comparison side rests on one cluster or unit.

The data then do not show how that side varies: the fit absorbs its mean, and the
standard error misses its variance. REGISTRY.md, "Numerical conventions (all
estimators)", Note "one cluster or unit on a side", states the rule and its limits.
"""

import warnings
from dataclasses import dataclass, field
from itertools import chain
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Dict,
    Iterator,
    List,
    Mapping,
    Optional,
    Sequence,
    Set,
    Tuple,
)

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import lsmr

from diff_diff._imputation_rounding import clear_bootstrap
from diff_diff.linalg import _LSTSQ_CUTOFF
from diff_diff.survey import FIXED, LEFT_OUT, SAMPLED, variance_status
from diff_diff.utils import stacklevel_outside_package

if TYPE_CHECKING:
    from diff_diff.survey import ResolvedSurveyDesign

#: What a warning says when a treated side is lone.
ONE_TREATED_UNIT = (
    " Methods built for one treated unit: SyntheticControl (placebo tests), "
    "SyntheticDiD (placebo variance) and LWDiD(vcov_type='classical', n_bootstrap=0)."
)

#: What a side with fewer than two sampling units rests on when the design has other PSUs.
LEVEL_IN_VARIANCE = (
    "unit or PSU, or on none, that the variance uses (census or certainty PSUs and "
    "those left out by lonely_psu='remove' do not count)"
)

#: The level of a side whose PSUs could not be counted (:func:`_moves` found no solution).
NOT_COUNTED = "number of PSUs that is not known"
WHY_NOT_COUNTED = (
    "the solve that tells whose outcomes are in the estimate did not converge, and the panel "
    "is too large for a direct one"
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
    #: False: the variance uses none there, the estimate also needs PSUs that the variance
    #: leaves out, or the PSUs could not be counted
    one: bool = field(default=True, compare=False)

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
        if self.level == NOT_COUNTED:
            return f"the PSUs on its {self.side} side could not be counted: {WHY_NOT_COUNTED}"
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
        columns.append(variance_status(design).astype(np.int64))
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


def _lone_level(name: str, labels: np.ndarray, status: Optional[np.ndarray]) -> Optional[str]:
    """What a side rests on if fewer than two of its labels show how it varies, else ``None``.

    ``status`` (``survey.variance_status``, by row) for a survey fit: only PSUs that the
    variance uses count, except that a side in PSUs without sampling variance is exempt.
    """
    if len(labels) == 0:
        return None
    if status is not None:
        if (status == FIXED).all():
            return None
        others = labels[status != SAMPLED]
        labels = labels[status == SAMPLED]
        if len(labels) == 0 or (len(others) and (labels == labels[0]).all()):
            return name if len(labels) and (others == labels[0]).all() else LEVEL_IN_VARIANCE
    return name if (labels == labels[0]).all() else None


def _any_sampled(status: np.ndarray) -> bool:
    return bool((status == SAMPLED).any())


def _places(columns: Sequence[np.ndarray]) -> np.ndarray:
    """One code by row for what the rows have in all these columns of codes."""
    place = columns[0]
    for column in columns[1:]:
        place = _codes(place * (int(column.max(initial=0)) + 1) + column)
    return place


def _alike(unit: np.ndarray, place: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """By row: a number that units share if they have the same places with proportional weights.

    The sets are compared by two sums of random numbers, which are exact in floating point.
    """
    total = pd.Series(weights).groupby([unit, place]).transform("sum")
    share = (total / total.groupby(unit).transform("max")).to_numpy()
    place = _places([place, _codes(np.round(share, 12))])
    numbers = np.random.default_rng(0).integers(1, 2**40, size=(2, int(place.max(initial=0)) + 1))
    first = ~pd.DataFrame({"unit": unit, "place": place}).duplicated().to_numpy()
    sums = [np.bincount(unit[first], n[place[first]]) for n in numbers.astype(float)]
    return pd.DataFrame(dict(enumerate(sums))).groupby([0, 1]).ngroup().to_numpy()[unit]


def _standardized(x: np.ndarray, used: Any = slice(None)) -> np.ndarray:
    """The columns with mean 0 and size 1 in the rows ``used`` (their mean is one of the fixed
    effects). Other rows do not enter: a code like 1e12 there would hide a small column."""
    x = x - x[used].mean(axis=0)
    size = np.abs(x[used]).max(axis=0, initial=0.0)
    return np.asarray(x / np.where(size > 0, size, 1.0))


def _moves(
    effects: Sequence[np.ndarray],
    indicator: np.ndarray,
    weights: Optional[np.ndarray] = None,
    covariates: Optional[np.ndarray] = None,
) -> Optional[np.ndarray]:
    """By row: whether the outcome of the row moves the coefficient of ``indicator``.

    The regression has a dummy for every code of each of the ``effects``, and ``covariates``.
    The weight of an outcome in the coefficient is proportional to the row's residual in the
    regression of the indicator on these dummies. It is zero for a row that its own effect
    absorbs, for example. ``None`` if the solve did not converge and a direct one is too large:
    the residuals then say nothing, so callers that need the count withhold the inference.
    """
    columns = [_codes(c) for c in (*effects, indicator)]
    w = np.ones(len(indicator)) if weights is None else np.asarray(weights, dtype=float)
    # Rows that agree in everything, and then units (the first effect) with the same rows and
    # proportional weights, have the same residual, so one of each stands for all.
    x = np.zeros((len(w), 0)) if covariates is None else _standardized(covariates)
    place = _places([*columns[1:], *(_codes(c) for c in x.T)])
    kind = _alike(columns[0], place, w)
    rows = pd.DataFrame({"kind": kind, "place": place, "w": w})
    group = rows.groupby(["kind", "place"], sort=False)
    of_row, root = group.ngroup().to_numpy(), np.sqrt(group["w"].sum().to_numpy())
    one = np.zeros(len(root), dtype=np.int64)
    one[of_row[::-1]] = np.arange(len(of_row))[::-1]
    n = len(one)
    dummies = [
        sparse.csr_matrix((root, (np.arange(n), pd.factorize(column[one])[0])))
        for column in (kind, *columns[1:-1])
    ]
    design = sparse.hstack([*dummies, x[one] * root[:, None]]).tocsr()
    target = root * np.asarray(indicator, dtype=float)[one]
    # The second pass takes out what rounding left of the design in the first residual. With
    # weights of very different size that looked like a weight of outcomes that have none.
    # Many periods that only their neighbours link need several iterations for each column.
    residual = target
    for _ in range(2):
        solved = lsmr(
            design,
            residual,
            atol=1e-13,
            btol=1e-13,
            conlim=0,
            maxiter=max(5000, 20 * design.shape[1]),
        )
        residual = residual - design @ solved[0]
    if solved[1] == 7:  # stopped early
        n_kinds = dummies[0].shape[1]
        if n * (design.shape[1] - n_kinds) > _DENSE:
            return None
        residual = _rest_within(pd.factorize(kind[one])[0], root, design[:, n_kinds:], target)
    residual = np.abs(residual)
    if residual.max(initial=0.0) <= 1e-9 * target.max(initial=0.0):
        return np.zeros(len(w), dtype=bool)
    parts = w * (residual / np.where(root > 0, root, 1.0))[of_row]  # in the units of the outcomes
    return np.asarray(parts > 1e-7 * parts.max())


def _rest_within(
    group: np.ndarray, root: np.ndarray, columns: sparse.csr_matrix, target: np.ndarray
) -> np.ndarray:
    """The residual of ``target`` on dummies of ``group`` and ``columns``, by a direct solve.

    Rows are multiplied by ``root``, the square root of their weight.
    """
    z = np.column_stack([columns.toarray(), target]) / root[:, None]
    mass = np.bincount(group, root**2)
    z -= np.column_stack([np.bincount(group, root**2 * c) / mass for c in z.T])[group]
    z *= root[:, None]
    size = np.linalg.norm(z, axis=0)
    z, rest = z[:, :-1] / np.where(size > 0, size, 1.0)[:-1], z[:, -1]
    for _ in range(2):
        rest = rest - z @ np.linalg.lstsq(z, rest, rcond=1e-12)[0]
    return np.asarray(rest)


def moving_outcomes(
    X: np.ndarray,
    columns: Sequence[int],
    coefficients: np.ndarray,
    weights: Optional[np.ndarray] = None,
) -> np.ndarray:
    """By row and effect: whether the outcome of the row moves the coefficient of the column.

    ``X`` is the design that the fit solved and ``coefficients`` its solution, NaN for the
    columns left out. As in :func:`_moves`, but with everything the regression holds, so
    covariates count too: a dummy of one cluster can take its outcomes out of the effect.
    """
    kept = np.flatnonzero(~np.isnan(coefficients))
    rows = X[:, kept] if weights is None else X[:, kept] * np.sqrt(weights)[:, None]
    size = np.linalg.norm(rows, axis=0)
    q, r = np.linalg.qr(rows / np.where(size > 0, size, 1.0))
    parts = np.abs(q @ np.linalg.solve(r.T, np.eye(len(kept))[:, np.searchsorted(kept, columns)]))
    if weights is not None:  # in the units of the outcomes
        parts *= np.sqrt(weights)[:, None]
    return np.asarray(parts > 1e-7 * parts.max(axis=0))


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
        Only the PSUs that its variance uses count. A side in PSUs without sampling
        variance (a fully enumerated stratum, for example) withholds nothing.
    rows : np.ndarray, optional
        Positions of the rows to look at (:func:`enough_rows`). The arguments above still
        cover the whole sample; the masks given to the checks cover only these rows.
    status : np.ndarray, optional
        ``survey.variance_status`` of the design by row, if it is known already.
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
        status: Optional[np.ndarray] = None,
    ) -> None:
        looked_at = slice(None) if rows is None else rows
        self._treated = np.asarray(treated, dtype=bool)[looked_at]
        n = len(self._treated)
        self._used = (
            np.ones(n, dtype=bool)
            if weights is None
            else np.asarray(weights, dtype=float)[looked_at] > 0
        )
        self._weights = None if weights is None else np.asarray(weights, dtype=float)[looked_at]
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
        self._status = status  # by row, once a side needs it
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
                one = self.status is None or _any_sampled(self.status[group])
                self.withheld[label] = LoneSide(side, level, where, one=one)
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

    @property
    def status(self) -> Optional[np.ndarray]:
        """``survey.variance_status`` by row; ``None`` without a survey design."""
        if self._status is None and self._design is not None:
            self._status = variance_status(self._design)[self._looked_at]
        return self._status

    @property
    def used(self) -> np.ndarray:
        """By row: whether its weight is positive."""
        return self._used

    @property
    def counts_all(self) -> bool:
        """Whether the variance uses every PSU of the sample (always so without a design)."""
        return self.status is None or bool((self.status[self._used] == SAMPLED).all())

    def _single(self, rows: np.ndarray) -> Optional[str]:
        """What these rows (mask or positions) rest on (:func:`_lone_level`), if on one."""
        status = None if self.status is None else self.status[rows]
        found = (_lone_level(name, codes[rows], status) for name, codes in self._levels.items())
        return next((level for level in found if level is not None), None)

    def saturated(
        self,
        cohort: np.ndarray,
        period: np.ndarray,
        cells: np.ndarray,
        moves: Optional[Mapping[Tuple[Any, Any], np.ndarray]] = None,
    ) -> "Cells":
        """The checks by count for a fit with an effect for every cell of cohort and period.

        ``cells`` is boolean by row: the row belongs to such a cell. ``moves`` holds the rows
        of :func:`moving_outcomes` by cell, for a fit with covariates.
        """
        assert self._effects is not None and self.status is not None
        used = self._used
        weights = np.ones(len(used)) if self._weights is None else self._weights
        return Cells(
            unit=self._effects[0][used],
            cohort=cohort[used],
            period=period[used],
            cell=cells[used],
            label=next(iter(self._levels.values()))[used],
            status=self.status[used],
            weights=weights[used],
            moves=None if moves is None else {cell: by[used] for cell, by in moves.items()},
        )

    def links(self, means: np.ndarray, own: np.ndarray, n_means: int) -> "Links":
        """What the rows of a saturated fit compare with each other, and what they no longer
        compare without one cluster or unit.

        ``means`` holds a code by row: which period or cell effect the row has next to its
        ``unit_effects``. ``own`` is the cohort by row: for an effect on a cohort its own rows
        are the treated side and all others the comparison side, and each is left out on its
        own. Rows without sampling variance in the survey design always stay, and those that
        the variance leaves out go with every label. An effect that the data do not identify
        without these is lost on the side whose rows lose it, so there each side is left out
        while the left-out rows of the other one stay (``one_side``).
        """
        assert self._effects is not None
        at = np.flatnonzero(self._used)
        mean, cohort, n = means[at], own[at], n_means
        group = _codes(self._effects[0][at])
        found = Links(_linked(group, mean, n))
        for level, codes in self._levels.items():
            label = codes[at]
            out = np.zeros(len(at), dtype=bool)
            if self.status is not None:
                label = np.where(self.status[at] != FIXED, label, codes.max(initial=-1) + 1)
                out = self.status[at] == LEFT_OUT
            by_side = False
            if out.any():
                found.rest = _linked(group[~out], mean[~out], n)
                by_side = not _same_sets(found.rest, found.all)
            set_of, labels, open_rows = _linking(group[~out], mean[~out], label[~out], n)
            if out.any():
                level, labels = LEVEL_IN_VARIANCE, [*labels, _ALWAYS_IN]
                if by_side:  # where left-out rows stay, groups with such rows can link more
                    mixed = ~out & _present(group, out)[group]
                    labels = sorted({*labels, *np.unique(label[mixed]).tolist()})
                in_rest, open_rows = open_rows, np.ones(len(at), dtype=bool)
                open_rows[~out] = in_rest
            for one in labels:
                if one > codes.max(initial=-1):
                    continue  # the rows that always stay
                rows = (label == one) | out
                whole = _linked(group[open_rows & ~rows], set_of[mean[open_rows & ~rows]], n)
                found.whole.append((level, one, whole[set_of]))
                members = np.unique(cohort[rows])
                for g in members if len(members) > 1 else ():
                    for side, gone in (("treated", cohort == g), ("comparison", cohort != g)):
                        key = side, len(found.whole) - 1, g
                        kept = ~(rows & gone)
                        left = open_rows & kept & ~out
                        found.part[key] = _linked(group[left], set_of[mean[left]], n)[set_of]
                        if by_side:
                            linked = _linked(group[kept], set_of[mean[kept]], n)[set_of]
                            found.one_side[key] = linked
                found.cohorts.append(set(members))
        return found

    def check_effects(
        self, label: Any, treated: np.ndarray, post: np.ndarray, effects: Sequence[Any]
    ) -> bool:
        """Whether an effect of ``treated * post`` rests on one cluster or unit once these
        fixed effects (labels by row) are taken out: without it the data do not identify the
        effect, although both sides may have several. Rows without sampling variance in the
        survey design always stay, and those that the variance leaves out never do."""
        switched_on = np.asarray(treated, dtype=float) != 0
        interaction = switched_on & (np.asarray(post, dtype=float) != 0)
        columns = [_codes(c) for c in (post, *effects)]
        if (switched_on & ~interaction)[self._used].any():
            columns.append(_codes(switched_on))  # otherwise it is the effect itself
        fixed = np.zeros(len(interaction), dtype=bool)
        used = self._used
        if self.status is not None:
            fixed, used = self.status == FIXED, used & (self.status != LEFT_OUT)
        for name, codes in self._levels.items():
            rows = pd.DataFrame(
                dict(enumerate([np.where(fixed, _ALWAYS_IN, codes), interaction, *columns]))
            )
            if (used != self._used).any():
                name = LEVEL_IN_VARIANCE
                if not _identified(rows[used].drop_duplicates()):
                    side = "comparison" if interaction[used].any() else "treated"
                    self.withheld[label] = LoneSide(side, name, net_of_effects=True, one=False)
                    return True
            for code in _needed(rows[used].drop_duplicates()):
                of_code = used & ~fixed & (codes == code)
                side = "treated" if interaction[of_code].any() else "comparison"
                self.withheld[label] = LoneSide(side, name, net_of_effects=True)
                return True
        return False

    def warn(self, estimator: str, names: Mapping[Any, str]) -> None:
        """:func:`warn_lone_sides` for the estimates withheld here."""
        warn_lone_sides(estimator, self.withheld, names)


class Cells:
    """Counts the PSUs on each side of effects of cells of cohort and period.

    For survey designs with PSUs that the variance does not use: the other PSUs of a side may
    then be too few although all together identify the estimate. A PSU counts on a side if its
    outcomes there, in the period of the cell, move the estimate (:func:`_moves`).

    ``cell`` marks the rows with an effect of their own cell; the other ones are untreated.
    ``unit`` holds the unit effects. ``imputed``: the fit takes the unit and period effects from
    the untreated rows alone, so other cells tell nothing about the effect of one.
    """

    def __init__(
        self,
        *,
        unit: np.ndarray,
        cohort: np.ndarray,
        period: np.ndarray,
        cell: np.ndarray,
        label: np.ndarray,
        status: np.ndarray,
        weights: np.ndarray,
        imputed: bool = False,
        moves: Optional[Mapping[Tuple[Any, Any], np.ndarray]] = None,
    ) -> None:
        columns = [_codes(c) for c in (unit, cohort, period, label, status)]
        cell = np.asarray(cell, dtype=bool)
        # Units with the same rows, PSU and proportional weights are one unit with their sum
        place = _places([cell.astype(np.int64), *columns[1:]])
        rows = pd.DataFrame(
            {
                "unit": _alike(columns[0], place, np.asarray(weights, dtype=float)),
                "place": place,
                "cohort": np.asarray(cohort),
                "period": np.asarray(period),
                "cell": cell,
                "label": columns[3],
                "status": np.asarray(status),
                "weight": np.asarray(weights, dtype=float),
            }
        ).groupby(["unit", "place"], sort=False)
        self._weight = rows["weight"].sum().to_numpy()
        table = rows.first()
        self._unit = table.index.get_level_values("unit").to_numpy()
        self._cohort, self._period = table["cohort"].to_numpy(), table["period"].to_numpy()
        self._cell, self._label = table["cell"].to_numpy(), table["label"].to_numpy()
        self._status = table["status"].to_numpy()
        self._of_cell = _codes(
            pd.MultiIndex.from_arrays([self._cohort, self._period]).factorize()[0]
        )
        self._imputed = imputed
        self._found: Dict[Tuple[Any, Any], Tuple[np.ndarray, np.ndarray]] = {}
        #: By cell: the sides of which ``_found`` may hold only a part of the rows that count
        self._not_counted: Dict[Tuple[Any, Any], Tuple[bool, bool]] = {}
        if moves is not None:  # known for every row, so none stands for others
            self._label, self._status = columns[3], np.asarray(status)
            for (g, t), by_row in moves.items():
                at = by_row & (np.asarray(period) == t)
                own = np.asarray(cohort) == g
                others = at & ~own & ~cell
                self._found[g, t] = (np.flatnonzero(at & own & cell), np.flatnonzero(others))

    def _sides(self, g: Any, t: Any) -> Tuple[np.ndarray, np.ndarray]:
        """Rows (positions) of the treated and of the comparison side of a cell that count."""
        if (g, t) in self._found:
            return self._found[g, t]
        at = self._period == t
        treated = at & (self._cohort == g) & self._cell
        others = at & (self._cohort != g) & ~self._cell

        def also_at(side: np.ndarray, periods: np.ndarray) -> np.ndarray:
            """The rows of units that have untreated rows in these periods too."""
            units = self._unit[~self._cell & np.isin(self._period, periods)]
            return side & np.isin(self._unit, units)

        def before(side: np.ndarray) -> np.ndarray:
            return self._period[~self._cell & ~at & np.isin(self._unit, self._unit[side])]

        # Two units that are both seen in the period and in an earlier one compare directly
        direct = also_at(treated, before(others)), also_at(others, before(treated))
        if any(
            (all_rows & ~plain).any() and not self._enough(np.flatnonzero(plain))
            for all_rows, plain in zip((treated, others), direct)
        ):  # The other units may be linked with them by a longer chain, or tell nothing
            keep = ~self._cell | treated if self._imputed else np.ones(len(at), dtype=bool)
            own_effect = np.where(self._cell & ~treated, self._of_cell + 1, 0)
            found = _moves(
                [self._unit[keep], self._period[keep], own_effect[keep]],
                treated[keep],
                self._weight[keep],
            )
            if found is None:
                self._not_counted[g, t] = self._varies(treated), self._varies(others)
            else:
                moves = np.zeros(len(at), dtype=bool)
                moves[keep] = found
                direct = treated & moves, others & moves
        self._found[g, t] = (np.flatnonzero(direct[0]), np.flatnonzero(direct[1]))
        return self._found[g, t]

    def _level(self, members: Sequence[Tuple[Any, Any]], side: int) -> Optional[str]:
        """What the treated (0) or comparison (1) side of these cells rests on, if on too few."""
        rows = np.concatenate([self._sides(g, t)[side] for g, t in members])
        if self._enough(rows):
            return None
        if any(self._not_counted.get(cell, (False, False))[side] for cell in members):
            return NOT_COUNTED
        level = _lone_level("", self._label[rows], self._status[rows])
        return None if level is None else LEVEL_IN_VARIANCE

    def _varies(self, rows: np.ndarray) -> bool:
        return bool((self._status[rows] != FIXED).any())

    def _one(self, members: Sequence[Tuple[Any, Any]], side: int) -> bool:
        """Whether a side that rests on too few PSUs has one (``False``: none, or not known)."""
        rows = np.concatenate([self._sides(g, t)[side] for g, t in members])
        unknown = any(self._not_counted.get(cell, (False, False))[side] for cell in members)
        return not unknown and _any_sampled(self._status[rows])

    def _enough(self, rows: np.ndarray) -> bool:
        return len(np.unique(self._label[rows][self._status[rows] == SAMPLED])) > 1

    def lone_comparison(self, g: Any, t: Any) -> Optional[str]:
        """What the comparison side of a cell rests on, if on too few PSUs."""
        return self._level([(g, t)], 1)

    def side_of(self, members: Sequence[Tuple[Any, Any]]) -> Optional[LoneSide]:
        """The lone side of an average over these cells (cohort, period), if any.

        The treated side is pooled over the cells; the comparison side is judged for each.
        """
        level = self._level(members, 0)
        if level is not None:
            return LoneSide("treated", level, one=self._one(members, 0))
        found = [self.lone_comparison(g, t) for g, t in members]
        for level in (LEVEL_IN_VARIANCE, NOT_COUNTED):
            if level in found:
                one = all(self._one([cell], 1) for cell, of in zip(members, found) if of)
                part = "" if set(found) == {level} else "period"
                return LoneSide("comparison", level, part, one=one)
        return None


class Links:
    """Which effects of a saturated fit are identified, and by which single cluster or unit.

    Every row is the sum of a unit effect and a mean: that of its period, or of its cell of
    cohort and period if it has one. A unit compares all means in which it has a row, so the
    data identify the difference of two means if, and only if, a chain of units leads from
    one to the other. An effect is the difference of the mean of its cell and its period.
    """

    def __init__(self, linked: np.ndarray) -> None:
        self.all = linked  #: by mean: the number of the set that is linked with it
        #: the same without the rows that the variance leaves out, if there are any
        self.rest = linked
        self.whole: List[Tuple[str, int, np.ndarray]] = []  #: level, label, sets without it
        self.cohorts: List[Set[Any]] = []  #: the cohorts of each of these labels
        #: side, label, cohort: the sets without its rows on this side of the cohort's effects
        self.part: Dict[Tuple[str, int, Any], np.ndarray] = {}
        #: the same with the left-out rows of the other side, for effects that need left-out rows
        self.one_side: Dict[Tuple[str, int, Any], np.ndarray] = {}

    def needed(self, side: str, cell: int, period: int, cohort: Any) -> Set[Tuple[str, int]]:
        """Level and label of all without whose rows on this side the effect is lost.

        ``side`` "treated and comparison": the labels with rows on both, of which neither
        side alone is needed, but one of the two is.
        """
        found: Set[Tuple[str, int]] = set()
        if not self.identified(cell, period):
            return found
        part = self.part if self.rest[cell] == self.rest[period] else self.one_side
        for i, (level, label, linked) in enumerate(self.whole):
            if side == "treated and comparison":
                parts = [part.get((one, i, cohort)) for one in ("treated", "comparison")]
                if any(p is None or p[cell] != p[period] for p in parts):
                    continue
            elif (side, i, cohort) in part:
                linked = part[side, i, cohort]
            elif (cohort in self.cohorts[i]) != (side == "treated"):
                continue  # no row on this side
            if linked[cell] != linked[period]:
                found.add((level, label))
        return found

    def identified(self, cell: int, period: int) -> bool:
        return bool(self.all[cell] == self.all[period])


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
    status : np.ndarray, optional
        By row, for a survey fit: ``survey.variance_status``.
    covariates : np.ndarray, optional
        The covariates of the first step (a matrix), to tell which untreated outcomes count.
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
        status: Optional[np.ndarray] = None,
        covariates: Optional[np.ndarray] = None,
    ) -> None:
        self._x = covariates
        self._within: Optional[Tuple[np.ndarray, ...]] = None
        used = np.ones(len(untreated), dtype=bool) if weights is None else np.asarray(weights) > 0
        self._weights = np.ones(len(used)) if weights is None else np.asarray(weights, dtype=float)
        self._imputed = np.asarray(imputed, dtype=bool) & used
        self._untreated = np.asarray(untreated, dtype=bool)
        #: positions in the untreated rows of those with a positive weight
        self._first_step = np.flatnonzero(used[self._untreated])
        self._first_rows = np.flatnonzero(self._untreated & used)  #: the same, in all rows
        self._unit, self._period = _codes(unit), _codes(period)
        # Never-treated units (missing cohort) are one group here
        self._cohort = pd.factorize(np.asarray(cohort))[0]
        self._levels = {name: _codes(labels) for name, labels in levels.items()}
        self._status = status
        self._varies = np.ones(len(used), dtype=bool) if status is None else status == SAMPLED
        self._left_out = np.zeros(len(used), dtype=bool) if status is None else status == LEFT_OUT
        self._lost: List[Tuple[str, np.ndarray]] = []
        #: effects (by row) whose comparison side has no PSU in the variance, or not known
        self._not_one = np.zeros(len(used), dtype=bool)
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
            level = _lone_level(
                name, codes[rows], None if self._status is None else self._status[rows]
            )
            if level is not None:
                one = self._status is None or _any_sampled(self._status[rows])
                self.withheld[label] = LoneSide("treated", level, one=one)
                return True
            part = self._needed_by_all(name, rows)
            if part is not None:
                self.withheld[label] = LoneSide("treated", name, part)
                return True
        for name, lost in self._each_lost():
            found = np.count_nonzero(rows[lost])
            if found:
                part = "" if found == np.count_nonzero(rows) else "period"
                one = not (rows & self._not_one).any()
                self.withheld[label] = LoneSide("comparison", name, part, one=one)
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
        varies, stays = self._at(self._varies), ~self._at(self._left_out)
        n_periods = int(self._period.max(initial=-1)) + 1
        at = np.flatnonzero(self._imputed)
        if not stays.all():
            gone = at[~self._linked(at, stays, np.ones(len(unit), dtype=bool))]
            self._not_one[gone] = True
        if not varies.all():  # the PSUs that the variance uses may be too few by count
            found = self._few_comparisons(at)
            for level in (LEVEL_IN_VARIANCE, NOT_COUNTED):
                lost = at[found == level]
                if len(lost):
                    yield level, lost
        if not stays.all() and len(gone):
            yield LEVEL_IN_VARIANCE, gone
        everything = _linked(unit[stays], period[stays], n_periods)
        # The effects compare these periods: theirs, and those in which their units have rows
        compared = np.zeros(n_periods, dtype=bool)
        compared[self._period[at]] = True
        compared[period[_present(self._unit, self._imputed)[unit]]] = True

        for name, codes in self._levels.items():
            label = self._at(codes)
            few = self._few(name) & stays
            if not _same_sets(_linked(unit[few], period[few], n_periods), everything):
                few = stays
            # Rows that the design fixes stay in: they get a label that is never left out.
            # Those that the variance leaves out go with every label.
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
                keep = stays & (labels != names[one])
                lost = at[~self._linked(at, keep, np.ones(len(unit), dtype=bool))]
                if len(lost):
                    yield name if stays.all() else LEVEL_IN_VARIANCE, lost

    def _few_comparisons(self, at: np.ndarray) -> np.ndarray:
        """For each imputed effect in ``at``: what its comparison side rests on by count, if
        on too few PSUs."""
        assert self._status is not None
        cohort = self._cohort + 1  # never-treated units are a cohort here
        cells = cohort[at] * (int(self._period.max()) + 1) + self._period[at]
        kinds, of_row = np.unique(cells, return_inverse=True)
        pairs = [divmod(int(kind), int(self._period.max()) + 1) for kind in kinds]
        rows = np.concatenate([self._first_rows, np.flatnonzero(self._imputed)])
        moves = None
        if self._x is not None:
            moves = {pair: self._imputing(cells, k)[rows] for pair, k in zip(pairs, kinds)}
        counts = Cells(
            unit=self._unit[rows],
            cohort=cohort[rows],
            period=self._period[rows],
            cell=self._imputed[rows],
            label=next(iter(self._levels.values()))[rows],
            status=self._status[rows],
            weights=self._weights[rows],
            imputed=True,
            moves=moves,
        )
        found = [counts.lone_comparison(*pair) for pair in pairs]
        not_one = [bool(of) and not counts._one([pair], 1) for of, pair in zip(found, pairs)]
        self._not_one[at] |= np.array(not_one, dtype=bool)[of_row]
        return np.array(found, dtype=object)[of_row]

    def _imputing(self, cell_of_imputed: np.ndarray, cell: int) -> np.ndarray:
        """By row: whether its outcome is part of what the fit with covariates imputes for a
        cell on average. The weights are the smallest that give the means of its columns."""
        assert self._x is not None
        first, unit = self._first_rows, self._unit
        root = np.sqrt(self._weights[first])
        if self._within is None:  # periods and covariates net of the unit effects
            periods = self._period[:, None] == np.arange(self._period.max() + 1)
            z = np.column_stack([periods, _standardized(self._x, first)])
            raw = np.linalg.norm(z[first] * root[:, None], axis=0)
            mass = np.bincount(unit[first], root**2, minlength=unit.max() + 1)
            mass[mass == 0] = 1.0
            z -= np.column_stack(
                [
                    np.bincount(unit[first], root**2 * c, minlength=len(mass)) / mass
                    for c in z[first].T
                ]
            )[unit]
            rows = z[first] * root[:, None]
            size = np.linalg.norm(rows, axis=0)
            absorbed = size <= 1e-10 * raw
            size[absorbed], rows[:, absorbed], z[:, absorbed] = 1.0, 0.0, 0.0
            q, r = np.linalg.qr(rows / size)
            # The cutoff of the fit, so that a covariate it leaves out is left out here too
            self._within = z / size, mass, q, np.linalg.pinv(r, rcond=_LSTSQ_CUTOFF)
        z, mass, q, inverse = self._within
        at = np.flatnonzero(self._imputed)[cell_of_imputed == cell]
        share = self._weights[at] / self._weights[at].sum()
        own = np.bincount(unit[at], share, minlength=len(mass)) / mass
        parts = root * np.abs(root * own[unit[first]] + q @ (share @ z[at] @ inverse))
        moves = np.zeros(len(unit), dtype=bool)
        moves[first] = parts > 1e-7 * parts.max(initial=0.0)
        moves[at] = True
        return moves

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
        varies, stays = self._at(self._varies), ~self._at(self._left_out)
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
            if not varies.all():
                assert self._status is not None
                status, codes_at = self._at(self._status), self._at(codes)
                x = None if self._x is None else self._at(self._x)
                moves = _moves(columns, lead, self._at(self._weights), x)
                if moves is None:
                    moves = np.isin(period, period[lead])  # all rows that may count
                    if (status[moves] != FIXED).any():
                        self.withheld[label] = LoneSide(
                            "treated and comparison", NOT_COUNTED, one=False
                        )
                        return True
                # By row: another cohort compares in one period and has this lead in another
                others_at = moves & ~lead & np.isin(period, period[moves & lead])
                for side, rows in (("treated", moves & lead), ("comparison", others_at)):
                    level = _lone_level(name, codes_at[rows], status[rows])
                    if level is not None:
                        one = _any_sampled(status[rows]) and (stays.all() or identified(stays))
                        self.withheld[label] = LoneSide(side, level, one=one)
                        return True
            if not stays.all():
                name = LEVEL_IN_VARIANCE
                if not identified(stays):
                    self.withheld[label] = LoneSide("treated and comparison", name, one=False)
                    return True
                few = few & stays if identified(few & stays) else stays
            for one in _needed(_distinct([cluster, lead, *columns], few)):
                rows = (cluster == one) | ~stays
                if identified(~rows):
                    continue
                side = "treated and comparison"
                if not identified(stays & ~(rows & of_lead)):
                    side = "treated"
                elif not identified(stays & ~(rows & ~of_lead)):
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
    status = None
    if fit["resolved_survey"] is not None:
        status = variance_status(fit["resolved_survey"])
        if fit.get("keep_mask") is not None:
            status = status[fit["keep_mask"].to_numpy(dtype=bool)]
    untreated = fit["omega_0_mask"].to_numpy(dtype=bool)
    never = df[columns["never_treated"]].to_numpy(dtype=bool)
    covariates = list(fit.get("covariates") or [])
    if covariates and fit.get("kept_cov_mask") is not None:  # those the fit kept
        covariates = [c for c, kept in zip(covariates, fit["kept_cov_mask"]) if kept]
    return ImputedSides(
        unit=df[fit["unit"]].to_numpy(),
        period=df[fit["time"]].to_numpy(),
        cohort=df[fit["first_treat"]].where(~never).to_numpy(),
        untreated=untreated,
        imputed=~untreated & np.isfinite(df[columns[effect]].to_numpy(dtype=float)),
        levels={name: df[column].to_numpy() for name, column in fit["lone_levels"].items()},
        weights=fit["survey_weights"],
        status=status,
        covariates=df[covariates].to_numpy(dtype=float) if covariates else None,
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
    parts, not_counted = [], []
    for found, labels in by_reason.items():
        shown = ", ".join(labels[:5])
        if len(labels) > 5:
            shown += f" and {len(labels) - 5} more"
        if found.level == NOT_COUNTED:
            not_counted.append(f"the {found.side} side of {shown}")
        else:
            parts.append(f"the {found.side} side of {shown} rests on {found.on}")
    clauses = []
    if parts:
        clauses.append(f"{'; '.join(parts)}, so the data do not show how that side varies")
    if not_counted:
        clauses.append(
            f"the PSUs on {' and '.join(not_counted)} could not be counted, because "
            f"{WHY_NOT_COUNTED}"
        )
    if also:
        clauses.append(also)
    text = (
        f"{estimator}: {'; '.join(clauses)}. "
        "Standard errors, t-statistics, p-values and confidence intervals are NaN; the "
        "estimates are unaffected."
    )
    if advice is not None:
        text += advice
    elif any(found.side == "treated" and found.level != NOT_COUNTED for found in by_reason):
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
    moves: Optional[Callable[[], np.ndarray]] = None,
) -> LoneSides:
    """The check of a single treated-by-post effect, under the label ``"overall"``.

    A treatment column that switches on over time (no treated row at baseline) is read as
    well as a group indicator: with unit effects its treated side is then every unit that is
    ever treated. ``post`` may
    have any two values; the lower one is the baseline. ``effects`` are the fixed effects of a
    fit whose user chooses them (:meth:`LoneSides.check_effects`). ``moves`` gives the
    :func:`moving_outcomes` of the effect: next to PSUs that do not count, only these do.
    """
    target = np.asarray(post) != np.min(post)
    effect = (np.asarray(treated, dtype=float) != 0) & target
    used = np.ones(len(effect), dtype=bool) if weights is None else np.asarray(weights) > 0
    side = np.asarray(treated, dtype=float) != 0
    if unit_effects is not None and not (side & used & ~target).any():
        codes = _codes(unit_effects)
        side = _present(codes, effect & used)[codes]
    lone = LoneSides(side, levels, weights=weights, unit_effects=unit_effects, design=design)
    count = np.ones(len(effect), dtype=bool)
    if moves is not None and not lone.counts_all:
        count = moves()
    if not lone.check("overall", target & count, ~target & count) and effects:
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
