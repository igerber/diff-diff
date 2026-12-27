"""Estimates whose treated or comparison side rests on one cluster or unit.

The data then do not show how that side varies: the fit absorbs its mean, and the
standard error misses its variance. REGISTRY.md, "Numerical conventions (all
estimators)", Note "one cluster or unit on a side", states the rule and its limits.
"""

import warnings
from dataclasses import dataclass
from itertools import chain
from typing import TYPE_CHECKING, Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from diff_diff.utils import stacklevel_outside_package

if TYPE_CHECKING:
    from diff_diff.survey import ResolvedSurveyDesign


@dataclass(frozen=True)
class LoneSide:
    """One side of a comparison that rests on a single cluster, unit or row."""

    side: str  #: "treated" or "comparison"
    level: str  #: what there is only one of, e.g. "unit" or "'state' cluster"
    part: str = ""  #: the kind of part ("period") in which that is so, if not overall

    @property
    def on(self) -> str:
        """What the side rests on."""
        return f"a single {self.level}" + (f" in at least one {self.part}" if self.part else "")

    @property
    def reason(self) -> str:
        """Why the estimate has no inference, as a clause."""
        return f"the {self.side} side rests on {self.on}"


def _codes(labels: Any) -> np.ndarray:
    """Labels as codes 0, 1, ...; every missing label is its own."""
    codes = pd.factorize(np.asarray(labels))[0].astype(np.int64)
    missing = codes < 0
    codes[missing] = codes.max(initial=-1) + 1 + np.arange(int(missing.sum()))
    return codes


def _as_list(effects: Optional[Any]) -> Sequence[Any]:
    """One set of labels or a list of them, as a list."""
    if effects is None:
        return []
    return effects if isinstance(effects, list) else [effects]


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
        A list of such labels: a side is withheld when it is alone under any one of them.
    design : ResolvedSurveyDesign, optional
        A cluster that this design fixes (a fully enumerated stratum, for example)
        withholds nothing.
    """

    def __init__(
        self,
        treated: np.ndarray,
        levels: Mapping[str, Any],
        *,
        weights: Optional[np.ndarray] = None,
        unit_effects: Optional[Any] = None,
        design: Optional["ResolvedSurveyDesign"] = None,
    ) -> None:
        self._treated = np.asarray(treated, dtype=bool)
        n = len(self._treated)
        self._used = (
            np.ones(n, dtype=bool) if weights is None else np.asarray(weights, dtype=float) > 0
        )
        self._levels: Dict[str, np.ndarray] = {
            name: _codes(labels) for name, labels in levels.items()
        } or {"row": np.arange(n)}
        # By effect: the codes, and which of them have both sides inside. Such an effect is
        # coarser than the unit and absorbs neither side.
        self._effects: List[Tuple[np.ndarray, np.ndarray]] = []
        for labels in _as_list(unit_effects):
            codes = _codes(labels)
            arms = [_present(codes, self._used & (self._treated == arm)) for arm in (True, False)]
            self._effects.append((codes, arms[0] & arms[1]))
        self._design = design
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
        if not self._effects:
            return [at_target, before if reference is None else rows & reference]
        groups = []
        for codes, mixed in self._effects:  # each effect on its own
            both = _present(codes, at_target) & _present(codes, before) | mixed
            groups.append(at_target & both[codes])
            if reference is None:
                groups.append(before & both[codes])
            else:
                elsewhere = _present(codes, rows & ~reference) | mixed
                groups.append(rows & reference & elsewhere[codes])
        return groups

    def _single(self, rows: np.ndarray) -> Optional[str]:
        """The name of a level on which these rows (mask or positions) have one label.

        ``None`` if there is no such level, or if the survey design fixes that label.
        """
        for name, codes in self._levels.items():
            of_rows = codes[rows]
            if len(of_rows) == 0 or (of_rows != of_rows[0]).any():
                continue
            if self._design is not None:
                if self._varies is None:
                    from diff_diff.survey import rows_that_vary

                    self._varies = rows_that_vary(self._design)
                if not self._varies[rows].any():
                    continue
            return name
        return None

    def warn(self, estimator: str, names: Mapping[Any, str]) -> None:
        """:func:`warn_lone_sides` for the estimates withheld here."""
        warn_lone_sides(estimator, self.withheld, names)


def warn_lone_sides(
    estimator: str, withheld: Mapping[Any, LoneSide], names: Mapping[Any, str]
) -> None:
    """One warning for the fit; ``names`` says how to call each estimate."""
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
    if any(found.side == "treated" for found in by_reason):
        text += (
            " Methods built for one treated unit: SyntheticControl (placebo tests), "
            "SyntheticDiD (placebo variance) and LWDiD(vcov_type='classical')."
        )
    warnings.warn(text, UserWarning, stacklevel=stacklevel_outside_package())


def two_by_two(
    treated: np.ndarray,
    post: np.ndarray,
    levels: Mapping[str, Any],
    *,
    weights: Optional[np.ndarray] = None,
    unit_effects: Optional[Any] = None,
    design: Optional["ResolvedSurveyDesign"] = None,
) -> LoneSides:
    """The check of a single treated-by-post effect, under the label ``"overall"``.

    A treatment column that switches on over time (no treated row at baseline) is read as
    well as a group indicator: with unit effects its treated side is then every unit that is
    ever treated. ``post`` may
    have any two values; the lower one is the baseline.
    """
    target = np.asarray(post) != np.min(post)
    effect = (np.asarray(treated, dtype=float) != 0) & target
    used = np.ones(len(effect), dtype=bool) if weights is None else np.asarray(weights) > 0
    side = np.asarray(treated, dtype=float) != 0
    effects = _as_list(unit_effects)
    if effects and not (side & used & ~target).any():
        side = np.ones(len(effect), dtype=bool)
        for labels in effects:
            codes = _codes(labels)
            side &= _present(codes, effect & used)[codes]
    lone = LoneSides(side, levels, weights=weights, unit_effects=unit_effects, design=design)
    lone.check("overall", target, ~target)
    return lone


def own_effects(
    effects: Sequence[Any], levels: Sequence[Any], weights: Optional[np.ndarray] = None
) -> List[Any]:
    """The absorbed ``effects`` (labels by row) that group the rows with a positive weight
    exactly as one of ``levels`` does, whatever the columns are called."""

    def grouping(labels: Any) -> np.ndarray:
        labels = np.asarray(labels)
        return _codes(labels if weights is None else labels[np.asarray(weights) > 0])

    known = [grouping(labels) for labels in levels]
    # Codes follow the order of first appearance, so the same groups have the same codes.
    return [e for e in effects if any(np.array_equal(grouping(e), k) for k in known)]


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
