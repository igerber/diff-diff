"""Do the comparison units of a cell cover the covariates of its treated units?

Estimators that fit the outcome on covariates among comparison units only, and
predict for treated units, need the treated covariates to lie in the row space
of ``[1, X]`` of the comparison units. Outside it (a region without comparison
units, a covariate that is constant among them) the counterfactual is not
identified and the number depends on how the covariates are written. The rule
and its limits are in ``docs/methodology/REGISTRY.md``, CallawaySantAnna, "Note
(comparison units that do not cover the covariates)". Estimators that fit unit and time
effects on untreated observations use :func:`uncovered_after_effects`; see ImputationDiD,
"Note (treated observations that the untreated ones do not cover)".
"""

import warnings
from typing import Any, List, NamedTuple, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.linalg import solve_triangular

from diff_diff._dr_scores import _GRAM_RCOND, _OUTCOME_SOLVE_COND
from diff_diff._lone_clusters import LoneSide, sampling_levels
from diff_diff.linalg import (
    _HC_LEVERAGE_THRESHOLD,
    _detect_rank_deficiency,
    _format_dropped_columns,
    solve_ols,
)
from diff_diff.utils import _FixedEffectSystem

# ``skip_reason`` of a cell withheld by this check.
UNCOVERED_COVARIATES = "uncovered_covariates"

# Differences up to this multiple of a covariate's level are rounding.
_LEVEL_ROUNDING = 8.0 * float(np.finfo(np.float64).eps)

# Largest deviation, in comparison standard deviations, put down to rounding of the
# absent directions. Only extreme treated values next to near-copies get this far.
_MAX_BASIS_ROUNDING = 1e-3

# Relative size at which unit and time effects count as explaining a covariate fully,
# as in ``utils.snap_absorbed_regressors``.
_ABSORBED = 1e-10

# Share of the treated units outside the range of the comparison units from which
# :func:`poor_overlap_message` is given. Library choice: REGISTRY, CallawaySantAnna,
# "Note (treated units outside the range of the comparison units)".
POOR_OVERLAP_SHARE = 0.5


class ComparisonSupport:
    """The covariate directions that are present among a set of comparison units.

    ``X`` has no intercept column. Rows of zero weight do not count.
    """

    def __init__(self, X: np.ndarray, weights: Optional[np.ndarray] = None) -> None:
        X = _positive_weight_rows(X, weights)
        # An empty group or a non-finite value is for the estimator to handle.
        self._checkable = bool(X.shape[0] and X.shape[1] and np.all(np.isfinite(X)))
        if not self._checkable:
            return
        n, p = X.shape
        # A second pass removes the rounding error of the first mean, which grows
        # with the number of rows and would make a constant look like it varies.
        center = X.mean(axis=0)
        self._center = center + (X - center).mean(axis=0)
        self._level = np.abs(X).max(axis=0)
        centered = X - self._center
        # Largest deviation first, so that squaring neither overflows nor underflows.
        reach = np.abs(centered).max(axis=0)
        scaled = centered / np.where(reach > 0, reach, 1.0)
        spread = reach * np.sqrt(np.mean(scaled**2, axis=0))
        self._constant = spread <= _LEVEL_ROUNDING * self._level
        self._varying = np.flatnonzero(~self._constant)
        self._spread = spread[self._varying]
        self._absent, self._basis_rounding = _absent_directions(scaled[:, self._varying])
        if self._absent is not None:
            # What the comparison units themselves deviate along these directions.
            steps = centered[:, self._varying] / self._spread
            self._own = np.abs(steps @ self._absent).max(axis=0)
        self.covers_everything = not self._constant.any() and self._absent is None

    def uncovered(self, X_treated: np.ndarray, weights: Optional[np.ndarray] = None) -> List[int]:
        """Positions of the covariates along which some treated unit is not covered."""
        if not self._checkable or self.covers_everything:
            return []
        X_treated = _positive_weight_rows(X_treated, weights)
        if not X_treated.shape[0] or not np.all(np.isfinite(X_treated)):
            return []
        distance = X_treated - self._center
        level = np.maximum(self._level, np.abs(X_treated))
        outside = self._constant & np.any(np.abs(distance) > _LEVEL_ROUNDING * level, axis=0)
        if self._absent is not None:
            v = self._varying
            size = np.abs(self._absent)
            steps = distance[:, v] / self._spread
            component = np.abs(steps @ self._absent)
            terms = np.abs(steps) @ size
            rounding = _LEVEL_ROUNDING * ((level[:, v] / self._spread) @ size)
            # A covariate without a part in a direction enters it with rounding error only.
            # Capped: beyond it the check cannot tell, and withholding is the safe side.
            assert self._basis_rounding is not None
            basis = np.abs(steps @ self._basis_rounding).sum(axis=1, keepdims=True)
            rounding += np.minimum(basis, _MAX_BASIS_ROUNDING)
            violated = (
                (component > _OUTCOME_SOLVE_COND * terms)
                & (component > rounding)
                & (component > (1.0 + _OUTCOME_SOLVE_COND) * self._own)
            )
            outside[v] |= violated.any(axis=0)
        return np.flatnonzero(outside).tolist()


def _absent_directions(scaled: np.ndarray) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Projector on the directions absent among the rows, and its rounding, or (None, None)."""
    n, p = scaled.shape
    if p == 0:
        return None, None
    design = scaled / np.linalg.norm(scaled, axis=0)
    if n > p:
        # Squared singular values: clearly full rank needs no factorization.
        eigenvalues = np.linalg.eigvalsh(design.T @ design)
        if eigenvalues[0] > _GRAM_RCOND * eigenvalues[-1]:
            return None, None
    _, sizes, directions = np.linalg.svd(np.linalg.qr(design, mode="r"), full_matrices=True)
    sizes = np.concatenate([sizes, np.zeros(p - len(sizes))])
    is_absent = sizes <= _OUTCOME_SOLVE_COND * sizes[0]
    if not is_absent.any():
        return None, None
    # An absent direction is known up to rounding error along each present one,
    # more so the smaller that one is. This gives a unit's error from it.
    present = directions[~is_absent]
    basis_rounding = _LEVEL_ROUNDING * p * present.T * (sizes[0] / sizes[~is_absent])
    # The projector does not depend on the basis the SVD returns.
    absent = directions[is_absent]
    return absent.T @ absent, basis_rounding


def _positive_weight_rows(X: np.ndarray, weights: Optional[np.ndarray]) -> np.ndarray:
    X = np.asarray(X, dtype=np.float64)
    return X if weights is None else X[np.asarray(weights) > 0]


def uncovered_covariates(
    X_treated: np.ndarray,
    X_comparison: np.ndarray,
    names: Optional[Sequence[Any]] = None,
    w_treated: Optional[np.ndarray] = None,
    w_comparison: Optional[np.ndarray] = None,
) -> Optional[Tuple[str, ...]]:
    """Names of the covariates the comparison units do not cover, or None if they cover all.

    Parameters
    ----------
    X_treated, X_comparison : ndarray
        Covariates without an intercept column, one row per unit.
    names : sequence, optional
        Covariate names, in column order. Positions are used without them.
    w_treated, w_comparison : ndarray, optional
        Weights; rows of zero weight are ignored on both sides.
    """
    found = ComparisonSupport(X_comparison, w_comparison).uncovered(X_treated, w_treated)
    return covariate_names(found, names)


def share_outside_range(
    X_treated: np.ndarray,
    X_comparison: np.ndarray,
    w_treated: Optional[np.ndarray] = None,
    w_comparison: Optional[np.ndarray] = None,
) -> float:
    """Share of the treated units with a covariate outside the comparison units' range.

    The range is the minimum to the maximum of each covariate on its own. The share
    counts treated units by their weight; comparison units of zero weight do not count.
    0.0 when a side is empty or holds a non-finite value.
    """
    compared = _positive_weight_rows(X_comparison, w_comparison)
    treated = _positive_weight_rows(X_treated, w_treated)
    if not compared.size or not treated.size:
        return 0.0
    if not (np.all(np.isfinite(compared)) and np.all(np.isfinite(treated))):
        return 0.0
    low, high = compared.min(axis=0), compared.max(axis=0)
    rounding = _LEVEL_ROUNDING * np.maximum(np.abs(low), np.abs(high))
    outside = ((treated < low - rounding) | (treated > high + rounding)).any(axis=1)
    if w_treated is None:
        return float(outside.mean())
    w = np.asarray(w_treated, dtype=np.float64)
    w = w[w > 0]
    return float(w[outside].sum() / w.sum())


def is_poor_overlap(share: float) -> bool:
    """Is ``share`` at least ``POOR_OVERLAP_SHARE``, up to rounding of summed weights?"""
    return share >= POOR_OVERLAP_SHARE * (1.0 - 1e-12)


def poor_overlap_message(
    owner: str,
    found: Sequence[Tuple[Any, float]],
    how_counted: str = "",
    what: str = "ATT(g,t) cell(s)",
) -> str:
    """The warning for estimates with poor overlap: ``(label, share)`` per estimate.

    ``how_counted`` is a sentence on what the shares refer to, where that is not plain.
    """
    labels = [f"{label} ({share:.0%})" for label, share in found]
    if how_counted:
        how_counted = f" {how_counted}"
    return (
        f"{owner}: poor overlap in {len(labels)} {what}: {_listing(labels)}. In each, at "
        "least half of the treated units (share in parentheses) have a covariate value below "
        "the smallest or above the largest value among the comparison units used."
        f"{how_counted} No comparison unit is like them, so the estimate relies on "
        "extrapolation and may be wrong, and its standard error does not show this. Compare "
        "the covariates of the two groups. Restricting the sample to values that both have "
        "gives the effect for those units only. Leaving out the covariate ends this warning, "
        "but not the problem if untreated trends depend on it."
    )


class EffectCoverage(NamedTuple):
    """Result of :func:`uncovered_after_effects`.

    ``outside`` has one row per observation and one column per covariate: True
    where the untreated observations do not cover the observation along that
    covariate. None if the unit and time effects could not be computed.
    """

    outside: Optional[np.ndarray]


def covered_rows(coverage: Optional[EffectCoverage], n: int) -> np.ndarray:
    """Per observation: known to be covered.

    True for all if nothing had to be checked (``coverage`` is None), False for all
    if the check could not be done, so that a replicate then gives no standard error.
    """
    if coverage is None:
        return np.ones(n, dtype=bool)
    if coverage.outside is None:
        return np.zeros(n, dtype=bool)
    return ~coverage.outside.any(axis=1)


def first_stage_coefficients(
    demeaned: np.ndarray,
    outcome: np.ndarray,
    names: List[str],
    rank_deficient_action: str,
    weights: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Coefficients of the covariates net of unit and time effects, NaN for dropped ones.

    ``solve_ols`` refuses more columns than rows before it reduces the rank. The columns
    that the effects absorb are zero, so they are left out first if there are too many.
    Rows of weight zero do not count: a column that only they move is left out as well.
    Too many others are still refused, and so is any absorbed one under ``"error"``.
    """
    kept = np.ones(demeaned.shape[1], dtype=bool)
    if demeaned.shape[0] < demeaned.shape[1] and rank_deficient_action != "error":
        kept = (demeaned if weights is None else demeaned[weights > 0]).any(axis=0)
        if not kept.all() and rank_deficient_action == "warn":
            dropped = _format_dropped_columns(np.flatnonzero(~kept), names)
            warnings.warn(
                f"Rank-deficient design matrix: dropping {np.sum(~kept)} of {len(kept)} "
                f"columns ({dropped}), which do not vary in the untreated rows net of "
                "unit and time effects. "
                "Coefficients for these columns are set to NA.",
                UserWarning,
                stacklevel=3,
            )
    coefficients = np.full(len(kept), np.nan)
    if kept.any():
        coefficients[kept] = solve_ols(
            demeaned if kept.all() else demeaned[:, kept],
            outcome,
            return_vcov=False,
            rank_deficient_action=rank_deficient_action,
            column_names=[name for name, keep in zip(names, kept) if keep],
            weights=weights,
        )[0]
    return coefficients


def may_lack_directions(
    demeaned: np.ndarray, kept: np.ndarray, weights: Optional[np.ndarray] = None
) -> bool:
    """Did the first stage drop a covariate, or can its solve have cut off a direction?

    The solve can return finite coefficients for all covariates and still ignore a
    combination of them. ``demeaned`` and ``weights`` are those of the solve.
    """
    if not kept.all():
        return True
    if weights is not None:
        seen = weights > 0
        demeaned = demeaned[seen] * np.sqrt(weights[seen])[:, None]
    size = np.linalg.norm(demeaned, axis=0)
    if not np.all(size > 0):
        return True
    design = demeaned / size
    eigenvalues = np.linalg.eigvalsh(design.T @ design)
    return not eigenvalues[0] > _GRAM_RCOND * eigenvalues[-1]


def uncovered_after_effects(
    X: np.ndarray,
    unit: np.ndarray,
    time: np.ndarray,
    untreated: np.ndarray,
    weights: Optional[np.ndarray] = None,
    kept: Optional[np.ndarray] = None,
) -> EffectCoverage:
    """Which treated observations do the untreated ones not cover, net of unit and time effects?

    For estimators that fit unit effects, time effects and covariates on untreated
    observations and predict for treated ones. The rule and its limits are in
    ``docs/methodology/REGISTRY.md``, ImputationDiD, "Note (treated observations
    that the untreated ones do not cover)".

    All arguments cover the same rows. Untreated rows of zero weight do not count.
    The others count by their weight, as in the first stage, so that both see the same
    directions.
    ``kept`` marks the covariates that the first stage did not drop (default: all).
    The result means nothing for a treated row whose unit and period the untreated
    rows do not link (``_linked_through_untreated``).
    """
    X = np.asarray(X, dtype=np.float64)
    untreated = np.asarray(untreated, dtype=bool)
    base = untreated if weights is None else untreated & (np.asarray(weights) > 0)
    outside = np.zeros(X.shape, dtype=bool)
    if not base.any() or untreated.all():
        return EffectCoverage(outside)

    w = np.ones(int(base.sum())) if weights is None else np.asarray(weights, dtype=float)[base]
    w = w / w.max()
    root = np.sqrt(w)[:, None]
    total = w.sum()

    level = np.abs(X[base]).max(axis=0)
    scaled = X - (w @ X[base]) / total
    scaled = scaled - (w @ scaled[base]) / total
    reach = np.abs(scaled[base]).max(axis=0)
    constant = reach <= _LEVEL_ROUNDING * level
    scale = np.where(constant, np.where(level > 0, level, 1.0), reach)
    scaled = scaled / scale

    unit_codes, units = pd.factorize(unit)
    time_codes, times = pd.factorize(time)
    system = _FixedEffectSystem(
        [unit_codes[base], time_codes[base]],
        [len(units), len(times)],
        w,
        10_000,
        eliminate=0,
    )
    effects = np.empty_like(scaled)
    for k in range(X.shape[1]):
        found = system.effects(scaled[base, k])
        if found is None:
            return EffectCoverage(None)
        effects[:, k] = found[0][unit_codes] + found[1][time_codes]
    net = scaled - effects
    size = np.abs(scaled) + np.abs(effects)
    rounding = _LEVEL_ROUNDING * (np.maximum(level, np.abs(X)) / scale + size)

    # Covariates that the effects explain fully among untreated rows.
    spread = np.sqrt((w @ net[base] ** 2) / total)
    spread_before = np.sqrt((w @ scaled[base] ** 2) / total)
    spread_of_rounding = (root * rounding[base]).max(axis=0) * np.sqrt(len(w) / total)
    absorbed = (spread <= _ABSORBED * spread_before) | (spread <= spread_of_rounding)
    if kept is not None:
        absorbed &= ~kept | (spread == 0)  # the first stage decides
    moves = np.abs(net) > _OUTCOME_SOLVE_COND * np.maximum(size, spread_before)
    moves &= np.abs(net) > 4.0 * rounding
    outside[:, absorbed] = moves[:, absorbed]

    # Combinations of the others that do not vary among untreated rows.
    # The solve sees only the columns it kept, and may cut off more among them.
    present = [~absorbed] if kept is None or kept.all() else [~absorbed, ~absorbed & kept]
    for v in map(np.flatnonzero, present):
        absent, basis_rounding = _absent_directions(root * net[np.ix_(base, v)])
        if absent is not None:
            assert basis_rounding is not None
            parts = np.abs(absent)
            steps = net[:, v] / spread[v]
            component = np.abs(steps @ absent)
            own = (root * component[base]).max(axis=0)
            noise = (rounding[:, v] / spread[v]) @ parts
            basis = np.abs(steps @ basis_rounding).sum(axis=1, keepdims=True)
            noise += np.minimum(basis, _MAX_BASIS_ROUNDING)
            # A part below the cutoff times the untreated spread is of no consequence.
            terms = np.maximum(np.abs(steps), 1.0) @ parts
            outside[:, v] |= (
                (component > _OUTCOME_SOLVE_COND * terms)
                & (component > noise)
                & (component > (1.0 + _OUTCOME_SOLVE_COND) * own)
            )
    outside[untreated] = False
    return EffectCoverage(outside)


def leave_out_uncovered(
    coverage: Optional[EffectCoverage],
    linked: np.ndarray,
    treated: np.ndarray,
    weights: Optional[np.ndarray],
    covariates: Optional[Sequence[Any]],
    owner: str,
    rank_deficient_action: str,
) -> np.ndarray:
    """``linked`` without the treated observations outside ``coverage``; reports them once.

    ``coverage`` is None when nothing had to be checked. Observations of zero weight
    are left out but not counted. Warns under ``rank_deficient_action="silent"`` too,
    because effects are missing.
    """
    if coverage is None:
        return linked
    if coverage.outside is None:
        warnings.warn(
            f"{owner}: could not check whether the untreated observations cover the covariates "
            "of the treated ones. If they do not, the estimates depend on how the covariates "
            "are written.",
            UserWarning,
            stacklevel=3,
        )
        return linked
    counted = treated if weights is None else treated & (weights > 0)
    judged = coverage.outside & (counted & linked)[:, None]
    n_out = int(judged.any(axis=1).sum())
    if n_out:
        names = covariate_names(np.flatnonzero(judged.any(axis=0)).tolist(), covariates) or ()
        message = (
            f"{owner}: {n_out} of {int(counted.sum())} treated observations have no estimated "
            "effect and are left out of all averages, because the untreated observations do not "
            f"cover their covariates ({_listing(names, 10)}). These take values, or combinations "
            "of values, that the untreated observations do not help to predict after unit and "
            "time effects, for example a covariate that moves only after treatment. Without "
            "such covariates the estimate covers these observations too, but is not adjusted for "
            "them."
        )
        if rank_deficient_action == "error":
            raise ValueError(message)
        warnings.warn(message, UserWarning, stacklevel=3)
    return linked & covered_rows(coverage, len(linked))


def treatment_is_combination(treatment: np.ndarray, X: np.ndarray) -> bool:
    """Is treatment a linear combination of an intercept and the covariates?

    Then its effect cannot be told apart from theirs, also with one slope for
    both groups. An example: all treated units in a region without control units.
    """
    d = np.asarray(treatment, dtype=np.float64)
    d = d - d.mean()
    centered = X - X.mean(axis=0)
    centered = centered - centered.mean(axis=0)
    reach = np.abs(centered).max(axis=0)
    varies = reach > _LEVEL_ROUNDING * np.abs(X).max(axis=0)
    design = centered[:, varies] / reach[varies]
    if not design.shape[1]:
        return False
    # Only directions within the rounding of the values are left out: any other,
    # however small, may carry treatment.
    noise = _LEVEL_ROUNDING * np.linalg.norm(np.abs(X).max(axis=0)[varies] / reach[varies])
    coefficients = np.linalg.lstsq(design, d, rcond=noise)[0]
    residual = np.linalg.norm(d - design @ coefficients)
    # Large coefficients (treatment in a tiny difference of covariates) carry rounding.
    rounding = _LEVEL_ROUNDING * np.sqrt(len(d)) * np.abs(coefficients).sum()
    return bool(residual <= _OUTCOME_SOLVE_COND * np.linalg.norm(d) + rounding)


def unidentified_covariates(
    treatment: np.ndarray, X: np.ndarray, separate_slopes: bool
) -> List[int]:
    """Positions of the covariates that leave a regression adjustment unidentified.

    With separate slopes the comparison units have to cover the treated units.
    One common slope is also learned from the treated units, so it only needs
    treatment not to be a combination of the covariates.
    """
    treated = treatment == 1
    if not separate_slopes and not treatment_is_combination(treatment, X):
        return []
    found = ComparisonSupport(X[~treated]).uncovered(X[treated])
    # A difference below the tolerance of the support rule can still equal treatment.
    return found if found or separate_slopes else list(range(X.shape[1]))


def _fitted_alone(design: np.ndarray, labels: np.ndarray) -> List[Any]:
    """Labels whose rows could hold a combination of the columns that is 0 in all other rows.

    Then the regression fits that combination without a residual. The summed leverage of
    such rows is at least 1; the reverse does not hold, so the caller has to check.
    """
    kept = np.delete(design, _detect_rank_deficiency(design)[1], axis=1)
    q = np.linalg.qr(kept / np.linalg.norm(kept, axis=0))[0]
    names, codes = np.unique(labels, return_inverse=True)
    leverage = np.bincount(codes.ravel(), weights=np.sum(q**2, axis=1))
    return names[leverage >= _HC_LEVERAGE_THRESHOLD].tolist()


def lone_for_covariates(
    treatment: np.ndarray,
    X: Optional[np.ndarray],
    separate_slopes: bool,
    cluster: Optional[Tuple[str, Any]] = None,
) -> Optional[LoneSide]:
    """The unit or cluster without which the covariates leave the effect unidentified, if any.

    An example is the only comparison unit of a region with treated units: the regression
    fits it exactly, so its noise is in the estimate and in no residual. One row per unit.
    With separate slopes the comparison units of a cluster are left out, else all its units.
    One on the comparison side is reported before one on the treated side alone.
    """
    if X is None or not X.shape[1] or not np.all(np.isfinite(X)):
        return None
    treated = np.asarray(treatment) == 1
    fitted = ~treated if separate_slopes else np.ones(len(treated), dtype=bool)
    # Centered, so that the level of a covariate does not hide how it varies.
    centered = X - X[fitted].mean(axis=0)
    ones = np.ones(len(treated))
    columns = [ones, centered] if separate_slopes else [ones, treated, centered]
    design = np.column_stack(columns).astype(np.float64)[fitted]
    levels = sampling_levels(unit=(None, np.arange(len(treated))), cluster=cluster)
    on_treated = None
    for level, labels in levels.items():
        codes = np.unique(np.asarray(labels), return_inverse=True)[1].ravel()
        for code in _fitted_alone(design, codes[fitted]):
            others = fitted & (codes != code)
            if separate_slopes:
                if others.any() and ComparisonSupport(X[others]).uncovered(X[treated]):
                    return LoneSide(
                        "comparison", level, covariates="for some values of the covariates"
                    )
            elif 0 < treated[others].sum() < others.sum() and treatment_is_combination(
                treated[others], X[others]
            ):
                arms = treated[codes == code]
                side = "treated and comparison" if arms.any() else "comparison"
                found = LoneSide(
                    "treated" if arms.all() else side,
                    level,
                    covariates="once the covariates are taken out",
                )
                if found.side != "treated":
                    return found
                on_treated = on_treated or found
    return on_treated


def lone_in_mean_prediction(
    X_comparison: np.ndarray,
    X_treated: np.ndarray,
    comparison_labels: np.ndarray,
    treated_labels: np.ndarray,
    treated_scores: Optional[np.ndarray],
    level: str,
) -> Optional[LoneSide]:
    """The cluster or unit whose noise the standard error of a mean prediction misses, if any.

    For the mean treated outcome less its prediction from a regression among comparison rows,
    with a variance from sums of scores. The labels are the clusters or units to check.
    ``treated_scores`` says which treated rows are summed to one score, None if that is by the
    labels. It is not if each row is a score of its own, or if clusters split the units to check.

    If only one cluster has comparison rows for a direction of ``[1, X]`` (the single
    comparison unit of a city), the regression fits it there without a residual. Its noise
    then reaches the variance only through the treated rows that are predicted with it. One
    score with all of these rows carries it in full. Spread over several scores it counts as
    if each had noise of its own, which is too little. So does a shock to the cluster that
    also reaches the estimate in another way: through treated rows of its own, or through
    comparison rows in directions that it shares with other clusters.
    """
    if not X_comparison.shape[1]:
        return None
    if not (np.all(np.isfinite(X_comparison)) and np.all(np.isfinite(X_treated))):
        return None
    # Centered, so that the level of a covariate does not hide how it varies.
    center = X_comparison.mean(axis=0)
    design, target = (
        np.column_stack([np.ones(len(X)), X - center]) for X in (X_comparison, X_treated)
    )
    n = len(design)
    codes = pd.factorize(np.concatenate([comparison_labels, treated_labels]))[0]
    codes, treated_codes = codes[:n], codes[n:]
    scores = treated_codes if treated_scores is None else pd.factorize(treated_scores)[0]
    size = np.linalg.norm(design, axis=0)
    if np.all(size > 0):
        # Clearly full rank and no cluster near leverage 1: the usual case, without a QR
        scaled = design / size
        gram = scaled.T @ scaled
        eigenvalues = np.linalg.eigvalsh(gram)
        if eigenvalues[0] > _GRAM_RCOND * eigenvalues[-1]:
            row = np.sum(scaled * np.linalg.solve(gram, scaled.T).T, axis=1)
            if np.bincount(codes, weights=row).max() < 0.99:
                return None
    dropped = _detect_rank_deficiency(design)[1]
    design, target = (np.delete(X, dropped, axis=1) for X in (design, target))
    size = np.linalg.norm(design, axis=0)
    q, r = np.linalg.qr(design / size)
    leverage = np.bincount(codes, weights=np.sum(q**2, axis=1))
    candidates = np.flatnonzero(leverage >= _HC_LEVERAGE_THRESHOLD)
    if not len(candidates):
        return None
    # What the prediction for each score takes from each direction of ``q``
    sums = pd.DataFrame(target / size).groupby(scores).sum()
    needed = solve_triangular(r, sums.to_numpy().T, trans="T").T
    total = needed.sum(axis=0)
    noise = _OUTCOME_SOLVE_COND * np.linalg.norm(total)
    for code in candidates:
        _, lengths, directions = np.linalg.svd(q[codes == code], full_matrices=False)
        # The directions in which only this cluster has comparison rows
        alone = directions[lengths**2 >= _HC_LEVERAGE_THRESHOLD]
        taken = needed @ alone.T
        if not np.any(np.abs(taken) > noise):
            continue  # it has no direction to itself, or no prediction needs one
        # The scores that a shock to it reaches in another way: those of its treated rows,
        # and its own score if a shock to all its comparison rows moves the shared directions.
        # Any size gives the same span.
        own = np.append(np.isin(sums.index, scores[treated_codes == code]), False)
        if treated_scores is None and not own.any():
            shared = q[codes == code].sum(axis=0) @ (total - alone.T @ (alone @ total))
            own[-1] = abs(shared) > noise
        if own.any():
            taken = np.vstack([taken, np.zeros(len(alone))])
            taken = np.column_stack([taken, own * np.linalg.norm(total)])
        # A shock ``u`` along them moves the estimate by ``sum(taken @ u)`` and adds
        # ``|taken @ u|^2`` to the sum of squared scores. The largest ratio of the squared
        # move to that is the squared length of the vector of ones within the span of ``taken``.
        span, reach, _ = np.linalg.svd(taken, full_matrices=False)
        if np.sum(span[:, reach > noise].sum(axis=0) ** 2) > 1.0 + 1e-6:
            return LoneSide(
                "comparison",
                level,
                covariates="for some values of the covariates or absorbed effects",
            )
    return None


def covariate_names(
    positions: Sequence[int], names: Optional[Sequence[Any]]
) -> Optional[Tuple[str, ...]]:
    """Covariate names at ``positions``, or None if there are none."""
    if not len(positions):
        return None
    return tuple(f"#{j + 1}" if names is None else str(names[j]) for j in positions)


def _listing(items: Sequence[str], limit: int = 5) -> str:
    more = f" and {len(items) - limit} more" if len(items) > limit else ""
    return ", ".join(items[:limit]) + more


def uncovered_message(
    owner: str,
    found: Sequence[Tuple[Any, Sequence[str]]],
    consequence: str = "",
    what: str = "ATT(g,t) cell(s)",
) -> str:
    """The text of the warning, or of the error under ``rank_deficient_action="error"``.

    ``found`` holds one ``(label, covariate names)`` pair per withheld estimate;
    the label is None when the estimator has a single one.
    """
    names = list(dict.fromkeys(name for _, cell_names in found for name in cell_names))
    labels = [str(label) for label, _ in found if label is not None]
    where = "no estimate"
    if labels:
        where = f"{len(labels)} {what} not estimated: {_listing(labels)}"
    return " ".join(
        part
        for part in (
            f"{owner}: {where}. The comparison units do not cover the covariates of the "
            f"treated units ({_listing(names, 10)}): some treated units have values, or "
            "combinations of values, that no comparison unit helps to predict, for example "
            "a region without comparison units.",
            consequence,
            "To get an estimate, merge categories or leave out the covariate.",
        )
        if part
    )
