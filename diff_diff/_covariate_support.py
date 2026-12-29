"""Do the comparison units of a cell cover the covariates of its treated units?

Estimators that fit the outcome on covariates among comparison units only, and
predict for treated units, need the treated covariates to lie in the row space
of ``[1, X]`` of the comparison units. Outside it (a region without comparison
units, a covariate that is constant among them) the counterfactual is not
identified and the number depends on how the covariates are written. The rule
and its limits are in ``docs/methodology/REGISTRY.md``, CallawaySantAnna, "Note
(comparison units that do not cover the covariates)".
"""

from typing import Any, List, Optional, Sequence, Tuple

import numpy as np

from diff_diff._dr_scores import _GRAM_RCOND, _OUTCOME_SOLVE_COND
from diff_diff._lone_clusters import LoneSide, sampling_levels
from diff_diff.linalg import _HC_LEVERAGE_THRESHOLD, _detect_rank_deficiency

# ``skip_reason`` of a cell withheld by this check.
UNCOVERED_COVARIATES = "uncovered_covariates"

# Differences up to this multiple of a covariate's level are rounding.
_LEVEL_ROUNDING = 8.0 * float(np.finfo(np.float64).eps)

# Largest deviation, in comparison standard deviations, put down to rounding of the
# absent directions. Only extreme treated values next to near-copies get this far.
_MAX_BASIS_ROUNDING = 1e-3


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
        self._absent = self._absent_directions(scaled[:, self._varying])
        if self._absent is not None:
            # What the comparison units themselves deviate along these directions.
            steps = centered[:, self._varying] / self._spread
            self._own = np.abs(steps @ self._absent).max(axis=0)
        self.covers_everything = not self._constant.any() and self._absent is None

    def _absent_directions(self, scaled: np.ndarray) -> Optional[np.ndarray]:
        """Projector on the directions absent among the rows, or None if there are none."""
        n, p = scaled.shape
        if p == 0:
            return None
        design = scaled / np.linalg.norm(scaled, axis=0)
        if n > p:
            # Squared singular values: clearly full rank needs no factorization.
            eigenvalues = np.linalg.eigvalsh(design.T @ design)
            if eigenvalues[0] > _GRAM_RCOND * eigenvalues[-1]:
                return None
        _, sizes, directions = np.linalg.svd(np.linalg.qr(design, mode="r"), full_matrices=True)
        sizes = np.concatenate([sizes, np.zeros(p - len(sizes))])
        is_absent = sizes <= _OUTCOME_SOLVE_COND * sizes[0]
        if not is_absent.any():
            return None
        # An absent direction is known up to rounding error along each present one,
        # more so the smaller that one is. This gives a unit's error from it.
        present = directions[~is_absent]
        self._basis_rounding = _LEVEL_ROUNDING * p * present.T * (sizes[0] / sizes[~is_absent])
        # The projector does not depend on the basis the SVD returns.
        absent = directions[is_absent]
        return absent.T @ absent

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
            basis = np.abs(steps @ self._basis_rounding).sum(axis=1, keepdims=True)
            rounding += np.minimum(basis, _MAX_BASIS_ROUNDING)
            violated = (
                (component > _OUTCOME_SOLVE_COND * terms)
                & (component > rounding)
                & (component > (1.0 + _OUTCOME_SOLVE_COND) * self._own)
            )
            outside[v] |= violated.any(axis=0)
        return np.flatnonzero(outside).tolist()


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
    columns = [np.ones(len(treated)), X] if separate_slopes else [np.ones(len(treated)), treated, X]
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
