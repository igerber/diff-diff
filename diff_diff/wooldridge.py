"""WooldridgeDiD: Extended Two-Way Fixed Effects (ETWFE) estimator.

Implements Wooldridge (2025, 2023) ETWFE, faithful to the Stata jwdid package.

References
----------
Wooldridge (2025). Two-Way Fixed Effects, the Two-Way Mundlak Regression,
  and Difference-in-Differences Estimators. Empirical Economics, 69(5), 2545-2587.
Wooldridge (2023). Simple approaches to nonlinear difference-in-differences
  with panel data. The Econometrics Journal, 26(3), C31-C66.
Friosavila (2021). jwdid: Stata module. SSC s459114.
"""

from __future__ import annotations

import uuid
import warnings
from dataclasses import dataclass, replace
from fractions import Fraction
from functools import lru_cache
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Dict,
    List,
    NamedTuple,
    Optional,
    Sequence,
    Set,
    Tuple,
)

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.linalg import qr
from scipy.linalg import qr as pivoted_qr
from scipy.optimize import linprog, nnls

from diff_diff import _input_boundary
from diff_diff._base import BaseEstimator
from diff_diff._cohort_shares import _Conley, _nested, _size_covariance
from diff_diff._lone_clusters import (
    _ALWAYS_IN,
    LoneSide,
    LoneSides,
    enough_rows,
    moving_outcomes,
    sampling_levels,
)
from diff_diff._treated_support import SUPPORT_ATTR, support_from_rows, variance_use
from diff_diff.linalg import (
    _HC_LEVERAGE_THRESHOLD,
    _absorbed_fe_vcov_scale,
    _PoissonNotConverged,
    _robust_vcov_factor,
    compute_robust_vcov,
    effective_cluster_count,
    solve_logit,
    solve_ols,
    solve_poisson,
)
from diff_diff.survey import SAMPLED, variance_status
from diff_diff.utils import (
    ClusterArg,
    absorbed_fe_cr1_k_increment,
    absorbed_fe_rank,
    outcome_scale,
    pre_demean_norms,
    resolve_tail_df,
    safe_inference,
    snap_absorbed_regressors,
    stacklevel_outside_package,
    validate_anticipation,
    validate_cluster,
    validate_df_convention,
    validate_n_bootstrap,
    within_transform,
)
from diff_diff.wooldridge_results import (
    WooldridgeDiDResults,
    contrast_se,
    standard_error,
)

if TYPE_CHECKING:
    from diff_diff.survey import ResolvedSurveyDesign

_VALID_METHODS = ("ols", "logit", "poisson")
_VALID_CONTROL_GROUPS = ("never_treated", "not_yet_treated")
_VALID_BOOTSTRAP_WEIGHTS = ("rademacher", "webb", "mammen")


def _logistic(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def _logistic_deriv(x: np.ndarray) -> np.ndarray:
    p = _logistic(x)
    return p * (1.0 - p)


def _cell_weight_total(cell_mask: Any, survey_weights: Optional[np.ndarray]) -> float:
    """Aggregation weight of a cohort-time cell: its rows, or their survey-weight total."""
    if survey_weights is None:
        return int(cell_mask.sum())
    return float(survey_weights[np.asarray(cell_mask)].sum())


def _compute_weighted_agg(
    gt_effects: Dict,
    gt_weights: Dict,
    gt_keys: List,
    gt_vcov: Optional[np.ndarray],
    alpha: float,
    df: Optional[float] = None,
) -> Dict:
    """Compute simple (overall) weighted average ATT and SE via delta method.

    A cell whose inference is withheld has NaN in ``gt_vcov``, and so has the average if
    that cell is part of it.
    """
    post_keys = [(g, t) for (g, t) in gt_keys if t >= g]
    w_total = sum(gt_weights.get(k, 0) for k in post_keys)
    if w_total == 0:
        att = float("nan")
        se = float("nan")
    else:
        att = (
            sum(gt_weights.get(k, 0) * gt_effects[k]["att"] for k in post_keys if k in gt_effects)
            / w_total
        )
        if gt_vcov is not None:
            w_vec = np.array(
                [gt_weights.get(k, 0) / w_total if k in post_keys else 0.0 for k in gt_keys]
            )
            se = contrast_se(w_vec, gt_vcov)
        else:
            se = float("nan")

    t_stat, p_value, conf_int = safe_inference(att, se, alpha=alpha, df=df)
    return {"att": att, "se": se, "t_stat": t_stat, "p_value": p_value, "conf_int": conf_int}


def _gradient_se(
    gradient: np.ndarray, vcov: np.ndarray, gt_vcov: Optional[np.ndarray], weights: np.ndarray
) -> float:
    """Delta-method SE of an average of cells; NaN if ``contrast_se`` says that it cancels."""
    if gt_vcov is not None and np.isnan(contrast_se(weights, gt_vcov)):
        return float("nan")
    return float(np.sqrt(max(float(gradient @ vcov @ gradient), 0.0)))


def _covariate_mean_influence(
    effects: Sequence[Tuple[np.ndarray, np.ndarray]],
    n_rows: int,
    weights: Optional[np.ndarray],
    cluster_ids: Optional[np.ndarray],
    survey: bool,
) -> np.ndarray:
    """Influence of each row on the cell ATTs through the average over the cell's covariates.

    ``effects`` holds, per cell, its rows and their fitted effects ``h``. The ATT is the
    (weighted) mean of ``h``, so a row adds ``w (h - ATT) / sum(w)``, times the usual
    ``sqrt(G / (G - 1))`` for the ``G`` clusters (or rows) of the cell. The variance of a
    survey design has that factor itself.
    """
    influence = np.zeros((n_rows, len(effects)))
    for k, (rows, h) in enumerate(effects):
        w = np.ones(len(rows)) if weights is None else weights[rows]
        influence[rows, k] = w * (h - np.average(h, weights=w)) / w.sum()
        if not survey:
            n = len(rows) if cluster_ids is None else len(pd.unique(cluster_ids[rows]))
            influence[rows, k] *= np.sqrt(n / max(n - 1, 1))
    return influence


def _adjusted_residuals(
    residuals: np.ndarray, Q: np.ndarray, vcov_type: str, cluster_ids: Optional[np.ndarray]
) -> np.ndarray:
    """Residuals as they enter the scores of ``vcov_type``; ``Q`` spans the design."""
    if vcov_type == "hc2":
        leverage = np.einsum("ij,ij->i", Q, Q)
        exact = leverage >= _HC_LEVERAGE_THRESHOLD
        if exact.any():
            # The regression kernel, which judges the columns as given, can miss this if they
            # are nearly collinear
            warnings.warn(
                f"WooldridgeDiD: HC2 variance is undefined: {int(exact.sum())} observation(s) are "
                "fitted exactly (leverage 1). Standard errors and inference are NaN.",
                UserWarning,
                stacklevel=stacklevel_outside_package(),
            )
            return np.full_like(residuals, np.nan)
        return residuals / np.sqrt(1.0 - leverage)
    if vcov_type != "hc2_bm":
        return residuals
    # CR2: (I - Q_g Q_g')^(-1/2) by cluster, a pseudo-inverse as in _cr2_adjustment_matrix
    adjusted = residuals.copy()
    for rows in (
        pd.Series(np.arange(len(residuals))).groupby(np.asarray(cluster_ids)).indices.values()
    ):
        U, sv, _ = np.linalg.svd(Q[rows], full_matrices=False)
        left = 1.0 - sv**2
        root = np.where(left > 1e-10, 1.0 / np.sqrt(np.maximum(left, 1e-10)), 0.0)
        adjusted[rows] += U @ ((root - 1.0) * (U.T @ residuals[rows]))
    return adjusted


def _warn_left_out(sv: np.ndarray, limit: float, consequence: str) -> None:
    """Warn if the solver leaves out a direction, given the singular values of the scaled columns.

    Rounding can put a direction at the limit on the other side there, hence the margin of 1%.
    """
    doubtful = int((sv <= 1.01 * limit * sv.max(initial=0.0)).sum())
    if doubtful:
        warnings.warn(
            f"WooldridgeDiD: covariate terms are so nearly collinear that {doubtful} "
            "direction(s) of the design are below, or within 1% of, the limit at which the "
            "regression leaves them out. The estimates and their standard errors then depend "
            f"on how the covariates are written, and {consequence}. Drop one of the nearly "
            "equal covariates, or use their difference.",
            UserWarning,
            stacklevel=stacklevel_outside_package(),
        )


def _fitted_directions(
    root: np.ndarray, limit: float = 1e-7, warn: bool = True, basis: bool = True
) -> Tuple[np.ndarray, np.ndarray]:
    """Orthonormal basis ``B`` of the directions of ``root`` in the estimates, and ``P``.

    ``root`` holds the columns with a coefficient, times the root of any weights. The estimates
    are ``P @ B' (root of the weights * y)``. ``limit`` is the relative singular value below
    which the solver leaves a direction out (``linalg._equilibrated_lstsq``); 0 for a GLM,
    whose solvers leave out none.
    """
    size = np.linalg.norm(root, axis=0)
    size[size == 0] = 1.0
    root = root / size  # the caller's matrix can go
    if basis:
        Q, R = np.linalg.qr(root)
    else:
        Q, R = np.zeros((0, root.shape[1])), np.linalg.qr(root, mode="r")
    U, sv, Vt = np.linalg.svd(R)
    used = sv > limit * sv[0]
    if limit and warn:
        _warn_left_out(sv, limit, "within that 1% the standard errors may not match the estimates")
    return Q @ U[:, used], Vt[used].T / sv[used] / size[:, None]


def _score_influence(
    X: np.ndarray,
    gradients: np.ndarray,
    residuals: np.ndarray,
    weights: Optional[np.ndarray],
    cluster_ids: Optional[np.ndarray],
    resolved: Optional["ResolvedSurveyDesign"],
    *,
    info: Optional[np.ndarray] = None,
    vcov_type: str = "hc1",
    cluster_k_adjustment: int = 0,
    fe_scale: float = 1.0,
    warn: bool = True,
) -> np.ndarray:
    """Influence of each row on the cell ATTs through the scores of the regression.

    With the finite-sample factor of ``vcov_type``, so that its meat is the covariance of the
    ATTs at given covariates. Arguments as in ``_add_mean_influence``; ``warn`` tells of
    directions that the solver left out.
    """
    bread = np.ones(len(X)) if info is None else info
    if weights is not None:
        bread = bread * weights
    basis, inverse = _fitted_directions(
        X * np.sqrt(bread)[:, None],
        limit=1e-7 if info is None else 0.0,
        warn=warn,
        basis=vcov_type in ("hc2", "hc2_bm"),
    )
    residuals = _adjusted_residuals(residuals, basis, vcov_type, cluster_ids)
    if weights is not None:
        residuals = residuals * weights
    scores = X @ (inverse @ (gradients @ inverse).T)
    scores *= residuals[:, None]
    # The scores of hc2 and hc2_bm and the meat of a survey design need no factor.
    factor = 1.0
    if resolved is None and vcov_type == "hc1":
        n_clusters = None if cluster_ids is None else effective_cluster_count(cluster_ids, bread)
        factor = fe_scale * _robust_vcov_factor(
            int(np.count_nonzero(bread > 0)), X.shape[1], n_clusters, cluster_k_adjustment
        )
    scores *= np.sqrt(factor)
    return scores


def _add_mean_influence(
    gt_vcov: np.ndarray,
    mean_influence: np.ndarray,
    X: np.ndarray,
    gradients: np.ndarray,
    residuals: np.ndarray,
    weights: Optional[np.ndarray],
    cluster_ids: Optional[np.ndarray],
    resolved: Optional["ResolvedSurveyDesign"],
    *,
    info: Optional[np.ndarray] = None,
    vcov_type: str = "hc1",
    cluster_k_adjustment: int = 0,
    fe_scale: float = 1.0,
    keep: Optional[List[np.ndarray]] = None,
) -> np.ndarray:
    """Covariance of the cell ATTs when the covariate means of the cells are estimated too.

    ``gt_vcov`` is the covariance at given covariates, from the scores of the regression.
    Per row the influence on the ATTs is ``score + mean_influence``. The meat of ``vcov_type``
    (by cluster or PSU; ``_conley_covariance`` has the kernel) is taken of both parts together,
    so their covariance counts: they are correlated if, for example, the outcome also depends
    on the covariate of an earlier period. They are added up before the variance is taken,
    because they can nearly cancel.

    ``X`` holds the columns with a coefficient, ``gradients`` the derivatives of the ATTs with
    respect to them (cells x columns), ``info`` the information weights of a GLM.
    ``cluster_k_adjustment`` and ``fe_scale`` count absorbed fixed effects in the factor of ``hc1``.
    ``keep`` receives the influence of each row.
    """
    known = np.isfinite(np.diag(gt_vcov))
    if not known.any():
        return gt_vcov
    gradients = np.where(known[:, None], gradients, 0.0)  # the others stay NaN
    influence = mean_influence + _score_influence(
        X,
        gradients,
        residuals,
        weights,
        cluster_ids,
        resolved,
        info=info,
        vcov_type=vcov_type,
        cluster_k_adjustment=cluster_k_adjustment,
        fe_scale=fe_scale,
    )
    if keep is not None:
        keep.append(influence)

    def meat(influence: np.ndarray) -> np.ndarray:
        if resolved is not None:
            from diff_diff.survey import _compute_stratified_psu_meat

            return _compute_stratified_psu_meat(influence, resolved)[0]
        if cluster_ids is not None:
            influence = (
                pd.DataFrame(influence).groupby(pd.factorize(cluster_ids)[0]).sum().to_numpy()
            )
        return influence.T @ influence

    vcov = meat(influence)
    vcov[~known, :] = vcov[:, ~known] = np.nan
    return vcov


def _conley_covariance(
    mean_influence: np.ndarray,
    X: np.ndarray,
    cells: np.ndarray,
    residuals: np.ndarray,
    cluster_ids: Optional[np.ndarray],
    *,
    coords: np.ndarray,
    cutoff: float,
    metric: Any,
    kernel: str,
    **panel: Any,
) -> np.ndarray:
    """Conley covariance of the cell ATTs, from the influence of each row on them.

    The influence is that of the scores plus ``mean_influence`` (see ``_add_mean_influence``).
    ``cells`` are the columns of the cells in ``X``. ``X`` has the columns that the solver
    kept, so QR recovers their scores; the inverse of ``X'X`` would lose nearly collinear ones.
    Directions that the least-squares step left out of the estimates are left out here too.
    """
    from diff_diff.conley import _compute_conley_meat, _validate_conley_kwargs

    _validate_conley_kwargs(
        coords, cutoff, metric, kernel, len(X), cluster_ids=cluster_ids, **panel
    )
    basis, inverse = _fitted_directions(X)
    influence = (basis @ inverse[cells].T) * residuals[:, None] + mean_influence
    return _compute_conley_meat(
        influence, coords, cutoff, metric, kernel, cluster_ids=cluster_ids, **panel
    )


def _reject_zero_weight_groups(
    weights: Optional[np.ndarray],
    frame: pd.DataFrame,
    unit: str,
    time: str,
) -> None:
    """Reject a design where some unit or period carries zero total weight.

    A zero-weight group makes the weighted within-transformation compute 0/0.
    The library's contract is to REJECT it rather than estimate around it
    (pinned by ``test_ols_survey_zero_weight_unit_rejected``); genuine domain
    estimation is `SurveyDesign.subpopulation`, which the ETWFE within-transform
    path does not implement.

    Called TWICE on the OLS path by design: once on the PRE-exclusion frame and
    once just before the within-transform. Only the second existed originally,
    and unidentified cohort exclusion could delete the offending rows before it
    ran -- so a subpopulation-style fit whose zero-weight units happened to make
    up a whole unidentified cohort silently degraded to naive subsetting,
    returning a fit whose survey df was computed from a design missing entire
    PSUs (measured: ``df`` 22 -> 14) instead of raising. Checking pre-exclusion
    restores the contract. Normalization is multiplicative and positive, so a
    raw zero-sum group is a normalized zero-sum group -- the raw vector is a
    valid input.

    OLS ONLY. This is the weighted within-transform's 0/0 constraint; the
    logit/Poisson paths use explicit cohort + time dummies and fit zero-weight
    cells cleanly by design, so the caller gates the pre-exclusion call on
    ``method == "ols"``. Those paths therefore still express cohort exclusion as
    row deletion under a survey design -- the general domain-estimation gap
    (`SurveyDesign.subpopulation` semantics inside ETWFE) is tracked in TODO.md.
    """
    if weights is None or not np.any(weights == 0):
        return
    w_series = pd.Series(weights, index=frame.index)
    for grp_col, grp_label in [(unit, "unit"), (time, "time period")]:
        grp_sums = w_series.groupby(frame[grp_col], observed=True).sum()
        zero_grps = grp_sums[grp_sums == 0].index.tolist()
        if zero_grps:
            raise ValueError(
                f"Survey weights sum to zero for {grp_label}(s) "
                f"{zero_grps[:3]}. Cannot compute weighted "
                f"within-transformation. Remove zero-weight "
                f"{grp_label}s or use non-zero weights."
            )


def _row_space_svd(rows: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Singular values and right singular vectors of a matrix with many rows.

    The rounding error of a direct SVD grows with the number of rows, by how much depends on
    the BLAS. QR on small batches of rows first, repeated until few are left, keeps it at a
    few machine epsilons.
    """
    k = rows.shape[1]
    batch = max(64, 4 * k)
    while len(rows) > batch:
        padded = np.vstack([rows, np.zeros((-len(rows) % batch, k))])
        rows = np.asarray(np.linalg.qr(padded.reshape(-1, batch, k), mode="r")).reshape(-1, k)
    _, sv, vt = np.linalg.svd(rows, full_matrices=False)
    return sv, vt


# Observations that a logit or Poisson fit can predict without error, in words.
_PREDICTED_EXACTLY = {
    "poisson": "have only zero outcomes",
    "logit": "are predicted exactly (all their outcomes are 0, or all are 1, or a covariate "
    "separates the zeros from the ones)",
}


def _exact_echelon(rows: List[List[Fraction]]) -> Tuple[List[List[Fraction]], List[int]]:
    """Reduced row echelon form and the pivot column of each row; no pivots if dependent."""
    pivots: List[int] = []
    for n in range(len(rows)):
        pivot = next((j for j, v in enumerate(rows[n]) if v), None)
        if pivot is None:
            return rows, []
        scale = rows[n][pivot]
        rows[n] = [v / scale if v else v for v in rows[n]]
        for m in range(len(rows)):
            factor = rows[m][pivot]
            if m != n and factor:
                rows[m] = [a - factor * b if b else a for a, b in zip(rows[m], rows[n])]
        pivots.append(pivot)
    order = sorted(range(len(rows)), key=pivots.__getitem__)
    return [rows[n] for n in order], [pivots[n] for n in order]


class _ExactRemainder:
    """What linearly independent rows leave of another row, in exact arithmetic.

    All numbers are taken as the fractions that the floats are, so there is no rounding and
    no tolerance. The remainder has one entry per missing dimension, and is zero if and only
    if the row is a linear combination of ``fixed``.
    """

    def __init__(self, fixed: np.ndarray):
        k = fixed.shape[1]
        reduced, pivots = _exact_echelon([[Fraction(v) for v in row] for row in fixed.tolist()])
        free = [j for j in range(k) if j not in pivots]
        self.usable = len(pivots) == len(fixed)
        self.size = len(free)
        # The columns of ``null`` span the directions that leave ``fixed`` alone.
        self.null = [[Fraction(int(j == f)) for f in free] for j in range(k)]
        for row, pivot in zip(reduced, pivots):
            self.null[pivot] = [-row[f] for f in free]

    def __call__(self, row: np.ndarray) -> List[Fraction]:
        used = [(Fraction(float(row[j])), self.null[j]) for j in np.flatnonzero(row)]
        return [sum((v * n[c] for v, n in used), Fraction(0)) for c in range(self.size)]

    def is_zero(self, row: np.ndarray) -> bool:
        return self.usable and not any(self(row))


class _ExactCone:
    """Decides exactly whether a row is ``mu @ fixed + lam @ generators`` with ``lam >= 0``.

    A ``True`` comes with weights that reproduce the row, a ``False`` with a direction that
    lowers no generator, leaves ``fixed`` alone and lowers the row.
    """

    def __init__(self, remainder: _ExactRemainder, generators: np.ndarray, start: np.ndarray):
        """``start`` picks generators that together with ``fixed`` form a basis."""
        self._project = remainder
        self.null = remainder.null
        self.generators = generators
        self.sizes = np.abs(generators)
        self.basis = [int(i) for i in start]
        d = remainder.size
        self.greedy_steps = 10 * d + 50
        rows = [
            remainder(generators[i]) + [Fraction(int(n == m)) for m in range(d)]
            for n, i in enumerate(self.basis)
        ]
        reduced, pivots = _exact_echelon(rows)
        self.usable = remainder.usable and pivots == list(range(d))
        self.inverse = [row[d:] for row in reduced]

    def _entering(self, z: List[Fraction], first: bool) -> Optional[int]:
        """A generator that ``z`` lowers: the lowest one, or the first one; None if none."""
        change = np.array([float(sum(a * b for a, b in zip(row, z))) for row in self.null])
        moves = self.generators @ change
        error = (len(change) + 8) * np.finfo(np.float64).eps * (self.sizes @ np.abs(change))
        lowered = np.flatnonzero(moves < -2 * error)
        if len(lowered) and not first:
            return int(lowered[np.argmin(moves[lowered])])
        for i in np.flatnonzero(moves <= 2 * error):  # floats cannot tell for most of these
            if moves[i] < -2 * error[i]:
                return int(i)
            if sum(a * b for a, b in zip(self._project(self.generators[i]), z)) < 0:
                return int(i)
        return None

    def contains(self, row: np.ndarray) -> bool:
        """Simplex steps from the basis of the last call until the weights are non-negative."""
        target = self._project(row)
        d = len(target)
        step = 0
        while True:
            weights = [sum(target[c] * self.inverse[c][j] for c in range(d)) for j in range(d)]
            negative = [j for j in range(d) if weights[j] < 0]
            if not negative:
                return True
            # Taking the first index on both sides cannot cycle (Bland's rule). The largest
            # change is usually faster, so it goes first.
            first = step >= self.greedy_steps
            if first:
                leaving = min(negative, key=lambda j: self.basis[j])
            else:
                leaving = min(negative, key=lambda j: weights[j])
            entering = self._entering([row_[leaving] for row_ in self.inverse], first)
            if entering is None:
                return False
            new = self._project(self.generators[entering])
            load = [sum(new[c] * self.inverse[c][j] for c in range(d)) for j in range(d)]
            for r in self.inverse:
                r[leaving] /= load[leaving]
                for j in range(d):
                    if j != leaving and load[j]:
                        r[j] -= load[j] * r[leaving]
            self.basis[leaving] = entering
            step += 1


def _separated_outcomes(
    X: np.ndarray,
    y: np.ndarray,
    weights: Optional[np.ndarray],
    counterfactuals: Callable[[], Dict[Any, np.ndarray]],
    method: str,
) -> Tuple[np.ndarray, np.ndarray, Dict[Any, np.ndarray], List[Any]]:
    """Outcomes that a Poisson or logit likelihood fits exactly, at the edge of its range.

    Poisson: a row with ``y == 0`` is separated when some change of the coefficients lowers
    its linear predictor, raises that of no other zero count and leaves every row with a
    positive outcome alone. The likelihood then rises all the way to a fitted mean of zero, and
    some coefficients have no finite estimate (Correia, Guimaraes and Zylkin 2019). A linear
    program on the design decides. Fitted means play no part: those of a separated row can look
    ordinary when the solver stops.

    Logit: the same with two edges. The change may lower the rows
    with ``y == 0`` and raise those with ``y == 1``; only outcomes strictly between 0 and 1 have
    to stay. A row with ``y == 1`` enters with its sign reversed, so that "down" always means
    towards the edge.

    A counterfactual row ``x0`` is determined in two cases: it is a combination of the rows
    that are not separated (its mean is finite), or of those plus a NON-NEGATIVE combination
    of separated rows, with these signs. Its mean is then exactly zero, or exactly one if that
    holds for ``-x0`` (logit). Otherwise its mean depends on how the coefficients run away.

    ``X`` is the full-rank design the fit used and ``counterfactuals()`` maps each cell to its
    counterfactual design rows. Everything is computed in an orthonormal basis of the design,
    with rows of length one, so units and levels of the columns play no part. What counts as
    zero is the rounding error of that basis, which grows with the condition number. Rows for
    which that error could decide are settled in exact arithmetic, and only an exact proof that
    a row is determined is accepted.

    Returns the mask of separated rows; a matrix ``T`` whose columns span the coefficient
    directions that the other rows determine; for each cell, the exact mean (0 or 1) of the
    counterfactual rows that have one, NaN for those with an ordinary mean; and the cells with a
    counterfactual that is not determined.
    """
    used = np.ones(len(X), dtype=bool) if weights is None else weights > 0
    candidates = used & (y == 0)
    if method == "logit":
        candidates |= used & (y == 1)
    separated = np.zeros(len(X), dtype=bool)
    if not candidates.any():
        return separated, np.eye(X.shape[1]), {}, []

    undecided = (
        f"method='{method}': some groups of observations {_PREDICTED_EXACTLY[method]}, and it "
        "cannot be determined numerically whether the model has a finite estimate for "
        "them. Drop these observations or simplify the covariates."
    )
    eps = np.finfo(np.float64).eps
    norms = np.sqrt(np.einsum("ij,ij->j", X[used], X[used]))
    R = np.asarray(np.linalg.qr(X[used] / norms, mode="r"))
    R_inv = np.linalg.solve(R, np.eye(len(R)))

    # Every quantity below comes with a bound on its rounding error. When that error could
    # change an answer, exact arithmetic decides if the question is about a single row, and
    # the fit raises otherwise. Exact ties are the exception, because rounding always could:
    # a size within its error counts as zero if the error is below ``limit``.
    limit = 1e-10

    def nonzero(size: np.ndarray, error: Any) -> np.ndarray:
        near = size <= 10 * error
        if np.any(near & ((size > error) | (error > limit))):
            raise ValueError(undecided)
        return ~near

    def closest(rows: np.ndarray, target: np.ndarray, some: np.ndarray) -> Tuple[np.ndarray, float]:
        """``combine`` with the rows ``some``; NaN distance if ``nnls`` fails."""
        weights = np.zeros(len(rows))
        try:
            weights[some], distance = nnls(rows[some].T, target)
        except RuntimeError:  # iteration limit
            return np.zeros(len(rows)), np.nan
        # SciPy can report a distance that the weights it returns do not have.
        actual = float(np.linalg.norm(weights @ rows - target))
        if abs(actual - distance) > 1e-12 * (1 + float(weights.sum())):
            return np.zeros(len(rows)), np.nan
        return weights, actual

    def combine(rows: np.ndarray, target: np.ndarray) -> Tuple[np.ndarray, float]:
        """Non-negative weights that bring ``rows`` closest to ``target``, and the distance.

        The distance is NaN when the search did not finish or was too coarse to tell.
        """
        if len(rows) <= 1000:  # nnls can need memory quadratic in the rows
            weights, distance = closest(rows, target, np.arange(len(rows)))
            if np.isfinite(distance):
                return weights, distance
        # Pick a few rows first.
        k = len(target)
        res = linprog(
            np.concatenate([np.zeros(len(rows)), np.ones(2 * k)]),
            A_eq=np.hstack([rows.T, np.eye(k), -np.eye(k)]),
            b_eq=target,
            method="highs-ds",
        )
        if not res.success:
            raise ValueError(undecided)
        some = np.flatnonzero(res.x[: len(rows)] > 0)
        if not len(some):
            return np.zeros(len(rows)), float(np.linalg.norm(target))
        weights, distance = closest(rows, target, some)
        if len(some) < len(rows) and 1e-12 < distance < 1e-6:  # beyond what linprog resolves
            distance = np.nan
        return weights, distance

    def unit_rows(rows: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Distinct rows in the orthonormal basis, their errors, and the position of each row.

        The error is that of the triangular solve. An error in ``R`` is the same change of
        basis for every row, so it moves no answer.
        """
        distinct, position = np.unique(rows, axis=0, return_inverse=True)
        coords = np.linalg.solve(R.T, (distinct / norms).T).T
        length = np.linalg.norm(coords, axis=1, keepdims=True)
        coords = coords / length
        error = 10 * eps * np.linalg.norm(np.abs(coords) @ np.abs(R) @ np.abs(R_inv), axis=1)
        return coords, error, position.ravel()

    def span(rows: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
        """Basis of the row space, how strongly the rows determine it, and their error."""
        if not len(rows):
            return np.empty((0, rows.shape[1])), np.empty(0), 0.0
        coords, errors, _ = unit_rows(rows)
        error = float(errors.max())
        sv, vt = _row_space_svd(coords)
        keep = nonzero(sv / sv[0], error)
        return vt[keep], sv[keep] / sv[0], error

    def outside(
        rows: np.ndarray, error: np.ndarray, basis: np.ndarray, strength: np.ndarray, noise: float
    ) -> Tuple[np.ndarray, np.ndarray]:
        """What the span leaves of each row, and its error.

        The error is large only for a row that leans on a weakly determined direction.
        """
        inside = rows @ basis.T
        return (
            rows - inside @ basis,
            error + noise * np.linalg.norm(inside / strength, axis=1),
        )

    def own_axes(rest: np.ndarray, error: np.ndarray) -> np.ndarray:
        """Map to the axes that ``rest`` spans, each scaled by its size in ``rest``.

        Without it, a direction that is short next to the rest of the design would hide
        differences that are large within that direction.
        """
        sv, vt = _row_space_svd(rest)
        per_row = np.sqrt(len(rest))  # so that ``limit`` applies to one row, not to their sum
        keep = nonzero(sv / per_row, float(np.linalg.norm(error)) / per_row)
        return vt[keep].T / sv[keep]

    def on_axes(
        rest: np.ndarray, error: np.ndarray, axes: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Rows on the new axes, scaled to length one, and the error of that direction."""
        rows = rest @ axes
        length = np.linalg.norm(rows, axis=1)
        return rows / length[:, None], error * np.linalg.norm(axes, 2) / length

    def independent(among: np.ndarray, count: int) -> np.ndarray:
        """Rows of the design that span the same space as all rows ``among``."""
        rows = np.unique(X[among], axis=0)
        if not count:
            return rows[:0]
        scaled = rows / norms
        scaled /= np.linalg.norm(scaled, axis=1, keepdims=True)
        return rows[pivoted_qr(scaled.T, mode="r", pivoting=True)[1][:count]]

    def leaves_span(
        rest: np.ndarray, error: np.ndarray, raw: np.ndarray, exact: Callable[[], _ExactRemainder]
    ) -> np.ndarray:
        """Which rows are more than a combination of the span that left ``rest`` of them.

        Where rounding could decide, a row that is exactly such a combination counts as one.
        """
        size, error = np.linalg.norm(rest, axis=1), error.copy()
        for i in np.flatnonzero((size <= 10 * error) & ((size > error) | (error > limit))):
            if not exact().is_zero(raw[i]):
                raise ValueError(undecided)
            size[i] = error[i] = 0.0
        return nonzero(size, error)

    fixed = span(X[used & ~candidates])
    if len(fixed[0]) == X.shape[1]:  # the positive outcomes determine every coefficient
        return separated, np.eye(X.shape[1]), {}, []
    towards = np.where(y == 0, 1.0, -1.0)[:, None]
    towards_edge = X * towards + 0.0  # no negative zeros
    edge_rows, error, position = unit_rows(towards_edge[candidates])
    rest, error = outside(edge_rows, error, *fixed)
    free = leaves_span(
        rest,
        error,
        np.unique(towards_edge[candidates], axis=0),
        lru_cache(lambda: _ExactRemainder(independent(used & ~candidates, len(fixed[0])))),
    )
    if free.any():
        # Maximize how many candidates can move down at once, none of them moving up.
        G, noise = on_axes(rest[free], error[free], own_axes(rest[free], error[free]))
        m, k = G.shape

        def split(bound: float) -> Optional[np.ndarray]:
            """Which candidates can move, proven for all of them; None without a proof."""
            res = linprog(
                np.concatenate([np.zeros(k), -np.ones(m)]),
                A_ub=sparse.hstack([sparse.csr_matrix(G), sparse.identity(m)], format="csr"),
                b_ub=np.zeros(m),
                bounds=[(-bound, bound)] * k + [(0, 1)] * m,
                method="highs",
            )
            if not res.success:
                return None
            moves, direction = res.x[k:], res.x[:k]
            if np.any((moves > 1e-5) & (moves < 1 - 1e-5)):
                return None
            moving = moves > 0.5
            if not moving.all():
                # No direction moves the other rows if a combination of them with weights of at
                # least one cancels: along a direction of length one that raises none of them,
                # their moves would add up to ``slack`` at most, but they are at least
                # ``sv[-1]``. The rows are scaled to have the same error; their length plays no
                # part.
                still, even = int(np.sum(~moving)), float(noise[~moving].min())
                stay = G[~moving] * (even / noise[~moving])[:, None]
                extra, gap = combine(stay, -stay.mean(axis=0))
                slack = still * (gap + even * (1 + float(extra.sum())))
                sv, vt = _row_space_svd(stay)
                keep = nonzero(sv / np.sqrt(still), even)
                if not slack <= 0.1 * sv[keep][-1]:
                    return None
                direction = direction - (direction @ vt[keep].T) @ vt[keep]
            margin = -G[moving] @ direction
            if np.any(noise[moving] * np.linalg.norm(direction) >= 0.1 * margin):
                return None
            return moving

        # The solver can fail with a wide bound, depending on the order of the rows, and a
        # bound can be too short to separate rows that nearly tie. Any proof will do.
        proven = None
        for bound in (1e5, 1e3, 10.0, np.inf):
            try:
                proven = split(bound)
            except ValueError:  # undecided in one of the steps
                continue
            if proven is not None:
                break
        if proven is None:
            raise ValueError(undecided)
        down = np.zeros(len(edge_rows), dtype=bool)
        down[np.flatnonzero(free)[proven]] = True
        separated[np.flatnonzero(candidates)[down[position]]] = True
    if not separated.any():
        return separated, np.eye(X.shape[1]), {}, []

    informed = span(X[used & ~separated])
    rest, error = outside(*unit_rows(towards_edge[separated])[:2], *informed)
    axes = own_axes(rest, error)
    generators, noise = on_axes(rest, error, axes)
    spanned = np.linalg.qr(axes)[0].T
    # A solution uses at most as many generators as there are dimensions, and neighbouring
    # rows share them, so the ones already found are tried before all of them.
    found: Set[int] = set()

    @lru_cache(maxsize=None)
    def exact_remainder() -> _ExactRemainder:
        return _ExactRemainder(independent(used & ~separated, len(informed[0])))

    @lru_cache(maxsize=None)
    def exact_cone() -> _ExactCone:
        start = pivoted_qr(generators.T, mode="r", pivoting=True)[1][: generators.shape[1]]
        return _ExactCone(exact_remainder(), np.unique(towards_edge[separated], axis=0), start)

    def in_cone(row: np.ndarray, row_noise: float, raw: np.ndarray) -> bool:
        """Whether ``row`` is a non-negative combination of the separated rows."""
        for columns in (sorted(found), range(len(generators))):
            if not columns:
                continue
            index = np.asarray(columns)
            solution, distance = combine(generators[index], row)
            reliance = row_noise + float(solution @ noise[index])
            support = index[solution > 0]
            if distance <= reliance <= limit or (
                len(support) == len(row)
                and distance + reliance
                <= 0.1
                * float(np.linalg.svd(generators[support], compute_uv=False)[-1])
                * float(solution[solution > 0].min())
            ):
                found.update(support.tolist())  # tried first for the next row
                return True
        if distance > 10 * reliance:
            return False
        if exact_cone().usable and exact_cone().contains(raw):  # rounding could decide
            return True
        raise ValueError(undecided)

    exact_means = {}
    lost = []
    for cell, rows in counterfactuals().items():
        coords, error, position = unit_rows(rows)
        distinct = np.unique(rows, axis=0)
        rest, error = outside(coords, error, *informed)
        beyond = leaves_span(rest, error, distinct, exact_remainder)
        missed = np.linalg.norm(rest[beyond] - (rest[beyond] @ spanned.T) @ spanned, axis=1)
        determined = not nonzero(missed, error[beyond]).any()
        means = np.full(len(rest), np.nan)
        if determined and beyond.any():
            for i, row, size in zip(
                np.flatnonzero(beyond), *on_axes(rest[beyond], error[beyond], axes)
            ):
                if in_cone(row, float(size), distinct[i]):
                    means[i] = 0.0
                elif method == "logit" and in_cone(-row, float(size), -distinct[i]):
                    means[i] = 1.0
                else:
                    determined = False
                    break
        if determined:
            exact_means[cell] = means[position]
        else:
            lost.append(cell)
    return separated, np.linalg.solve(R, informed[0].T) / norms[:, None], exact_means, lost


def _logit_fit_is_finite(
    X: np.ndarray, y: np.ndarray, probs: np.ndarray, weights: Optional[np.ndarray]
) -> bool:
    """Whether the score of a logit fit proves that no outcome is separated.

    Along a change ``z`` of the coefficients that separates outcomes, every term
    ``w * (y - p) * x'z`` of the score is non-negative: ``x'z`` is at most zero where
    ``y == 0``, at least zero where ``y == 1``, and zero elsewhere. Their sum is then at least
    the length of the vector of these terms, which for a unit ``z`` is at least the smallest
    singular value of the rows ``w * (y - p) * x``. No such ``z`` exists if the score is shorter
    than that. ``False`` decides nothing: the linear program does.
    """
    residual = y - probs
    if weights is not None:
        X, residual = X[weights > 0], (weights * residual)[weights > 0]
    Q, R = np.linalg.qr(X / np.linalg.norm(X, axis=0))
    terms = Q * residual[:, None]
    sizes = np.linalg.svd(np.linalg.qr(terms, mode="r"), compute_uv=False)
    scale = np.ones(len(residual)) if weights is None else weights[weights > 0]
    rounding = 16 * np.finfo(np.float64).eps * np.linalg.cond(R) * float(np.linalg.norm(scale))
    return bool(np.linalg.norm(terms.sum(axis=0)) + rounding <= 0.1 * sizes[-1])


_LOGIT_NOT_CONVERGED = (
    "method='logit': the fit did not converge, so it has no usable estimate. Likely "
    "causes: weights that differ by many orders of magnitude, or nearly collinear "
    "covariates."
)


def _refit_logit(X: np.ndarray, y: np.ndarray, weights: Optional[np.ndarray]) -> np.ndarray:
    """Logit coefficients on a design whose column space contains the constant.

    ``solve_logit`` adds an intercept, so the other columns are made orthogonal to it.
    """
    if not X.shape[1]:
        return np.empty(0)
    root = np.sqrt(len(X))
    Q, R = np.linalg.qr(X)
    Q, R = Q * root, R / root
    constant = Q.mean(axis=0)
    others = np.linalg.qr(constant[:, None], mode="complete")[0][:, 1:]
    solver: Dict[str, Any] = {}
    for step_halving in (False, True):  # full steps can overshoot for ever
        coef, _ = solve_logit(
            Q @ others,
            y,
            max_iter=100,
            check_separation=False,
            rank_deficient_action="silent",
            weights=weights,
            epv_threshold=0.0,
            diagnostics_out=solver,
            emit_fit_warnings=False,
            step_halving=step_halving,
        )
        if solver["converged"]:
            break
    if not (solver["converged"] and np.all(np.isfinite(coef))):
        raise ValueError(_LOGIT_NOT_CONVERGED)
    return np.linalg.solve(R, constant * coef[0] + others @ coef[1:])


def _counterfactual_design(
    X: np.ndarray,
    kept: np.ndarray,
    gt_keys: List[Tuple[Any, Any]],
    cohorts: np.ndarray,
    times: np.ndarray,
    n_cov_interact: int,
    weights: Optional[np.ndarray],
) -> Dict[Any, np.ndarray]:
    """Rows of each cell with the treatment block set to zero, on the kept columns.

    ``X`` starts with the intercept, the cell indicators and the cell x covariate terms.
    """
    n_cells = len(gt_keys)
    design = {}
    for idx, (g, t) in enumerate(gt_keys):
        rows = (cohorts == g) & (times == t)
        if weights is not None:
            rows = rows & (weights > 0)
        if kept[1 + idx] and rows.any():
            x0 = X[rows]
            x0[:, 1 : 1 + n_cells * (1 + n_cov_interact)] = 0.0
            design[(g, t)] = x0[:, kept]
    return design


def _require_counterfactuals(lost: List[Any], method: str) -> None:
    """Raise if the counterfactual of some cell depends on coefficients without an estimate."""
    if not lost:
        return
    shown = ", ".join(f"({g}, {t})" for g, t in lost[:8])
    more = f" (+{len(lost) - 8} more)" if len(lost) > 8 else ""
    raise ValueError(
        f"method='{method}': the counterfactual of {len(lost)} cohort-time "
        f"cell(s) is not identified: {shown}{more}. The comparison "
        f"observations it is built from {_PREDICTED_EXACTLY[method]}, so the model "
        "has no finite estimate for it (with covariates, this includes a "
        "treated unit outside their range). Drop these cohorts or periods, or "
        "use method='ols'."
    )


def _information_basis(
    X: np.ndarray,
    directions: np.ndarray,
    info: np.ndarray,
    weights: Optional[np.ndarray],
    method: str,
) -> Tuple[np.ndarray, np.ndarray]:
    """Change to a basis in which the information matrix of a GLM is the identity.

    The sandwich variance is the same in any basis, and this one keeps it accurate when some
    directions carry far less information than others.
    """
    for scale in (np.ones(len(X)), info if weights is None else info * weights):
        scaled = X * np.sqrt(scale)[:, None]
        col_norms = np.linalg.norm(scaled, axis=0)
        R = np.asarray(np.linalg.qr(scaled / col_norms, mode="r"))
        basis = np.linalg.inv(R) / col_norms[:, None]
        directions, X = directions @ basis, X @ basis
    # R now belongs to the information matrix. Below this size the solver cannot resolve a
    # direction, and its coefficient and standard error would be arbitrary.
    sv = np.linalg.svd(R, compute_uv=False)
    if sv[-1] < np.sqrt(8 * len(sv) * np.finfo(np.float64).eps) * sv[0]:
        informative = "with positive outcomes" if method == "poisson" else "not predicted exactly"
        raise ValueError(
            f"method='{method}': the data carry almost no information about some "
            "coefficients, so their estimates and standard errors are not reliable. Likely "
            f"causes: a covariate that hardly varies among the observations {informative}, "
            "or weights that differ by many orders of magnitude."
        )
    return X, directions


def _require_complete_cell_set(
    requested_keys: List[Tuple[Any, Any]],
    gt_effects: Dict,
) -> None:
    """Every cell the design ASKED for must come back identified.

    A finite ``att`` does NOT mean the reported ATT set is complete.
    When rank reduction removes some but not all treatment columns, the
    survivors are silently re-identified as whatever contrast the remaining
    design supports -- and they keep their ``ATT(g, t)`` labels.

    Measured: never-treated units observed through t=4, cohorts 3 and 4 through
    t=5. At t=5 every unit is treated, so ``g3_t5 + g4_t5`` equals the t=5
    indicator and the pair is collinear with the time FE. QR drops one; the
    survivor identifies ``-(effect_4 - effect_3)`` and was reported as
    ``ATT(3, 5) = -1.9393`` when the true ATT(3, 5) is ``+1.0`` -- wrong SIGN --
    and folded into ``att = +0.7703`` against a true ~1.8. Under
    ``rank_deficient_action="silent"`` there was no warning at all.

    So this compares the cells the builder emitted against the coefficients that
    actually survived, and fails closed on any unexplained loss. NOT gated on
    ``rank_deficient_action``: that setting controls how rank warnings surface,
    not whether a mislabeled contrast may be returned as an ATT. Cells the
    builder deliberately never emitted (the reference, unobserved pairs) are not
    in ``requested_keys`` and so are not counted as losses.

    The same-period comparison-support filter now catches the most common cause
    BEFORE the solve, with a better message: periods where no unit is untreated
    are removed from the estimation sample and reported. This remains the
    correctness backstop for what that filter cannot see -- cohorts sharing no
    comparison period, and covariate collinearity.
    """
    missing = [
        k
        for k in requested_keys
        if k not in gt_effects or not np.isfinite(gt_effects[k].get("att", float("nan")))
    ]
    if not missing:
        return
    shown = ", ".join(f"({g}, {t})" for g, t in missing[:8])
    more = f" (+{len(missing) - 8} more)" if len(missing) > 8 else ""
    raise ValueError(
        f"{len(missing)} requested cohort-time cell(s) were not identified and "
        f"were removed by rank reduction: {shown}{more}. The remaining "
        "coefficients are NOT the requested ATT(g, t) -- once a cell is dropped, "
        "the survivors identify whatever contrast the reduced design supports "
        "(e.g. a difference between two treated cohorts), so reporting them "
        "under their original labels, or averaging them into the overall ATT, "
        "would be silently wrong. Periods with no eligible comparison group are "
        "already removed before the solve, so this points at one of two other "
        "causes: treated cohorts that share no comparison period with each "
        "other, or a covariate collinear with the treatment cells. Check your "
        "covariates first if any were supplied; otherwise restrict the panel to "
        "cohorts observed over a common window, or add never-treated "
        "observations."
    )


def _spanned_columns(columns: np.ndarray, others: np.ndarray) -> np.ndarray:
    """Positions in ``columns`` that ``others`` and the remaining columns span.

    Only ties that hold to rounding count (1e-12 of the length of a column). A weaker
    tie stays in, for the rank check of the solver and the check of the cells.
    """
    norms = np.linalg.norm(columns, axis=0)
    unit = columns / np.where(norms > 0, norms, 1.0)
    basis, sizes, _ = np.linalg.svd(others, full_matrices=False)
    basis = basis[:, sizes > 1e-12 * sizes[0]]
    for _ in range(2):  # the second pass removes what rounding left in the first
        unit = unit - basis @ (basis.T @ unit)
    r, pivot = qr(unit, mode="r", pivoting=True)
    left = np.zeros(unit.shape[1])
    diagonal = np.abs(np.diag(r))
    left[: len(diagonal)] = diagonal
    return np.sort(pivot[left <= 1e-12])


def _leave_out_spanned_covariates(
    X_design: np.ndarray,
    raw_sizes: np.ndarray,
    col_names: List[str],
    n_cells: int,
    fixed_effects: np.ndarray,
    rank_deficient_action: str,
) -> Tuple[np.ndarray, np.ndarray, List[str], np.ndarray]:
    """Leave out the covariate columns that the fixed effects and the others already span.

    ``solve_ols`` refuses more columns than rows before it reduces the rank, so a small
    panel needs this first. No treatment cell takes part in it, so it cannot hide a tie
    with one. The last value returned marks the columns that stay.
    """
    spare = n_cells + _spanned_columns(X_design[:, n_cells:], fixed_effects)
    varying = ~np.isin(np.arange(X_design.shape[1]), spare)
    if len(spare) and rank_deficient_action == "warn":
        gone = [name for name, keep in zip(col_names, varying) if not keep]
        warnings.warn(
            f"Rank-deficient design matrix: leaving out {len(gone)} covariate "
            "columns that the fixed effects and the other covariate columns "
            f"already span ({', '.join(gone)}). "
            "This does not change the effects.",
            UserWarning,
            stacklevel=4,
        )
    kept_names = [name for name, keep in zip(col_names, varying) if keep]
    return X_design[:, varying], raw_sizes[varying], kept_names, varying


class _RemovedColumns(NamedTuple):
    """The ties behind the columns that rank reduction removed from a design.

    Each removed column ``d`` (or combination of removed columns) equals ``K b`` for the kept
    columns ``K``, so ``(b, -1)`` spans the null space of the design, and a linear combination
    of the coefficients is estimable only if it is zero along every such vector. All columns
    are scaled to unit length.
    """

    kept: np.ndarray  # positions in the design
    removed: np.ndarray
    b: np.ndarray
    mix: np.ndarray  # the combinations of removed columns
    R_inv: np.ndarray  # inverse of the QR factor of K
    error: np.ndarray  # of each tie
    k_entry: np.ndarray  # error of one entry of each column
    d_entry: np.ndarray
    k_size: np.ndarray  # length of each column before scaling
    d_size: np.ndarray

    def aliased(self, column: int) -> bool:
        """Whether the coefficient of ``column`` depends on which columns were removed."""
        if column in self.removed:
            return True
        row = np.searchsorted(self.kept, column)
        return bool(np.any(np.abs(self.b[row]) > np.linalg.norm(self.R_inv[row]) * self.error))

    def moves(self, values: np.ndarray, columns: np.ndarray, root: np.ndarray) -> bool:
        """Whether ``values`` times the coefficients of ``columns`` depends on it, in any row.

        ``root`` is the square root of the weight of each row.
        """
        values = values * root[:, None]
        k = np.flatnonzero(np.isin(columns, self.kept))
        d = np.flatnonzero(np.isin(columns, self.removed))
        in_k = np.searchsorted(self.kept, columns[k])
        in_d = np.searchsorted(self.removed, columns[d])
        of_kept = values[:, k] / self.k_size[in_k]
        load = of_kept @ self.b[in_k] - (values[:, d] / self.d_size[in_d]) @ self.mix[in_d]
        reach = np.linalg.norm(of_kept @ self.R_inv[in_k], axis=1)
        entry = self.k_entry[in_k] @ np.abs(self.b[in_k]) + self.d_entry[in_d].sum(axis=0)
        bound = reach[:, None] * self.error + root[:, None] * entry
        return bool(np.any(np.abs(load) > bound))


def _removed_columns(
    coefs: np.ndarray,
    X: np.ndarray,
    raw: np.ndarray,
    weights: Optional[np.ndarray],
    demean_tol: float,
) -> Optional[_RemovedColumns]:
    """Ties of the columns without a coefficient; ``None`` if there are none.

    An error of norm ``e`` in ``d - K b`` moves a combination ``c'b`` by at most ``e`` times
    the norm of ``c'`` times the pseudo-inverse of ``K``. ``e`` adds up the residual found and
    the rounding of each column: 16 machine epsilons of ``raw`` (the largest absolute value it
    was computed from) and ``demean_tol`` of the column's own size.
    """
    eps = np.finfo(float).eps
    root = np.ones(X.shape[0]) if weights is None else np.sqrt(weights)
    present = np.linalg.norm(X * root[:, None], axis=0) > 0  # a zero column is tied to nothing
    kept = present & ~np.isnan(coefs)
    removed = np.flatnonzero(present & np.isnan(coefs))
    if len(removed) == 0:
        return None

    def _unit_columns(which: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Columns scaled to unit length, the error of each, of one entry, and the lengths."""
        Z = X[:, which] * root[:, None]
        largest = np.maximum(Z.max(axis=0), -Z.min(axis=0))
        norms = np.linalg.norm(Z, axis=0)
        Z /= norms
        entry = 16 * eps * raw[which] / norms
        error = entry * np.linalg.norm(root) + (demean_tol * largest * np.sqrt(X.shape[0]) / norms)
        return Z, error, entry, norms

    D, d_error, d_entry, d_size = _unit_columns(removed)
    kept_cols = np.flatnonzero(kept)
    K, k_error, k_entry, k_size = _unit_columns(kept_cols)
    Q, R = np.linalg.qr(K)
    R_inv = np.linalg.solve(R, np.eye(R.shape[0]))
    b = R_inv @ (Q.T @ D)
    # A tie can also run through several removed columns at once: each is then only
    # nearly a combination of the kept ones, and what is left over cancels between
    # them. The right singular vectors of what is left over are those combinations.
    left_over = D - K @ b
    if len(removed) > 1:
        mix = np.linalg.svd(np.linalg.qr(left_over, mode="r"))[2].T
        mix = np.hstack([np.eye(len(removed)), mix])
        b, left_over = b @ mix, left_over @ mix
        d_error, d_entry = d_error @ np.abs(mix), d_entry[:, None] * np.abs(mix)
    else:
        mix, d_entry = np.eye(1), d_entry[:, None]
    error = np.linalg.norm(left_over, axis=0) + d_error + k_error @ np.abs(b)
    return _RemovedColumns(
        kept_cols, removed, b, mix, R_inv, error, k_entry, d_entry, k_size, d_size
    )


def _cells_without_slopes(
    design: np.ndarray,
    raw_sizes: np.ndarray,
    stay: np.ndarray,
    X: np.ndarray,
    projected: np.ndarray,
    coefs: np.ndarray,
    coef_offset: int,
    n_cells: int,
    n_cov_interact: int,
    weights: Optional[np.ndarray],
    fixed_effects: Optional[np.ndarray],
    demean_tol: float,
) -> List[int]:
    """Cells of an OLS fit in which the effect of each single row is not identified.

    The average effect of a cell can be identified while the way the effect varies with the
    covariates is not. The fitted effects, and with them the sampling error of the covariate
    mean, then depend on which tied column has no coefficient. So the sum of the cell's
    covariate terms has to be estimable for every row of the cell (see ``_RemovedColumns``).

    ``design`` holds the cells, the cell x covariate terms and the other covariate terms,
    ``raw_sizes`` their sizes as in ``_require_cells_not_aliased`` and ``stay`` marks those
    that are in ``X``, the columns of the solve, from ``coef_offset`` on.
    ``projected`` is ``X`` before the columns that the fixed effects nearly span were set to
    zero: what is left of them can be tied to a term of a cell. ``fixed_effects``
    are the dummies that ``X`` was demeaned by, needed only if columns were left out.
    """
    # The columns left out before the solve are removed columns too
    root = np.ones(len(X)) if weights is None else np.sqrt(weights)
    others = design[:, ~stay]
    if fixed_effects is not None and others.shape[1]:
        F = fixed_effects * root[:, None]
        others = others - fixed_effects @ np.linalg.lstsq(F, others * root[:, None], rcond=None)[0]
    column_of = np.where(stay, coef_offset + np.cumsum(stay) - 1, X.shape[1] + np.cumsum(~stay) - 1)
    columns = np.hstack([projected, others])
    raw = np.abs(columns).max(axis=0, initial=1.0)
    raw[column_of] = raw_sizes
    # What the projection left of these is rounding (see _removed_columns): they say nothing
    # about a slope, whether or not the solver gave them a coefficient
    rounding = 16 * np.finfo(float).eps * raw * np.linalg.norm(root)
    absorbed = np.linalg.norm(columns * root[:, None], axis=0) <= rounding
    columns[:, absorbed] = 0.0
    coefs = np.append(coefs, np.full(others.shape[1], np.nan))
    ties = _removed_columns(coefs, columns, raw, weights, demean_tol)
    absorbed[: X.shape[1]] |= ~X.any(axis=0)
    noise = 16 * np.finfo(float).eps * raw

    found = []
    for k in range(n_cells):
        rows = np.flatnonzero((design[:, k] != 0) & (root > 0))
        terms = n_cells + k * n_cov_interact + np.arange(n_cov_interact)
        values, block = design[np.ix_(rows, terms)], column_of[terms]
        # An absorbed term has no tie
        if np.any((np.abs(values) > noise[block]) & absorbed[block]) or (
            ties is not None and ties.moves(values, block, root[rows])
        ):
            found.append(k)
    return found


def _require_cells_not_aliased(
    gt_keys: List[Tuple[Any, Any]],
    coefs: np.ndarray,
    X: np.ndarray,
    coef_offset: int,
    raw_sizes: np.ndarray,
    weights: Optional[np.ndarray],
    demean_tol: float = 0.0,
    n_cov_interact: int = 0,
    cohort_trends: bool = False,
) -> Optional[_RemovedColumns]:
    """Every treatment cell that was KEPT must still have one possible effect.

    Returns the ties of the removed columns, ``None`` if there are none.

    Rank reduction removes one column of each exact tie. When a covariate column
    is the one removed, every cell keeps a finite coefficient, but if the tie
    also runs through a cell, that coefficient depends on which column went.
    Measured on a balanced two-period panel with a true effect of 2: ``ATT = 2.0``
    or ``0.5``, both with SE 0.011, depending on the covariate's units.
    ``_require_complete_cell_set`` cannot see this, because no cell is missing.

    What has to be estimable (see ``_RemovedColumns``):

    - No covariate interactions (``n_cov_interact = 0``; every OLS fit): the cell
      coefficient. In a logit or Poisson fit it separates the counterfactual index
      from the observed one, which is always estimable.
    - Logit and Poisson with covariates: the counterfactual removes the cell coefficient plus the
      cell's covariate interactions from the index of each observation, so that
      sum has to be estimable for every observation of the cell.

    "Zero" is judged against the error of that number, not a fixed cutoff: a
    covariate with a large level loads weakly on a cell, and the tie is no less
    exact. ``raw_sizes`` is the largest absolute value of the covariate behind each
    column after ``coef_offset``, as it enters the design, over the rows of the column
    with positive weight, before any demeaning. A column that is only the rounding
    left by demeaning a constant therefore never counts. Not gated
    on ``rank_deficient_action``, as in ``_require_complete_cell_set``.
    """
    kept = ~np.isnan(coefs)
    n_cells = len(gt_keys)
    cells = np.arange(coef_offset, coef_offset + n_cells)
    if kept.all() or not kept[cells].all():
        return None  # nothing removed, or _require_complete_cell_set reports it
    root = np.ones(X.shape[0]) if weights is None else np.sqrt(weights)
    raw = np.abs(X).max(axis=0, initial=1.0)
    raw[coef_offset : coef_offset + len(raw_sizes)] = raw_sizes
    ties = _removed_columns(coefs, X, raw, weights, demean_tol)
    if ties is None:
        return None

    aliased = []
    for idx, cell in enumerate(cells):
        if n_cov_interact == 0:
            bad = ties.aliased(cell)
        else:
            first = coef_offset + n_cells + idx * n_cov_interact
            block = np.r_[cell, first : first + n_cov_interact]
            rows = np.flatnonzero((X[:, cell] != 0) & (root > 0))
            bad = ties.moves(X[np.ix_(rows, block)], block, root[rows])
        if bad:
            aliased.append(gt_keys[idx])
    if not aliased:
        return ties
    shown = ", ".join(f"({g}, {t})" for g, t in aliased[:8])
    more = f" (+{len(aliased) - 8} more)" if len(aliased) > 8 else ""
    if len(raw_sizes) == n_cells and not cohort_trends:
        raise ValueError(
            f"{len(aliased)} requested cohort-time cell(s) are not identified: "
            f"{shown}{more}. No comparison observations connect the periods before treatment "
            "with these cells, so their ATT(g, t) would depend on which cohort or period "
            "effect rank reduction removes. Each such cell needs comparison units that are "
            "observed in its period and in a period before treatment in which its cohort is "
            "observed (a chain of cohorts and periods can link the two). Add such "
            "observations or drop these cohorts or periods."
        )
    if len(raw_sizes) == n_cells:  # no covariates: the cohort trends are what is tied
        raise ValueError(
            f"cohort_trends=True: {len(aliased)} requested cohort-time cell(s) are not "
            f"identified: {shown}{more}. The linear trend of the cohort cannot be told apart "
            "from the period effects, and the ATT(g, t) are measured from that trend. A cohort "
            "needs at least two periods before treatment in which comparison units are "
            "observed too. Add such periods or use cohort_trends=False."
        )
    raise ValueError(
        f"{len(aliased)} requested cohort-time cell(s) are not identified: "
        f"{shown}{more}. The covariates and their interactions with cohort, "
        "period and treatment cell are jointly collinear with these cells, so "
        "their ATT(g, t) would depend on which covariate column rank reduction "
        "removes. Remove or replace a covariate. The usual causes are a covariate "
        "that varies only by period, one that is constant within each cohort in "
        "some period, and, with control_group='never_treated', one with a common "
        "time trend, such as age."
    )


def _require_estimable_overall_att(
    overall: Dict,
    gt_effects: Dict,
    anticipation: int,
    control_group: str,
) -> None:
    """Fail closed when a fit cannot produce a finite overall ATT.

    THE INVARIANT: a successful ``WooldridgeDiD.fit()`` either reports a finite
    overall ATT or raises explaining why it cannot. It must never hand back a
    result object whose headline number is NaN, which reads as a completed
    estimate and silently defeats any downstream aggregation or plot.

    This is the LAST line of defence, deliberately placed after the solve so it
    sees rank reduction. `fit()` also guards at BUILD time (no supported
    post-treatment cell), which fires earlier and gives a sharper message; that
    check cannot see coefficients dropped by QR, and the build-time notion of a
    treatment cell (``t >= g - anticipation``, every emitted cell) is WIDER than
    the aggregation's (``t >= g``, anticipation-window leads excluded per
    W2025), so neither check subsumes the other. Three distinct causes reach
    here, and each gets its own message rather than a generic "undefined":

    1. no cell survived the solve at all (collinear design),
    2. cells survived but all are pre-treatment / inside the anticipation
       window, so none contributes to the overall ATT,
    3. post-treatment cells survived but their coefficients are NaN.

    Raising is correct rather than warning: every one of these means the
    requested estimand does not exist in the fitted design (per the library's
    no-silent-NaN convention, ledger row ``M-124``).

    NOT every branch is a final answer. Cause (2) discards anticipation-window
    ATT(g, t) that ARE identified, and remains a STOPGAP with a follow-up row in
    ``TODO.md``. Cause (3) was a post-hoc stand-in for the comparison-support
    diagnostic, which the estimator now computes BEFORE the solve -- so it is
    reached only by what that filter cannot see (cohorts sharing no comparison
    period, covariate collinearity). Cause (1) and the zero-weight case are
    terminal.
    """
    if np.isfinite(overall.get("att", float("nan"))):
        return

    post = [(g, t) for (g, t) in gt_effects if t >= g]
    finite_post = [k for k in post if np.isfinite(gt_effects[k].get("att", float("nan")))]
    hint = (
        "Add a never-treated group, lengthen the post-treatment window, or "
        "reduce `anticipation`."
    )

    if not gt_effects:
        raise ValueError(
            "No treatment effect is identified: every cohort-time cell was "
            "removed from the design, so the overall ATT is undefined. This "
            "means the treatment cells are collinear with the absorbed "
            f"fixed effects even after unsupported periods were removed -- with "
            f"control_group={control_group!r}, this happens when the surviving "
            "cohorts share no comparison period, or when a supplied covariate is "
            f"collinear with the cells. {hint}"
        )
    if not post:
        raise ValueError(
            f"No cohort-time cell contributes to the overall ATT: all "
            f"{len(gt_effects)} estimated cell(s) fall before their cohort's "
            f"treatment period (t < g). With anticipation={anticipation}, cells "
            f"from t >= g - {anticipation} are ESTIMATED, but the overall ATT "
            "averages only t >= g (anticipation-window leads are excluded per "
            f"Wooldridge 2025), so no cohort is observed once treated. {hint} "
            "Per-cell ATT(g, t) for the anticipation window are available on a "
            "fit that also observes at least one t >= g cell."
        )
    if not finite_post:
        raise ValueError(
            f"The overall ATT is undefined: all {len(post)} post-treatment "
            "cell(s) have NaN coefficients, so nothing finite remains to "
            "average. Their columns were dropped as rank-deficient -- they are "
            "collinear with the absorbed fixed effects or with each other. "
            f"{hint}"
        )
    raise ValueError(
        "The overall ATT is undefined: the post-treatment cells carry zero "
        "total weight, so the weighted average has no denominator. Check for "
        "zero or missing survey weights on the treated observations."
    )


def _resolve_survey_for_wooldridge(survey_design, sample, cluster_ids, cluster_name):
    """Resolve survey design, inject cluster as PSU, recompute metadata.

    Shared helper for all three WooldridgeDiD sub-fitters.  Matches the
    resolution chain in DifferenceInDifferences.fit() (estimators.py:344-359).
    """
    from diff_diff.survey import (
        _inject_cluster_as_psu,
        _resolve_effective_cluster,
        _resolve_survey_for_fit,
        _warn_lonely_implicit_psu,
        compute_survey_metadata,
    )

    resolved, survey_weights, survey_weight_type, survey_metadata = _resolve_survey_for_fit(
        survey_design, sample
    )
    if resolved is not None and resolved.uses_replicate_variance:
        raise NotImplementedError(
            "WooldridgeDiD does not yet support replicate-weight variance. "
            "Use TSL (strata/PSU/FPC) instead."
        )
    if resolved is not None and resolved.weight_type != "pweight":
        raise ValueError(
            f"WooldridgeDiD survey support requires weight_type='pweight', "
            f"got '{resolved.weight_type}'. The survey variance math "
            f"assumes probability weights (pweight)."
        )
    if resolved is not None:
        effective_cluster = _resolve_effective_cluster(resolved, cluster_ids, cluster_name)
        if effective_cluster is not None:
            resolved = _inject_cluster_as_psu(resolved, effective_cluster)
            if resolved.psu is not None and survey_metadata is not None:
                raw_w = (
                    sample[survey_design.weights].values.astype(np.float64)
                    if survey_design.weights is not None
                    else np.ones(len(sample), dtype=np.float64)
                )
                survey_metadata = compute_survey_metadata(resolved, raw_w)
        # user -> fit -> _fit_<method> -> this function
        _warn_lonely_implicit_psu(resolved, stacklevel=6)
    df_inf = resolved.df_survey if resolved is not None else None
    return resolved, survey_weights, survey_weight_type, survey_metadata, df_inf


def _cohort_dummies(cohorts: pd.Series, weights: Optional[np.ndarray]) -> np.ndarray:
    """Dummies of the cohorts with a row of positive weight, without the first of them.

    Leaving out a cohort without such a row (never-treated units outside the domain) would
    make the rest add up to the intercept in the rows that enter the fit.
    """
    dummies = pd.get_dummies(cohorts)
    if weights is not None:
        dummies = dummies.loc[:, dummies.to_numpy()[weights > 0].any(axis=0)]
    return dummies.iloc[:, 1:].to_numpy(dtype=float)


def _suggest_nonlinear_method(outcome_values) -> Optional[str]:
    """Outcome-fit hint for ``WooldridgeDiD(method="ols")``.

    Return ``"logit"`` when the outcome support is binary (exactly ``{0, 1}``)
    or ``"poisson"`` when it is a non-negative integer count (>2 distinct
    values), else ``None``.

    OLS/Gaussian QMLE is a valid method for any response (Wooldridge 2023
    Table 1), but for binary / count outcomes a matching nonlinear model
    (logit / Poisson) is often the *more appropriate* specification: it imposes
    parallel trends on the link/index scale rather than in levels (level-PT can be
    unrealistic for such limited outcomes). In Wooldridge's (2023) simulations
    where that nonlinear mean holds, the linear model is less precise in every
    design and strongly biased in some of them. It rests on a *different identifying assumption* — which one
    fits depends on which parallel-trends restriction holds — so this is a
    recommended comparison, not a free upgrade and not a canonical-link
    requirement.

    Pure and non-fatal: non-numeric / all-non-finite / empty inputs return
    ``None`` rather than raising, so a fit that would otherwise succeed is
    never broken by the hint.
    """
    try:
        y = np.asarray(outcome_values, dtype=float)
    except (TypeError, ValueError):
        return None
    y = y[np.isfinite(y)]
    if y.size == 0:
        return None
    uniq = np.unique(y)
    # Binary: support is exactly {0, 1} (both present) -> Bernoulli QMLE (logit).
    if uniq.size == 2 and np.all((uniq == 0) | (uniq == 1)):
        return "logit"
    # Count: non-negative integers with >2 distinct values -> Poisson QMLE.
    if uniq.size > 2 and np.all(y >= 0) and np.all(y == np.floor(y)):
        return "poisson"
    return None


def _filter_sample(
    data: pd.DataFrame,
    unit: str,
    time: str,
    cohort: str,
    control_group: str,
    anticipation: int,
) -> pd.DataFrame:
    """Return the analysis sample following jwdid selection rules.

    All treated units keep ALL observations (pre- and post-treatment) for
    proper FE estimation. The control_group setting affects which additional
    control observations are included, AND the interaction matrix structure
    (see _build_interaction_matrix).
    """
    df = data.copy()

    treated_mask = df[cohort] > 0

    if control_group == "never_treated":
        control_mask = df[cohort] == 0
    else:  # not_yet_treated
        # Keep untreated-at-t observations for not-yet-treated units
        control_mask = (df[cohort] == 0) | (df[cohort] > df[time])

    return df[treated_mask | control_mask].copy()


def _find_disconnected_cells(
    unit_vals: np.ndarray,
    time_vals: np.ndarray,
    supported: np.ndarray,
    emitted_times: List[Any],
) -> List[Any]:
    """Return the emitted periods that are NOT identified against the reference.

    Per-period support says a cohort has *some* positive-weight observation at
    ``t``. That is NECESSARY but not SUFFICIENT: identification runs through the
    unit fixed effects, so what matters is whether the cell is CONNECTED to an
    unemitted period in the bipartite graph whose nodes are this cohort's units
    and periods (edge = a supported observation).

    Within any connected component, if EVERY period is emitted as a cell, those
    columns sum to the component's unit indicators over its own rows -- which the
    unit FE absorb -- so the block is rank-deficient and QR drops one of them,
    possibly a genuine post-treatment effect. That is issue #724's failure mode
    reached by a different route: the reference omission fixes the whole-cohort
    case, this covers the sub-cohort case.

    Concretely, on ``never_treated`` + OLS every period except the reference is
    emitted, so a component that does not contain the reference is doomed. Units
    observed at ``{2, 4}`` and others at ``{1, 5}`` give exactly that: ``ref=2``
    sits in the first component, and ``{1, 5}`` is a closed component whose two
    cells are collinear. Measured before this check: ``g4_t5`` silently dropped
    and ``att`` computed from the single surviving post cell.

    On ``not_yet_treated`` (and the nonlinear paths) pre-treatment periods are
    not emitted at all, so a component holding any pre-period is fine -- which is
    why the condition is "contains an unemitted period", not "contains the
    reference".

    Mirrors the ``spillover.py`` Omega_0 connectivity guard; scipy is already a
    hard dependency.
    """
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components

    if not emitted_times:
        return []

    uniq_units, unit_idx = np.unique(unit_vals[supported], return_inverse=True)
    uniq_times, time_idx = np.unique(time_vals[supported], return_inverse=True)
    n_u, n_t = len(uniq_units), len(uniq_times)
    if n_u == 0 or n_t == 0:
        return []

    # Bipartite adjacency: nodes 0..n_u-1 are units, n_u.. are periods.
    rows = np.concatenate([unit_idx, n_u + time_idx])
    cols = np.concatenate([n_u + time_idx, unit_idx])
    adj = csr_matrix(
        (np.ones(len(rows), dtype=np.int8), (rows, cols)),
        shape=(n_u + n_t, n_u + n_t),
    )
    _, labels = connected_components(adj, directed=False)
    time_labels = labels[n_u:]

    emitted_set = set(emitted_times)
    # A component is SAFE if it holds at least one period that is not emitted.
    safe = {int(lbl) for lbl, t in zip(time_labels, uniq_times) if t not in emitted_set}
    return [
        t for lbl, t in zip(time_labels, uniq_times) if t in emitted_set and int(lbl) not in safe
    ]


def _exclude_unidentified_cohorts(
    sample: pd.DataFrame,
    cohort: str,
    time: str,
    unidentified: List[Any],
    control_group: str,
) -> pd.DataFrame:
    """Drop cohorts with no ETWFE reference period, then re-check identification.

    A cohort with no observed period before ``g - anticipation`` has no
    reference cell, so none of its ATTs are identified. Its ROWS must go, not
    just its columns: ``_filter_sample`` retains every treated row, so a cohort
    left in the frame without cells joins the omitted baseline and its treatment
    effect loads onto the time fixed effects, biasing the cohorts that ARE
    identified.

    Removing rows can cascade — those observations may have been the
    not-yet-treated comparison for another cohort. On a ``{1, 3}`` panel over
    ``t=1..4`` with no never-treated group, excluding cohort 1 leaves cohort 3
    alone and every one of its cells collinear with the time FE, which produces
    an all-NaN fit rather than an error. So the surviving frame is re-checked
    here and fails closed, rather than deferring to a rank warning.
    """
    kept = sample[~sample[cohort].isin(unidentified)].copy()

    labels = ", ".join(str(g) for g in sorted(unidentified))
    warnings.warn(
        f"Cohort(s) {labels} have no pre-treatment period before treatment begins "
        f"(accounting for anticipation), so their ATT(g, t) are unidentified under "
        f"the ETWFE normalization (Wooldridge 2025, Eq. 6.1/6.4 use g-1 as the "
        f"omitted reference). Their observations are EXCLUDED from the estimation "
        f"sample -- retaining them would make a treated cohort part of the "
        f"comparison baseline. The surviving cohorts are therefore estimated on "
        f"this REDUCED sample, and their ATT(g, t) will differ from a fit that "
        f"retained the excluded rows (that difference is the bias being removed).",
        UserWarning,
        stacklevel=3,
    )

    surviving = sorted(g for g in kept[cohort].unique() if g > 0)
    has_never_treated = bool((kept[cohort] == 0).any())

    if not surviving:
        raise ValueError(
            f"Excluding unidentified cohort(s) {labels} leaves no treated cohort. "
            "Every treated cohort lacks a pre-treatment period, so no ATT is "
            "identified. Provide a panel with pre-treatment observations, or "
            "reduce `anticipation`."
        )
    if control_group == "not_yet_treated" and len(surviving) < 2 and not has_never_treated:
        raise ValueError(
            f"Excluding unidentified cohort(s) {labels} leaves a single treated "
            f"cohort ({surviving[0]}) with no never-treated group, so no "
            "comparison observations remain and its post-treatment cells are "
            "collinear with the time fixed effects. Add a never-treated group, "
            "or reduce `anticipation` so the excluded cohort(s) retain a "
            "reference period."
        )
    return kept


@dataclass
class InteractionDiagnostics:
    """What the interaction builder decided, for the caller to act on.

    The builder cannot drop rows — it returns a design matrix — so an
    unidentified cohort is reported here and ``fit()`` removes its observations.
    Retaining them would silently move a treated cohort into the comparison
    baseline (measured on ``mpdta`` at ``anticipation=1``: ATT(2006, 2006) moves
    0.0077, well past the 5e-3 this library treats as material).

    Attributes
    ----------
    references : dict
        ``{cohort: reference period}`` — the omitted ETWFE reference cell
        (W2025 Eq. 6.1/6.4), or ``None`` where the cohort has no pre-treatment
        support and is therefore unidentified.
    unidentified : list
        Cohorts with no reference period, in sorted order. ``fit()`` excludes
        their rows and warns by cohort.
    skipped_unobserved : list
        ``(g, t)`` pairs omitted because that cohort has no observation there.
        Emitting them would add identically-zero columns for QR to drop.
    disconnected : list
        ``(g, t)`` pairs that ARE observed but sit in a connected component of
        the cohort's (unit x period) support graph that contains no unemitted
        period -- so the component's cells sum to its unit indicators, which the
        unit fixed effects absorb. Aggregate per-period support does not imply
        identification; see ``_find_disconnected_cells``.
    """

    references: Dict[Any, Any]
    unidentified: List[Any]
    skipped_unobserved: List[Tuple[Any, Any]]
    disconnected: List[Tuple[Any, Any]]


def _compute_cell_support(
    cohort_vals: np.ndarray,
    time_vals: np.ndarray,
    weights: Optional[np.ndarray] = None,
) -> Set[Tuple[Any, Any]]:
    """The set of (cohort, period) cells carrying POSITIVE total weight.

    A cell "exists" only if it carries positive total weight. Survey weights
    scale the design by sqrt(w) (`solve_ols`), so a cell whose rows all carry
    zero pweight is absent from the effective regression even though its rows
    are present in the frame - and a reference chosen from raw presence would
    then omit nothing, leaving the cohort's block spanning the absorbed cohort
    dummy and QR free to drop a real post-treatment cell (issue #724 again,
    this time on the survey path). Weight NORMALIZATION is multiplicative, so
    a raw zero stays zero and reading the pre-resolution column here is
    equivalent FOR ZEROS -- which is the whole of what that argument covers.
    It says nothing about NaN / negative / Inf, and `nansum` would read those
    cells as unsupported, silently reshaping the sample. `fit()` therefore
    runs `survey.validate_raw_weights` on the raw column before it reaches
    this function, so by here the vector is finite and non-negative.

    Computed ONCE by grouped accumulation rather than per (g, t). The naive
    form allocated an n-row boolean mask for every cohort-period pair during
    reference selection and again while building columns -- O(n*G*T) on top of
    the matrix construction, material on large staggered panels (codex R7).
    `nan_to_num` reproduces the previous `np.nansum` semantics: a NaN weight
    contributes 0 rather than poisoning the cell's total. (`fit()` rejects NaN
    weights upstream; direct callers of this function may still pass them.)
    """
    totals = (
        pd.Series(
            np.ones(len(cohort_vals))
            if weights is None
            else np.nan_to_num(np.asarray(weights, dtype=float), nan=0.0)
        )
        .groupby([pd.Series(cohort_vals), pd.Series(time_vals)], sort=False)
        .sum()
    )
    return {key for key, total in totals.items() if total > 0}


def _compute_references(
    groups: List[Any],
    cohort_vals: np.ndarray,
    time_vals: np.ndarray,
    anticipation: int,
    supported: Set[Tuple[Any, Any]],
) -> Dict[Any, Any]:
    """Per-cohort ETWFE reference period, or ``None`` when unidentified.

    W2025 Eq. 6.1/6.4: the ``g-1`` cell is EXCLUDED so it serves as the
    reference. Computed over each cohort's OWN observed support, never the
    panel-wide period list: a cohort unobserved at the globally-latest
    pre-period would otherwise have an all-zero column omitted, leaving its
    cell block spanning the unit-FE-absorbed cohort dummy and letting QR drop
    an arbitrary -- possibly post-treatment -- cell instead (issue #724).
    ``None`` marks a cohort with no pre-treatment support at all, whose ATTs
    are unidentified; the caller excludes it.

    Callable on the PRE-filter frame so `fit()` can detect a reference that
    moves when unsupported periods are dropped (branch 1) or assert that none
    can move (branch 2).
    """
    references: Dict[Any, Any] = {}
    for g in groups:
        observed = np.unique(time_vals[cohort_vals == g])
        # latest SUPPORTED pre-period, not merely the latest observed one
        pre = [t for t in observed if t < g - anticipation and (g, t) in supported]
        references[g] = max(pre) if pre else None
    return references


def _cells_derived_groups(gt_effects: Dict) -> List[Any]:
    """Cohorts carrying at least one ESTIMATED cell, for results metadata.

    Distinct from the fit-level ``groups`` list, which is the cohorts PRESENT in
    the estimation frame. The two diverge whenever a cohort is retained purely
    as a control: cohort ``G_max`` on an all-eventually-treated panel receives
    no cells by the W2025 Section 5.4 normalization, and a cohort can lose every
    row to comparison-support filtering. Reporting either as an estimated cohort
    produces the "phantom zero-member cohort" the results contract forbids
    (``set(results.groups) == {g for (g, t) in group_time_effects}``).

    Use for ``results.groups`` and ``_n_g_per_cohort`` ONLY. The design-side
    readers of ``groups`` -- the covariate block (``D_g × X``) and the cohort-trend block -- require the PRESENT list and leave
    out the last cohort themselves when there are no never-treated rows.
    """
    return sorted({g for (g, _t) in gt_effects})


def _build_interaction_matrix(
    data: pd.DataFrame,
    cohort: str,
    time: str,
    anticipation: int,
    control_group: str = "not_yet_treated",
    method: str = "ols",
    weights: Optional[np.ndarray] = None,
    unit: Optional[str] = None,
) -> Tuple[np.ndarray, List[str], List[Tuple[Any, Any]], "InteractionDiagnostics"]:
    """Build the saturated cohort×time interaction design matrix.

    For ``not_yet_treated``: only post-treatment cells (t >= g - anticipation).
    Pre-treatment obs from treated units sit in the regression baseline alongside
    not-yet-treated controls.

    For ``never_treated`` + OLS: every (g, t) pair for each treated cohort
    EXCEPT its reference cell ``ref(g)`` (see below). This "absorbs"
    pre-treatment obs from treated units into their own indicators so they do
    not serve as implicit controls in the baseline. Only never-treated
    observations and the omitted reference cells remain in the baseline.
    Pre-treatment coefficients (t < g) serve as placebo/pre-trend tests.

    For ``never_treated`` + nonlinear (logit/Poisson): post-treatment cells only.
    Nonlinear paths use explicit cohort + time dummies (not within-transformation),
    so including all (g, t) cells would create exact collinearity between each
    cohort dummy and the sum of its cell indicators.

    Returns
    -------
    X_int : (n, n_cells) binary indicator matrix
    col_names : list of string labels "g{g}_t{t}"
    gt_keys : list of (g, t) tuples in same column order
    """
    groups = sorted(g for g in data[cohort].unique() if g > 0)
    times = sorted(data[time].unique())
    cohort_vals = data[cohort].values
    time_vals = data[time].values

    # OLS + never_treated: all (g,t) pairs (placebo via within-transform FE)
    # Nonlinear + never_treated: post-treatment only (avoids cohort dummy collinearity)
    # not_yet_treated: post-treatment only (always)
    include_pre = control_group == "never_treated" and method == "ols"

    # Cell support and per-cohort references live in module-level helpers so
    # `fit()` can compute both on the PRE-filter frame (comparison-support
    # filtering needs the references before this matrix is built).
    _supported_pairs = _compute_cell_support(cohort_vals, time_vals, weights)

    def _cell_supported(g: Any, t: Any) -> bool:
        return (g, t) in _supported_pairs

    references = _compute_references(groups, cohort_vals, time_vals, anticipation, _supported_pairs)

    cols = []
    col_names = []
    gt_keys = []
    skipped_unobserved: List[Tuple[Any, Any]] = []

    for g in groups:
        if references[g] is None:
            # Unidentified cohort: emit nothing. The caller drops its rows too —
            # retaining them would silently make a treated cohort part of the
            # comparison baseline.
            continue
        for t in times:
            if not (include_pre or t >= g - anticipation):
                continue
            if t == references[g]:
                continue  # the omitted reference cell
            if not _cell_supported(g, t):
                # An identically-zero column: QR would drop it with a generic
                # rank warning. Skip it and report the pair instead.
                skipped_unobserved.append((g, t))
                continue
            indicator = ((cohort_vals == g) & (time_vals == t)).astype(float)
            cols.append(indicator)
            col_names.append(f"g{g}_t{t}")
            gt_keys.append((g, t))

    unidentified = [g for g in groups if references[g] is None]

    # Per-period support is necessary but NOT sufficient: identification runs
    # through the unit FE, so each emitted cell must be connected to an
    # unemitted period within its cohort's support graph. Requires unit
    # identity, which only `fit()` supplies -- direct callers that omit `unit`
    # (tests exercising column layout) skip the check.
    disconnected: List[Tuple[Any, Any]] = []
    # OLS ONLY. The condition is collinearity with ABSORBED UNIT FIXED EFFECTS,
    # and only the OLS path within-transforms them away. logit/Poisson use
    # explicit cohort + time dummies with no unit FE, so nothing absorbs a
    # component's cell block and such designs are full rank -- applying the
    # check there rejects valid fits (codex R9). Verified: a cohort whose
    # pre-period units are disjoint from its post-period units is correctly
    # refused under OLS and fits cleanly under logit and Poisson.
    if unit is not None and method == "ols":
        unit_vals = data[unit].values
        for g in groups:
            if references[g] is None:
                continue
            emitted_g = [t for (gg, t) in gt_keys if gg == g]
            if not emitted_g:
                continue
            in_cohort = cohort_vals == g
            if weights is None:
                supported_rows = in_cohort
            else:
                w = np.nan_to_num(np.asarray(weights, dtype=float), nan=0.0)
                supported_rows = in_cohort & (w > 0)
            bad_times = _find_disconnected_cells(unit_vals, time_vals, supported_rows, emitted_g)
            disconnected.extend((g, t) for t in bad_times)

    if not cols:
        return (
            np.empty((len(data), 0)),
            [],
            [],
            InteractionDiagnostics(references, unidentified, skipped_unobserved, disconnected),
        )
    return (
        np.column_stack(cols),
        col_names,
        gt_keys,
        InteractionDiagnostics(references, unidentified, skipped_unobserved, disconnected),
    )


def _center_within_cells(
    X: np.ndarray,
    cohort_vals: np.ndarray,
    time_vals: np.ndarray,
    weights: Optional[np.ndarray] = None,
) -> np.ndarray:
    """``X`` minus its cohort-by-period means (W2025 Eqs. 10.2-10.3).

    With ``weights`` the means are weighted ones over the rows with a positive
    weight, so a zero-weight row cannot move them. A cell without any positive
    weight is left as it is: it does not enter the weighted regression.
    """
    X = X.astype(float)
    keys = [cohort_vals, time_vals]
    if weights is None:
        return X - pd.DataFrame(X).groupby(keys).transform("mean").to_numpy()
    counted = weights > 0
    w = np.where(counted, weights, 0.0)
    total = pd.Series(w).groupby(keys).transform("sum").to_numpy()
    weighted = pd.DataFrame(np.where(counted[:, None], X, 0.0) * w[:, None])
    summed = weighted.groupby(keys).transform("sum").to_numpy()
    return X - summed / np.where(total > 0, total, 1.0)[:, None]


class WooldridgeDiD(BaseEstimator):
    """Extended Two-Way Fixed Effects (ETWFE) DiD estimator.

    Implements the Wooldridge (2025) saturated cohort×time regression
    (*Empirical Economics* 69(5), 2545-2587; DOI
    10.1007/s00181-025-02807-z) and Wooldridge (2023) nonlinear
    extensions (logit, Poisson). Produces all four ``jwdid_estat``
    aggregation types: simple, group, calendar, event. Opt-in surfaces
    include paper W2025 Section 7 cohort-share aggregation
    (``aggregate(weights="cohort_share")``, Eqs. 7.4 + 7.6) and paper
    W2025 Section 8 heterogeneous cohort-specific linear trends
    (``cohort_trends=True``, Eq. 8.1; OLS path only).

    Parameters
    ----------
    method : {"ols", "logit", "poisson"}
        Estimation method. ``"ols"`` is the linear baseline — valid for any
        response (Wooldridge 2023) and the usual choice for continuous outcomes;
        ``"logit"`` for binary or fractional outcomes; ``"poisson"`` for count
        data. When ``method="ols"`` is used on a binary (``{0, 1}``) or
        non-negative integer-count outcome, a ``UserWarning`` notes that a
        matching nonlinear model (logit / Poisson) is often the *more
        appropriate* specification — it imposes parallel trends on the link
        scale rather than in levels. In Wooldridge's (2023) simulations where
        the nonlinear mean holds, the linear model is less precise in every
        design and strongly biased in some of them. It rests on a different identifying assumption
        than linear OLS, so it is a recommended comparison, not an automatic
        switch; suppress via ``warnings.filterwarnings``.
    control_group : {"not_yet_treated", "never_treated"}
        Which units serve as the comparison group.  "not_yet_treated" (jwdid
        default) uses all untreated observations at each time period.

        "never_treated" restricts the comparison pool to never-treated units
        ON THE OLS PATH ONLY, where every ``(g, t)`` cell except each cohort's
        reference is emitted, so treated units' pre-treatment rows sit in their
        own indicators rather than the baseline.  On the **nonlinear** paths
        (``method="logit"`` / ``"poisson"``) only post-treatment cells are
        emitted -- including all cells would make each cohort dummy collinear
        with the sum of its own indicators -- so treated units' pre-treatment
        rows ARE part of the identifying comparison there, exactly as under
        ``"not_yet_treated"``.  This asymmetry is structural; see the REGISTRY
        note.  Note that ``n_control_units`` counts
        never-treated UNITS on this setting regardless of method, so on the
        nonlinear paths it under-reports the rows actually doing the
        comparison.
    anticipation : int
        Number of periods before treatment onset to include as treatment cells
        (anticipation effects).  0 means no anticipation.  Must be a
        non-negative integer; ``bool`` is rejected.
    demean_covariates : bool
        If True (jwdid default), the covariates in the treatment interactions
        are centred at their mean in each cohort×period cell (the survey-weighted
        mean with ``survey_design``), so that an OLS cell coefficient is the average
        effect in the cell. The covariates themselves enter the regression as they
        are. With False the interactions of an OLS fit use the raw covariates too:
        a cell coefficient is then the effect at a covariate value of 0. Logit and
        Poisson effects are averages over the observations of the cell and do not
        depend on this setting.
    alpha : float
        Significance level for confidence intervals.
    cluster : str, None or False
        Column name to use for cluster-robust SEs.  Defaults to the ``unit``
        identifier passed to ``fit()``. ``False`` switches the clustering off
        explicitly: the plain heteroskedasticity-robust
        sandwich on the OLS arms (within-transform hc1 carries the
        absorbed-FE full-K rescale; residual-df t inference) and the plain
        QMLE sandwich on the logit/poisson arms; rejected with
        ``n_bootstrap > 0`` (the multiplier bootstrap draws at the cluster)
        and with ``vcov_type="hc2_bm"`` (cluster-only Bell-McCaffrey DOF).
        Column labels must be ``str``.
    n_bootstrap : int
        Number of bootstrap replications.  0 disables bootstrap.
    bootstrap_weights : {"rademacher", "webb", "mammen"}
        Bootstrap weight distribution.
    seed : int or None
        Random seed for reproducibility.
    rank_deficient_action : {"warn", "error", "silent"}
        How to handle rank-deficient design matrices. It does not apply to
        few events per variable in a logit fit of a 0/1 outcome, which always
        only warn.
    vcov_type : {"classical", "hc1", "hc2", "hc2_bm", "conley"}, default "hc1"
        Variance-covariance family for the analytical sandwich, OLS path only.
        ``hc1`` (default) is the CR1 Liang-Zeger cluster-robust sandwich via
        the within-transform path. ``hc2_bm``
        auto-routes to a full-dummy saturated design (intercept + treatment
        cells + unit dummies + time dummies) — FWL preserves cohort coefficients
        but NOT the hat matrix, so HC2 leverage and Bell-McCaffrey Satterthwaite
        DOF must be computed on the full FE projection (matches
        ``clubSandwich::vcovCR(lm(...), type="CR2") + coef_test()$df_Satt``;
        with covariates, the SE also has the sampling error of their means).
        ``classical`` / ``hc2`` are supported via the same full-dummy route AND
        an auto-drop of the unit auto-cluster (one-way families don't compose
        with cluster_ids per the linalg validator). Explicit ``cluster="X"`` +
        one-way ``vcov_type`` raises at the validator. ``"conley"`` (Conley 1999
        spatial-HAC) threads the ``conley_*`` params through ``solve_ols`` on the
        within-transform design (``conley_lag_cutoff=0`` = within-period spatial only;
        ``>0`` adds within-unit Bartlett serial — the panel-aware path, not pooled
        cross-sectional, since ``conley_time`` / ``conley_unit`` are always supplied); the
        unit auto-cluster is dropped (an explicit ``cluster=`` enables the
        spatial+cluster product kernel) and ``survey_design=`` / ``weights`` /
        ``n_bootstrap>0`` are rejected. Conley is OLS-path-only; it routes
        through the full-dummy design when ``cohort_trends=True`` (same as the
        other full-dummy families), and its vcov flows through
        ``aggregate("group"|"calendar"|"event")``.

        ``method`` in ``{"logit","poisson"}`` + ``vcov_type != "hc1"`` is
        REJECTED at ``__init__``: the GLM QMLE sandwich path uses pseudo-
        residuals, and CR2-BM composition with QMLE on canonical-link pseudo-
        residuals is not supported. Survey
        designs combined with ``vcov_type != "hc1"`` raise
        ``NotImplementedError`` at ``fit()`` because the survey TSL / replicate-
        refit variance overrides the analytical sandwich.
    cohort_trends : bool, default False
        When True, adds linear ``dg_i · t`` cohort-specific trend
        interactions to the design matrix per paper W2025 Section 8 /
        Eq. 8.1. Under a heterogeneous-trends DGP this recovers ``τ``
        even when parallel trends fails (paper Section 8.3). OLS-path
        only: ``cohort_trends=True`` + ``method ∈ {"logit","poisson"}``
        raises ``NotImplementedError`` at ``__init__``. Auto-routes to
        the full-dummy design regardless of ``vcov_type`` (matching the
        absorb→fixed_effects auto-route). Each cohort that RECEIVES a
        trend column must have ≥ 2 observed pre-periods in the final
        analysis sample for ``dg_i · t`` to be separately identified
        from cohort + time FE; ``fit()`` raises ``ValueError``
        otherwise. The check runs after comparison-support filtering and
        unidentified-cohort exclusion, and skips the last cohort on
        all-eventually-treated panels because that cohort gets no trend
        column. On such panels the last cohort's trend column is dropped
        per paper Section 5.4, matching the cell-level normalization
        applied to the design, so ``cohort_trend_coefs`` carries ``G-1``
        entries. ``cohort_trends=True`` + ``survey_design`` raises
        ``NotImplementedError`` at ``fit()``.
        ``cohort_trends=True`` + ``control_group="never_treated"``
        also raises ``NotImplementedError`` at ``fit()``. The
        OLS + never_treated branch emits the ``(g, t)`` placebo cell
        dummies (paper Section 4.4 placebo coverage) minus each cohort's
        reference cell, and the appended ``dg_i · t`` trend columns are
        still spanned — jointly by those cells and the unit fixed effects,
        which absorb ``1{cohort=g}`` and so recover the omitted reference.
        The Section 8 trend specification is therefore unidentified on this
        branch. Use ``control_group="not_yet_treated"`` (the default) for
        the cohort_trends surface.
    df_convention : {"residual", "cluster", "normal"}, default "cluster"
        Degrees-of-freedom convention for the OLS analytical t/p/CI (per-cell
        and aggregated). ``"cluster"`` (default) uses the Stata/fixest cluster
        df ``G − 1`` on hc1-clustered fits (inert on one-way and conley
        families); ``"residual"`` uses the fitted residual df (``n − rank(X)``
        on the classical/hc2 arms); ``"normal"`` deliberately uses
        normal-theory z at the fallback level. Survey design df and hc2_bm Bell-McCaffrey DOF
        always take precedence; the logit/poisson arms are knob-independent
        (survey df or normal theory — an explicitly non-default value warns
        at fit time).

        .. versionchanged:: 4.0
           The default changed from ``"residual"`` to ``"cluster"``; pass
           ``df_convention="residual"`` to reproduce 3.x OLS inference.
    unsupported_period_action : {"drop", "error"}, default "drop"
        How to handle periods lacking the required comparison support.
        ``"drop"`` removes those periods before estimation and warns;
        ``"error"`` raises ``ValueError`` before removing them. Support
        requires a positive-weight never-treated observation on OLS with
        ``control_group="never_treated"``; other paths also admit observations
        before ``g - anticipation``. This policy is independent of
        ``rank_deficient_action`` and does not control unidentified-cohort
        exclusion. With ``survey_design``, ``"drop"`` still raises
        ``NotImplementedError`` if periods would be removed, because survey
        domain estimation is not supported; ``"error"`` raises ``ValueError``
        after the existing pre-filter configuration, cohort, and survey-design
        checks. Later validation (including covariate columns, nonlinear
        outcomes, and some explicit cluster columns) is not preflighted: an
        unsupported-period refusal can precede those input errors.
    cohort_shares : {"estimated", "fixed"}, default "estimated"
        Whether the standard errors of averages over cells (the overall ATT and
        ``aggregate()``) include the sampling error of the cell and cohort sizes
        that weigh them. ``"estimated"`` includes it (Wooldridge 2025, Section
        7). ``"fixed"`` takes the weights as known, as R's ``etwfe``
        does. When effects differ between cohorts, the two give different standard errors, and those with
        ``"fixed"`` do not describe the uncertainty about the population
        effect. The estimates, and the standard errors of the cells, do not
        depend on it.
    """

    def __init__(
        self,
        method: str = "ols",
        control_group: str = "not_yet_treated",
        anticipation: int = 0,
        demean_covariates: bool = True,
        alpha: float = 0.05,
        cluster: ClusterArg = None,
        n_bootstrap: int = 0,
        bootstrap_weights: str = "rademacher",
        seed: Optional[int] = None,
        rank_deficient_action: str = "warn",
        vcov_type: str = "hc1",
        cohort_trends: bool = False,
        conley_coords: Optional[Tuple[str, str]] = None,
        conley_cutoff_km: Optional[float] = None,
        conley_metric: str = "haversine",
        conley_kernel: str = "bartlett",
        conley_lag_cutoff: Optional[int] = None,
        df_convention: str = "cluster",
        unsupported_period_action: str = "drop",
        cohort_shares: str = "estimated",
    ) -> None:
        self._validate_constructor_args(
            method=method,
            control_group=control_group,
            bootstrap_weights=bootstrap_weights,
            vcov_type=vcov_type,
            cohort_trends=cohort_trends,
            df_convention=df_convention,
        )

        self.method = method
        self.control_group = control_group
        self.anticipation = validate_anticipation(anticipation)
        self.demean_covariates = demean_covariates
        self.alpha = alpha
        self.cluster = validate_cluster(cluster)
        validate_n_bootstrap(n_bootstrap)
        self.n_bootstrap = n_bootstrap
        self.bootstrap_weights = bootstrap_weights
        self.seed = seed
        self.rank_deficient_action = rank_deficient_action
        self.vcov_type = vcov_type
        self.cohort_trends = cohort_trends
        self.conley_coords = conley_coords
        self.conley_cutoff_km = conley_cutoff_km
        self.conley_metric = conley_metric
        self.conley_kernel = conley_kernel
        self.conley_lag_cutoff = conley_lag_cutoff
        self.df_convention = df_convention
        if cohort_shares not in ("estimated", "fixed"):
            raise ValueError(f"cohort_shares must be 'estimated' or 'fixed', got {cohort_shares!r}")
        self.cohort_shares = cohort_shares
        self._validate_unsupported_period_action(unsupported_period_action)
        self.unsupported_period_action = unsupported_period_action
        # Track whether the user explicitly opted out of the "hc1" default.
        # The auto-cluster-at-unit default in `_fit_ols` is suppressed only
        # when the user explicitly opts into a one-way family (``hc2``,
        # ``classical``). ``hc1`` and ``hc2_bm`` preserve the auto-cluster
        # (route to CR1 / CR2 Bell-McCaffrey at unit respectively). Mirrors
        # the SunAbraham PR #472 pattern at ``sun_abraham.py:572``.
        self._vcov_type_explicit = vcov_type != "hc1"

        self.is_fitted_: bool = False
        self._results: Optional[WooldridgeDiDResults] = None

    @staticmethod
    def _validate_unsupported_period_action(value: str) -> None:
        """Validate the period policy without coercing non-string values."""
        if not isinstance(value, str) or value not in ("drop", "error"):
            raise ValueError(f"unsupported_period_action must be 'drop' or 'error', got {value!r}")

    @staticmethod
    def _validate_constructor_args(
        *,
        method: str,
        control_group: str,
        bootstrap_weights: str,
        vcov_type: str,
        cohort_trends: bool = False,
        df_convention: str = "cluster",
    ) -> None:
        """Shared validation for both ``__init__`` and ``set_params``.

        Catches the input-contract surface (allowed sets, ranges, and the
        ``method`` × ``vcov_type`` interaction) without depending on instance
        state, so ``set_params`` can re-run it after mutation.
        """
        if method not in _VALID_METHODS:
            raise ValueError(f"method must be one of {_VALID_METHODS}, got {method!r}")
        if control_group not in _VALID_CONTROL_GROUPS:
            raise ValueError(
                f"control_group must be one of {_VALID_CONTROL_GROUPS}, got {control_group!r}"
            )
        if bootstrap_weights not in _VALID_BOOTSTRAP_WEIGHTS:
            raise ValueError(
                f"bootstrap_weights must be one of {_VALID_BOOTSTRAP_WEIGHTS}, "
                f"got {bootstrap_weights!r}"
            )
        if vcov_type not in ("classical", "hc1", "hc2", "hc2_bm", "conley"):
            raise ValueError(
                f"vcov_type must be one of "
                f"{{'classical','hc1','hc2','hc2_bm','conley'}}; got '{vcov_type}'"
            )
        validate_df_convention(df_convention)
        if method != "ols" and vcov_type != "hc1":
            raise NotImplementedError(
                f"WooldridgeDiD(method={method!r}, vcov_type={vcov_type!r}) is "
                "not yet supported. The logit / poisson paths use a QMLE "
                "sandwich with pseudo-residuals (probs*(1-probs) or mu_hat "
                "weights); composing HC2 leverage and Bell-McCaffrey "
                "Satterthwaite DOF with QMLE on canonical-link pseudo-"
                "residuals needs derivation + R parity against "
                "clubSandwich::vcovCR(glm(...)). "
                "Use vcov_type='hc1' (default) for non-OLS methods."
            )
        if cohort_trends and method != "ols":
            raise NotImplementedError(
                f"WooldridgeDiD(method={method!r}, cohort_trends=True) is "
                f"not supported. Paper W2025 Section 8 / Eq. 8.1 specifies "
                f"heterogeneous cohort-specific linear trends `dg_i · t` "
                f"only for the OLS path (Eq. 5.3 POLS); the paper does not "
                f"extend Section 8 to logit / Poisson. Set "
                f"cohort_trends=False or use method='ols'."
            )

    @property
    def results_(self) -> WooldridgeDiDResults:
        if not self.is_fitted_:
            raise RuntimeError("Call fit() before accessing results_")
        return self._results

    # get_params/set_params come from BaseEstimator.
    _DERIVED_CONFIG_ATTRS = ("_vcov_type_explicit",)

    def fit(
        self,
        data: pd.DataFrame,
        outcome: str,
        unit: str,
        time: str,
        first_treat: str,
        exovar: Optional[List[str]] = None,
        xtvar: Optional[List[str]] = None,
        xgvar: Optional[List[str]] = None,
        survey_design=None,
    ) -> WooldridgeDiDResults:
        """Fit the ETWFE model.  See class docstring for parameter details.

        Parameters
        ----------
        data : DataFrame with panel data (long format)
        outcome : outcome column name
        unit : unit identifier column
        time : time period column
        first_treat : first treatment period column (0 or inf = never treated)
        exovar : time-invariant covariates
        xtvar : time-varying covariates
        xgvar : covariates whose slope differs by cohort. All three types get the
                same terms: the covariate and its interactions with the cohorts,
                the periods and the treatment cells. A covariate that varies over
                time, under any of the three, must not be affected by the treatment
                (W2025 Eq. 10.1), and in OLS fits must be strictly exogenous given
                the unit effects; otherwise the effects have no causal
                interpretation.
                Standard errors account for the covariates within each cell being a
                sample, except with ``vcov_type="classical"``, which takes them as
                fixed, and in OLS fits with ``demean_covariates=False``, whose effects
                are those at covariate values of 0. Averages over cells take the
                realized cell weights as given. With ``"hc2"``, ``"conley"``, ``cluster=False`` or
                a survey design without a PSU they can still be too small for averages
                over cells. If the data do not identify how the effect varies with the
                covariates in a cell, OLS fits that include this part keep the ATT with
                NaN inference and a warning; logit and Poisson raise a ``ValueError``.
        survey_design : SurveyDesign, optional
            Survey design specification for complex survey data.  Supports
            stratified, clustered, and weighted designs via Taylor Series
            Linearization (TSL).  Replicate-weight designs raise
            ``NotImplementedError``.

        Raises
        ------
        ValueError
            On invalid input or an unidentified design. With ``method="logit"`` or
            ``method="poisson"``, also when the fit does not converge. With
            ``method="poisson"``, also when every outcome is zero, when the data carry
            almost no information about a coefficient, and when groups of observations with
            only zero outcomes leave a cell's counterfactual unidentified (the message names
            the cells) or rounding could decide whether they do. The second
            can refuse a cell that is identified. Near ties whose estimated rounding error is
            at most ``1e-10`` are taken as ties instead of raising.
        """
        # Fit-time re-check: __init__ and set_params validate eagerly, so
        # this only catches DIRECT attribute mutation (est.anticipation = ...)
        # — an out-of-domain value silently changes the ESTIMAND. The
        # assignment also re-normalizes a mutated numpy scalar to int.
        self.anticipation = validate_anticipation(self.anticipation)
        self._validate_unsupported_period_action(self.unsupported_period_action)
        # Fit-time re-check of the shared cluster contract (str | None | False,
        # [M-155]): __init__ and set_params validate eagerly, so this only
        # catches DIRECT attribute mutation. `False` is normalized to None
        # locally so it never reaches a column lookup ([M-080]).
        validate_cluster(self.cluster)
        user_cluster = None if self.cluster is False else self.cluster

        # Input contract (docs/input-contract.md): one shared entry check.
        data = _input_boundary.check_inputs(
            data,
            owner=type(self).__name__,
            outcome=outcome,
            labels=(time, first_treat),
            key_columns=(unit, time),
            unit=unit,
            covariates=_input_boundary.joined_names(exovar, xtvar, xgvar),
            covariate_arguments={"exovar": exovar, "xtvar": xtvar, "xgvar": xgvar},
            level_note=(
                "With demean_covariates=False the effects are those at a covariate value of 0, "
                "so a shift changes which value that is."
                if self.method == "ols" and not self.demean_covariates
                else ""
            ),
            survey_design=survey_design,
        )

        df = data.copy()
        # +inf marks never-treated units too (IC-15); everything below reads 0. In a
        # column of its own, since the caller's may also name the clusters or PSUs;
        # the random name can neither replace a caller's column nor stand in for one.
        cohort = f"_cohort_{uuid.uuid4().hex}"
        df[cohort] = df[first_treat].replace(np.inf, 0)

        # 0a. Validate cohort is time-invariant within unit
        cohort_per_unit = df.groupby(unit)[cohort].nunique()
        bad_units = cohort_per_unit[cohort_per_unit > 1]
        if len(bad_units) > 0:
            example = bad_units.index[0]
            raise ValueError(
                f"Cohort column '{first_treat}' is not time-invariant within unit. "
                f"Unit {example!r} has {int(bad_units.iloc[0])} distinct cohort "
                f"values. The cohort column must be constant within each unit."
            )

        # 0b. Reject bootstrap for nonlinear methods (not implemented)
        if self.n_bootstrap > 0 and self.method != "ols":
            raise ValueError(
                f"Bootstrap inference is only supported for method='ols'. "
                f"Got method={self.method!r} with n_bootstrap={self.n_bootstrap}. "
                f"Set n_bootstrap=0 for analytic SEs."
            )

        # 0c. Reject bootstrap + survey (no survey-aware bootstrap variant)
        if self.n_bootstrap > 0 and survey_design is not None:
            raise ValueError(
                "Bootstrap inference is not supported with survey_design. "
                "Set n_bootstrap=0 for analytic survey SEs."
            )

        # 0d.i Reject cohort_trends=True + survey_design. The cohort_trends
        # path auto-routes to the full-dummy design (regardless of
        # vcov_type) to keep the math closure verified against PR #483's
        # R-parity goldens; the survey TSL machinery hasn't yet been
        # validated under the full-dummy + dg_i · t composition. Use
        # cohort_trends=False on survey designs (the default) or wait
        # for the deferred follow-up.
        if survey_design is not None and self.cohort_trends:
            raise NotImplementedError(
                "WooldridgeDiD(cohort_trends=True) with survey_design is "
                "not yet supported: the cohort_trends path auto-routes to "
                "a full-dummy design with `dg_i · t` interactions whose "
                "composition with the survey TSL variance has not been "
                "validated against R-parity goldens. Use "
                "cohort_trends=False (default) for survey designs."
            )

        # 0d.ii Reject cohort_trends=True + control_group="never_treated".
        # The OLS + never_treated branch (paper W2025 Section 4.4 / library
        # ``_build_interaction_matrix`` ``include_pre=True``) emits the
        # ``(g, t)`` cells for each treated cohort as treatment-cell
        # indicator dummies — including pre-treatment placebo cells —
        # minus each cohort's reference cell. For any treated cohort,
        # ``dg_i · t = Σ_t t · 1{cohort=g, time=t}`` is still spanned:
        # the emitted cells cover every t except ``ref(g)``, and the unit
        # FE absorbs ``1{cohort=g}``, which recovers the omitted one. So
        # the appended trend columns remain unidentified. The per-cohort
        # pre-period guard above counts observed periods but doesn't
        # catch this collinearity. Fail-close pending a redesigned
        # design-matrix path that drops the placebo dummies (or restricts
        # to post-treatment cells) under the trend specification — codex
        # R9 P1 fix.
        if self.cohort_trends and self.control_group == "never_treated":
            raise NotImplementedError(
                "WooldridgeDiD(cohort_trends=True, "
                "control_group='never_treated') is not yet supported: "
                "the OLS never_treated path emits the (g, t) placebo cells "
                "(paper W2025 Section 4.4 placebo coverage) minus each "
                "cohort's reference cell, and the appended dg_i · t trend "
                "columns are still spanned - jointly by those cells and the "
                "unit fixed effects, which absorb 1{cohort=g} and recover the "
                "omitted reference - so the Section 8 trend specification is "
                "unidentified on this branch. Use "
                "control_group='not_yet_treated' (the default) for "
                "cohort_trends=True."
            )

        # 0d. Reject survey_design + non-hc1 analytical family. The survey-
        # design TSL (or replicate-weight refit) variance overrides the
        # analytical sandwich, so the requested HC2/HC2-BM/classical family
        # would be silently discarded. Mirrors the SunAbraham PR #472 pattern
        # at ``sun_abraham.py:688-705``. Use vcov_type='hc1' (default) for
        # survey designs. ``conley`` is excluded here so it routes to the
        # dedicated conley validator at 0f below, which raises the
        # conley-specific survey-deferral message (consistent with SunAbraham).
        if survey_design is not None and self.vcov_type not in ("hc1", "conley"):
            raise NotImplementedError(
                f"WooldridgeDiD(vcov_type={self.vcov_type!r}) with "
                "survey_design is not yet supported: the survey-design TSL "
                "(or replicate-weight refit) variance overrides the analytical "
                "sandwich, so the requested HC2/HC2-BM/classical family would "
                "be silently discarded. Use vcov_type='hc1' (default) for "
                "survey designs; the survey TSL machinery computes the "
                "design-based variance independently."
            )

        # 0e. Reject bootstrap + one-way analytical vcov_type. The multiplier
        # bootstrap is intrinsically clustered (draws per-cluster weights);
        # one-way ``vcov_type in {"hc2","classical"}`` either drops the unit
        # auto-cluster (``cluster=None`` → bootstrap has no cluster to draw
        # at) OR is rejected by the linalg validator (``cluster=X`` + one-way
        # + cluster_ids). Both fail paths produce a less-informative downstream
        # error, so reject at the estimator boundary across both. The user
        # must drop bootstrap (``n_bootstrap=0``) or pick a cluster-compatible
        # ``vcov_type`` (``hc1`` or ``hc2_bm``).
        # 4.0 (M-080): cluster=False switches the analytical clustering off, but
        # the multiplier bootstrap draws one weight per analytical cluster - the
        # combination is incoherent; and the Bell-McCaffrey DOF lane is
        # cluster-only (TODO.md tracks the one-way BM DOF port).
        if self.cluster is False and self.n_bootstrap > 0:
            raise ValueError(
                f"WooldridgeDiD(cluster=False, n_bootstrap={self.n_bootstrap}) is not "
                "supported: the multiplier bootstrap draws one weight per cluster, so "
                "it cannot run unclustered. Set n_bootstrap=0 for the plain HC sandwich, "
                "or keep clustering (cluster=None auto-clusters at unit)."
            )
        if self.cluster is False and self.vcov_type == "hc2_bm":
            raise ValueError(
                "WooldridgeDiD(cluster=False, vcov_type='hc2_bm') is not supported: the "
                "Bell-McCaffrey DOF lane is cluster-only. Use vcov_type='hc2' or 'hc1' "
                "with cluster=False, or keep clustering (cluster=None auto-clusters at unit)."
            )
        if self.n_bootstrap > 0 and self.vcov_type in ("hc2", "classical"):
            raise ValueError(
                f"WooldridgeDiD(vcov_type={self.vcov_type!r}, "
                f"n_bootstrap={self.n_bootstrap}) is not supported: the "
                "multiplier bootstrap is intrinsically clustered, but the "
                "one-way vcov_type does not compose with cluster_ids — "
                "either the unit auto-cluster is dropped (when cluster=None) "
                "leaving the bootstrap with no cluster to draw weights at, "
                "or the linalg validator rejects one-way + cluster_ids at "
                "fit (when cluster=X). Use vcov_type='hc1' / 'hc2_bm' for "
                "the analytical sandwich, or set n_bootstrap=0."
            )

        # 0f. Conley spatial-HAC front-door validation + bootstrap incompatibility.
        # The shared validator gates coords/cutoff/unit/lag/cluster columns and
        # rejects conley + survey_design (deferred). WooldridgeDiD has no
        # `inference=` param, so pass the literal "analytical"; the OLS-only
        # restriction is already enforced by the method != "ols" guard in
        # _validate_constructor_args.
        if self.vcov_type == "conley":
            from diff_diff.conley import _validate_conley_estimator_inputs

            _validate_conley_estimator_inputs(
                estimator_name="WooldridgeDiD",
                data=data,
                unit=unit,
                conley_coords=self.conley_coords,
                conley_cutoff_km=self.conley_cutoff_km,
                conley_lag_cutoff=self.conley_lag_cutoff,
                survey_design=survey_design,
                inference="analytical",
                cluster=user_cluster,
            )
            if self.n_bootstrap > 0:
                raise ValueError(
                    "WooldridgeDiD(vcov_type='conley') is incompatible with "
                    "n_bootstrap > 0: the multiplier bootstrap overrides the "
                    "analytical Conley sandwich. Use n_bootstrap=0 for the "
                    "analytical Conley SE, or vcov_type='hc1' with the bootstrap."
                )

        # 0g. Outcome-fit hint (non-fatal): method="ols" on a binary or
        # non-negative-count outcome. For such outcomes a matching nonlinear
        # model (logit / Poisson) is often the MORE APPROPRIATE specification —
        # it imposes parallel trends on the link/index scale, not in levels
        # (Wooldridge 2023: level-PT can be unrealistic for limited outcomes), and
        # where the nonlinear mean holds its sims show the linear model less
        # precise in every design and strongly biased in some. A DIFFERENT identifying assumption than
        # linear OLS (which fits depends on which PT holds), so the hint is a
        # recommended comparison, not a free upgrade (see REGISTRY.md
        # §WooldridgeDiD "Nonlinear extensions"). Detection reads the FULL
        # outcome column: outcome *type* is a property of the variable, so the
        # named column is the right signal, and it is DELIBERATELY read before
        # any row filtering. `_filter_sample` still expresses the control-group
        # choice through the design matrix rather than by dropping rows
        # (invariant pinned by test_filter_sample_preserves_outcome_support),
        # but the estimation sample is no longer always identical to this
        # column: a cohort with no ETWFE reference period has its rows excluded
        # downstream (see `_exclude_unidentified_cohorts`). Classifying on the
        # variable is the right call regardless — "binary"/"count" is a property
        # of how the outcome was measured, not of which rows survive
        # identification, so the hint must not flip on a sample reduction.
        if self.method == "ols":
            suggested = _suggest_nonlinear_method(df[outcome])
            if suggested is not None:
                kind = "binary" if suggested == "logit" else "count"
                warnings.warn(
                    f"WooldridgeDiD(method='ols'): outcome {outcome!r} looks "
                    f"{kind}. For a {kind} outcome a matching nonlinear model "
                    f"(method={suggested!r}) is often the more appropriate "
                    f"specification — it imposes parallel trends on the "
                    f"link/index scale, not in levels (Wooldridge 2023: "
                    f"level-PT can be unrealistic for limited outcomes). In that "
                    f"paper's simulations where the nonlinear mean holds, the "
                    f"linear model is less precise in every design and strongly "
                    f"biased in some of them. It is a different "
                    f"identifying assumption than linear OLS (which fits depends "
                    f"on which parallel-trends restriction holds), so treat "
                    f"method={suggested!r} as a recommended comparison, not an "
                    f"automatic switch; suppress this hint via "
                    f"warnings.filterwarnings.",
                    UserWarning,
                    stacklevel=2,
                )

        # 1. Filter to analysis sample
        sample = _filter_sample(df, unit, time, cohort, self.control_group, self.anticipation)

        # 1b. Identification checks
        groups = sorted(g for g in sample[cohort].unique() if g > 0)
        if len(groups) == 0:
            raise ValueError(
                "No treated cohorts found in data. Ensure the cohort column "
                "contains values > 0 for treated units."
            )
        if self.control_group == "never_treated" and not (sample[cohort] == 0).any():
            raise ValueError(
                "control_group='never_treated' but no never-treated units "
                "(cohort == 0) found. Use 'not_yet_treated' or add "
                "never-treated units."
            )
        if self.control_group == "not_yet_treated":
            # Verify at least some untreated comparison observations exist
            has_untreated = (sample[cohort] == 0).any() or (
                (sample[cohort] - self.anticipation) > sample[time]
            ).any()
            if not has_untreated:
                raise ValueError(
                    "control_group='not_yet_treated' but no untreated comparison "
                    "observations exist. All units are treated at all observed "
                    "time periods. Use 'never_treated' with a never-treated group."
                )

        # 1c. The cohort_trends=True identification check MOVED -- it now runs on
        # the FINAL sample and final `groups`, after period filtering and
        # unidentified-cohort exclusion. See "1c (relocated)" below.

        # 2. Build interaction matrix.
        #
        # Run once to learn which cohorts have no ETWFE reference period. Those
        # are unidentified, and their ROWS must go too: the builder can only
        # omit columns, and `_filter_sample` keeps every treated row, so a
        # cohort left in the frame without cells falls into the omitted baseline
        # beside the controls and loads its treatment effect onto the time FE.
        # Everything downstream (covariates, within-transform, cluster ids,
        # results metadata) reads `sample`, so the exclusion happens here,
        # BEFORE any of it, and the matrix is rebuilt on the reduced frame.
        # Cell support must be weight-aware (see `_build_interaction_matrix`).
        # Survey weights resolve later in fit(), but normalization is
        # multiplicative so a raw zero stays zero; reading the column here is
        # equivalent for support purposes and avoids reordering the pipeline.
        #
        # That equivalence covers ZEROS only. An invalid weight (NaN, negative,
        # Inf) would also change support -- `_cell_supported` uses `nansum`, so
        # an all-NaN or negative cell reads as unsupported -- and support drives
        # COHORT EXCLUSION. A poisoned weight confined to the excluded rows
        # would then never reach the survey resolution below, and the fit would
        # drop a cohort, return a confident finite estimate, and warn that the
        # cohort "has no pre-treatment period" when its periods were merely
        # poisoned. So validate the raw column against survey.py's own rules
        # BEFORE it can influence anything (codex R3 P1).
        _cell_w = None
        if survey_design is not None:
            # Validate the COMPLETE design against the PRE-exclusion sample.
            #
            # Support decisions below can DELETE an unidentified cohort's rows,
            # and every survey validation that runs after that point is blind to
            # whatever those rows contained. Patching individual checks into this
            # spot one at a time (weights, then weight_type, then zero-weight
            # groups) kept missing cases -- missing strata/PSU values, non-nested
            # PSU reuse, invalid FPC -- because the defect is the ORDER, not any
            # single check. So resolve the whole design here, purely for its
            # validation side effects, and let `_resolve_survey_for_wooldridge`
            # do the real resolution later on the final sample. Warnings are
            # suppressed because that later call is the one whose normalization
            # notice the user should see; this pass must not double-warn.
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                survey_design.resolve(sample)

            # `is not None`, not truthiness: resolve() treats any non-None
            # string — an empty-string column name included — as a column.
            if getattr(survey_design, "weights", None) is not None:
                _cell_w = sample[survey_design.weights].to_numpy(dtype=float)
                # The weighted within-transform's 0/0 constraint, checked before
                # exclusion can delete the offending rows. OLS only: logit and
                # Poisson use explicit cohort + time dummies and fit zero-weight
                # cells cleanly, so this does not apply to them.
                if self.method == "ols":
                    _reject_zero_weight_groups(_cell_w, sample, unit, time)

        # ---- Per-period comparison support (W2025 Section 5.4) -------------
        #
        # A period is retained only if some unit is UNTREATED there, i.e. only
        # if ATT(g, t) at that period has an eligible comparison outcome. The
        # eligible set differs by path, because the regression baseline does:
        #
        #   include_pre  -> cohort == 0 only. On `never_treated` + OLS the
        #       builder emits a cell for every (g, t) except each cohort's
        #       reference, so a later cohort's rows sit in their OWN indicator,
        #       not the baseline. The omitted reference rows ARE in the
        #       baseline, but they do not IDENTIFY the period: cohort h's
        #       indicator is absorbed by the unit FE
        #       (1{h,t} = D_h - sum_{t' != t} h_{t'}), so the period dummy stays
        #       reproducible from the emitted cells and the design is still
        #       collinear. Counting reference rows as support therefore makes a
        #       period look identified when it is not.
        #   otherwise    -> cohort == 0 OR not-yet-treated rows, which carry no
        #       emitted cell below t = g - anticipation and so are baseline.
        #
        # Weight-aware: a zero-weight row is absent from the sqrt(w)-scaled
        # regression, so it cannot supply support.
        _include_pre = self.control_group == "never_treated" and self.method == "ols"
        _cohort_arr = sample[cohort].to_numpy()
        _time_arr = sample[time].to_numpy()
        _w_arr = (
            np.ones(len(sample))
            if _cell_w is None
            else np.nan_to_num(np.asarray(_cell_w, dtype=float), nan=0.0)
        )

        _eligible = _cohort_arr == 0
        if not _include_pre:
            _eligible = _eligible | ((_cohort_arr - self.anticipation) > _time_arr)
        _eligible = _eligible & (_w_arr > 0)

        _supported_periods = set(np.unique(_time_arr[_eligible]).tolist())
        _unsupported_periods = sorted(set(np.unique(_time_arr).tolist()) - _supported_periods)

        # References are needed BEFORE the filter -- not by the predicate above,
        # which reads only cohort/time/anticipation and row weights, but to tell
        # a legitimate reference move (branch 1) from a silent renormalization.
        _pre_refs = _compute_references(
            groups,
            _cohort_arr,
            _time_arr,
            self.anticipation,
            _compute_cell_support(_cohort_arr, _time_arr, _cell_w),
        )
        _pre_filter_groups = list(groups)
        # Cohorts surviving the period filter, captured BEFORE unidentified-cohort
        # exclusion recomputes `groups` again. Warning (b) differences against
        # THIS list: a cohort removed later by exclusion already has its own
        # warning, and naming it here too would double-report it.
        _post_filter_groups = list(groups)
        # Per-cohort unit counts on the PRE-filter frame. `_n_g_per_cohort` (the
        # W2025 Eq. 7.4/7.6 cohort-share weight) is read off the FINAL sample,
        # and period filtering is the first thing in this estimator that can
        # remove SOME units of a RETAINED cohort -- `_filter_sample` keeps every
        # row of every treated unit, and unidentified-cohort exclusion removes
        # whole cohorts. On an unbalanced panel a unit observed only at
        # unsupported periods vanishes entirely, shrinking N_g and silently
        # reweighting the aggregate (measured: a cohort supplied with 100 units
        # of which 90 appear only at a dropped period is counted as 10, moving
        # aggregate(weights="cohort_share") from 1.8078 to 3.8157). Which N_g
        # the paper intends is genuinely ambiguous there -- W2025 Section 7
        # assumes a balanced panel -- so the count is carried to the results
        # object and `aggregate` fails closed rather than picking one silently.
        _pre_filter_unit_counts = {
            g: int(sample.loc[sample[cohort] == g, unit].nunique()) for g in groups
        }

        if _unsupported_periods:
            if self.unsupported_period_action == "error":
                _n_unsupported = int(sample[time].isin(_unsupported_periods).sum())
                _plabels = ", ".join(str(t) for t in _unsupported_periods)
                raise ValueError(
                    f"Period(s) {_plabels} have no eligible comparison group "
                    f"and contain {_n_unsupported} of {len(sample)} observations. "
                    "unsupported_period_action='error' refuses the fit before "
                    "removing these unsupported periods. Use "
                    "unsupported_period_action='drop' to permit automatic "
                    "filtering (unavailable with survey_design), or supply data "
                    "with the required comparison support."
                )
            if survey_design is not None:
                # Same naive-subsetting problem the unidentified-cohort path
                # refuses below: deleting rows removes their PSUs and strata
                # from the Taylor-linearized meat and from
                # `df_survey = n_PSU - n_strata`. Decided and raised BEFORE any
                # row is removed. `SurveyDesign.subpopulation()` is NOT the
                # remedy here -- it zero-pads the excluded rows, which
                # `_reject_zero_weight_groups` then refuses on the OLS path.
                _plabels = ", ".join(str(t) for t in _unsupported_periods)
                raise NotImplementedError(
                    f"Period(s) {_plabels} have no eligible comparison group, so "
                    "they carry no identified ATT(g, t) and would be dropped from "
                    "the estimation sample. Deleting rows under `survey_design=` "
                    "is naive subsetting: it removes their PSUs and strata from "
                    "the TSL variance and from `df_survey = n_PSU - n_strata`, so "
                    "the surviving estimates would be reported with a variance "
                    "computed on a design you never specified. Restrict the frame "
                    "to the supported periods explicitly and re-fit -- but first "
                    "confirm every PSU and stratum survives that restriction. On "
                    "an unbalanced panel a PSU observed only at these periods "
                    "disappears with them, which changes the variance in exactly "
                    "the way this refusal exists to prevent."
                )

            _keep_rows = ~pd.Series(_time_arr, index=sample.index).isin(_unsupported_periods)
            _n_dropped = int((~_keep_rows).sum())
            _n_total = len(sample)
            _n_periods_total = len(set(np.unique(_time_arr).tolist()))
            sample = sample.loc[_keep_rows.to_numpy()].copy()
            if _cell_w is not None:
                _cell_w = _cell_w[_keep_rows.to_numpy()]

            if _include_pre:
                _cause = (
                    "no never-treated units are observed at those periods, so "
                    "ATT(g, t) there is not identified against any untreated "
                    "outcome"
                )
            else:
                _cause = (
                    "every unit is already treated (accounting for "
                    f"`anticipation={self.anticipation}`), so ATT(g, t) there is "
                    "not identified against any untreated outcome"
                )
            warnings.warn(
                f"Dropped {_n_dropped} of {_n_total} observations "
                f"({len(_unsupported_periods)} of {_n_periods_total} periods: "
                f"{', '.join(str(t) for t in _unsupported_periods)}) from the "
                f"estimation sample: no eligible comparison group exists at those "
                f"periods -- {_cause}. To estimate those periods, add "
                "never-treated units or restrict the panel.",
                UserWarning,
                stacklevel=2,
            )

            # `groups` is fixed pre-filter and otherwise refreshed only inside
            # the unidentified-cohort branch. A cohort can lose EVERY row here,
            # which would leave the covariate block with an all-zero
            # D{g}_x_{cov} column for a cohort no longer present.
            groups = sorted(g for g in sample[cohort].unique() if g > 0)
            _post_filter_groups = list(groups)

            # Reference movement. Branch 2 cannot move a reference (eligibility
            # `t < g - anticipation` IS the predicate's second disjunct, so any
            # reference period is supported by construction) -- assert that.
            # Branch 1 CAN, legitimately: the ATTs stay correctly labelled and
            # validly identified, just normalized against a different baseline
            # period, so warn instead of raising.
            _post_refs = _compute_references(
                groups,
                sample[cohort].to_numpy(),
                sample[time].to_numpy(),
                self.anticipation,
                _compute_cell_support(sample[cohort].to_numpy(), sample[time].to_numpy(), _cell_w),
            )
            _moved = [
                (g, _pre_refs[g], _post_refs[g])
                for g in _post_refs
                if g in _pre_refs
                and _pre_refs[g] is not None
                and _post_refs[g] is not None
                and _pre_refs[g] != _post_refs[g]
            ]
            if _moved and not _include_pre:
                _detail = "; ".join(f"cohort {g}: {old} -> {new}" for g, old, new in _moved)
                raise ValueError(
                    "Internal invariant violated: filtering unsupported periods "
                    f"moved a reference period on the not-yet-treated path ({_detail}). "
                    "Reference eligibility is the support predicate's own second "
                    "disjunct, so this cannot happen; the ATTs would be silently "
                    "renormalized (issue #724). Please report this panel."
                )
            for _g, _old, _new in _moved:
                warnings.warn(
                    f"Cohort {_g}'s reference period moved from {_old} to {_new} "
                    f"because period {_old} has no never-treated observations. "
                    f"ATT({_g}, .) are normalized against t={_new}.",
                    UserWarning,
                    stacklevel=2,
                )
            # A reference that became None is NOT a move: the cohort is now
            # unidentified and `_exclude_unidentified_cohorts` warns by name.

        def _build(frame: pd.DataFrame, w: Optional[np.ndarray]):
            return _build_interaction_matrix(
                frame,
                cohort=cohort,
                time=time,
                anticipation=self.anticipation,
                control_group=self.control_group,
                method=self.method,
                weights=w,
                unit=unit,
            )

        X_int, int_col_names, gt_keys, interaction_diagnostics = _build(sample, _cell_w)

        if interaction_diagnostics.unidentified and survey_design is not None:
            # Excluding a cohort under a complex survey design is DOMAIN
            # estimation, and this path does not implement it. Deleting the rows
            # removes their PSUs and strata from the Taylor-linearized meat and
            # from `df_survey = n_PSU - n_strata`, so the surviving ATTs would be
            # reported with variance computed on a design the user never
            # specified (measured: `df_survey` 22 -> 14 on a two-stratum panel,
            # with a finite SE and no indication anything was wrong).
            #
            # `docs/methodology/REGISTRY.md` "Subpopulation Analysis (Phase 6)"
            # and Lumley (2004) Section 3.4 require the opposite: zero the
            # excluded rows' weights and RETAIN the strata/PSU layout.
            # `SurveyDesign.subpopulation()` implements that contract, but
            # composing it here also needs the weighted within-transform to
            # tolerate zero-weight units -- shared machinery behind several
            # estimators. Until that lands, refuse the combination rather than
            # return a confident number from the wrong design (TODO.md).
            _labels = ", ".join(str(g) for g in sorted(interaction_diagnostics.unidentified))
            raise NotImplementedError(
                f"Cohort(s) {_labels} have no pre-treatment period before treatment "
                f"begins (accounting for anticipation), so their ATT(g, t) are "
                f"unidentified and their observations would have to be excluded. "
                f"Combining that exclusion with `survey_design=` is not supported: "
                f"dropping the rows would also drop their PSUs/strata from the "
                f"survey variance and degrees of freedom, silently changing the "
                f"design the estimate is based on. Either restrict the data to "
                f"identified cohorts yourself (making the design explicit), reduce "
                f"`anticipation` so the cohort(s) keep a reference period, or fit "
                f"without `survey_design=`."
            )

        if interaction_diagnostics.unidentified:
            # The builder can only omit COLUMNS. A cohort with no reference is
            # unidentified and its ROWS must go too, or it joins the omitted
            # baseline and loads its effect onto the time FE. Rebuild on the
            # reduced frame, and recompute `groups` from it -- every downstream
            # consumer (covariate blocks, fit dispatch, results metadata,
            # aggregation counts) reads `groups`, and a stale one emits
            # all-zero `D{g}_x_{cov}` columns for a cohort that is no longer
            # present, which fails outright under rank_deficient_action="error".
            keep_mask = ~sample[cohort].isin(interaction_diagnostics.unidentified)
            sample = _exclude_unidentified_cohorts(
                sample, cohort, time, interaction_diagnostics.unidentified, self.control_group
            )
            if _cell_w is not None:
                _cell_w = _cell_w[keep_mask.to_numpy()]
            groups = sorted(g for g in sample[cohort].unique() if g > 0)
            X_int, int_col_names, gt_keys, interaction_diagnostics = _build(sample, _cell_w)

        # 1c (relocated). Identification check for cohort_trends=True (paper
        # W2025 Section 8 / Eq. 8.1). Each cohort that RECEIVES a trend column
        # needs at least 2 distinct pre-treatment periods (``t < g -
        # anticipation``) for ``dg_i · t`` to be separately identified from
        # cohort + time FE; with 1 pre-period the trend is observationally
        # equivalent to cohort FE on that single point.
        #
        # Counts pre-treatment periods OBSERVED FOR THIS COHORT rather than the
        # global panel time set -- on unbalanced panels a cohort can have one
        # observed pre-period even when the panel has many (codex R2 P1).
        #
        # Runs HERE, not before the filter, for two reasons measured during
        # review: (a) a cohort whose only observation is a to-be-filtered period
        # would be rejected instead of filtered, making the auto-filtered fit
        # diverge from the same frame filtered by hand; (b) on `{3,5,8}` at
        # anticipation=2 a cohort can keep its rows but have no reference, so
        # the guard would fire before exclusion removes it.
        #
        # Iterates `trend_groups`, NOT every present cohort: with no
        # never-treated group the last cohort's trend column is deliberately
        # dropped (the Section 5.4 normalization, see the trend block below), so
        # demanding two pre-periods of a cohort that receives no trend column is
        # a spurious refusal.
        if self.cohort_trends:
            _has_nt_trend = bool((sample[cohort] == 0).any())
            _trend_check_groups = groups if _has_nt_trend else groups[:-1]
            for g in _trend_check_groups:
                cohort_pre_times = sample.loc[
                    (sample[cohort] == g) & (sample[time] < g - self.anticipation),
                    time,
                ].unique()
                n_pre_periods = len(cohort_pre_times)
                if n_pre_periods < 2:
                    raise ValueError(
                        f"cohort_trends=True requires at least 2 pre-treatment "
                        f"periods OBSERVED FOR EACH TREATED COHORT (paper W2025 "
                        f"Section 8 / Eq. 8.1 identification). Cohort g={g} has "
                        f"only {n_pre_periods} pre-treatment period(s) observed "
                        f"in the analysis sample (t < g - anticipation = "
                        f"{g - self.anticipation}); the cohort-specific linear "
                        f"trend dg_i · t is not separately identified from "
                        f"cohort + time fixed effects on a single point. Drop "
                        f"cohort_trends=True or use a panel where each treated "
                        f"cohort has at least 2 observed pre-periods."
                    )

        # Warning (b): cohorts left with NO estimated cells, and cohorts that
        # lost every row to period filtering. Emitted after the FINAL build --
        # the zero-cell set differs between the two builds whenever
        # unidentified-cohort exclusion also fires, and reading the first build
        # would double-report a cohort that already has its own exclusion
        # warning. Not gated on `rank_deficient_action`: that governs how rank
        # warnings surface, not whether the estimation sample changed.
        _emitted_cohorts = {g for g, _t in gt_keys}
        _zero_cell = [g for g in groups if g not in _emitted_cohorts]
        _fully_dropped = [g for g in _pre_filter_groups if g not in _post_filter_groups]
        if _zero_cell or _fully_dropped:
            _parts = []
            if _zero_cell:
                _parts.append(
                    f"Cohort(s) {', '.join(str(g) for g in _zero_cell)} have NO "
                    "estimated cells and are excluded from `results.groups`"
                )
            if _fully_dropped:
                _parts.append(
                    f"cohort(s) {', '.join(str(g) for g in _fully_dropped)} lost "
                    "every observation to comparison-support filtering"
                )
            # The Section 5.4 normalization explains exactly ONE zero-cell
            # cohort: the LAST one, and only when no never-treated group is
            # present. Every other zero-cell cohort has a different cause -- a
            # cohort not treated within the observed periods is the common one
            # -- and attributing it to a deliberate normalization would tell the
            # user the wrong thing about their own panel (measured: cohorts
            # {0, 3, 7} over t=1..5 warns on cohort 7, which is zero-cell only
            # because t never reaches 7, on a panel that HAS never-treated
            # units). Explain each cause against the cohorts it actually covers.
            _ref_cohort = groups[-1] if groups and not bool((sample[cohort] == 0).any()) else None
            _normalized = [g for g in _zero_cell if g == _ref_cohort]
            _other_zero = [g for g in _zero_cell if g != _ref_cohort]
            _why = []
            if _normalized:
                _why.append(
                    f"Cohort {_normalized[0]} is the W2025 Section 5.4 reference: "
                    "with no never-treated group the last cohort serves as the "
                    "comparison and receives no cells of its own."
                )
            if _other_zero:
                _why.append(
                    f"Cohort(s) {', '.join(str(g) for g in _other_zero)} yielded no "
                    "estimable cell -- typically the cohort is not treated within "
                    "the observed periods, or each of its cells falls at a period "
                    "with no eligible comparison group."
                )
            if _fully_dropped:
                _why.append(
                    "Cohorts that lost every observation were observed only at "
                    "periods with no eligible comparison group."
                )
            warnings.warn(
                "; ".join(_parts) + ". Their ATT(g, t) are not estimated. " + " ".join(_why),
                UserWarning,
                stacklevel=2,
            )

        if interaction_diagnostics.skipped_unobserved and self.rank_deficient_action != "silent":
            _pairs = ", ".join(
                f"({g}, {t})" for g, t in interaction_diagnostics.skipped_unobserved[:8]
            )
            _more = (
                f" (+{len(interaction_diagnostics.skipped_unobserved) - 8} more)"
                if len(interaction_diagnostics.skipped_unobserved) > 8
                else ""
            )
            _msg = (
                f"Skipped {len(interaction_diagnostics.skipped_unobserved)} cohort-time "
                f"cell(s) with no observations: {_pairs}{_more}. These would have entered "
                "the design as all-zero columns. Their ATTs are not estimable."
            )
            # Honor ALL THREE `rank_deficient_action` modes, not just "silent".
            # Pre-3.9 these cells reached the design as identically-zero columns
            # and QR dropped them, so `"error"` FAILED CLOSED. Skipping them
            # earlier is the better behavior, but it must not quietly downgrade
            # a caller's explicit `"error"` to a warning (codex R6): the whole
            # point of the setting is that an unestimable cell is fatal.
            if self.rank_deficient_action == "error":
                raise ValueError(
                    f"{_msg} rank_deficient_action='error' requires every "
                    "requested cohort-time cell to be estimable. Provide "
                    "observations for the listed cell(s), restrict the panel to "
                    "cohorts and periods that are observed, or set "
                    "rank_deficient_action='warn'."
                )
            warnings.warn(_msg, UserWarning, stacklevel=2)
        if interaction_diagnostics.disconnected:
            # These cells are OBSERVED but not identified: their connected
            # component of the cohort's (unit x period) support graph contains no
            # unemitted period, so the block sums to that component's unit
            # indicators and QR drops one of them -- possibly a real
            # post-treatment effect, leaving `overall_att` an average over an
            # incomplete cell set. That is issue #724's failure mode reached
            # through unit support rather than through the reference, so it fails
            # closed here rather than being left to a rank warning.
            #
            # NOT gated on `rank_deficient_action`: that setting governs how
            # rank warnings are surfaced, not whether an unidentified estimand
            # may be returned as a number (same convention as the
            # unidentified-cohort and survey refusals). Resolving these cells
            # properly -- component-aware estimation, or documented row removal
            # with the estimand restated -- is tracked in TODO.md.
            _cells = ", ".join(f"({g}, {t})" for g, t in interaction_diagnostics.disconnected[:8])
            _extra = (
                f" (+{len(interaction_diagnostics.disconnected) - 8} more)"
                if len(interaction_diagnostics.disconnected) > 8
                else ""
            )
            raise ValueError(
                f"Cohort-time cell(s) {_cells}{_extra} are observed but NOT "
                "identified: within their cohort, the units that observe them "
                "form a group whose periods are all treatment cells, so those "
                "columns are collinear with the unit fixed effects. Per-period "
                "observation counts do not detect this -- identification runs "
                "through the units. Estimating anyway would drop one cell "
                "arbitrarily and average the rest into a partial overall ATT. "
                "Restrict the panel to units with overlapping observation "
                "periods within each cohort, or drop the disconnected units."
            )

        # A successful fit must retain at least one estimable POST-treatment
        # cell. `X_int.shape[1] == 0` is too weak a condition on the
        # `never_treated` + OLS path: `include_pre` also emits placebo (t < g)
        # columns, so a cohort with no supported post-treatment cell still
        # yields a NON-empty design, and the fit returns placebo coefficients
        # with `overall_att = NaN` instead of failing. Condition on the
        # treatment cells this message already names, which subsumes the
        # empty-design case (no columns => no post cells).
        post_cells = [(g, t) for g, t in gt_keys if t >= g - self.anticipation]
        if not post_cells:
            _skipped = interaction_diagnostics.skipped_unobserved
            _detail = ""
            if _skipped:
                _pairs = ", ".join(f"({g}, {t})" for g, t in _skipped[:8])
                _detail = f" Cell(s) skipped for lack of observations: {_pairs}."
            raise ValueError(
                "No estimable post-treatment cells found: no treated cohort has "
                "a supported observation at or after its treatment start "
                f"(t >= g - anticipation, anticipation={self.anticipation})."
                f"{_detail} Check that treated units have post-treatment "
                "observations in the data."
            )

        # 3. Covariates
        # The three covariate types get the same terms (W2025 Eq. 5.3): raw X,
        # D_g × X, f_t × X and the cell × centred X interactions. A covariate named
        # under two types enters once.
        cov_names_list = list(dict.fromkeys([*(exovar or []), *(xtvar or []), *(xgvar or [])]))
        X_cov = sample[cov_names_list].to_numpy(dtype=float) if cov_names_list else None
        raw_sizes: Optional[np.ndarray] = None

        all_regressors = int_col_names.copy()
        if X_cov is not None:
            counted = np.ones(len(sample), dtype=bool)
            if survey_design is not None and survey_design.weights is not None:
                counted = sample[survey_design.weights].to_numpy(dtype=float) > 0
            # A common shift of a covariate moves the raw, D_g × X and f_t × X terms
            # only by constants that the cohort (or unit) and period effects absorb.
            # So these terms use the covariate minus its median: a level about 1e10
            # times the variation would otherwise make them look absorbed. The lower
            # median is a value of the data, which keeps integer covariates exact.
            X_shifted = X_cov
            X_level = X_cov
            if counted.any():
                median = np.sort(X_cov[counted], axis=0)[(counted.sum() - 1) // 2]
                # A row with zero weight does not enter the fit. Its covariate values,
                # which can be a missing-value code, must not reach the rank checks or
                # overflow a prediction either.
                X_cov = np.where(counted[:, None], X_cov, median)
                X_shifted = X_cov - median
                # The units of a covariate are arbitrary too, but the rank checks and
                # the stopping rules of the solvers use absolute sizes. A power of two
                # changes no digit of the values.
                spread = X_shifted[counted].std(axis=0)
                usable = np.isfinite(spread) & (spread > 0)
                scale = 2.0 ** np.round(np.log2(np.where(usable, spread, 1.0)))
                X_shifted, X_level = X_shifted / scale, X_cov / scale
            # Build treatment × demeaned-covariate interactions (W2025 Eq. 5.3)
            # For each (g,t) cell indicator and each covariate, create the
            # moderating interaction: X_int[:, i] * x_hat[:, j]
            # This allows treatment effects to vary with covariates within cells.
            # Only these terms are centred, at the (survey-weighted) mean of the
            # cell, so that a cell coefficient is the average effect in the cell.
            # Centring the raw block too would push differences between cohorts in
            # the path of a covariate into the ATTs.
            X_cov_demeaned = X_level
            # Uncentred, an OLS cell coefficient is the effect at x = 0. A logit or Poisson
            # effect averages over the observations of the cell, so centring does not
            # change it and only keeps the cell terms apart.
            centre_cells = self.demean_covariates or self.method != "ols"
            if centre_cells:
                cov_weights = None
                if survey_design is not None and survey_design.weights is not None:
                    cov_weights = sample[survey_design.weights].to_numpy(dtype=float)
                X_cov_demeaned = _center_within_cells(
                    X_shifted, sample[cohort].to_numpy(), sample[time].to_numpy(), cov_weights
                )

            interact_cols = []
            interact_names = []
            for i, gt_name in enumerate(int_col_names):
                for j, col in enumerate(cov_names_list):
                    interact_cols.append(X_int[:, i] * X_cov_demeaned[:, j])
                    interact_names.append(f"{gt_name}_x_{col}")

            # Cohort × covariate interactions (W2025 Eq. 5.3: D_g × X)
            # Without a never-treated group the last cohort is the baseline
            # (W2025 Section 5.4): its D_g × X would repeat the raw covariate.
            cohort_cov_cols = []
            cohort_cov_names = []
            cohort_vals_arr = sample[cohort].values
            # Never-treated units without weight cannot be the baseline either.
            never_treated = ~sample[cohort].isin(groups).to_numpy()
            has_never_treated = bool(never_treated[counted].any())
            for g in groups if has_never_treated else groups[:-1]:
                g_ind = (cohort_vals_arr == g).astype(float)
                for j, col in enumerate(cov_names_list):
                    cohort_cov_cols.append(g_ind * X_shifted[:, j])
                    cohort_cov_names.append(f"D{g}_x_{col}")

            # Time × covariate interactions (W2025 Eq. 5.3: f_t × X)
            # All covariates get f_t × X, drop first time for identification
            times_sorted = sorted(sample[time].unique())
            time_cov_cols = []
            time_cov_names = []
            time_vals_arr = sample[time].values
            for t in times_sorted[1:]:  # drop first
                t_ind = (time_vals_arr == t).astype(float)
                for j, col in enumerate(cov_names_list):
                    time_cov_cols.append(t_ind * X_shifted[:, j])
                    time_cov_names.append(f"ft{t}_x_{col}")

            # Assemble: [cell_indicators, cell×cov, D_g×X, f_t×X, raw_cov]
            blocks = [X_int]
            if interact_cols:
                blocks.append(np.column_stack(interact_cols))
                all_regressors.extend(interact_names)
            if cohort_cov_cols:
                blocks.append(np.column_stack(cohort_cov_cols))
                all_regressors.extend(cohort_cov_names)
            if time_cov_cols:
                blocks.append(np.column_stack(time_cov_cols))
                all_regressors.extend(time_cov_names)
            blocks.append(X_shifted)
            for i in range(X_cov.shape[1]):
                all_regressors.append(f"_cov_{i}")
            X_design = np.hstack(blocks)

            # Largest covariate value behind each column, over the rows that carry
            # weight and enter the column. A centred cell column is as exact as the
            # values it was centred from. See _require_cells_not_aliased.
            n_cells = X_int.shape[1]
            cell_source = X_shifted if centre_cells else X_level
            raw_sizes = np.abs(X_design[counted]).max(axis=0, initial=0.0)
            raw_sizes[:n_cells] = 1.0
            for i in range(n_cells):
                inside = cell_source[counted & (X_int[:, i] != 0)]
                first = n_cells + i * X_cov.shape[1]
                raw_sizes[first : first + X_cov.shape[1]] = np.abs(inside).max(axis=0, initial=0.0)
        else:
            X_design = X_int

        # Inert-config warning (no-silent-failures): the df_convention knob
        # applies to the OLS analytical arms only. The logit/poisson QMLE
        # paths use the survey design df when present and normal theory
        # otherwise, independent of the knob — an explicitly non-default
        # value would be silently ignored there.
        if self.method != "ols" and self.df_convention != "cluster":
            warnings.warn(
                f"df_convention={self.df_convention!r} has no effect on the "
                "logit/poisson arms — their inference uses the survey design "
                "df when present and normal theory otherwise.",
                UserWarning,
                stacklevel=2,
            )

        n_cov_interact = X_cov.shape[1] if X_cov is not None else 0
        if self.method == "ols":
            results, survey_used = self._fit_ols(
                sample,
                outcome,
                unit,
                time,
                cohort,
                X_design,
                all_regressors,
                gt_keys,
                int_col_names,
                groups,
                survey_design=survey_design,
                raw_sizes=raw_sizes,
                n_cov_interact=n_cov_interact,
            )
        elif self.method == "logit":
            results, survey_used = self._fit_logit(
                sample,
                outcome,
                unit,
                time,
                cohort,
                X_design,
                all_regressors,
                gt_keys,
                int_col_names,
                groups,
                n_cov_interact=n_cov_interact,
                survey_design=survey_design,
                raw_sizes=raw_sizes,
            )
        else:  # poisson
            results, survey_used = self._fit_poisson(
                sample,
                outcome,
                unit,
                time,
                cohort,
                X_design,
                all_regressors,
                gt_keys,
                int_col_names,
                groups,
                n_cov_interact=n_cov_interact,
                survey_design=survey_design,
                raw_sizes=raw_sizes,
            )

        # Units a RETAINED, ESTIMATED cohort lost to comparison-support
        # filtering. Attached here rather than threaded through three fitter
        # signatures: all three paths converge on this line, and every one of
        # them builds `_n_g_per_cohort` from the post-filter sample. Empty
        # whenever nothing was filtered, so the balanced all-eventually-treated
        # deliverable -- which drops whole PERIODS and no units at all -- is
        # untouched.
        results._cohort_units_dropped = {
            g: _pre_filter_unit_counts[g] - results._n_g_per_cohort[g]
            for g in results.groups
            if g in _pre_filter_unit_counts
            and g in results._n_g_per_cohort
            and _pre_filter_unit_counts[g] > results._n_g_per_cohort[g]
        }

        results.unsupported_period_action = self.unsupported_period_action
        results.cohort_shares = self.cohort_shares
        results._survey_cell_weights = (
            survey_design is not None and survey_design.weights is not None
        )
        in_fit = sample[outcome]
        if survey_design is not None and survey_design.weights is not None:
            in_fit = in_fit[sample[survey_design.weights] > 0]
        results._outcome_scale = outcome_scale([in_fit])
        results._withhold_rounding_inference()
        results._warn_cells_without_slopes()
        results._warn_negative_variances()
        results._withhold_lone_sides(
            self._lone_sides(
                sample,
                unit,
                time,
                cohort,
                results._gt_keys,
                survey_used,
                results.__dict__.pop("_moves", None),
            )
        )
        never = self.control_group == "never_treated"
        if results._gt_keys and (never or self.anticipation > 0):  # else no leads
            codes = sample[unit].to_numpy()
            if survey_used is not None and survey_used.psu is not None:
                codes = np.asarray(survey_used.psu)
            elif survey_used is None and isinstance(results.cluster_name, str):
                codes = sample[results.cluster_name].to_numpy()
            treated_rows = pd.MultiIndex.from_arrays([sample[cohort], sample[time]]).isin(
                results._gt_keys
            )
            used = np.ones(len(sample), dtype=bool)
            if survey_design is not None and survey_design.weights is not None:
                used = sample[survey_design.weights].to_numpy() > 0
            setattr(
                results,
                SUPPORT_ATTR,
                support_from_rows(
                    (sample[time] - sample[cohort]).to_numpy(),
                    sample[time].to_numpy(),
                    sample[cohort].to_numpy(),
                    used,
                    treated_rows,
                    (
                        ~sample[cohort].isin({g for g, _ in results._gt_keys}).to_numpy()
                        if never
                        else ~treated_rows
                    ),
                    np.ones(len(sample), dtype=bool),
                    codes,
                    sample[unit].to_numpy(),
                    variance_use(survey_used),
                    conley=self.vcov_type == "conley",
                    # The nonlinear fits have cohort effects, not unit effects
                    absorbed=None if self.method == "ols" else sample[cohort].to_numpy(),
                ).with_lone(results._lone_sides),
            )
        self._results = results
        self.is_fitted_ = True
        return results

    def _lone_sides(
        self,
        sample: pd.DataFrame,
        unit: str,
        time: str,
        cohort: str,
        cells: Sequence[Tuple[Any, Any]],
        design: Optional["ResolvedSurveyDesign"],
        moves: Optional[Callable[[], np.ndarray]] = None,
    ) -> Dict[Tuple[str, Any], LoneSide]:
        """The estimates of this fit, and of any later ``aggregate()``, that rest on one
        cluster or unit on a side, keyed by (kind, key) as in ``RoundingScreen``.

        A cell needs a cluster or unit if the data do not identify its effect without it. An
        average rests on one of the treated side if all its cells need that one, and on one of
        the comparison side, or with rows of both sides, if any of its cells does. ``moves``
        gives the rows whose outcomes move each cell, in a survey fit with covariates.
        """
        cohorts, periods = sample[cohort].to_numpy(), sample[time].to_numpy()
        units = sample[unit].to_numpy()
        weights = np.ones(len(sample)) if design is None else design.weights
        named = isinstance(self.cluster, str)
        levels = sampling_levels(
            unit=(unit, units),
            cluster=(str(self.cluster), sample[self.cluster].to_numpy()) if named else None,
            psu=None if design is None else design.psu,
            survey=design is not None,
            conley=self.vcov_type == "conley",
        )
        coarser = [labels for name, labels in levels.items() if name != "unit"]
        rows = enough_rows(units, [cohorts, periods, weights > 0, *coarser], design)
        if moves is not None and design is not None:
            if (variance_status(design)[weights > 0] == SAMPLED).all():
                moves = None  # no count is needed
            else:  # covariates tell units apart
                rows = np.arange(len(units))
        lone = LoneSides(
            cohorts > 0,
            levels,
            weights=weights,
            # logit and poisson have cohort effects, which absorb no single unit
            unit_effects=units if self.method == "ols" else cohorts,
            design=design,
            rows=rows,
        )
        cohorts, periods = cohorts[rows], periods[rows]
        cohort_names, of_cohort = np.unique(cohorts, return_inverse=True)
        period_names, of_period = np.unique(periods, return_inverse=True)
        row_of, column_of = (
            {name: i for i, name in enumerate(names)} for names in (cohort_names, period_names)
        )
        of_both = of_cohort * len(period_names) + of_period

        estimates: Dict[Tuple[str, Any], List[Tuple[Any, Any]]] = {("overall", None): []}
        for g, t in cells:
            estimates[("cell", (g, t))] = [(g, t)]
            estimates.setdefault(("event", t - g), []).append((g, t))
            if t >= g:
                estimates[("overall", None)].append((g, t))
                estimates.setdefault(("group", g), []).append((g, t))
                estimates.setdefault(("period", t), []).append((g, t))

        # A mean for every period and, on top, one for every cell
        n_periods = len(period_names)
        cell_mean = {cell: n_periods + i for i, cell in enumerate(cells)}
        means = np.tile(np.arange(n_periods), (len(cohort_names), 1))
        for (g, t), mean in cell_mean.items():
            means[row_of[g], column_of[t]] = mean
        mean_of_row = means.ravel().take(of_both)
        links = lone.links(mean_of_row, cohorts, n_periods + len(cells))
        counts = None
        if not lone.counts_all:
            by_cell = None if moves is None else dict(zip(cells, moves().T))
            counts = lone.saturated(cohorts, periods, mean_of_row >= n_periods, by_cell)
        needed = {
            side: {
                (g, t): links.needed(side, cell_mean[g, t], column_of[t], g)
                for g, t in dict.fromkeys(cells)
            }
            for side in ("treated", "comparison", "treated and comparison")
        }

        def side_of(members: List[Tuple[Any, Any]]) -> Optional[LoneSide]:
            members = [
                (g, t) for g, t in members if links.identified(cell_mean[g, t], column_of[t])
            ]
            if not members:
                return None
            # Not one PSU alone if the effect also needs those that the variance leaves out
            one = all(
                label != _ALWAYS_IN
                for of_side in needed.values()
                for cell in members
                for _, label in of_side[cell]
            )
            by_count = None if counts is None else counts.side_of(members)
            if by_count is not None:
                return replace(by_count, one=by_count.one and one)
            in_all = set.intersection(*(needed["treated"][cell] for cell in members))
            if in_all:
                return LoneSide("treated", min(in_all)[0], one=one)
            for side in ("comparison", "treated and comparison"):
                of_cells = [needed[side][cell] for cell in members]
                found = next((labels for labels in of_cells if labels), None)
                if found is not None:
                    part = "" if all(of_cells) else "period"
                    return LoneSide(side, min(found)[0], part, one=one)
            return None

        sides = {label: side_of(members) for label, members in estimates.items()}
        return {label: side for label, side in sides.items() if side is not None}

    def _count_shares(
        self,
        results: WooldridgeDiDResults,
        sample: pd.DataFrame,
        unit: str,
        time: str,
        cohort: str,
        weights: Optional[np.ndarray],
        cell_influence: Callable[[], np.ndarray],
        *,
        cluster_ids: Optional[np.ndarray],
        survey: Optional["ResolvedSurveyDesign"],
        conley: Optional[_Conley] = None,
        bm_df: Optional[float] = None,
    ) -> Optional[np.ndarray]:
        """Add the sampling error of the cohort shares to the inference of the overall ATT.

        Stores on ``results`` what ``aggregate()`` needs for the same. Returns the cell of each
        row; None with ``cohort_shares="fixed"`` or without an analytical variance.
        """
        vcov = results._gt_vcov
        if self.cohort_shares == "fixed" or vcov is None:
            return None
        cohorts, times = sample[cohort].to_numpy(), sample[time].to_numpy()
        cell = np.full(len(sample), -1)
        for k, (g, t) in enumerate(results._gt_keys):
            cell[(cohorts == g) & (times == t)] = k
        # Survey fits have no averages by cohort size
        groups = list(results.groups) if survey is None else []
        cohort_code = np.full(len(sample), -1)
        for k, g in enumerate(groups):
            cohort_code[cohorts == g] = k
        sizes = _size_covariance(
            vcov,
            cell,
            cohort_code,
            len(groups),
            pd.factorize(sample[unit])[0],
            weights,
            cell_influence,
            cluster_ids=cluster_ids,
            survey=survey,
            conley=conley,
            estimator="WooldridgeDiD",
        )
        results._size_vcov = sizes.vcov
        results._size_root = sizes.root
        results._size_draws = sizes.draws
        results._size_split_clusters = sizes.split_clusters
        results._count_overall_shares(bm_df)
        return cell

    def _count_control_units(self, sample: pd.DataFrame, unit: str, cohort: str, time: str) -> int:
        """Count control units consistent with control_group setting."""
        n_never = int(sample[sample[cohort] == 0][unit].nunique())
        if self.control_group == "not_yet_treated":
            # Also count future-treated units that contribute pre-anticipation obs
            nyt = sample[
                (sample[cohort] > 0) & (sample[time] < sample[cohort] - self.anticipation)
            ][unit].nunique()
            return n_never + int(nyt)
        return n_never

    def _fit_ols(
        self,
        sample: pd.DataFrame,
        outcome: str,
        unit: str,
        time: str,
        cohort: str,
        X_design: np.ndarray,
        col_names: List[str],
        gt_keys: List[Tuple],
        int_col_names: List[str],
        groups: List[Any],
        survey_design=None,
        raw_sizes: Optional[np.ndarray] = None,
        n_cov_interact: int = 0,
    ) -> Tuple[WooldridgeDiDResults, Optional["ResolvedSurveyDesign"]]:
        """OLS path: within-transform FE, solve_ols, cluster SE.

        Branches on ``self.vcov_type``: ``hc1`` (default) and ``conley``
        (spatial-HAC) use the within-transform path bit-equally;
        ``hc2``/``hc2_bm``/``classical`` — and any vcov_type when
        ``cohort_trends=True`` — auto-route to a full-dummy saturated design
        because FWL preserves cohort coefficients but NOT the hat matrix (HC2
        leverage and Bell-McCaffrey Satterthwaite DOF require the full FE
        projection; conley works on either design, with row-aligned coord/time/
        unit arrays threaded into ``solve_ols``). Mirrors the SunAbraham PR #472
        pattern at ``sun_abraham.py:1364``.
        """
        design, stay, sizes = X_design, np.ones(X_design.shape[1], dtype=bool), raw_sizes
        fixed_effects: Optional[List[np.ndarray]] = None
        projected: Optional[np.ndarray] = None
        # The ATTs are taken at the covariate means of the cells, which are estimates.
        # "classical" takes the regressors as fixed, and with demean_covariates=False the
        # effects are those at x = 0.
        estimated_means = (
            n_cov_interact > 0 and self.demean_covariates and self.vcov_type != "classical"
        )
        # Reset index so numpy positional indexing matches pandas groupby
        sample = sample.reset_index(drop=True)
        # Units left out of the sample (already treated) keep their category, which would
        # add an all-zero unit dummy and shift the trend coefficients.
        sample = _input_boundary._drop_unused_unit_categories(sample, unit)
        # Cluster IDs: default to unit level for hc1/hc2_bm; drop the auto-
        # cluster when the user opts into one-way ``vcov_type in {"hc2",
        # "classical"}`` explicitly (one-way families don't compose with
        # cluster_ids per the linalg validator). Explicit ``self.cluster=X``
        # always wins. Mirrors SunAbraham PR #472 at ``sun_abraham.py:792-797``.
        user_cluster = None if self.cluster is False else self.cluster
        if self.cluster is False:
            # 4.0 (M-080): the uniform explicit off-switch - plain HC sandwich
            # (absorbed-FE full-K rescale below on the within lane), no
            # auto-cluster, no survey PSU injection. Bootstrap / hc2_bm were
            # rejected at fit().
            cluster_col: Optional[str] = None
            cluster_ids: Optional[np.ndarray] = None
        elif user_cluster is not None:
            cluster_col = user_cluster
            cluster_ids = sample[cluster_col].values
        elif self.vcov_type == "conley":
            # Conley: never auto-cluster at unit (a unit-cluster product kernel
            # would zero every between-unit spatial pair). Explicit cluster=
            # enables the combined spatial+cluster product kernel (above).
            cluster_col = None
            cluster_ids = None
        elif self.vcov_type in ("hc2", "classical") and self._vcov_type_explicit:
            cluster_col = None
            cluster_ids = None
        else:
            cluster_col = unit
            cluster_ids = sample[cluster_col].values
        # Bootstrap cluster level: user's ``self.cluster`` if set, else unit
        # (the panel's natural unit of variation). This preserves the prior
        # behavior — bootstrap matches the analytical cluster on hc1/hc2_bm
        # paths and falls back to unit when the analytical sandwich drops the
        # auto-cluster under explicit one-way. The fit() guard rejects
        # ``n_bootstrap > 0`` + one-way + ``cluster=None``, so the fallback to
        # unit only kicks in when the user explicitly set ``cluster=X``
        # (already handled above) — in that explicit-one-way + explicit-cluster
        # case the bootstrap matches the analytical cluster too.
        bootstrap_cluster_col = user_cluster if user_cluster is not None else unit
        cluster_ids_bootstrap = sample[bootstrap_cluster_col].values

        # Resolve survey design, inject cluster as PSU only when user explicitly set cluster=
        survey_cluster_ids = cluster_ids if user_cluster is not None else None
        resolved, survey_weights, survey_weight_type, survey_metadata, df_inf = (
            _resolve_survey_for_wooldridge(survey_design, sample, survey_cluster_ids, user_cluster)
        )

        # Branch design build on vcov_type. ``hc1`` keeps within-transform
        # (FWL preserves the CR1 cluster-robust score → bit-equal to prior
        # at atol=1e-14). The full-dummy branch handles hc2 / hc2_bm /
        # classical, which need the hat matrix on the full FE projection
        # (FWL does not preserve it). ``coef_offset`` shifts gt_effects
        # indexing to account for the intercept under full-dummy.
        #
        # ``cohort_trends=True`` (paper W2025 Section 8 / Eq. 8.1) forces
        # the full-dummy path regardless of ``vcov_type``: composing
        # ``dg_i · t`` interactions with the within-transformation yields
        # ``(dg_i − mean(dg_i)) · (t − mean(t))`` which is correct but
        # non-trivial to verify across all panel shapes; the full-dummy
        # auto-route (matching the absorb→fixed_effects pattern at
        # ``feedback_absorb_to_fixed_effects_auto_route``) keeps the math
        # closure verified on the same path already locked by PR #483's
        # HC2 / HC2-BM / classical R-parity goldens.
        use_full_dummy = self.vcov_type in ("hc2", "hc2_bm", "classical") or self.cohort_trends

        if use_full_dummy:
            # Full-dummy build: [intercept, X_design, unit_dummies,
            # time_dummies, cohort_trend_cols (if cohort_trends=True)].
            # Survey + non-hc1 was rejected at fit(), so survey_weights /
            # resolved are None here. ``coef_offset = 1`` shifts the
            # gt_effects loop to skip the intercept.
            n_obs = len(sample)
            n_units_fe = int(sample[unit].nunique())
            n_times_fe = int(sample[time].nunique())
            n_trend_cols = len(groups) if self.cohort_trends else 0
            dense_cells = n_obs * (
                1 + X_design.shape[1] + (n_units_fe - 1) + (n_times_fe - 1) + n_trend_cols
            )
            if dense_cells > 50_000_000:
                warnings.warn(
                    f"WooldridgeDiD(vcov_type={self.vcov_type!r}, "
                    f"cohort_trends={self.cohort_trends!r}) builds a "
                    f"dense full-dummy saturated design (~{dense_cells:,} "
                    "float64 cells, >50M). FWL preserves coefficients but not "
                    "the hat matrix, so HC2/HC2-BM/classical requires the full-"
                    "dummy projection (within-transform would produce a "
                    "methodologically different statistic). For very high-"
                    "cardinality panels, consider vcov_type='hc1' (within-"
                    "transform) + cohort_trends=False or reducing the panel "
                    "size.",
                    UserWarning,
                    stacklevel=3,
                )
            intercept_col = np.ones((n_obs, 1))
            unit_dummies = pd.get_dummies(
                sample[unit], prefix=f"_fe_{unit}", drop_first=True
            ).values.astype(float)
            time_dummies = pd.get_dummies(
                sample[time], prefix=f"_fe_{time}", drop_first=True
            ).values.astype(float)
            design_parts: List[np.ndarray] = [intercept_col, X_design, unit_dummies, time_dummies]
            cohort_trend_col_names: List[str] = []
            if self.cohort_trends:
                # Paper W2025 Eq. 8.1: ``dg_i · t`` for each treated cohort.
                # Never-treated cohort uses no trend (acts as control trend).
                cohort_vals = sample[cohort].values
                # Measured from the cohort's own first period: the unit effects
                # absorb the constant, and a distant origin (raw labels of about
                # 2e7, such as dates written 20240101, or an early period only
                # controls have) would make the columns numerically collinear.
                time_vals = sample[time].values.astype(float)
                # All-eventually-treated normalization: when there is no
                # never-treated baseline cohort (g=0 not in sample), the
                # full set of G trend columns ``dg_i · t`` is collinear
                # with the time fixed effects (paper W2025 Section 5.4:
                # "all variables in regression (5.3) involving dT_i get
                # dropped" when the last cohort serves as control). Drop
                # the LAST cohort's trend column deterministically — that
                # cohort then acts as the trend baseline. The matching
                # last-cohort handling for cohort × time CELLS is the
                # comparison-support filter in ``fit()``, so this branch
                # is now reachable end-to-end: the fully-treated periods
                # are removed before the solve rather than sinking the
                # design, and ``cohort_trend_coefs`` surfaces G-1 entries.
                #
                # `groups` here MUST be the PRESENT-cohort list, not the
                # cells-derived one used for results metadata: the trend
                # baseline is exactly the zero-cell cohort G_max, so a
                # cells-derived list would drop the second-to-last
                # cohort's trend column instead and shift every ATT.
                has_never_treated = (sample[cohort] == 0).any()
                trend_groups = groups if has_never_treated else groups[:-1]
                trend_cols: List[np.ndarray] = []
                for g in trend_groups:
                    own = cohort_vals == g
                    trend_col = np.where(own, time_vals - time_vals[own].min(), 0.0)
                    trend_cols.append(trend_col.reshape(-1, 1))
                    cohort_trend_col_names.append(f"trend_g{g}")
                if trend_cols:
                    design_parts.append(np.hstack(trend_cols))
            if (
                raw_sizes is not None
                and self.rank_deficient_action != "error"
                and sum(part.shape[1] for part in design_parts) > n_obs
            ):
                X_design, raw_sizes, col_names, stay = _leave_out_spanned_covariates(
                    X_design,
                    raw_sizes,
                    col_names,
                    len(gt_keys),
                    np.hstack([intercept_col, unit_dummies, time_dummies]),
                    self.rank_deficient_action,
                )
                design_parts[1] = X_design
            X = np.hstack(design_parts)
            y = sample[outcome].values.astype(float)
            coef_offset = 1
        else:
            if (
                raw_sizes is not None
                and self.rank_deficient_action != "error"
                and X_design.shape[1] > len(sample)
            ):
                fixed_effects = [np.ones((len(sample), 1))] + [
                    pd.get_dummies(sample[c], drop_first=True).to_numpy(dtype=float)
                    for c in (unit, time)
                ]
                X_design, raw_sizes, col_names, stay = _leave_out_spanned_covariates(
                    X_design,
                    raw_sizes,
                    col_names,
                    len(gt_keys),
                    np.hstack(fixed_effects),
                    self.rank_deficient_action,
                )
            # Within-transform path (hc1 default; preserves prior bit-equal
            # behavior). 4. Within-transform: absorb unit + time FE
            # Internal names only, so that no column of the user can collide with them
            all_vars = ["_y"] + [f"_x{i}" for i in range(X_design.shape[1])]
            tmp = sample[[unit, time]].set_axis(["_unit", "_time"], axis=1)
            tmp["_y"] = sample[outcome].values
            for i in range(X_design.shape[1]):
                tmp[f"_x{i}"] = X_design[:, i]

            # Use iterative alternating projections for demeaning (exact for
            # both balanced and unbalanced panels).  Survey weights change
            # the weighted FWL projection — all columns (treatment
            # interactions + covariates) are demeaned together.
            wt_weights = survey_weights if survey_weights is not None else np.ones(len(tmp))

            # Guard: zero-weight unit/time groups cause 0/0 in within_transform.
            # Also run pre-exclusion in fit(); see _reject_zero_weight_groups.
            _reject_zero_weight_groups(survey_weights, sample, unit, time)

            _w_regressors = [f"_x{i}" for i in range(X_design.shape[1])]
            _pre_norms = pre_demean_norms(tmp, _w_regressors, weights=wt_weights)
            transformed = within_transform(
                tmp,
                all_vars,
                unit="_unit",
                time="_time",
                suffix="_demeaned",
                weights=wt_weights,
            )
            if raw_sizes is not None:
                # With covariates, repeat the step on columns of size 1, as SunAbraham
                # does: on unbalanced panels, or with weights that change over time,
                # the error left by the first pass can hide that a covariate is tied to
                # a treatment cell, and it matters more the smaller the covariate is.
                counted = wt_weights > 0
                rescaled: Dict[str, float] = {}
                for name in [f"{v}_demeaned" for v in all_vars]:
                    values = transformed[name].to_numpy()
                    size = np.abs(values[counted]).max(initial=0.0)
                    size = size if size > 0 and np.isfinite(size) else 1.0
                    transformed[name] = values / size
                    rescaled[name] = size
                within_transform(
                    transformed,
                    list(rescaled),
                    unit="_unit",
                    time="_time",
                    inplace=True,
                    suffix="",
                    weights=wt_weights,
                    tol=1e-12,
                )
                for name, size in rescaled.items():
                    transformed[name] = transformed[name].to_numpy() * size
            X_cols = [f"_x{i}_demeaned" for i in range(X_design.shape[1])]
            projected = transformed[X_cols].to_numpy(copy=True) if estimated_means else None
            # Snap FE-spanned design columns (e.g. a unit-constant covariate)
            # to exact zero so rank handling drops them deterministically.
            snap_absorbed_regressors(
                transformed,
                _w_regressors,
                _pre_norms,
                absorbed_desc=f"unit '{unit}' and time '{time}' fixed effects",
                group_vars=["_unit", "_time"],
                rank_deficient_action=self.rank_deficient_action,
                suffix="_demeaned",
                display_names=dict(zip(_w_regressors, col_names)),
                weights=wt_weights,
            )

            y = transformed["_y_demeaned"].values
            X = transformed[X_cols].values
            coef_offset = 0

        # 6. Solve OLS (skip cluster-robust vcov when survey will provide TSL vcov).
        # Pass ``column_names=col_names`` only on the within-transform branch;
        # under full-dummy ``X`` has additional intercept + FE columns whose
        # names aren't in ``col_names``, and ``solve_ols`` only uses names for
        # rank-deficiency error messages (cosmetic). Omitting under full-dummy
        # keeps rank-deficiency reporting consistent with the column count.
        # Conley spatial-HAC arrays, row-aligned to X. Both the within-transform
        # and full-dummy designs are built from `sample` without dropping rows
        # (conley rejects survey/weights, so there is no weight-based drop), so
        # coordinates/time/unit read from the post-reset `sample` align to X.
        if self.vcov_type == "conley":
            assert self.conley_coords is not None  # guaranteed by _validate_conley_estimator_inputs
            _cl_coords = np.column_stack(
                [
                    sample[self.conley_coords[0]].values.astype(np.float64),
                    sample[self.conley_coords[1]].values.astype(np.float64),
                ]
            )
            _cl_time = np.asarray(sample[time].values)
            _cl_unit = sample[unit].values
        else:
            _cl_coords = _cl_time = _cl_unit = None

        # Clustered-CR1 K_reference increment (variance-conventions.md D2 —
        # the original jwdid SE-gap finding): the within-transform design has
        # NO intercept column (coef_offset = 0), so the absorbed constant
        # contributes the +1 term and the delta is T on the unit-clustered
        # arms. Nestedness runs against the SAME resolved cluster array
        # passed below. The cohort_trends full-dummy branch keeps 0 (its
        # documented L1-convention opt-in), as do survey fits (TSL replaces
        # CR1) and one-way/conley families.
        _cr1_k_adj_w = 0
        if (
            not use_full_dummy
            and self.vcov_type == "hc1"
            and cluster_ids is not None
            and resolved is None
        ):
            _cr1_k_adj_w = absorbed_fe_cr1_k_increment(
                sample,
                [unit, time],
                cluster_ids,
                has_intercept_col=False,
                weights=survey_weights,
            )

        # The kernels are built once, for the scores and the covariate means together (below)
        conley_means = estimated_means and self.vcov_type == "conley"
        coefs, resids, vcov = solve_ols(  # type: ignore[call-overload]  # mypy union-explosion limitation at this many Optional args
            X,
            y,
            cluster_ids=cluster_ids,
            return_vcov=(resolved is None and not conley_means),
            rank_deficient_action=self.rank_deficient_action,
            column_names=col_names if not use_full_dummy else None,
            weights=survey_weights,
            weight_type=survey_weight_type,
            cluster_k_adjustment=_cr1_k_adj_w,
            vcov_type=self.vcov_type,
            conley_coords=_cl_coords,
            conley_cutoff_km=self.conley_cutoff_km,
            conley_metric=self.conley_metric,
            conley_kernel=self.conley_kernel,
            conley_time=_cl_time,
            conley_unit=_cl_unit,
            conley_lag_cutoff=self.conley_lag_cutoff,
        )
        if n_cov_interact and not estimated_means:  # the covariance above stays as it is
            root = X[:, ~np.isnan(coefs)]
            if survey_weights is not None:
                root = root * np.sqrt(survey_weights)[:, None]
            size = np.linalg.norm(root, axis=0)
            size[size == 0] = 1.0
            sv = np.linalg.svd(np.linalg.qr(root / size, mode="r"), compute_uv=False)
            _warn_left_out(sv, 1e-7, "the standard errors may not match the estimates")
        ties = _require_cells_not_aliased(
            gt_keys,
            coefs,
            X,
            coef_offset,
            raw_sizes if raw_sizes is not None else np.ones(len(gt_keys)),
            survey_weights,
            demean_tol=0.0 if use_full_dummy else 1e-12,
            cohort_trends=self.cohort_trends,
        )

        # 4.0 (M-080): the unclustered hc1 within-transform lane (cluster=False)
        # carries the absorbed-FE full-K rescale, so its SE equals the explicit
        # full-dummy HC1 sandwich (fixest vcov="hetero") and matches the
        # library's other within surfaces (LinearRegression, the TWFE
        # event-study core). Conley also runs the within solve but is never
        # rescaled (linalg's classical/hc1 gate); clustered and survey lanes
        # carry their own K accounting. NaN-void on a non-positive full-K df.
        _fe_rank_within: Optional[int] = None
        _fe_scale_w = 1.0
        if (
            vcov is not None
            and cluster_ids is None
            and resolved is None
            and not use_full_dummy
            and self.vcov_type == "hc1"
        ):
            _fe_rank_within = absorbed_fe_rank(
                sample, [unit, time], has_intercept_col=False, weights=survey_weights
            )
            _fe_scale_w = _absorbed_fe_vcov_scale(
                float(X.shape[0]), int((~np.isnan(coefs)).sum()), _fe_rank_within
            )
            if np.isnan(_fe_scale_w):
                vcov = np.full_like(vcov, np.nan)
            elif _fe_scale_w != 1.0:
                vcov = vcov * _fe_scale_w

        # Extract cohort-trend coefficients (paper W2025 Eq. 8.1 ``δ_g``).
        # Trend columns live at the tail of the full-dummy design after
        # the unit + time dummies. Empty dict when cohort_trends=False
        # (matches the no-op contract under default).
        #
        # ``trend_groups`` mirrors the design-build branch above: when
        # there is no never-treated baseline cohort the last cohort's
        # trend column is dropped per paper W2025 Section 5.4's
        # all-treated normalization rule. ``cohort_trend_coefs`` only
        # surfaces the identified cohorts; the dropped cohort's slope
        # is the baseline (zero in deviation form) and is intentionally
        # absent from the dict.
        cohort_trend_coefs: Dict[Any, float] = {}
        if self.cohort_trends and use_full_dummy:
            n_units_for_trend = int(sample[unit].nunique())
            n_times_for_trend = int(sample[time].nunique())
            trend_start_idx = (
                1 + X_design.shape[1] + (n_units_for_trend - 1) + (n_times_for_trend - 1)
            )
            has_never_treated_trend = (sample[cohort] == 0).any()
            trend_groups_extract = groups if has_never_treated_trend else groups[:-1]
            undetermined = []
            for i, g in enumerate(trend_groups_extract):
                idx = trend_start_idx + i
                if idx < len(coefs):
                    cohort_trend_coefs[g] = float(coefs[idx])
                    if ties is not None and ties.aliased(idx):
                        cohort_trend_coefs[g] = float("nan")
                        undetermined.append(g)
                else:
                    cohort_trend_coefs[g] = float("nan")
            if undetermined:
                warnings.warn(
                    "The linear trend of cohort(s) "
                    f"{', '.join(str(g) for g in undetermined)} is not identified, so "
                    "cohort_trend_coefs reports NaN for them. Their trend is collinear with "
                    "other terms of the regression, typically the cohort x covariate term of a "
                    "covariate with a common time trend, such as age. The ATTs do not depend on "
                    "it.",
                    UserWarning,
                    stacklevel=3,
                )

        # Survey TSL vcov replaces cluster-robust vcov
        if resolved is not None:
            from diff_diff.survey import compute_survey_vcov

            nan_mask_ols = np.isnan(coefs)
            if np.any(nan_mask_ols):
                kept = ~nan_mask_ols
                vcov_kept = compute_survey_vcov(X[:, kept], resids, resolved)
                vcov = np.full((len(coefs), len(coefs)), np.nan)
                kept_idx = np.where(kept)[0]
                vcov[np.ix_(kept_idx, kept_idx)] = vcov_kept
            else:
                vcov = compute_survey_vcov(X, resids, resolved)

        # 7. Extract β_{g,t} and build gt_effects dict. Under full-dummy
        # (``coef_offset = 1``), treatment cells occupy columns
        # ``1..1+n_int-1`` (intercept at 0); under within-transform
        # (``coef_offset = 0``), treatment cells occupy columns
        # ``0..n_int-1``. The shift only affects this loop's indexing into
        # ``coefs`` / ``vcov`` — the (g, t) key space and the order of
        # ``gt_keys`` are identical across branches.
        #
        # First pass: collect non-dropped (g, t) cells + att + se. Per-cell
        # df_Satt is computed in a single batched call below (BM DOF section)
        # so per-cell inference fields use the Satterthwaite DOF rather than
        # df_inf=None (normal-theory).
        gt_effects: Dict[Tuple, Dict] = {}
        gt_weights: Dict[Tuple, float] = {}
        gt_coef_index_map: Dict[Tuple, int] = {}  # (g, t) -> full-coef-space index
        for idx, (g, t) in enumerate(gt_keys):
            coef_idx = idx + coef_offset
            if coef_idx >= len(coefs):
                break
            # Skip cells whose coefficient was dropped (rank deficiency)
            if np.isnan(coefs[coef_idx]):
                continue
            att = float(coefs[coef_idx])
            gt_effects[(g, t)] = {
                "att": att,
                "se": float("nan"),
                "t_stat": float("nan"),
                "p_value": float("nan"),
                "conf_int": (float("nan"), float("nan")),
            }
            gt_weights[(g, t)] = _cell_weight_total(
                (sample[cohort] == g) & (sample[time] == t), survey_weights
            )
            gt_coef_index_map[(g, t)] = coef_idx

        # Extract vcov submatrix for identified β_{g,t} only (skip NaN/dropped).
        # Shift by coef_offset so the submatrix lands on treatment cells
        # under full-dummy.
        gt_keys_ordered = list(gt_effects.keys())
        if (vcov is not None or conley_means) and gt_keys_ordered:
            orig_indices = [i + coef_offset for i, k in enumerate(gt_keys) if k in gt_effects]
            if conley_means:
                gt_vcov = np.full((len(orig_indices), len(orig_indices)), np.nan)
            else:
                gt_vcov = vcov[np.ix_(orig_indices, orig_indices)]
        else:
            gt_vcov = None

        # A cell that is missing here is refused below
        mean_influence: Optional[np.ndarray] = None
        row_influence: List[np.ndarray] = []
        no_slopes: List[Tuple] = []
        if gt_vcov is not None and estimated_means and len(gt_effects) == len(gt_keys):
            column_of = np.where(stay, coef_offset + np.cumsum(stay) - 1, -1)
            slopes = np.append(np.nan_to_num(coefs), 0.0)[column_of]
            effects = []
            for idx, key in enumerate(gt_keys_ordered):
                rows = np.flatnonzero(design[:, idx])
                terms = len(gt_keys) + idx * n_cov_interact + np.arange(n_cov_interact)
                effects.append((rows, design[np.ix_(rows, terms)] @ slopes[terms]))
            mean_influence = _covariate_mean_influence(
                effects, len(sample), survey_weights, cluster_ids, resolved is not None
            )
            kept_cols = np.flatnonzero(~np.isnan(coefs))
            if conley_means:
                gt_vcov = _conley_covariance(
                    mean_influence,
                    X[:, kept_cols],
                    np.searchsorted(kept_cols, orig_indices),
                    resids,
                    cluster_ids,
                    coords=_cl_coords,
                    cutoff=self.conley_cutoff_km,
                    metric=self.conley_metric,
                    kernel=self.conley_kernel,
                    time=_cl_time,
                    unit=_cl_unit,
                    lag_cutoff=self.conley_lag_cutoff,
                )
            else:
                gt_vcov = _add_mean_influence(
                    gt_vcov,
                    mean_influence,
                    X[:, kept_cols],
                    1.0 * (np.array(orig_indices)[:, None] == kept_cols),
                    resids,
                    survey_weights,
                    cluster_ids,
                    resolved,
                    vcov_type=self.vcov_type,
                    cluster_k_adjustment=_cr1_k_adj_w,
                    fe_scale=_fe_scale_w,
                    keep=row_influence,
                )
            assert sizes is not None
            unknown = _cells_without_slopes(
                design,
                sizes,
                stay,
                X,
                X if projected is None else projected,
                coefs,
                coef_offset,
                len(gt_keys),
                n_cov_interact,
                survey_weights,
                None if fixed_effects is None else np.hstack(fixed_effects),
                0.0 if use_full_dummy else 1e-12,
            )
            no_slopes = [gt_keys_ordered[idx] for idx in unknown]
            gt_vcov[unknown, :] = gt_vcov[:, unknown] = np.nan
            mean_influence[:, unknown] = np.nan
        if gt_vcov is not None:
            for key, variance in zip(gt_keys_ordered, np.diag(gt_vcov)):
                gt_effects[key]["se"] = standard_error(variance)

        # 8. Bell-McCaffrey contrast DOF threading for hc2_bm. Computes (in
        # one batched call) the per-coefficient ``df_Satt`` for every
        # present ``(g, t)`` cell AND the post-period-average overall ATT
        # contrast DOF. Per-cell DOFs are applied to ``gt_effects`` inference
        # below (8a); the overall DOF is applied to the simple aggregation
        # (8b). BM artifacts (X, cluster_ids, bread, coef_index_map) are
        # also stashed on the Results object so that downstream
        # ``aggregate("group" | "calendar" | "event")`` can compute contrast-
        # specific DOFs lazily without recomputing the full-dummy fit.
        # Mirrors the SunAbraham PR #472 pattern at
        # ``sun_abraham.py:1008-1097`` and the StackedDiD PR #479 R3 fix.
        # Per ``feedback_bm_contrast_dof_fail_closed``: when DOF is
        # unavailable (helper raises or returns non-finite), affected
        # user-facing inference is NaN rather than falling back to
        # ``safe_inference(df=None)`` (silent normal-theory).
        overall_att_bm_dof: Optional[float] = None
        per_cell_bm_dof: Dict[Tuple, float] = {}
        bm_artifacts: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[Tuple, int]]] = None
        # Knob-resolved analytical fallback df for ALL OLS arms (3.9 tail-df
        # consolidation): ONE variable that every non-BM branch of the 8a/8b
        # ladders below consumes. Residual df per design shape — full-dummy
        # arms (classical/hc2/hc2_bm/cohort_trends, incl. hc1+cohort_trends)
        # use ``n − k_kept``, exactly the historical ``df_one_way`` formula,
        # so classical/hc2 stay bit-identical under the default; the
        # within-transform arm (hc1/conley) additionally subtracts the
        # absorbed [unit, time] rank. Survey df keeps precedence (df_inf);
        # otherwise resolve through the ``df_convention`` knob — ``G − 1``
        # under the 4.0 default "cluster" (hc1-clustered only; conley has
        # no documented G−1 reference and passes ``n_clusters=None``),
        # residual t under "residual" (the 3.9 fix: hc1 arms previously
        # dropped to silent normal theory; conley stays at
        # ``n_clusters=None``), z under "normal". ``resolve_tail_df``'s
        # guard returns None on a non-positive residual df, reproducing the
        # old ``df_one_way = NaN → df_inf`` degenerate lane.
        df_fallback: Optional[float] = None
        if resolved is not None:
            df_fallback = df_inf  # survey design df wins under every knob value
        elif vcov is not None or conley_means:
            n_kept = int((~np.isnan(coefs)).sum())
            if use_full_dummy:
                df_res = float(X.shape[0] - n_kept)
            else:
                df_res = float(
                    X.shape[0]
                    - n_kept
                    - (
                        _fe_rank_within
                        if _fe_rank_within is not None
                        else absorbed_fe_rank(
                            sample,
                            [unit, time],
                            has_intercept_col=False,
                            weights=survey_weights,
                        )
                    )
                )
            _g_eff_w = (
                effective_cluster_count(cluster_ids, survey_weights)
                if (self.vcov_type == "hc1" and cluster_ids is not None)
                else None
            )
            df_fallback = resolve_tail_df(
                self.df_convention, residual_df=df_res, n_clusters=_g_eff_w
            )
        if (
            self.vcov_type == "hc2_bm"
            and use_full_dummy
            and resolved is None
            and vcov is not None
            and gt_keys_ordered
            and cluster_ids is not None
        ):
            from diff_diff.linalg import _compute_cr2_bm_contrast_dof

            # Honor rank deficiency: solve_ols sets coefs[i] = NaN for dropped
            # columns. The full-design bread (X.T @ X) is singular on the
            # dropped columns, so _compute_cr2_bm_contrast_dof would
            # LinAlgError on it. Reduce X / bread / contrasts to the kept-
            # column subspace before computing BM DOF (matches the existing
            # event-study core pattern in estimators.py and SA's full-dummy
            # behavior). Identified (g, t) cells survive; cells whose
            # treatment-cell coefficient was dropped get per_cell_bm_dof=NaN
            # and the gt_effects loop fail-closes their inference.
            nan_mask = np.isnan(coefs)
            kept_indices = np.where(~nan_mask)[0]
            kept_set = set(int(i) for i in kept_indices.tolist())
            X_red = X[:, kept_indices]
            bread_red = X_red.T @ X_red
            # Map full-coef index → reduced-coef index for kept columns only.
            full_to_reduced: Dict[int, int] = {
                int(full_idx): red_pos for red_pos, full_idx in enumerate(kept_indices)
            }
            # Reduced coef-index map for (g, t) cells whose coefficient was
            # kept; cells with dropped coefficients are absent here and will
            # be fail-closed at gt_effects inference + aggregate() time.
            reduced_coef_idx_map: Dict[Tuple, int] = {
                k: full_to_reduced[v] for k, v in gt_coef_index_map.items() if int(v) in kept_set
            }
            n_red = X_red.shape[1]
            # Per-cell one-hot contrasts (kept cells only). Dropped cells get
            # NaN per_cell_bm_dof (caller fail-closes inference fields).
            per_cell_keys_kept = [k for k in gt_keys_ordered if k in reduced_coef_idx_map]
            per_cell_keys_dropped = [k for k in gt_keys_ordered if k not in reduced_coef_idx_map]
            # Overall ATT contrast across post-period kept cells.
            post_keys = [(g, t) for (g, t) in gt_keys_ordered if t >= g]
            post_keys_kept = [k for k in post_keys if k in reduced_coef_idx_map]
            w_total_post = sum(gt_weights.get(k, 0) for k in post_keys_kept)
            overall_contrast = np.zeros(n_red)
            if w_total_post > 0:
                for k in post_keys_kept:
                    overall_contrast[reduced_coef_idx_map[k]] = gt_weights[k] / w_total_post
            include_overall = w_total_post > 0 and bool(np.any(overall_contrast != 0))
            cols: List[np.ndarray] = []
            for k in per_cell_keys_kept:
                col = np.zeros(n_red)
                col[reduced_coef_idx_map[k]] = 1.0
                cols.append(col)
            if include_overall:
                cols.append(overall_contrast)
            if cols:
                contrasts_matrix = np.column_stack(cols)
                try:
                    dof_vec = _compute_cr2_bm_contrast_dof(
                        X_red, cluster_ids, bread_red, contrasts_matrix
                    )
                    for i, k in enumerate(per_cell_keys_kept):
                        candidate = float(dof_vec[i])
                        per_cell_bm_dof[k] = candidate if np.isfinite(candidate) else float("nan")
                    if include_overall:
                        candidate = float(dof_vec[-1])
                        overall_att_bm_dof = candidate if np.isfinite(candidate) else float("nan")
                except (ValueError, np.linalg.LinAlgError) as exc:
                    warnings.warn(
                        f"WooldridgeDiD(vcov_type='hc2_bm') analytical "
                        f"inference could not compute Bell-McCaffrey "
                        f"contrast DOF ({type(exc).__name__}: {exc}). "
                        "Affected per-cell and overall inference (t_stat / "
                        "p_value / conf_int) will be NaN to preserve the "
                        "hc2_bm contract.",
                        UserWarning,
                        stacklevel=3,
                    )
                    for k in per_cell_keys_kept:
                        per_cell_bm_dof[k] = float("nan")
                    if include_overall:
                        overall_att_bm_dof = float("nan")
            # Cells whose coefficient was dropped get NaN regardless of
            # whether the batched call succeeded.
            for k in per_cell_keys_dropped:
                per_cell_bm_dof[k] = float("nan")
            # Stash REDUCED artifacts for ``aggregate()`` so the lazy
            # contrast DOF computation operates in the same reduced
            # coefficient space and avoids the singular full-design bread.
            bm_artifacts = (X_red, cluster_ids, bread_red, reduced_coef_idx_map)

        # 8a. Apply DOF threading (or fail-closed NaN) to ``gt_effects``:
        # hc2_bm uses per-cell BM Satterthwaite DOF; every other OLS arm
        # consumes the ONE knob-resolved ``df_fallback`` (survey df on
        # surveyed fits, else the df_convention resolution over the per-shape
        # residual df — classical/hc2 reproduce the historical df_one_way
        # values bit-for-bit under the default). Per
        # ``feedback_bm_contrast_dof_fail_closed``: NaN BM DOF emits NaN
        # inference fields (never normal-theory).
        for (g, t), eff in gt_effects.items():
            if self.vcov_type == "hc2_bm" and use_full_dummy and resolved is None:
                cell_dof = per_cell_bm_dof.get((g, t), float("nan"))
                if np.isfinite(cell_dof):
                    t_stat, p_value, conf_int = safe_inference(
                        eff["att"], eff["se"], alpha=self.alpha, df=cell_dof
                    )
                else:
                    t_stat = float("nan")
                    p_value = float("nan")
                    conf_int = (float("nan"), float("nan"))
            else:
                # Every non-BM arm consumes the ONE knob-resolved fallback:
                # survey df on surveyed fits, else the df_convention-resolved
                # analytical df (t(G-1) under the default on hc1-clustered
                # fits; classical/hc2 reproduce the historical df_one_way
                # values bit-for-bit).
                t_stat, p_value, conf_int = safe_inference(
                    eff["att"], eff["se"], alpha=self.alpha, df=df_fallback
                )
            eff["t_stat"] = t_stat
            eff["p_value"] = p_value
            eff["conf_int"] = conf_int

        # 8b. Simple aggregation (always computed). DOF threading mirrors 8a:
        # hc2_bm uses the overall ATT BM contrast DOF (fail-closed NaN if
        # unavailable); every other arm uses the knob-resolved ``df_fallback``
        # (survey df on surveyed fits, else the df_convention resolution).
        if self.vcov_type == "hc2_bm" and use_full_dummy and resolved is None:
            if overall_att_bm_dof is not None and np.isfinite(overall_att_bm_dof):
                overall = _compute_weighted_agg(
                    gt_effects,
                    gt_weights,
                    gt_keys_ordered,
                    gt_vcov,
                    self.alpha,
                    df=overall_att_bm_dof,
                )
            else:
                # BM DOF unavailable: preserve att + se from a finite-df run
                # (so the user-facing att/se still match the sandwich), then
                # NaN-out the inference fields.
                overall = _compute_weighted_agg(
                    gt_effects,
                    gt_weights,
                    gt_keys_ordered,
                    gt_vcov,
                    self.alpha,
                    df=df_inf,
                )
                overall = {
                    "att": overall["att"],
                    "se": overall["se"],
                    "t_stat": float("nan"),
                    "p_value": float("nan"),
                    "conf_int": (float("nan"), float("nan")),
                }
        else:
            overall = _compute_weighted_agg(
                gt_effects, gt_weights, gt_keys_ordered, gt_vcov, self.alpha, df_fallback
            )

        # Metadata
        n_treated = int(sample[sample[cohort] > 0][unit].nunique())
        n_control = self._count_control_units(sample, unit, cohort, time)
        all_times = sorted(sample[time].unique().tolist())
        # Per-cohort unit counts ``N_g`` (paper Eqs. 7.4, 7.6) — needed by
        # ``aggregate(weights="cohort_share")``.
        # Results metadata is CELLS-derived (see `_cells_derived_groups`); the
        # design-side `groups` above stays PRESENT-cohort.
        result_groups = _cells_derived_groups(gt_effects)
        n_g_per_cohort = {
            g: int(sample[sample[cohort] == g][unit].nunique()) for g in result_groups
        }

        _require_complete_cell_set(gt_keys, gt_effects)
        _require_estimable_overall_att(overall, gt_effects, self.anticipation, self.control_group)

        results = WooldridgeDiDResults(
            group_time_effects=gt_effects,
            att=overall["att"],
            se=overall["se"],
            t_stat=overall["t_stat"],
            p_value=overall["p_value"],
            conf_int=overall["conf_int"],
            method=self.method,
            control_group=self.control_group,
            groups=result_groups,
            time_periods=all_times,
            n_obs=len(sample),
            n_treated_units=n_treated,
            n_control_units=n_control,
            alpha=self.alpha,
            anticipation=self.anticipation,
            survey_metadata=survey_metadata,
            vcov_type=self.vcov_type,
            # Cluster metadata: ``None`` under survey TSL because the
            # analytical sandwich (and its cluster_ids) was overridden by
            # the survey variance; ``survey_metadata`` carries the
            # design-side stratification/PSU instead. Under non-survey, the
            # analytical cluster (default unit, dropped for explicit one-way).
            cluster_name=(None if resolved is not None else cluster_col),
            n_clusters=(
                None
                if resolved is not None
                else (int(np.unique(cluster_ids).size) if cluster_ids is not None else None)
            ),
            conley_lag_cutoff=(self.conley_lag_cutoff if self.vcov_type == "conley" else None),
            _gt_weights=gt_weights,
            _n_g_per_cohort=n_g_per_cohort,
            _gt_vcov=gt_vcov,
            _gt_keys=gt_keys_ordered,
            _no_slopes=no_slopes,
            _df_survey=df_inf,
            _bm_per_cell_dof=per_cell_bm_dof,
            _bm_artifacts=bm_artifacts,
            _df_analytic_fallback=df_fallback,
            df_convention=self.df_convention,
            cohort_trend_coefs=cohort_trend_coefs,
            cohort_trends=self.cohort_trends,
        )

        def cell_influence() -> np.ndarray:
            if row_influence:
                return row_influence[0]
            kept = np.flatnonzero(~np.isnan(coefs))
            return _score_influence(
                X[:, kept],
                1.0 * (np.array(orig_indices)[:, None] == kept),
                resids,
                survey_weights,
                cluster_ids,
                resolved,
                vcov_type=self.vcov_type,
                cluster_k_adjustment=_cr1_k_adj_w,
                warn=False,  # the warnings of the fit have told it
            )

        conley_fit = None
        if self.vcov_type == "conley":
            assert _cl_coords is not None and _cl_time is not None
            assert self.conley_cutoff_km is not None
            conley_fit = _Conley(
                _cl_coords, _cl_time, self.conley_cutoff_km, self.conley_metric, self.conley_kernel
            )
        cell_of_row = self._count_shares(
            results,
            sample,
            unit,
            time,
            cohort,
            survey_weights,
            cell_influence,
            cluster_ids=cluster_ids,
            survey=resolved,
            conley=conley_fit,
            bm_df=overall_att_bm_dof,
        )

        # 9. Optional multiplier bootstrap (overrides analytic SE for overall ATT).
        # Clusters at ``self.cluster``, or at unit when it is None (via the
        # ``cluster_ids_bootstrap`` variable set just below the cluster-
        # handling block at the top of _fit_ols) — i.e., the bootstrap
        # honors the user's explicit ``cluster=X`` and falls back to unit
        # only when ``cluster=None`` (the panel's natural unit of variation).
        # The fit() guard at the top rejects ``n_bootstrap > 0`` +
        # ``vcov_type in {"hc2","classical"}`` regardless of cluster, so
        # under any combination that reaches here, the bootstrap cluster
        # matches the analytical cluster on hc1/hc2_bm paths.
        if self.n_bootstrap > 0:
            rng = np.random.default_rng(self.seed)
            unique_boot_clusters = np.unique(cluster_ids_bootstrap)
            n_boot_clusters = len(unique_boot_clusters)
            post_keys = [(g, t) for (g, t) in gt_keys_ordered if t >= g]
            w_total_b = sum(gt_weights.get(k, 0) for k in post_keys)
            boot_atts: List[float] = []
            # The draws keep the covariates, so the sampling error of their means is added
            mean_part = np.zeros(len(sample))
            if mean_influence is not None and w_total_b > 0:
                averaged = [k in post_keys for k in gt_keys_ordered]
                share = np.array([gt_weights[k] for k in post_keys]) / w_total_b
                mean_part = mean_influence[:, averaged] @ share
            unit_part = np.zeros(0)  # where clusters split units, the sizes get their own draws
            unit_codes = pd.factorize(sample[unit])[0]
            if cell_of_row is not None and w_total_b > 0 and results._contrast(post_keys)[2] != 0:
                share_part = results._size_influence(post_keys, cell_of_row)
                by_cluster = _nested(unit_codes, pd.factorize(cluster_ids_bootstrap)[0])
                draws = n_boot_clusters if by_cluster else int(unit_codes.max()) + 1
                share_part = share_part * np.sqrt(draws / max(draws - 1, 1))
                if by_cluster:
                    mean_part = mean_part + share_part
                else:
                    unit_part = np.bincount(unit_codes, weights=share_part)
            # Slopes that are not identified: every draw would be NaN
            no_draws = bool(np.isnan(mean_part).any())

            def multipliers(size: int) -> np.ndarray:
                if self.bootstrap_weights == "rademacher":
                    return rng.choice([-1.0, 1.0], size=size)
                if self.bootstrap_weights == "webb":
                    return rng.choice(
                        [-np.sqrt(1.5), -1.0, -np.sqrt(0.5), np.sqrt(0.5), 1.0, np.sqrt(1.5)],
                        size=size,
                    )
                phi = (1 + np.sqrt(5)) / 2  # mammen
                return rng.choice(
                    [-(phi - 1), phi],
                    p=[phi / np.sqrt(5), (phi - 1) / np.sqrt(5)],
                    size=size,
                )

            for _ in range(0 if no_draws else self.n_bootstrap):
                cl_weights = multipliers(n_boot_clusters)
                obs_weights = cl_weights[
                    np.searchsorted(unique_boot_clusters, cluster_ids_bootstrap)
                ]
                y_boot = y + obs_weights * resids
                # Thread vcov_type for grep consistency (no-op at runtime
                # because ``return_vcov=False``). Pass the analytical
                # ``cluster_ids`` (which may be ``None`` under one-way
                # explicit + ``cluster=None`` — the fit() guard prevents
                # that combination from reaching here).
                coefs_b, _, _ = solve_ols(
                    X,
                    y_boot,
                    cluster_ids=cluster_ids,
                    return_vcov=False,
                    rank_deficient_action="silent",
                    vcov_type=self.vcov_type,
                )
                if w_total_b > 0:
                    att_b = (
                        sum(
                            gt_weights.get(k, 0) * float(coefs_b[i + coef_offset])
                            for i, k in enumerate(gt_keys)
                            if k in post_keys and i + coef_offset < len(coefs_b)
                        )
                        / w_total_b
                    )
                    att_b += float(obs_weights @ mean_part)
                    if unit_part.size:
                        att_b += float(multipliers(len(unit_part)) @ unit_part)
                    boot_atts.append(att_b)
            if boot_atts or no_draws:
                boot_se = float("nan") if no_draws else float(np.std(boot_atts, ddof=1))
                t_stat_b, p_b, ci_b = safe_inference(results.att, boot_se, alpha=self.alpha)
                results.se = boot_se
                results.t_stat = t_stat_b
                results.p_value = p_b
                results.conf_int = ci_b
                results._bootstrap_used = True

        if resolved is not None and X_design.shape[1] > len(gt_keys):
            at = [coef_offset + i for i in range(len(gt_keys))]
            results.__dict__["_moves"] = lambda: moving_outcomes(X, at, coefs, survey_weights)
        return results, resolved

    def _fit_logit(
        self,
        sample: pd.DataFrame,
        outcome: str,
        unit: str,
        time: str,
        cohort: str,
        X_int: np.ndarray,
        col_names: List[str],
        gt_keys: List[Tuple],
        int_col_names: List[str],
        groups: List[Any],
        n_cov_interact: int = 0,
        survey_design=None,
        raw_sizes: Optional[np.ndarray] = None,
    ) -> Tuple[WooldridgeDiDResults, Optional["ResolvedSurveyDesign"]]:
        """Logit path: cohort + time additive FEs + solve_logit + ASF ATT.

        Matches Stata jwdid method(logit): logit y [treatment_interactions]
        i.gvar i.tvar — cohort main effects + time main effects (additive),
        not cohort×time saturated group FEs.
        """
        n_int = len(int_col_names)

        y = sample[outcome].values.astype(float)
        if not np.all(np.isfinite(y)):
            raise ValueError("Outcome contains non-finite values (NaN/Inf).")
        user_cluster = None if self.cluster is False else self.cluster
        # 4.0 (M-080): cluster=False -> the plain QMLE HC1 sandwich
        # (compute_robust_vcov with cluster_ids=None); inference stays
        # normal-theory (or the survey df) - only the SE moves.
        cluster_col: Optional[str] = user_cluster if user_cluster is not None else unit
        if self.cluster is False:
            cluster_col = None
        cluster_ids: Optional[np.ndarray] = (
            sample[cluster_col].values if cluster_col is not None else None
        )

        # Resolve survey design, inject cluster as PSU only when user explicitly set cluster=
        survey_cluster_ids = cluster_ids if user_cluster is not None else None
        resolved, survey_weights, survey_weight_type, survey_metadata, df_inf = (
            _resolve_survey_for_wooldridge(survey_design, sample, survey_cluster_ids, user_cluster)
        )
        _has_survey = resolved is not None

        # Design matrix: treatment interactions + cohort FEs + time FEs
        # This matches Stata's `i.gvar i.tvar` specification.
        cohort_dummies = _cohort_dummies(sample[cohort], survey_weights)
        time_dummies = pd.get_dummies(sample[time], drop_first=True).values.astype(float)
        X_full = np.hstack([X_int, cohort_dummies, time_dummies])

        weighted_y = y if survey_weights is None else y[survey_weights > 0]
        if np.any(weighted_y < 0) or np.any(weighted_y > 1):
            raise ValueError(
                f"method='logit' requires outcomes in [0, 1]. "
                f"Got range [{weighted_y.min():.4f}, {weighted_y.max():.4f}]."
            )
        if np.all(weighted_y == 0) or np.all(weighted_y == 1):
            raise ValueError(
                f"method='logit': the outcome is {weighted_y[0]:.0f} in every row with positive "
                "weight, so there is no finite fit."
            )
        solver: Dict[str, Any] = {}
        beta, probs = solve_logit(
            X_full,
            y,
            rank_deficient_action=self.rank_deficient_action,
            weights=survey_weights,
            diagnostics_out=solver,
            emit_fit_warnings=False,  # see below
            outcome_model=True,
        )
        X_with_intercept = np.column_stack([np.ones(len(y)), X_full])
        _require_cells_not_aliased(
            gt_keys,
            beta,
            X_with_intercept,
            1,
            raw_sizes if raw_sizes is not None else np.ones(n_int),
            survey_weights,
            n_cov_interact=n_cov_interact,
        )
        # solve_logit prepends intercept — beta[0] is intercept, beta[1:] are X_full cols
        beta_int_cols = beta[1 : n_int + 1]  # treatment interaction coefficients

        # Handle rank-deficient designs: identify kept columns, compute vcov
        # on reduced design, then expand back
        nan_mask = np.isnan(beta)
        beta_clean = np.where(nan_mask, 0.0, beta)
        kept_beta = ~nan_mask

        # Outcomes that are all 0 or all 1 can leave coefficients without a finite estimate, as
        # in the Poisson fit. The rows behind them then have a fitted probability of exactly 0
        # or 1, and the rest of the model is refitted without them, in the coefficient
        # directions the other rows determine.
        separated = np.zeros(len(y), dtype=bool)
        directions = np.eye(len(beta))[:, kept_beta]
        exact_means: Dict[Any, np.ndarray] = {}
        if np.any((y == 0) | (y == 1)) and not _logit_fit_is_finite(
            X_with_intercept[:, kept_beta], y, probs, survey_weights
        ):
            separated, determined, exact_means, lost = _separated_outcomes(
                X_with_intercept[:, kept_beta],
                y,
                survey_weights,
                lambda: _counterfactual_design(
                    X_with_intercept,
                    kept_beta,
                    gt_keys[:n_int],
                    sample[cohort].to_numpy(),
                    sample[time].to_numpy(),
                    n_cov_interact,
                    survey_weights,
                ),
                "logit",
            )
            _require_counterfactuals(lost, "logit")
            directions = directions @ determined
        if not separated.any() and not solver["converged"]:
            # The maximum is finite, but the full steps overshot it. Same design, so the
            # same columns are left out; what was already warned about is not repeated.
            beta, probs = solve_logit(
                X_full,
                y,
                max_iter=100,
                rank_deficient_action="silent",
                weights=survey_weights,
                epv_threshold=0.0,
                diagnostics_out=solver,
                emit_fit_warnings=False,
                outcome_model=True,
                step_halving=True,
            )
            if not solver["converged"]:
                raise ValueError(_LOGIT_NOT_CONVERGED)
            beta_clean = np.where(nan_mask, 0.0, beta)
        if not separated.any():  # otherwise the refit replaces that fit
            for message in solver["fit_warnings"]:
                warnings.warn(message, UserWarning)
        if separated.any():
            rest = ~separated if survey_weights is None else ~separated & (survey_weights > 0)
            beta_clean = directions @ _refit_logit(
                X_with_intercept[rest] @ directions,
                y[rest],
                None if survey_weights is None else survey_weights[rest],
            )
            probs = _logistic(np.clip(X_with_intercept @ beta_clean, -500, 500))
            probs[separated] = y[separated]
            warnings.warn(
                f"method='logit': some groups of observations {_PREDICTED_EXACTLY['logit']}, "
                "so their fitted probabilities are 0 or 1 and the coefficients that describe "
                "them have no finite estimate. The reported ATTs do not depend on those "
                "coefficients.",
                UserWarning,
                stacklevel=3,
            )

        # QMLE sandwich vcov
        resids = y - probs

        if separated.any():
            # Rows with a probability of 0 or 1 add nothing to the variance but stay in the
            # sample counts.
            info = np.maximum(probs * (1 - probs), np.finfo(np.float64).tiny)
            if directions.shape[1]:
                X_vcov, directions = _information_basis(
                    X_with_intercept @ directions, directions, info, survey_weights, "logit"
                )
            else:
                # Every outcome is predicted exactly and all scores are zero. A placeholder
                # column on which no ATT depends keeps the checks of the design and an
                # undefined variance (one PSU).
                X_vcov, directions = np.ones((len(y), 1)), np.zeros((len(beta), 1))
                info = np.ones(len(y))
            if _has_survey:
                from diff_diff.survey import compute_survey_vcov

                vcov_reduced = compute_survey_vcov(
                    X_vcov * np.sqrt(info)[:, None], resids / np.sqrt(info), resolved
                )
            else:
                vcov_reduced = compute_robust_vcov(
                    X_vcov,
                    resids,
                    cluster_ids=cluster_ids,
                    weights=info,
                    weight_type="aweight",
                )
        elif _has_survey:
            # X_tilde trick: transform design matrix so compute_survey_vcov
            # produces the correct QMLE sandwich for nonlinear models.
            # Bread: (X_tilde'WX_tilde)^{-1} = (X'diag(w*V)X)^{-1}
            # Scores: w*X_tilde*r_tilde = w*X*(y-mu)
            from diff_diff.survey import compute_survey_vcov

            V = probs * (1 - probs)
            sqrt_V = np.sqrt(np.clip(V, 1e-20, None))
            X_tilde = X_with_intercept * sqrt_V[:, None]
            r_tilde = resids / sqrt_V
            if np.any(nan_mask):
                X_tilde_r = X_tilde[:, kept_beta]
                vcov_reduced = compute_survey_vcov(X_tilde_r, r_tilde, resolved)
                k_full = len(beta)
                vcov_full = np.full((k_full, k_full), np.nan)
                kept_idx = np.where(kept_beta)[0]
                vcov_full[np.ix_(kept_idx, kept_idx)] = vcov_reduced
            else:
                vcov_full = compute_survey_vcov(X_tilde, r_tilde, resolved)
        else:
            # Cluster-robust QMLE sandwich (non-survey path)
            if np.any(nan_mask):
                X_reduced = X_with_intercept[:, kept_beta]
                vcov_reduced = compute_robust_vcov(
                    X_reduced,
                    resids,
                    cluster_ids=cluster_ids,
                    weights=probs * (1 - probs),
                    weight_type="aweight",
                )
                k_full = len(beta)
                vcov_full = np.full((k_full, k_full), np.nan)
                kept_idx = np.where(kept_beta)[0]
                vcov_full[np.ix_(kept_idx, kept_idx)] = vcov_reduced
            else:
                vcov_full = compute_robust_vcov(
                    X_with_intercept,
                    resids,
                    cluster_ids=cluster_ids,
                    weights=probs * (1 - probs),
                    weight_type="aweight",
                )
        beta = beta_clean
        # Use the reduced vcov, where there is one, for all standard errors below
        vcov_se = vcov_reduced if separated.any() or np.any(nan_mask) else vcov_full

        # Survey-weighted averaging helpers for ASF computation
        def _avg(a, cell_mask):
            if survey_weights is not None:
                return float(np.average(a, weights=survey_weights[cell_mask]))
            return float(np.mean(a))

        def _avg_ax0(a, cell_mask):
            if survey_weights is not None:
                return np.average(a, weights=survey_weights[cell_mask], axis=0)
            return np.mean(a, axis=0)

        # ASF ATT(g,t) for treated units in each cell
        gt_effects: Dict[Tuple, Dict] = {}
        gt_weights: Dict[Tuple, float] = {}
        gt_grads: Dict[Tuple, np.ndarray] = {}  # store per-cell gradients for aggregate SE
        effects = []  # rows of each cell and their effects
        for idx, (g, t) in enumerate(gt_keys):
            if idx >= n_int:
                break
            cell_mask = (sample[cohort] == g) & (sample[time] == t)
            if cell_mask.sum() == 0:
                continue
            # Skip cells whose interaction coefficient was dropped (rank deficiency)
            # Skip cells where all survey weights are zero (non-estimable)
            if survey_weights is not None and np.sum(survey_weights[cell_mask]) == 0:
                continue
            if np.isnan(beta_int_cols[idx]):
                continue
            delta = beta[1 + idx]
            if separated.any() and survey_weights is not None:
                cell_mask = cell_mask & (survey_weights > 0)
            eta_base = X_with_intercept[cell_mask] @ beta
            # Counterfactual: zero the FULL treatment block for cell (g,t).
            # This includes the scalar cell effect δ_{g,t} AND any cell ×
            # covariate interaction effects ξ_{g,t,j} * x_hat_j (W2023 Eq. 3.15).
            delta_total = np.full(cell_mask.sum(), float(delta))
            for j in range(n_cov_interact):
                coef_pos = 1 + n_int + idx * n_cov_interact + j
                if coef_pos < len(beta):
                    x_hat_j = X_with_intercept[cell_mask, coef_pos]
                    delta_total = delta_total + beta[coef_pos] * x_hat_j
            eta_0 = eta_base - delta_total
            p_1, slope_1 = _logistic(eta_base), _logistic_deriv(eta_base)
            p_0, slope_0 = _logistic(eta_0), _logistic_deriv(eta_0)
            if separated.any():
                cell_rows = np.flatnonzero(cell_mask.to_numpy())
                sure = separated[cell_rows]
                p_1[sure], slope_1[sure] = y[cell_rows][sure], 0.0
                sure = ~np.isnan(exact_means[(g, t)])
                p_0[sure], slope_0[sure] = exact_means[(g, t)][sure], 0.0
            att = _avg(p_1 - p_0, cell_mask)
            effects.append((np.flatnonzero(cell_mask), p_1 - p_0))
            # Delta method gradient: d(ATT)/d(β)
            #   for nuisance p: mean_i[(Λ'(η_1) - Λ'(η_0)) * X_p]
            #   for cell intercept: mean_i[Λ'(η_1)]
            #   for cell × cov j: mean_i[Λ'(η_1) * x_hat_j]
            d_diff = slope_1 - slope_0
            grad = _avg_ax0(X_with_intercept[cell_mask] * d_diff[:, None], cell_mask)
            grad[1 + idx] = _avg(slope_1, cell_mask)
            for j in range(n_cov_interact):
                coef_pos = 1 + n_int + idx * n_cov_interact + j
                if coef_pos < len(beta):
                    x_hat_j = X_with_intercept[cell_mask, coef_pos]
                    grad[coef_pos] = _avg(slope_1 * x_hat_j, cell_mask)
            # Compute SE in reduced parameter space if rank-deficient or separated
            if separated.any():
                grad = grad @ directions
            elif np.any(nan_mask):
                grad = grad[kept_beta]
            se = float(np.sqrt(max(float(grad @ vcov_se @ grad), 0.0)))
            t_stat, p_value, conf_int = safe_inference(att, se, alpha=self.alpha, df=df_inf)
            gt_effects[(g, t)] = {
                "att": att,
                "se": se,
                "t_stat": t_stat,
                "p_value": p_value,
                "conf_int": conf_int,
            }
            gt_weights[(g, t)] = _cell_weight_total(cell_mask, survey_weights)
            gt_grads[(g, t)] = grad

        gt_keys_ordered = [k for k in gt_keys if k in gt_effects]
        # ATT-level covariance: J @ vcov @ J' where J rows are per-cell gradients
        row_influence: List[np.ndarray] = []
        if gt_keys_ordered:
            J = np.array([gt_grads[k] for k in gt_keys_ordered])
            gt_vcov = J @ vcov_se @ J.T
            if n_cov_interact:
                # The ATTs average over the covariates of the cells, which are a sample too
                gt_vcov = _add_mean_influence(
                    gt_vcov,
                    _covariate_mean_influence(
                        effects, len(y), survey_weights, cluster_ids, _has_survey
                    ),
                    X_vcov if separated.any() else X_with_intercept[:, kept_beta],
                    J,
                    resids,
                    survey_weights,
                    cluster_ids,
                    resolved,
                    info=info if separated.any() else probs * (1 - probs),
                    keep=row_influence,
                )
                for idx, cell in enumerate(gt_effects.values()):
                    cell["se"] = float(np.sqrt(max(gt_vcov[idx, idx], 0.0)))
                    cell["t_stat"], cell["p_value"], cell["conf_int"] = safe_inference(
                        cell["att"], cell["se"], alpha=self.alpha, df=df_inf
                    )
        else:
            gt_vcov = None

        # Overall SE via joint delta method: ∇β(overall_att) = Σ w_k/w_total * grad_k
        post_keys = [(g, t) for (g, t) in gt_keys_ordered if t >= g]
        w_total = sum(gt_weights.get(k, 0) for k in post_keys)
        if w_total > 0 and post_keys and not n_cov_interact:
            overall_att = sum(gt_weights[k] * gt_effects[k]["att"] for k in post_keys) / w_total
            agg_grad = sum((gt_weights[k] / w_total) * gt_grads[k] for k in post_keys)
            post_weights = np.array(
                [gt_weights[k] / w_total if k[1] >= k[0] else 0.0 for k in gt_keys_ordered]
            )
            overall_se = _gradient_se(agg_grad, vcov_se, gt_vcov, post_weights)
            t_stat, p_value, conf_int = safe_inference(
                overall_att, overall_se, alpha=self.alpha, df=df_inf
            )
            overall = {
                "att": overall_att,
                "se": overall_se,
                "t_stat": t_stat,
                "p_value": p_value,
                "conf_int": conf_int,
            }
        else:
            overall = _compute_weighted_agg(
                gt_effects, gt_weights, gt_keys_ordered, gt_vcov, self.alpha, df=df_inf
            )

        _require_complete_cell_set(gt_keys, gt_effects)
        _require_estimable_overall_att(overall, gt_effects, self.anticipation, self.control_group)

        results = WooldridgeDiDResults(
            group_time_effects=gt_effects,
            att=overall["att"],
            se=overall["se"],
            t_stat=overall["t_stat"],
            p_value=overall["p_value"],
            conf_int=overall["conf_int"],
            method=self.method,
            control_group=self.control_group,
            groups=_cells_derived_groups(gt_effects),
            time_periods=sorted(sample[time].unique().tolist()),
            n_obs=len(sample),
            n_treated_units=int(sample[sample[cohort] > 0][unit].nunique()),
            n_control_units=self._count_control_units(sample, unit, cohort, time),
            alpha=self.alpha,
            anticipation=self.anticipation,
            survey_metadata=survey_metadata,
            # vcov_type is locked to "hc1" on the nonlinear paths (the
            # __init__ guard rejects non-hc1 + method != "ols"). Surface
            # cluster_name / n_clusters for shared introspection contract
            # with the OLS path. Under survey TSL the analytical sandwich
            # (including its cluster_ids) is replaced — surface ``None``
            # so downstream introspection doesn't claim a unit-cluster
            # that wasn't actually applied; survey_metadata carries the
            # design-side structure instead.
            vcov_type=self.vcov_type,
            cluster_name=(None if _has_survey else cluster_col),
            n_clusters=(
                None if (_has_survey or cluster_ids is None) else int(np.unique(cluster_ids).size)
            ),
            _gt_weights=gt_weights,
            _n_g_per_cohort={
                g: int(sample[sample[cohort] == g][unit].nunique())
                for g in _cells_derived_groups(gt_effects)
            },
            _gt_vcov=gt_vcov,
            _gt_keys=gt_keys_ordered,
            _df_survey=df_inf,
            # GLM inference is knob-independent (df_inf = survey df or None);
            # store it as the analytic fallback so post-fit aggregate()
            # reproduces the fit-time inference on logit/poisson results.
            _df_analytic_fallback=df_inf,
            df_convention=self.df_convention,
        )

        def cell_influence() -> np.ndarray:
            if row_influence:
                return row_influence[0]
            return _score_influence(
                X_vcov if separated.any() else X_with_intercept[:, kept_beta],
                J,
                resids,
                survey_weights,
                cluster_ids,
                resolved,
                info=info if separated.any() else probs * (1 - probs),
            )

        self._count_shares(
            results,
            sample,
            unit,
            time,
            cohort,
            survey_weights,
            cell_influence,
            cluster_ids=cluster_ids,
            survey=resolved,
        )
        return results, resolved

    def _fit_poisson(
        self,
        sample: pd.DataFrame,
        outcome: str,
        unit: str,
        time: str,
        cohort: str,
        X_int: np.ndarray,
        col_names: List[str],
        gt_keys: List[Tuple],
        int_col_names: List[str],
        groups: List[Any],
        n_cov_interact: int = 0,
        survey_design=None,
        raw_sizes: Optional[np.ndarray] = None,
    ) -> Tuple[WooldridgeDiDResults, Optional["ResolvedSurveyDesign"]]:
        """Poisson path: cohort + time additive FEs + solve_poisson + ASF ATT.

        Matches Stata jwdid method(poisson): poisson y [treatment_interactions]
        i.gvar i.tvar — cohort main effects + time main effects (additive),
        not cohort×time saturated group FEs.
        """
        n_int = len(int_col_names)

        y = sample[outcome].values.astype(float)
        if not np.all(np.isfinite(y)):
            raise ValueError("Outcome contains non-finite values (NaN/Inf).")
        user_cluster = None if self.cluster is False else self.cluster
        # 4.0 (M-080): cluster=False -> the plain QMLE HC1 sandwich
        # (compute_robust_vcov with cluster_ids=None); inference stays
        # normal-theory (or the survey df) - only the SE moves.
        cluster_col: Optional[str] = user_cluster if user_cluster is not None else unit
        if self.cluster is False:
            cluster_col = None
        cluster_ids: Optional[np.ndarray] = (
            sample[cluster_col].values if cluster_col is not None else None
        )

        # Resolve survey design, inject cluster as PSU only when user explicitly set cluster=
        survey_cluster_ids = cluster_ids if user_cluster is not None else None
        resolved, survey_weights, survey_weight_type, survey_metadata, df_inf = (
            _resolve_survey_for_wooldridge(survey_design, sample, survey_cluster_ids, user_cluster)
        )
        _has_survey = resolved is not None

        # Design matrix: intercept + treatment interactions + cohort FEs + time FEs.
        # Matches Stata's `i.gvar i.tvar` + treatment interaction specification.
        # solve_poisson does not prepend an intercept, so we include one explicitly.
        intercept = np.ones((len(sample), 1))
        cohort_dummies = _cohort_dummies(sample[cohort], survey_weights)
        time_dummies = pd.get_dummies(sample[time], drop_first=True).values.astype(float)
        X_full = np.hstack([intercept, X_int, cohort_dummies, time_dummies])
        # Treatment interaction coefficients start at column index 1.

        weighted_y = y if survey_weights is None else y[survey_weights > 0]
        if np.any(weighted_y < 0):
            raise ValueError(
                f"method='poisson' requires non-negative outcomes. "
                f"Got minimum value {weighted_y.min():.4f}."
            )

        mu_hat: Optional[np.ndarray]
        not_converged: Optional[ValueError] = None
        try:
            beta, mu_hat = solve_poisson(
                X_full,
                y,
                rank_deficient_action=self.rank_deficient_action,
                weights=survey_weights,
            )
        except _PoissonNotConverged as exc:
            # Zero counts without a finite fit can be the reason, and then the refit below
            # replaces this one. Only which columns were kept is used until then.
            beta, mu_hat, not_converged = np.full(X_full.shape[1], np.nan), None, exc
            beta[exc.kept_cols] = 0.0

        _require_cells_not_aliased(
            gt_keys,
            beta,
            X_full,
            1,
            raw_sizes if raw_sizes is not None else np.ones(n_int),
            survey_weights,
            n_cov_interact=n_cov_interact,
        )

        # Rank-deficient designs: the vcov is computed on the kept columns.
        # Preserve raw interaction coefficients BEFORE zeroing NaN so the
        # NaN check in the ASF loop correctly skips dropped cells.
        nan_mask = np.isnan(beta)
        beta_int_raw = beta[1 : 1 + n_int].copy()  # before zeroing
        beta_clean = np.where(nan_mask, 0.0, beta)
        kept_beta = ~nan_mask

        # Zero counts can leave coefficients without a finite estimate. The rows behind them
        # then have a fitted mean of exactly zero, and the rest of the model is refitted
        # without them, in the coefficient directions the other rows determine.
        directions = np.eye(len(beta))[:, kept_beta]
        separated, determined, exact_means, lost = _separated_outcomes(
            X_full[:, kept_beta],
            y,
            survey_weights,
            lambda: _counterfactual_design(
                X_full,
                kept_beta,
                gt_keys[:n_int],
                sample[cohort].to_numpy(),
                sample[time].to_numpy(),
                n_cov_interact,
                survey_weights,
            ),
            "poisson",
        )
        _require_counterfactuals(lost, "poisson")
        if separated.any():
            directions = directions @ determined
            rest = ~separated if survey_weights is None else ~separated & (survey_weights > 0)
            coef, mu_rest = solve_poisson(
                X_full[rest] @ directions,
                y[rest],
                rank_deficient_action="error",
                weights=None if survey_weights is None else survey_weights[rest],
            )
            beta_clean = directions @ coef
            mu_hat = np.exp(np.clip(X_full @ beta_clean, -500, 500))
            mu_hat[rest] = mu_rest
            mu_hat[separated] = 0.0
            warnings.warn(
                "method='poisson': some groups of observations have only zero outcomes, "
                "so their fitted means are zero and the coefficients that describe them "
                "have no finite estimate. The reported ATTs do not depend on those "
                "coefficients.",
                UserWarning,
                stacklevel=3,
            )

        if mu_hat is None:
            assert not_converged is not None
            raise not_converged

        # QMLE sandwich vcov
        resids = y - mu_hat
        # Rows with a mean of zero add nothing to the variance but stay in the sample counts.
        info = np.maximum(mu_hat, np.finfo(np.float64).tiny)
        X_vcov, directions = _information_basis(
            X_full @ directions if separated.any() else X_full[:, kept_beta],
            directions,
            info,
            survey_weights,
            "poisson",
        )

        if _has_survey:
            # X_tilde trick for nonlinear survey vcov (V = mu for Poisson)
            from diff_diff.survey import compute_survey_vcov

            sqrt_V = np.sqrt(info)
            vcov = compute_survey_vcov(X_vcov * sqrt_V[:, None], resids / sqrt_V, resolved)
        else:
            # Cluster-robust QMLE sandwich (non-survey path)
            vcov = compute_robust_vcov(
                X_vcov,
                resids,
                cluster_ids=cluster_ids,
                weights=info,
                weight_type="aweight",
            )
        beta = beta_clean

        # Treatment interaction coefficients (from cleaned beta for computation)
        beta_int = beta[1 : 1 + n_int]

        # Survey-weighted averaging helpers for ASF computation
        def _avg(a, cell_mask):
            if survey_weights is not None:
                return float(np.average(a, weights=survey_weights[cell_mask]))
            return float(np.mean(a))

        def _avg_ax0(a, cell_mask):
            if survey_weights is not None:
                return np.average(a, weights=survey_weights[cell_mask], axis=0)
            return np.mean(a, axis=0)

        # ASF ATT(g,t) for treated units in each cell.
        # eta_base = X_full @ beta already includes the treatment effect (D_{g,t}=1).
        # Counterfactual: eta_0 = eta_base - delta  (treatment switched off).
        # ATT = E[exp(η_1)] - E[exp(η_0)] = E[exp(η_base)] - E[exp(η_base - δ)]
        gt_effects: Dict[Tuple, Dict] = {}
        gt_weights: Dict[Tuple, float] = {}
        gt_grads: Dict[Tuple, np.ndarray] = {}  # per-cell gradients for aggregate SE
        effects = []  # rows of each cell and their effects
        for idx, (g, t) in enumerate(gt_keys):
            if idx >= n_int:
                break
            cell_mask = (sample[cohort] == g) & (sample[time] == t)
            if cell_mask.sum() == 0:
                continue
            # Skip cells whose interaction coefficient was dropped (rank deficiency).
            # Use raw coefficients (before NaN->0 zeroing) to detect dropped cells.
            if np.isnan(beta_int_raw[idx]):
                continue
            # Skip cells where all survey weights are zero (non-estimable)
            if survey_weights is not None and np.sum(survey_weights[cell_mask]) == 0:
                continue
            delta = beta_int[idx]
            if np.isnan(delta):
                continue
            # Predict only for rows that carry weight, and from the index itself: one
            # that is clipped would shift the counterfactual index by the same amount.
            if survey_weights is not None:
                cell_mask = cell_mask & (survey_weights > 0)
            eta_base = X_full[cell_mask] @ beta
            # Counterfactual: zero the FULL treatment block (W2023 Eq. 3.15)
            delta_total = np.full(cell_mask.sum(), float(delta))
            for j in range(n_cov_interact):
                coef_pos = 1 + n_int + idx * n_cov_interact + j
                if coef_pos < len(beta):
                    x_hat_j = X_full[cell_mask, coef_pos]
                    delta_total = delta_total + beta[coef_pos] * x_hat_j
            eta_0 = eta_base - delta_total
            mu_1 = np.exp(eta_base)
            mu_0 = np.exp(eta_0)
            if separated.any():
                cell_rows = np.flatnonzero(cell_mask.to_numpy())
                mu_1[separated[cell_rows]] = 0.0
                mu_0[exact_means[(g, t)] == 0] = 0.0
            att = _avg(mu_1 - mu_0, cell_mask)
            effects.append((np.flatnonzero(cell_mask), mu_1 - mu_0))
            # Delta method gradient:
            #   for nuisance p: mean_i[(μ_1 - μ_0) * X_p]
            #   for cell intercept: mean_i[μ_1]
            #   for cell × cov j: mean_i[μ_1 * x_hat_j]
            diff_mu = mu_1 - mu_0
            grad = _avg_ax0(X_full[cell_mask] * diff_mu[:, None], cell_mask)
            grad[1 + idx] = _avg(mu_1, cell_mask)
            for j in range(n_cov_interact):
                coef_pos = 1 + n_int + idx * n_cov_interact + j
                if coef_pos < len(beta):
                    x_hat_j = X_full[cell_mask, coef_pos]
                    grad[coef_pos] = _avg(mu_1 * x_hat_j, cell_mask)
            grad = grad @ directions
            se = float(np.sqrt(max(grad @ vcov @ grad, 0.0)))
            t_stat, p_value, conf_int = safe_inference(att, se, alpha=self.alpha, df=df_inf)
            gt_effects[(g, t)] = {
                "att": att,
                "se": se,
                "t_stat": t_stat,
                "p_value": p_value,
                "conf_int": conf_int,
            }
            gt_weights[(g, t)] = _cell_weight_total(cell_mask, survey_weights)
            gt_grads[(g, t)] = grad

        gt_keys_ordered = [k for k in gt_keys if k in gt_effects]
        # ATT-level covariance: J @ vcov @ J' where J rows are per-cell gradients
        row_influence: List[np.ndarray] = []
        if gt_keys_ordered:
            J = np.array([gt_grads[k] for k in gt_keys_ordered])
            gt_vcov = J @ vcov @ J.T
            if n_cov_interact:
                # The ATTs average over the covariates of the cells, which are a sample too
                gt_vcov = _add_mean_influence(
                    gt_vcov,
                    _covariate_mean_influence(
                        effects, len(y), survey_weights, cluster_ids, _has_survey
                    ),
                    X_vcov,
                    J,
                    resids,
                    survey_weights,
                    cluster_ids,
                    resolved,
                    info=info,
                    keep=row_influence,
                )
                for idx, cell in enumerate(gt_effects.values()):
                    cell["se"] = float(np.sqrt(max(gt_vcov[idx, idx], 0.0)))
                    cell["t_stat"], cell["p_value"], cell["conf_int"] = safe_inference(
                        cell["att"], cell["se"], alpha=self.alpha, df=df_inf
                    )
        else:
            gt_vcov = None

        # Overall SE via joint delta method
        post_keys = [(g, t) for (g, t) in gt_keys_ordered if t >= g]
        w_total = sum(gt_weights.get(k, 0) for k in post_keys)
        if w_total > 0 and post_keys and not n_cov_interact:
            overall_att = sum(gt_weights[k] * gt_effects[k]["att"] for k in post_keys) / w_total
            agg_grad = sum((gt_weights[k] / w_total) * gt_grads[k] for k in post_keys)
            post_weights = np.array(
                [gt_weights[k] / w_total if k[1] >= k[0] else 0.0 for k in gt_keys_ordered]
            )
            overall_se = _gradient_se(agg_grad, vcov, gt_vcov, post_weights)
            t_stat, p_value, conf_int = safe_inference(
                overall_att, overall_se, alpha=self.alpha, df=df_inf
            )
            overall = {
                "att": overall_att,
                "se": overall_se,
                "t_stat": t_stat,
                "p_value": p_value,
                "conf_int": conf_int,
            }
        else:
            overall = _compute_weighted_agg(
                gt_effects, gt_weights, gt_keys_ordered, gt_vcov, self.alpha, df=df_inf
            )

        _require_complete_cell_set(gt_keys, gt_effects)
        _require_estimable_overall_att(overall, gt_effects, self.anticipation, self.control_group)

        results = WooldridgeDiDResults(
            group_time_effects=gt_effects,
            att=overall["att"],
            se=overall["se"],
            t_stat=overall["t_stat"],
            p_value=overall["p_value"],
            conf_int=overall["conf_int"],
            method=self.method,
            control_group=self.control_group,
            groups=_cells_derived_groups(gt_effects),
            time_periods=sorted(sample[time].unique().tolist()),
            n_obs=len(sample),
            n_treated_units=int(sample[sample[cohort] > 0][unit].nunique()),
            n_control_units=self._count_control_units(sample, unit, cohort, time),
            alpha=self.alpha,
            anticipation=self.anticipation,
            survey_metadata=survey_metadata,
            # vcov_type locked to "hc1" on Poisson path (the __init__ guard
            # rejects non-hc1 + method != "ols"). Surface cluster_name /
            # n_clusters for shared introspection contract. Under survey
            # TSL the analytical sandwich is replaced — surface ``None``
            # so downstream introspection doesn't claim a unit-cluster
            # that wasn't actually applied.
            vcov_type=self.vcov_type,
            cluster_name=(None if _has_survey else cluster_col),
            n_clusters=(
                None if (_has_survey or cluster_ids is None) else int(np.unique(cluster_ids).size)
            ),
            _gt_weights=gt_weights,
            _n_g_per_cohort={
                g: int(sample[sample[cohort] == g][unit].nunique())
                for g in _cells_derived_groups(gt_effects)
            },
            _gt_vcov=gt_vcov,
            _gt_keys=gt_keys_ordered,
            _df_survey=df_inf,
            # GLM inference is knob-independent (df_inf = survey df or None);
            # store it as the analytic fallback so post-fit aggregate()
            # reproduces the fit-time inference on logit/poisson results.
            _df_analytic_fallback=df_inf,
            df_convention=self.df_convention,
        )

        def cell_influence() -> np.ndarray:
            if row_influence:
                return row_influence[0]
            return _score_influence(
                X_vcov,
                J,
                resids,
                survey_weights,
                cluster_ids,
                resolved,
                info=info,
            )

        self._count_shares(
            results,
            sample,
            unit,
            time,
            cohort,
            survey_weights,
            cell_influence,
            cluster_ids=cluster_ids,
            survey=resolved,
        )
        return results, resolved
