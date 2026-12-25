"""Covariate balancing weights (entropy balancing).

Implements **entropy balancing** (Hainmueller, J. (2012). "Entropy Balancing for
Causal Effects: A Multivariate Reweighting Method to Produce Balanced Samples in
Observational Studies." *Political Analysis*, 20(1), 25-46.
https://doi.org/10.1093/pan/mpr025).

Entropy balancing finds nonnegative control weights ``w_i`` that exactly match a set
of target covariate moments (here: the treated-group covariate means) while staying as
close as possible — in the Kullback-Leibler sense — to a set of base weights (uniform by
default). The solution is obtained from the convex dual

    minimize over λ:  L(λ) = log( Σ_i q_i exp(Z_iᵀ λ) ),   Z_i = X_i − target,

whose stationary point ``∇L = Σ_i w_i Z_i = 0`` is exactly first-moment balance, with
``w_i = q_i exp(Z_iᵀ λ) / Σ_j q_j exp(Z_jᵀ λ)``. ``L`` is convex (log-sum-exp), so a
damped Newton iteration (gradient = weighted mean of the centered moments, Hessian =
weighted covariance) converges to the balancing weights whenever the target lies in the
interior of the control covariate convex hull; otherwise no finite λ balances the
moments and the problem is **infeasible**.

This module is dependency-light (numpy, with an optional scipy L-BFGS fallback) and is
used by ``StackedDiD`` to construct the within-sub-experiment design weights ``b_{sa}``
for Covariate-Balanced Weighted Stacked DID (Ustyuzhanin 2026).
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np

__all__ = ["entropy_balance", "BalanceError"]


class BalanceError(ValueError):
    """Raised when entropy balancing fails to achieve first-moment balance.

    Carries the achieved ``max_residual`` and the per-covariate residual vector, both in
    the units of the covariates, and ``worst_index``: the column that failed, judged in
    standard deviations, so that it does not depend on those units. Callers (e.g.
    ``StackedDiD``) use it to name the covariate and add cohort context.
    """

    def __init__(
        self,
        message: str,
        *,
        max_residual: float,
        residuals: np.ndarray,
        worst_index: int,
    ):
        super().__init__(message)
        self.max_residual = max_residual
        self.residuals = residuals
        self.worst_index = worst_index


def entropy_balance(
    X: np.ndarray,
    target_means: np.ndarray,
    base_weights: Optional[np.ndarray] = None,
    *,
    max_iter: int = 200,
    tol: float = 1e-8,
    target_magnitude: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Solve entropy balancing for control weights matching ``target_means``.

    Parameters
    ----------
    X : np.ndarray, shape (n, k)
        Covariate matrix for the ``n`` control units (``k`` covariates).
    target_means : np.ndarray, shape (k,)
        Target first moments to match — for CBWSDID these are the treated-group
        covariate means.
    base_weights : np.ndarray, shape (n,), optional
        Nonnegative base weights ``q_i`` (the KL reference). Defaults to uniform.
        Internally renormalized to sum to one. Rows with zero base weight get weight zero and
        play no part in the fit, the tolerance or the checks.
    max_iter : int
        Maximum damped-Newton iterations (then a scipy L-BFGS fallback is attempted).
    tol : float
        Convergence tolerance on the maximum absolute moment residual, in standard deviations
        among the rows of ``X``. It is applied to uncorrelated linear combinations of the
        covariates that span all of them (the solver's standardized basis), so it does not
        depend on a covariate's units, and equivalent sets of covariates give the same weights
        up to a residual of that order. A column, or a combination
        of columns, that is constant up to rounding has no standard deviation and no weights
        can move its mean, so its target must equal that constant up to rounding.
    target_magnitude : np.ndarray, shape (k,), optional
        Largest absolute value that entered each target mean. It sets how precisely the target
        is known when it is compared with a constant column or combination, and has no effect on the others.

    Returns
    -------
    weights : np.ndarray, shape (n,)
        Nonnegative weights summing to one with ``Σ_i w_i X_i ≈ target_means``.
    info : dict
        ``converged`` (bool), ``max_residual`` (float, in the covariates' units), ``n_iter`` (int),
        ``ess`` (effective sample size ``1 / Σ_i w_i²``), ``solver`` (str).

    Raises
    ------
    BalanceError
        If neither the damped-Newton nor the L-BFGS fallback drives the maximum moment
        residual below ``tol``, or a constant column or combination of columns differs from
        its target, or columns are so nearly dependent that rounding hides their balance
        (otherwise the target is outside the control covariate hull, i.e. infeasible).
    ValueError
        On malformed inputs (shape mismatch, non-finite, negative base weights or magnitudes).
    """
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 2:
        raise ValueError(f"X must be 2-D (n, k); got shape {X.shape}")
    n, k = X.shape
    target = np.asarray(target_means, dtype=np.float64).reshape(-1)
    if target.shape[0] != k:
        raise ValueError(f"target_means length {target.shape[0]} != n_covariates {k}")
    if not np.all(np.isfinite(X)) or not np.all(np.isfinite(target)):
        raise ValueError("X and target_means must be finite")
    if n == 0:
        raise ValueError("X has no control rows")
    entered = np.zeros(k) if target_magnitude is None else np.asarray(target_magnitude, float)
    if entered.shape != (k,) or not np.all(np.isfinite(entered)) or np.any(entered < 0):
        raise ValueError("target_magnitude must hold one finite, nonnegative value per covariate")

    if base_weights is None:
        q = np.full(n, 1.0 / n)
    else:
        q = np.asarray(base_weights, dtype=np.float64).reshape(-1)
        if q.shape[0] != n:
            raise ValueError(f"base_weights length {q.shape[0]} != n_control {n}")
        if np.any(q < 0) or not np.all(np.isfinite(q)):
            raise ValueError("base_weights must be nonnegative and finite")
        s = q.sum()
        if s <= 0:
            raise ValueError("base_weights sum to zero")
        q = q / s
        used = q > 0
        if not used.all():
            # A row with zero base weight keeps weight zero, so nothing may depend on its values.
            weights = np.zeros(n)
            weights[used], used_info = entropy_balance(
                X[used],
                target,
                q[used],
                max_iter=max_iter,
                tol=tol,
                target_magnitude=target_magnitude,
            )
            return weights, used_info

    def raw_residuals(w: np.ndarray) -> np.ndarray:
        return w @ (X - target)

    # Columns that are constant up to rounding are settled first: no weights move their mean.
    # Whether a column is constant depends on the column alone.
    unit = 8 * np.finfo(np.float64).eps
    magnitude = np.abs(X).max(axis=0, initial=0.0)
    constant = np.ptp(X, axis=0) <= unit * magnitude
    rounding = unit * np.maximum(np.maximum(magnitude, np.abs(target)), entered)
    gap = np.abs(X - target).max(axis=0)
    mismatched = np.flatnonzero(constant & (gap > rounding))
    if mismatched.size:
        worst = int(mismatched[0])
        raise BalanceError(
            f"entropy balancing is infeasible: covariate index {worst} is constant "
            f"({X[0, worst]:.6g}) among the controls, so no weights can match its target "
            f"mean {target[worst]:.6g}.",
            max_residual=float(np.max(np.abs(raw_residuals(q)))),
            residuals=raw_residuals(q),
            worst_index=worst,
        )
    varying = np.flatnonzero(~constant)
    # Center and standardize, then solve in an orthogonal basis of the columns, each direction
    # scaled to a standard deviation of 1. The balancing weights are the same (the change of
    # basis is absorbed into the dual variable λ), and the tolerance then holds for every
    # combination of the covariates: two nearly equal columns cannot hide a gap in their
    # difference.
    center = X[:, varying].mean(axis=0)
    sd = X[:, varying].std(axis=0)
    D = (X[:, varying] - center) / sd
    goal = (target[varying] - center) / sd
    V = np.eye(varying.size)
    if varying.size > 1:
        V = np.linalg.svd(np.linalg.qr(D, mode="r"))[2].T
    # A combination that is constant up to rounding is settled like a constant column: its
    # range is compared with the sum of the bounds of its columns.
    combos = D @ V
    tied = np.ptp(combos, axis=0) <= (unit * magnitude[varying] / sd) @ np.abs(V)
    miss = np.abs(combos - goal @ V).max(axis=0) - (rounding[varying] / sd) @ np.abs(V)
    mismatched = np.flatnonzero(tied & (miss > 0))
    if mismatched.size:
        worst = int(varying[np.argmax(np.abs(V[:, mismatched[0]]))])
        raise BalanceError(
            "entropy balancing is infeasible: a linear combination of the covariates "
            f"(largest term: covariate index {worst}) is constant among the controls, and "
            "the target means do not satisfy it.",
            max_residual=float(np.max(np.abs(raw_residuals(q)))),
            residuals=raw_residuals(q),
            worst_index=worst,
        )
    # Close to that limit the difference of nearly equal columns is known too poorly to be
    # balanced: rounding would decide the weights. The spread is judged by the standard
    # deviation, so that one extreme control does not hide this. A single column has no such
    # difference.
    blurred = 2 * combos.std(axis=0) < 1e4 * unit * (np.abs(D).max(axis=0) @ np.abs(V))
    refused = np.flatnonzero(blurred & ~tied) if varying.size > 1 else np.array([], dtype=int)
    if refused.size:
        worst = int(varying[np.argmax(np.abs(V[:, refused[0]]))])
        raise BalanceError(
            "some covariates are so nearly linearly dependent among the controls (largest "
            f"term: covariate index {worst}) that rounding hides whether they are balanced. "
            "Replace nearly equal covariates by one of them and their difference.",
            max_residual=float(np.max(np.abs(raw_residuals(q)))),
            residuals=raw_residuals(q),
            worst_index=worst,
        )
    k = int(np.sum(~tied))
    if k == 0:
        return q, {
            "converged": True,
            "max_residual": float(np.max(np.abs(raw_residuals(q)), initial=0.0)),
            "n_iter": 0,
            "ess": float(1.0 / np.sum(q**2)),
            "solver": "newton",
        }
    Zs = (combos - goal @ V)[:, ~tied] / combos[:, ~tied].std(axis=0)

    def weights_at(lam: np.ndarray) -> np.ndarray:
        logits = Zs @ lam
        logits -= logits.max()
        ew = q * np.exp(logits)
        return ew / ew.sum()

    def dual_loss(lam: np.ndarray) -> float:
        logits = Zs @ lam
        m = logits.max()
        return float(m + np.log(np.sum(q * np.exp(logits - m))))

    lam = np.zeros(k)
    solver = "newton"
    n_iter = 0
    for n_iter in range(1, max_iter + 1):
        w = weights_at(lam)
        g = w @ Zs  # standardized moment residual = gradient of the dual loss
        if np.max(np.abs(g)) < tol:
            break
        Zc = Zs - g
        H = (w[:, None] * Zc).T @ Zc  # weighted covariance (PSD)
        ridge = 1e-10 * (np.trace(H) / k + 1e-12)
        try:
            direction = -np.linalg.solve(H + ridge * np.eye(k), g)
        except np.linalg.LinAlgError:
            direction = -np.linalg.lstsq(H, g, rcond=None)[0]
        # Backtracking (Armijo) line search on the convex dual loss. Near the solution the
        # difference of two losses is lost in rounding, so the change is summed row by row.
        base = dual_loss(lam)
        shift = Zs @ direction
        slope = float(g @ direction)  # < 0 (descent)
        step = 1.0
        for _ in range(40):
            change = dual_loss(lam + step * direction) - base
            if abs(change) < 0.1:
                with np.errstate(over="ignore"):
                    change = np.log1p(w @ np.expm1(step * shift))
            if change <= 1e-4 * step * slope:
                break
            step *= 0.5
        lam = lam + step * direction
    else:
        w = weights_at(lam)

    w = weights_at(lam)
    resid = w @ Zs
    max_resid = float(np.max(np.abs(resid)))

    if max_resid >= tol:
        # Fallback: scipy L-BFGS-B on the convex dual (robust to poor Newton scaling).
        try:
            from scipy.optimize import minimize

            res = minimize(
                dual_loss,
                lam,
                jac=lambda L: weights_at(L) @ Zs,
                method="L-BFGS-B",
                options={"maxiter": 500, "gtol": 1e-12},
            )
            w_lbfgs = weights_at(res.x)
            resid_lbfgs = w_lbfgs @ Zs
            if np.max(np.abs(resid_lbfgs)) < max_resid:
                lam, w, resid = res.x, w_lbfgs, resid_lbfgs
                max_resid = float(np.max(np.abs(resid)))
                solver = "lbfgs"
        except Exception:  # pragma: no cover - scipy always present, defensive
            pass

    converged = max_resid < tol
    info: Dict[str, Any] = {
        "converged": converged,
        "max_residual": float(np.max(np.abs(raw_residuals(w)))),
        "n_iter": n_iter,
        "ess": float(1.0 / np.sum(w**2)),
        "solver": solver,
    }
    if not converged:
        worst = int(varying[np.argmax(np.abs(raw_residuals(w)[varying]) / sd)])
        raise BalanceError(
            "entropy balancing did not converge to first-moment balance "
            f"(max moment residual {max_resid:.3e} >= tol {tol:.1e} standard deviations; "
            f"worst covariate index {worst}). The target mean is likely outside the convex "
            "hull of the control covariates (infeasible).",
            max_residual=info["max_residual"],
            residuals=raw_residuals(w),
            worst_index=worst,
        )
    return w, info
