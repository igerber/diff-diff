"""Shared doubly-robust DiD scores (private DML infrastructure).

Four distinct score families live here — the repo's methodology review
(``docs/methodology/papers/chang-2020-review.md``) pins that they are NOT
interchangeable:

- :func:`drdid_panel_inf_func` — the Sant'Anna & Zhao (2020) locally efficient
  doubly-robust panel influence function (``DRDID::drdid_panel$att.inf.func``
  parity), including the first-stage nuisance-correction terms.
  Algebra-preserving relocation from ``ContinuousDiD._dr_cell_inf_func``
  (fail-closed input validation added; the first-stage terms are built on the directions each
  nuisance fit kept); pinned by committed oracles in ``tests/test_dr_scores.py``.
- :func:`chang_panel_score` / :func:`chang_panel_score_augmented` — the
  Chang (2020) Neyman-orthogonal Case 1 (repeated outcomes) score for
  cross-fitted (DML) nuisances, normalized by the unconditional treated share
  ``p_hat``, with the augmented variant carrying the finite-dimensional
  treated-share variance correction (``G_1p = -theta/p_hat``).
- :func:`chang_rcs_score` / :func:`chang_rcs_lambda_slope` /
  :func:`chang_rcs_score_augmented` — the Chang (2020) Case 2 (repeated
  cross sections) score on LEVEL outcomes with the post-period sampling share
  ``lam_hat``, whose Theorem 2 variance carries BOTH finite-dimensional
  corrections (the treated-share fold-in plus an EXPLICIT
  ``G_2lambda * (T - lam_hat)`` term). The Case 2 outcome nuisance is a
  SINGLE control-only regression of ``(T - lam_hat) * Y`` on X — deliberately
  different from Sant'Anna-Zhao/DoubleML's four treatment-by-period outcome
  regressions, so ``doubleml.DoubleMLDIDCSBinary`` is a characterization
  anchor, not a parity oracle.
- :func:`ccps_panel_score` / :func:`ccps_panel_score_augmented` — the
  Caetano, Callaway, Payne & Sant'Anna (2026) Neyman-orthogonal bad-control
  score (their Equation 10 / sample analog Equation 11; paper review at
  ``docs/methodology/papers/caetano-2026-review.md``) with FOUR cross-fitted
  nuisances: the outcome regression ``m_0`` on ``(X_t, X_base, Z)``, its
  nested projection ``nu_0`` on ``(X_base, W, Z)``, the propensity ``p`` on
  ``(X_base, W, Z)``, and the nested odds projection ``omega_0`` on
  ``(X_t, X_base, Z)``. Every untreated term is normalized by the treated
  share ``1/p_hat`` (not ``1/(1-p_hat)``); with ``nu_hat = m_hat`` and
  ``omega_hat = ps/(1-ps)`` it collapses algebraically to
  :func:`chang_panel_score`, and its augmented step IS
  :func:`chang_panel_score_augmented` (``summand - theta - (theta/p_hat)(D -
  p_hat) == summand - D theta / p_hat``).

References
----------
Sant'Anna, P. H. C., & Zhao, J. (2020). Doubly robust difference-in-differences
estimators. Journal of Econometrics, 219(1), 101-122.

Chang, N.-C. (2020). Double/debiased machine learning for
difference-in-differences models. The Econometrics Journal, 23(2), 177-191.

Caetano, C., Callaway, B., Payne, S., & Sant'Anna, H. (2026).
Difference-in-differences with "bad controls". arXiv:2608.03881.
"""

from typing import Optional, Tuple

import numpy as np

# Relative singular-value cutoff of the outcome solve (``linalg.solve_ols``:
# gelsd on the unit-norm design).
_OUTCOME_SOLVE_COND = 1e-7
# ``linalg.solve_logit`` keeps its working probabilities this far from 0 and 1.
_LOGIT_PROB_FLOOR = 1e-10
# Beyond the columns it drops, ``linalg.solve_logit`` truncates only at machine
# precision.
_LOGIT_SOLVE_COND = float(np.finfo(np.float64).eps)
# Smallest eigenvalue ratio of a unit-diagonal Gram matrix that is inverted
# directly. The error of that inverse is about 1e-16 over the ratio, and every
# direction is then above the cutoffs of both solves.
_GRAM_RCOND = 1e-8

__all__ = [
    "drdid_panel_inf_func",
    "chang_panel_score",
    "chang_panel_score_augmented",
    "ccps_panel_score",
    "ccps_panel_score_augmented",
    "chang_rcs_score",
    "chang_rcs_lambda_slope",
    "chang_rcs_score_augmented",
]


def _normal_equation_score(
    X: np.ndarray, kept: np.ndarray, n: int, rcond: float, sqrt_w: Optional[np.ndarray] = None
) -> np.ndarray:
    """``X_i' (X' W X / n)^+`` per row, on the directions a least-squares fit kept.

    ``kept`` marks the columns the fit kept; among them, directions whose
    singular value is at or below ``rcond`` times the largest one are dropped,
    as in the fit's own solve: of the design with its rows weighted and its
    columns then scaled to unit norm. A
    nuisance influence function built from it is therefore that of the fit the
    point estimate used (issue #1006). With ``W^{1/2} X_kept / norm = U S V'``
    it is ``n W^{-1/2} U S^{-1} V' / norm``, formed without the Gram matrix,
    which squares the condition number and overflows for covariates of tiny
    magnitude. Dropped columns get zeros. ``sqrt_w`` must be positive.
    """
    return _truncated_score(X, kept, n, rcond, sqrt_w)[0]


def _truncated_score(
    X: np.ndarray, kept: np.ndarray, n: int, rcond: float, sqrt_w: Optional[np.ndarray]
) -> Tuple[np.ndarray, bool]:
    """:func:`_normal_equation_score`, and whether ``rcond`` dropped a direction."""
    out = np.zeros(X.shape)
    Xk = X[:, kept]
    if Xk.size == 0:
        return out, False
    if sqrt_w is not None:
        Xk = Xk * sqrt_w[:, np.newaxis]
    norm = np.linalg.norm(Xk, axis=0)
    norm[norm == 0] = 1.0
    Xk = Xk / norm
    u, sv, vt = np.linalg.svd(Xk, full_matrices=False)
    keep = sv > rcond * sv[0]
    score = n * ((u[:, keep] / sv[keep]) @ vt[keep]) / norm
    out[:, kept] = score if sqrt_w is None else score / sqrt_w[:, np.newaxis]
    return out, not bool(np.all(keep))


def first_stage_score(
    X: np.ndarray,
    weights: np.ndarray,
    kept: np.ndarray,
    rcond: float,
    tracker: Optional[list] = None,
) -> np.ndarray:
    """``x_i' (X' W X)^+`` per row, on the directions a nuisance fit used.

    An influence function carries the estimation error of a regression or logit
    fit as ``weight_i * residual_i * x_i' (X' W X)^+ m``, with ``m`` the derivative
    of the estimate with respect to the coefficients. The inverse must cover the
    directions of the fit, no more and no fewer: the Gram matrix squares the
    condition number of ``X``, so a rank rule of its own drops a covariate the fit
    kept (one with a level far larger than its spread, or a near-copy of another).

    Parameters
    ----------
    X : np.ndarray
        Design including the intercept, shape (n, k).
    weights : np.ndarray
        Nonnegative weights ``W``, shape (n,): zero for rows outside the fit.
    kept : np.ndarray
        Boolean mask (k,) of the columns the fit kept (finite coefficients).
    rcond : float
        Singular-value cutoff of the fit: ``_OUTCOME_SOLVE_COND`` or
        ``_LOGIT_SOLVE_COND``.
    tracker : list, optional
        Gets one entry, the condition number of ``X' W X``, when the fit dropped
        a column or a direction.

    Returns
    -------
    np.ndarray
        Shape (n, k). Zero for rows of weight zero and for dropped columns; NaN
        when the weights sum to zero.
    """
    out = np.zeros(X.shape)
    if not np.sum(weights) > 0 or not np.all(np.isfinite(X)):
        out[:] = np.nan
        return out
    fit = weights > 0
    Xf, w = (X, weights) if np.all(fit) else (X[fit], weights[fit])
    with np.errstate(all="ignore"):
        gram = Xf.T @ (w[:, np.newaxis] * Xf)
        G = gram[np.ix_(kept, kept)]
        scale = np.sqrt(np.diag(G))
        G = G / scale / scale[:, np.newaxis]
    eig = np.linalg.eigvalsh(G) if G.size and np.all(np.isfinite(G)) else np.zeros(1)
    if eig[0] > _GRAM_RCOND * eig[-1]:
        score, truncated = np.zeros(Xf.shape), False
        inverse = np.linalg.solve(G, np.eye(len(G))) / scale / scale[:, np.newaxis]
        score[:, kept] = Xf[:, kept] @ inverse
    else:
        score, truncated = _truncated_score(Xf, kept, 1, rcond, np.sqrt(w))
    if tracker is not None and (truncated or not np.all(kept)):
        with np.errstate(all="ignore"):
            tracker.append(float(np.linalg.cond(gram)))
    out[fit] = score
    return out


def logit_working_weights(ps_fit: np.ndarray) -> np.ndarray:
    """``p (1 - p)`` of a logit fit, at its fitted (not clipped) probabilities.

    They are bounded away from 0 and 1 as in ``linalg.solve_logit``'s own weights.
    """
    p = np.clip(ps_fit, _LOGIT_PROB_FLOOR, 1 - _LOGIT_PROB_FLOOR)
    return p * (1 - p)


def odds_move(ps: np.ndarray, ps_fit: np.ndarray) -> np.ndarray:
    """1.0 where the odds of ``ps`` move with the logit coefficients, else 0.0.

    ``ps`` is ``ps_fit`` after clipping. The derivative of the odds is odds times the
    design row, and 0 where clipping changed the probability. One that sits on a bound
    up to rounding was not changed: it moves with the fit. The test is
    ``|odds(ps) / odds(ps_fit) - 1| <= 1e-9``: near 1, the probabilities barely differ.
    """
    return np.where(np.abs(ps - ps_fit) <= 1e-9 * ps_fit * (1 - ps), 1.0, 0.0)


def drdid_panel_inf_func(
    dY: np.ndarray,
    D: np.ndarray,
    X: np.ndarray,
    gamma: np.ndarray,
    ps: np.ndarray,
    or_kept: Optional[np.ndarray] = None,
    ps_kept: Optional[np.ndarray] = None,
    ps_fit: Optional[np.ndarray] = None,
) -> np.ndarray:
    """DRDID ``drdid_panel`` doubly-robust per-unit influence function.

    Direct port of ``DRDID::drdid_panel$att.inf.func`` (unit weights = 1,
    propensity already clipped so no drop-trimming). Units are ordered
    treated-then-control. Validated to ~1e-13 against DRDID in the original
    spike; the algebra-preserving relocation from
    ``ContinuousDiD._dr_cell_inf_func`` is pinned
    by the committed oracles in ``tests/test_dr_scores.py``.

    Parameters
    ----------
    dY : np.ndarray
        Outcome changes, shape (n,).
    D : np.ndarray
        Treatment indicator (1 treated, 0 control), shape (n,).
    X : np.ndarray
        Covariate matrix INCLUDING the intercept column, shape (n, p).
    gamma : np.ndarray
        Outcome-regression coefficients (fit on controls), shape (p,).
    ps : np.ndarray
        Propensity scores, already clipped away from 1, shape (n,).
    or_kept, ps_kept : np.ndarray, optional
        Boolean masks, shape (p,), of the columns the outcome regression and
        the propensity fit kept (default: all). The first-stage terms are
        built on the directions each fit used, so the influence function is
        that of the point estimate (DRDID inverts full-rank matrices only).
    ps_fit : np.ndarray, optional
        The fitted probabilities ``ps`` was clipped from, in [0, 1], shape
        (n,) (default: ``ps``). The logit score and Hessian are those of the
        fit, and the weight of a control whose probability clipping changed
        does not move with the logit coefficients. One that already sat on
        the bound (relative 1e-9 of its odds) counts as unchanged.

    Returns
    -------
    np.ndarray
        Per-unit influence function, shape (n,).
    """
    dY = np.asarray(dY, dtype=np.float64)
    D = np.asarray(D, dtype=np.float64)
    X = np.asarray(X, dtype=np.float64)
    gamma = np.asarray(gamma, dtype=np.float64)
    ps = np.asarray(ps, dtype=np.float64)
    context = "drdid_panel_inf_func"
    if dY.ndim != 1 or D.ndim != 1 or ps.ndim != 1 or X.ndim != 2 or gamma.ndim != 1:
        raise ValueError(
            f"{context}: expected dY/D/ps 1-dimensional and X 2-dimensional with "
            "1-dimensional gamma"
        )
    n = dY.shape[0]
    if n == 0:
        raise ValueError(f"{context}: inputs are empty (n=0)")
    if D.shape[0] != n or ps.shape[0] != n or X.shape[0] != n:
        raise ValueError(f"{context}: dY/D/ps/X row counts must all equal {n}")
    if X.shape[1] != gamma.shape[0]:
        raise ValueError(
            f"{context}: X has {X.shape[1]} columns but gamma has {gamma.shape[0]} entries"
        )
    for name, arr in (("dY", dY), ("D", D), ("X", X), ("gamma", gamma), ("ps", ps)):
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"{context}: {name} contains non-finite values")
    if not np.all((D == 0.0) | (D == 1.0)):
        raise ValueError(f"{context}: D must be strictly binary 0/1")
    if not (np.any(D == 1.0) and np.any(D == 0.0)):
        raise ValueError(
            f"{context}: both treated and control units are required "
            "(the treated- and control-weight denominators would be zero)"
        )
    if np.any(ps < 0.0) or np.any(ps >= 1.0):
        raise ValueError(
            f"{context}: ps must lie in [0, 1) strictly; clip propensity scores " "before calling"
        )
    masks = []
    for name, mask in (("or_kept", or_kept), ("ps_kept", ps_kept)):
        m = np.ones(X.shape[1], dtype=bool) if mask is None else np.asarray(mask)
        if m.dtype != bool or m.shape != (X.shape[1],):
            raise ValueError(f"{context}: {name} must be a boolean mask with one entry per column")
        masks.append(m)
    p_fit = ps if ps_fit is None else np.asarray(ps_fit, dtype=np.float64)
    if p_fit.shape != (n,) or not np.all((p_fit >= 0.0) & (p_fit <= 1.0)):
        raise ValueError(f"{context}: ps_fit must hold one probability in [0, 1] per row")
    out_delta = X @ gamma
    w_treat = D
    w_cont = ps * (1 - D) / (1 - ps)
    dr_treat = w_treat * (dY - out_delta)
    dr_cont = w_cont * (dY - out_delta)
    w_cont_mean = w_cont.mean()
    if not np.isfinite(w_cont_mean) or w_cont_mean <= 0.0:
        raise ValueError(
            f"{context}: the control-odds mass is zero (every control unit has "
            "ps == 0); the comparison population is empty and the influence "
            "function is undefined"
        )
    eta_treat = dr_treat.mean() / w_treat.mean()
    eta_cont = dr_cont.mean() / w_cont_mean
    # Outcome regression: e_i X_i' (X_c' X_c / n)^+ on the controls.
    control = D == 0.0
    asy_wols = np.zeros(X.shape)
    asy_wols[control] = (dY - out_delta)[control, np.newaxis] * _normal_equation_score(
        X[control], masks[0], n, _OUTCOME_SOLVE_COND
    )
    # Propensity: (D_i - p_i) X_i' (X' W X / n)^+, W = p (1 - p), at the fitted p.
    asy_ps = (D - p_fit)[:, np.newaxis] * _normal_equation_score(
        X, masks[1], n, _LOGIT_SOLVE_COND, np.sqrt(logit_working_weights(p_fit))
    )
    inf_treat_1 = dr_treat - w_treat * eta_treat
    M1 = (w_treat[:, np.newaxis] * X).mean(axis=0)
    inf_treat = (inf_treat_1 - asy_wols @ M1) / w_treat.mean()
    inf_cont_1 = dr_cont - w_cont * eta_cont
    moves = w_cont * odds_move(ps, p_fit)
    M2 = (moves[:, np.newaxis] * (dY - out_delta - eta_cont)[:, np.newaxis] * X).mean(axis=0)
    M3 = (w_cont[:, np.newaxis] * X).mean(axis=0)
    inf_control = (inf_cont_1 + asy_ps @ M2 - asy_wols @ M3) / w_cont_mean
    return inf_treat - inf_control


def _validate_chang_inputs(
    dY: np.ndarray,
    D: np.ndarray,
    m_hat: np.ndarray,
    ps: np.ndarray,
    p_hat: float,
    context: str,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Shared validation for the Chang Case 1 score functions."""
    dY = np.asarray(dY, dtype=np.float64)
    D = np.asarray(D, dtype=np.float64)
    m_hat = np.asarray(m_hat, dtype=np.float64)
    ps = np.asarray(ps, dtype=np.float64)
    for name, arr in (("dY", dY), ("D", D), ("m_hat", m_hat), ("ps", ps)):
        if arr.ndim != 1:
            raise ValueError(f"{context}: {name} must be 1-dimensional, got ndim={arr.ndim}")
    n = dY.shape[0]
    if n == 0:
        raise ValueError(f"{context}: inputs are empty (n=0); the score is undefined")
    for name, arr in (("dY", dY), ("D", D), ("m_hat", m_hat), ("ps", ps)):
        if arr.shape[0] != n:
            raise ValueError(
                f"{context}: {name} has length {arr.shape[0]}, expected {n} (length of dY)"
            )
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"{context}: {name} contains non-finite values")
    if not np.all((D == 0.0) | (D == 1.0)):
        raise ValueError(f"{context}: D must be strictly binary 0/1")
    if not np.isfinite(p_hat) or not (0.0 < p_hat < 1.0):
        raise ValueError(
            f"{context}: p_hat must satisfy 0 < p_hat < 1 strictly, got {p_hat!r} "
            "(p_hat = 1 means no comparison population; the estimand is unidentified)"
        )
    if np.any(ps < 0.0) or np.any(ps >= 1.0):
        raise ValueError(
            f"{context}: ps must lie in [0, 1) strictly; clip/trim propensity "
            "scores before calling (values >= 1 would divide by zero)"
        )
    return dY, D, m_hat, ps


def chang_panel_score(
    dY: np.ndarray,
    D: np.ndarray,
    m_hat: np.ndarray,
    ps: np.ndarray,
    p_hat: float,
) -> np.ndarray:
    """Chang (2020) Case 1 per-unit UNCENTERED score summand.

    Returns ``summand_i = (D_i - ps_i (1 - D_i) / (1 - ps_i)) * (dY_i -
    m_hat_i) / p_hat``, whose sample mean is the ATT (Equation 3.1's
    ``psi_1`` equals ``summand - theta``). Nuisances ``m_hat`` (control
    outcome-change regression, cross-fitted out-of-fold) and ``ps``
    (propensity, cross-fitted, trimmed by the CALLER's policy) are plug-ins;
    no first-stage correction terms appear — under DML2 cross-fitting the
    score is Neyman-orthogonal in the infinite-dimensional nuisances.

    ``p_hat`` is caller-supplied; the library convention (see the REGISTRY
    "Cross-fitting, DR-score, and ridge infrastructure (DML)" Note) is the
    FULL-SAMPLE treated share.
    """
    dY, D, m_hat, ps = _validate_chang_inputs(dY, D, m_hat, ps, p_hat, "chang_panel_score")
    weight = (D - ps * (1 - D) / (1 - ps)) / p_hat
    return weight * (dY - m_hat)


def chang_panel_score_augmented(
    summand: np.ndarray,
    D: np.ndarray,
    theta: float,
    p_hat: float,
) -> np.ndarray:
    """Chang (2020) augmented score ``psi_bar_i = summand_i - D_i * theta / p_hat``.

    The finite-dimensional treated-share correction Chang's Theorem 2 variance
    requires (``G_1p = -theta/p_hat`` folded into the score). The variance
    estimator is ``SE = sqrt(mean(psi_bar**2) / N)``; this exact object was
    matched to DoubleML's SE at ~6e-17 in the committed parity spike
    (``benchmarks/doubleml/chang_case1_parity.py``).
    """
    summand = np.asarray(summand, dtype=np.float64)
    D = np.asarray(D, dtype=np.float64)
    context = "chang_panel_score_augmented"
    if summand.ndim != 1 or D.ndim != 1:
        raise ValueError(f"{context}: summand and D must be 1-dimensional")
    if summand.shape[0] == 0:
        raise ValueError(f"{context}: inputs are empty (n=0); the score is undefined")
    if summand.shape[0] != D.shape[0]:
        raise ValueError(
            f"{context}: summand has length {summand.shape[0]}, D has length {D.shape[0]}"
        )
    if not np.all(np.isfinite(summand)):
        raise ValueError(f"{context}: summand contains non-finite values")
    if not np.all((D == 0.0) | (D == 1.0)):
        raise ValueError(f"{context}: D must be strictly binary 0/1")
    if not np.isfinite(theta):
        raise ValueError(f"{context}: theta must be finite, got {theta!r}")
    if not np.isfinite(p_hat) or not (0.0 < p_hat < 1.0):
        raise ValueError(
            f"{context}: p_hat must satisfy 0 < p_hat < 1 strictly, got {p_hat!r} "
            "(p_hat = 1 means no comparison population; the estimand is unidentified)"
        )
    return summand - D * theta / p_hat


def _validate_ccps_inputs(
    dY: np.ndarray,
    D: np.ndarray,
    m_hat: np.ndarray,
    nu_hat: np.ndarray,
    ps: np.ndarray,
    omega_hat: np.ndarray,
    p_hat: float,
    context: str,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Shared validation for the CCPS (2026) bad-control score functions."""
    arrays = {
        "dY": np.asarray(dY, dtype=np.float64),
        "D": np.asarray(D, dtype=np.float64),
        "m_hat": np.asarray(m_hat, dtype=np.float64),
        "nu_hat": np.asarray(nu_hat, dtype=np.float64),
        "ps": np.asarray(ps, dtype=np.float64),
        "omega_hat": np.asarray(omega_hat, dtype=np.float64),
    }
    for name, arr in arrays.items():
        if arr.ndim != 1:
            raise ValueError(f"{context}: {name} must be 1-dimensional, got ndim={arr.ndim}")
    n = arrays["dY"].shape[0]
    if n == 0:
        raise ValueError(f"{context}: inputs are empty (n=0); the score is undefined")
    for name, arr in arrays.items():
        if arr.shape[0] != n:
            raise ValueError(
                f"{context}: {name} has length {arr.shape[0]}, expected {n} (length of dY)"
            )
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"{context}: {name} contains non-finite values")
    D_arr = arrays["D"]
    if not np.all((D_arr == 0.0) | (D_arr == 1.0)):
        raise ValueError(f"{context}: D must be strictly binary 0/1")
    if not np.isfinite(p_hat) or not (0.0 < p_hat < 1.0):
        raise ValueError(
            f"{context}: p_hat must satisfy 0 < p_hat < 1 strictly, got {p_hat!r} "
            "(p_hat = 1 means no comparison population; the estimand is unidentified)"
        )
    ps_arr = arrays["ps"]
    if np.any(ps_arr < 0.0) or np.any(ps_arr >= 1.0):
        raise ValueError(
            f"{context}: ps must lie in [0, 1) strictly; clip/trim propensity "
            "scores before calling (values >= 1 would divide by zero)"
        )
    if np.any(arrays["omega_hat"] < 0.0):
        raise ValueError(
            f"{context}: omega_hat must be non-negative (it estimates a conditional "
            "expectation of the odds p/(1-p)); clip the nested odds regression "
            "before calling"
        )
    return (
        arrays["dY"],
        D_arr,
        arrays["m_hat"],
        arrays["nu_hat"],
        ps_arr,
        arrays["omega_hat"],
    )


def ccps_panel_score(
    dY: np.ndarray,
    D: np.ndarray,
    m_hat: np.ndarray,
    nu_hat: np.ndarray,
    ps: np.ndarray,
    omega_hat: np.ndarray,
    p_hat: float,
) -> np.ndarray:
    """CCPS (2026) bad-control per-unit UNCENTERED score summand (their Equation 10).

    Returns::

        summand_i = (D_i/p_hat) dY_i - (D_i/p_hat) nu_hat_i
                    - ((1-D_i)/p_hat) (m_hat_i - nu_hat_i) ps_i/(1-ps_i)
                    - ((1-D_i)/p_hat) (dY_i - m_hat_i) omega_hat_i

    whose sample mean is the ATT (Equation 11's ``ATT_dr``). The four
    nuisances are cross-fitted plug-ins: ``m_hat`` = control outcome-change
    regression on ``(X_t, X_base, Z)``; ``nu_hat`` = its nested control
    projection on ``(X_base, W, Z)``; ``ps`` = propensity on ``(X_base, W, Z)``
    (trimmed by the CALLER's policy, strictly below 1); ``omega_hat`` = nested
    control projection of the odds ``p/(1-p)`` on ``(X_t, X_base, Z)``
    (non-negative; bounded by the caller's policy). Every untreated term is
    normalized by the treated share ``1/p_hat`` (Lemma S2 change of measure),
    never by ``1/(1-p_hat)``. Reduction: with ``nu_hat = m_hat`` and
    ``omega_hat = ps/(1-ps)`` this equals :func:`chang_panel_score` exactly.
    """
    dY, D, m_hat, nu_hat, ps, omega_hat = _validate_ccps_inputs(
        dY, D, m_hat, nu_hat, ps, omega_hat, p_hat, "ccps_panel_score"
    )
    treated = D / p_hat
    control = (1.0 - D) / p_hat
    return (
        treated * dY
        - treated * nu_hat
        - control * (m_hat - nu_hat) * ps / (1.0 - ps)
        - control * (dY - m_hat) * omega_hat
    )


def ccps_panel_score_augmented(
    summand: np.ndarray,
    D: np.ndarray,
    theta: float,
    p_hat: float,
) -> np.ndarray:
    """CCPS (2026) Algorithm 1 step 4 influence-function summand.

    The paper writes ``phi_i = phi_{1,i} - ATT - (ATT/pi)(D_i - pi)``; since
    ``-theta - (theta/p_hat)(D_i - p_hat) == -D_i theta / p_hat``, this is
    exactly :func:`chang_panel_score_augmented`, which is called verbatim (the
    centering identity is what makes the two augmented steps interchangeable;
    both are mean-zero and ``SE = sqrt(mean(psi_bar**2) / n)``).
    """
    return chang_panel_score_augmented(summand, D, theta, p_hat)


def _validate_chang_rcs_inputs(
    y: np.ndarray,
    D: np.ndarray,
    T: np.ndarray,
    m2_hat: np.ndarray,
    ps: np.ndarray,
    p_hat: float,
    lam_hat: float,
    context: str,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Shared validation for the Chang Case 2 (repeated cross sections) scores."""
    y = np.asarray(y, dtype=np.float64)
    D = np.asarray(D, dtype=np.float64)
    T = np.asarray(T, dtype=np.float64)
    m2_hat = np.asarray(m2_hat, dtype=np.float64)
    ps = np.asarray(ps, dtype=np.float64)
    for name, arr in (("y", y), ("D", D), ("T", T), ("m2_hat", m2_hat), ("ps", ps)):
        if arr.ndim != 1:
            raise ValueError(f"{context}: {name} must be 1-dimensional, got ndim={arr.ndim}")
    n = y.shape[0]
    if n == 0:
        raise ValueError(f"{context}: inputs are empty (n=0); the score is undefined")
    for name, arr in (("y", y), ("D", D), ("T", T), ("m2_hat", m2_hat), ("ps", ps)):
        if arr.shape[0] != n:
            raise ValueError(
                f"{context}: {name} has length {arr.shape[0]}, expected {n} (length of y)"
            )
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"{context}: {name} contains non-finite values")
    if not np.all((D == 0.0) | (D == 1.0)):
        raise ValueError(f"{context}: D must be strictly binary 0/1")
    if not np.all((T == 0.0) | (T == 1.0)):
        raise ValueError(f"{context}: T must be strictly binary 0/1")
    if not np.isfinite(p_hat) or not (0.0 < p_hat < 1.0):
        raise ValueError(
            f"{context}: p_hat must satisfy 0 < p_hat < 1 strictly, got {p_hat!r} "
            "(p_hat = 1 means no comparison population; the estimand is unidentified)"
        )
    if not np.isfinite(lam_hat) or not (0.0 < lam_hat < 1.0):
        raise ValueError(
            f"{context}: lam_hat must satisfy 0 < lam_hat < 1 strictly, got "
            f"{lam_hat!r} (lam_hat = 0 or 1 means all observations lie in one "
            "period; 1/(lam*(1-lam)) is undefined and the estimand is "
            "unidentified)"
        )
    if np.any(ps < 0.0) or np.any(ps >= 1.0):
        raise ValueError(
            f"{context}: ps must lie in [0, 1) strictly; clip/trim propensity "
            "scores before calling (values >= 1 would divide by zero)"
        )
    return y, D, T, m2_hat, ps


def chang_rcs_score(
    y: np.ndarray,
    D: np.ndarray,
    T: np.ndarray,
    m2_hat: np.ndarray,
    ps: np.ndarray,
    p_hat: float,
    lam_hat: float,
) -> np.ndarray:
    """Chang (2020) Case 2 per-observation UNCENTERED score summand.

    Returns ``summand_i = (D_i - ps_i) / (p_hat * lam_hat * (1 - lam_hat) *
    (1 - ps_i)) * ((T_i - lam_hat) * y_i - m2_hat_i)``, whose sample mean is
    the ATT (Equation 3.2's ``psi_2`` equals ``summand - theta``). ``m2_hat``
    is the SINGLE Case 2 outcome nuisance ``l_20(X) = E[(T - lam) * Y | X,
    D=0]`` — one cross-fitted regression of ``(T - lam_hat) * Y`` on X trained
    on control observations only (Chang's ``I_kz^c``), NOT the four
    treatment-by-period regressions of the Sant'Anna-Zhao/DoubleML RCS score.
    ``ps`` is cross-fitted and trimmed by the CALLER's policy.

    ``p_hat`` and ``lam_hat`` are caller-supplied; the library convention
    (REGISTRY "DMLDiD" Notes) is the FULL-SAMPLE-within-cell treated share and
    post-period sampling share (``mean(D)`` / ``mean(T)``), mirroring the
    Case 1 global-``p_hat`` convention and DoubleML's ``t.mean()``.
    """
    y, D, T, m2_hat, ps = _validate_chang_rcs_inputs(
        y, D, T, m2_hat, ps, p_hat, lam_hat, "chang_rcs_score"
    )
    weight = (D - ps) / (p_hat * lam_hat * (1.0 - lam_hat) * (1.0 - ps))
    return weight * ((T - lam_hat) * y - m2_hat)


def _validate_slope_weights(
    weights: Optional[np.ndarray], n: int, context: str
) -> Optional[np.ndarray]:
    """Validate optional survey weights for the lambda-slope family.

    Returns the coerced float64 weight vector, or ``None`` when no weights
    were supplied. Shared by the public wrappers AND the internal
    ``_with_slope`` entry (DMLDiD's RCS cell calls the latter directly, so
    validating only the public surface would leave the estimator's own
    call path unvalidated).
    """
    if weights is None:
        return None
    w = np.asarray(weights, dtype=np.float64)
    if w.ndim != 1:
        raise ValueError(f"{context}: weights must be 1-dimensional")
    if w.shape[0] != n:
        raise ValueError(f"{context}: weights has length {w.shape[0]}, expected {n}")
    if not np.all(np.isfinite(w)):
        raise ValueError(f"{context}: weights contains non-finite values")
    if np.any(w < 0):
        raise ValueError(f"{context}: weights must be non-negative")
    if not np.sum(w) > 0:
        raise ValueError(f"{context}: weights must have a positive sum")
    return w


def chang_rcs_lambda_slope(
    y: np.ndarray,
    D: np.ndarray,
    T: np.ndarray,
    m2_hat: np.ndarray,
    ps: np.ndarray,
    p_hat: float,
    lam_hat: float,
    *,
    weights: Optional[np.ndarray] = None,
) -> float:
    """Chang (2020) Case 2 lambda-slope estimator ``G_2lambda``.

    Sample mean of the closed-form derivative ``d/d(lambda) psi_2`` evaluated
    at the plug-in nuisances (recovered from the proof of Theorem 2, p. 55
    display; the paper prints NO explicit ``G_2lambda`` estimator — this
    natural sample analogue is a documented implementation decision, REGISTRY
    "DMLDiD" Note)::

        d_lam psi_2_i = -((1 - 2*lam) / (lam**2 * (1-lam)**2))
                          * ((D_i - ps_i) / (p_hat * (1 - ps_i)))
                          * ((T_i - lam) * y_i - m2_hat_i)
                        - (y_i / (p_hat * lam * (1-lam)))
                          * ((D_i - ps_i) / (1 - ps_i))

    Only consistency is required of this estimator (Theorem 2 imposes no
    rate). The first term equals ``-((1 - 2*lam) / (lam*(1-lam))) *
    summand_i`` — an algebraic identity the test suite cross-checks.
    """
    y, D, T, m2_hat, ps = _validate_chang_rcs_inputs(
        y, D, T, m2_hat, ps, p_hat, lam_hat, "chang_rcs_lambda_slope"
    )
    weights = _validate_slope_weights(weights, y.shape[0], "chang_rcs_lambda_slope")
    return _chang_rcs_lambda_slope_validated(y, D, T, m2_hat, ps, p_hat, lam_hat, weights=weights)


def _chang_rcs_lambda_slope_validated(
    y: np.ndarray,
    D: np.ndarray,
    T: np.ndarray,
    m2_hat: np.ndarray,
    ps: np.ndarray,
    p_hat: float,
    lam_hat: float,
    *,
    weights: Optional[np.ndarray] = None,
) -> float:
    # Assumes inputs already coerced/validated by _validate_chang_rcs_inputs
    # (and weights by _validate_slope_weights).
    odds = (D - ps) / (1.0 - ps)
    term1 = (
        -((1.0 - 2.0 * lam_hat) / (lam_hat**2 * (1.0 - lam_hat) ** 2))
        * (odds / p_hat)
        * ((T - lam_hat) * y - m2_hat)
    )
    term2 = -(y / (p_hat * lam_hat * (1.0 - lam_hat))) * odds
    if weights is None:
        return float(np.mean(term1 + term2))
    return float(np.average(term1 + term2, weights=weights))


def chang_rcs_score_augmented(
    summand: np.ndarray,
    D: np.ndarray,
    T: np.ndarray,
    y: np.ndarray,
    m2_hat: np.ndarray,
    ps: np.ndarray,
    theta: float,
    p_hat: float,
    lam_hat: float,
    *,
    weights: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Chang (2020) Case 2 augmented score with BOTH finite-dim corrections.

    Returns ``psi_bar_i = summand_i - D_i * theta / p_hat + G_2lambda *
    (T_i - lam_hat)`` — Theorem 2's combined score: the treated-share
    correction ``G_2p = -theta/p_hat`` folds into the score exactly as in
    Case 1, while the lambda-correction stays an EXPLICIT extra term
    (``G_2lambda`` computed internally via
    :func:`_chang_rcs_lambda_slope_validated`, the shared slope kernel
    behind :func:`chang_rcs_lambda_slope`).
    The variance estimator is ``SE = sqrt(mean(psi_bar**2) / N)``.

    Per the methodology review: "Omitting the λ-correction term is a
    plausible implementation bug the proof structure warns against" — the
    bare ``psi_2`` squared is NOT the Theorem 2 estimator, and no DoubleML
    parity anchor exists for this object (``DoubleMLDIDCSBinary``'s variance
    omits the lambda term; see the committed characterization spike).
    """
    return _chang_rcs_score_augmented_with_slope(
        summand, D, T, y, m2_hat, ps, theta, p_hat, lam_hat, weights=weights
    )[0]


def _chang_rcs_score_augmented_with_slope(
    summand: np.ndarray,
    D: np.ndarray,
    T: np.ndarray,
    y: np.ndarray,
    m2_hat: np.ndarray,
    ps: np.ndarray,
    theta: float,
    p_hat: float,
    lam_hat: float,
    *,
    weights: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, float]:
    """Internal variant returning ``(psi_bar, g2_lambda)``.

    Validates once and computes the O(n) lambda-slope pass once, so a
    caller needing both the augmented score and the ``G_2lambda``
    diagnostic (the DMLDiD RCS cell loop) avoids the duplicate
    validation + slope pass of calling the two public functions.
    """
    context = "chang_rcs_score_augmented"
    summand = np.asarray(summand, dtype=np.float64)
    if summand.ndim != 1:
        raise ValueError(f"{context}: summand must be 1-dimensional")
    if summand.shape[0] == 0:
        raise ValueError(f"{context}: inputs are empty (n=0); the score is undefined")
    if not np.all(np.isfinite(summand)):
        raise ValueError(f"{context}: summand contains non-finite values")
    if not np.isfinite(theta):
        raise ValueError(f"{context}: theta must be finite, got {theta!r}")
    y, D, T, m2_hat, ps = _validate_chang_rcs_inputs(y, D, T, m2_hat, ps, p_hat, lam_hat, context)
    if summand.shape[0] != y.shape[0]:
        raise ValueError(f"{context}: summand has length {summand.shape[0]}, expected {y.shape[0]}")
    weights = _validate_slope_weights(weights, y.shape[0], context)
    g2_lambda = _chang_rcs_lambda_slope_validated(
        y, D, T, m2_hat, ps, p_hat, lam_hat, weights=weights
    )
    return summand - D * theta / p_hat + g2_lambda * (T - lam_hat), g2_lambda
