"""
Global estimation method for the TROP estimator.

Contains the TROPGlobalMixin class with all methods for the global
(joint) estimation pathway. The global method fits a single weighted
model on control observations and extracts per-observation treatment
effects as post-hoc residuals.

This module is used via mixin inheritance — see trop.py for the
main TROP class definition.
"""

import logging
import warnings
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

from diff_diff._backend import (
    HAS_RUST_BACKEND,
    _rust_bootstrap_trop_variance_global,
    _rust_loocv_grid_search_global,
)
from diff_diff.bootstrap_utils import (
    stratified_bootstrap_indices,
    warn_bootstrap_failure_rate,
)
from diff_diff.trop_local import (
    _bootstrap_se,
    _drop_subnormal_weights,
    _outcomes_in_fit,
    _rao_wu_arm_draws,
    _run_trop_bootstrap_loop,
    _setup_trop_data,
    _soft_threshold_svd,
)
from diff_diff.trop_results import TROPResults
from diff_diff.utils import (
    RoundingScreen,
    outcome_scale,
    safe_inference,
    sorted_periods,
    warn_if_not_converged,
)


def _estimable_treated_cells(
    control_mask: np.ndarray, Y: np.ndarray, weights: np.ndarray, cells: np.ndarray
) -> np.ndarray:
    """``_treated_cell_is_estimable`` for many cells sharing one weight matrix.

    Same rule (the target unit and period lie in one connected component of the
    bipartite graph of positively-weighted observed control cells), computed with
    one connected-components pass instead of a search per cell. ``cells`` is a
    boolean (n_periods x n_units) mask; returns it with non-estimable cells cleared.
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    n_periods, n_units = Y.shape
    usable = control_mask & np.isfinite(Y) & (weights > 0)
    rows, cols = np.nonzero(usable)
    n_nodes = n_periods + n_units
    graph = coo_matrix((np.ones(rows.size), (rows, n_periods + cols)), shape=(n_nodes, n_nodes))
    _, labels = connected_components(graph, directed=False)
    has_period = usable.any(axis=1)
    has_unit = usable.any(axis=0)
    same = labels[:n_periods][:, np.newaxis] == labels[n_periods:][np.newaxis, :]
    return cells & same & has_period[:, np.newaxis] & has_unit[np.newaxis, :]


class TROPGlobalMixin:
    """Mixin providing global estimation method for TROP.

    Methods in this mixin access the following attributes from the main
    TROP class via ``self``:

    - Tuning grids: ``lambda_time_grid``, ``lambda_unit_grid``, ``lambda_nn_grid``
    - Solver params: ``max_iter``, ``tol``
    - Inference params: ``alpha``, ``n_bootstrap``, ``seed``
    - State: ``results_``, ``is_fitted_``

    """

    # Type hints for attributes accessed from the main TROP class
    lambda_time_grid: List[float]
    lambda_unit_grid: List[float]
    lambda_nn_grid: List[float]
    max_iter: int
    tol: float
    alpha: float
    n_bootstrap: int
    seed: Optional[int]
    results_: Any
    is_fitted_: bool

    def _compute_global_weights(
        self,
        Y: np.ndarray,
        D: np.ndarray,
        lambda_time: float,
        lambda_unit: float,
        treated_periods: int,
        n_units: int,
        n_periods: int,
    ) -> np.ndarray:
        """
        Compute distance-based weights for global estimation.

        Following the reference implementation, weights are computed based on:
        - Time distance: distance to center of treated block
        - Unit distance: RMSE to average treated trajectory over pre-periods

        Parameters
        ----------
        Y : np.ndarray
            Outcome matrix (n_periods x n_units).
        D : np.ndarray
            Treatment indicator matrix (n_periods x n_units).
        lambda_time : float
            Time weight decay parameter.
        lambda_unit : float
            Unit weight decay parameter.
        treated_periods : int
            Number of post-treatment periods.
        n_units : int
            Number of units.
        n_periods : int
            Number of periods.

        Returns
        -------
        np.ndarray
            Weight matrix (n_periods x n_units).
        """
        # Identify treated units (ever treated)
        treated_mask = np.any(D == 1, axis=0)
        treated_unit_idx = np.where(treated_mask)[0]

        if len(treated_unit_idx) == 0:
            raise ValueError("No treated units found")

        # Time weights: distance to center of treated block
        # Following reference: center = T - treated_periods/2
        center = n_periods - treated_periods / 2.0
        dist_time = np.abs(np.arange(n_periods, dtype=float) - center)
        delta_time = np.exp(-lambda_time * dist_time)

        # Unit weights: RMSE to average treated trajectory over pre-periods
        # Compute average treated trajectory (use nanmean to handle NaN)
        with warnings.catch_warnings():
            # A period with no observed treated outcome gives NaN (that period then
            # drops out of every distance); the "Mean of empty slice" warning is noise.
            warnings.simplefilter("ignore", RuntimeWarning)
            average_treated = np.nanmean(Y[:, treated_unit_idx], axis=1)

        # Pre-period mask: 1 in pre, 0 in post
        pre_mask = np.ones(n_periods, dtype=float)
        pre_mask[-treated_periods:] = 0.0

        # Compute RMS distance for each unit
        # dist_unit[i] = sqrt(sum_pre(avg_tr - Y_i)^2 / n_pre)
        # Use NaN-safe operations: treat NaN differences as 0 (excluded)
        diff = average_treated[:, np.newaxis] - Y
        diff_sq = np.where(np.isfinite(diff), diff**2, 0.0) * pre_mask[:, np.newaxis]

        # Count valid observations per unit in pre-period
        # Must check diff is finite (both Y and average_treated finite)
        # to match the periods contributing to diff_sq
        valid_count = np.sum(np.isfinite(diff) * pre_mask[:, np.newaxis], axis=0)
        sum_sq = np.sum(diff_sq, axis=0)
        n_pre = np.sum(pre_mask)

        if n_pre == 0:
            raise ValueError("No pre-treatment periods")

        # Track units with no valid pre-period data
        no_valid_pre = valid_count == 0

        # Use valid count per unit (avoid division by zero for calculation)
        valid_count_safe = np.maximum(valid_count, 1)
        dist_unit = np.sqrt(sum_sq / valid_count_safe)

        # Units with no valid pre-period data get zero weight
        # (dist is undefined, so we set it to inf -> delta_unit = exp(-inf) = 0)
        delta_unit = np.exp(-lambda_unit * dist_unit)
        delta_unit[no_valid_pre] = 0.0

        # Outer product: (n_periods x n_units)
        delta = np.outer(delta_time, delta_unit)

        # (1-W) masking: zero out treated observations per paper Eq. 2
        # Model is fit on control data only; tau extracted post-hoc
        delta = delta * (1 - D)

        return _drop_subnormal_weights(delta)

    def _solve_global_model(
        self,
        Y: np.ndarray,
        delta: np.ndarray,
        lambda_nn: float,
        _nonconvergence_tracker: Optional[List[int]] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Dispatch to no-lowrank or with-lowrank solver based on lambda_nn.

        Returns (alpha, beta, L) in all cases.
        """
        n_periods, n_units = Y.shape
        if lambda_nn >= 1e10:
            alpha, beta = self._solve_global_no_lowrank(Y, delta)
            L = np.zeros((n_periods, n_units))
        else:
            alpha, beta, L = self._solve_global_with_lowrank(
                Y,
                delta,
                lambda_nn,
                self.max_iter,
                self.tol,
                _nonconvergence_tracker=_nonconvergence_tracker,
            )
        return alpha, beta, L

    @staticmethod
    def _extract_posthoc_tau(
        Y: np.ndarray,
        D: np.ndarray,
        alpha: np.ndarray,
        beta: np.ndarray,
        L: np.ndarray,
        idx_to_unit: Optional[Dict] = None,
        idx_to_period: Optional[Dict] = None,
        unit_weights: Optional[np.ndarray] = None,
        delta: Optional[np.ndarray] = None,
    ) -> Tuple[float, Dict, List[float]]:
        """
        Extract post-hoc treatment effects: tau_it = Y - alpha - beta - L.

        Returns (att, treatment_effects_dict, tau_values_list).
        When idx_to_unit/idx_to_period are None, treatment_effects uses raw indices.

        When ``delta`` (the fit's weight matrix) is given, a treated cell whose
        ``alpha_i + beta_t`` is not identified by the positively-weighted observed
        control cells (``_treated_cell_is_estimable``, the same guard the local
        method applies) gets no effect: NaN in the dict, left out of the ATT. A
        period with no observed control outcome is the common case.
        """
        counterfactual = alpha[np.newaxis, :] + beta[:, np.newaxis] + L
        tau_matrix = Y - counterfactual

        treated_mask = D == 1
        finite_mask = np.isfinite(Y)
        valid_treated = treated_mask & finite_mask
        if delta is not None:
            valid_treated = _estimable_treated_cells(D == 0, Y, delta, valid_treated)

        tau_values = tau_matrix[valid_treated].tolist()
        if unit_weights is not None and tau_values:
            obs_weights = unit_weights[np.where(valid_treated)[1]]
            if np.sum(obs_weights) > 0:
                att = float(np.average(tau_values, weights=obs_weights))
            else:
                # The estimable treated cells carry no weight: no ATT. The point
                # fit warns; a bootstrap draw with a NaN ATT is a failed draw.
                att = np.nan
        else:
            att = float(np.mean(tau_values)) if tau_values else np.nan

        # Build treatment effects dict
        treatment_effects: Dict = {}
        n_periods, n_units = D.shape
        for t in range(n_periods):
            for i in range(n_units):
                if D[t, i] == 1:
                    uid = idx_to_unit[i] if idx_to_unit is not None else i
                    tid = idx_to_period[t] if idx_to_period is not None else t
                    if valid_treated[t, i]:
                        treatment_effects[(uid, tid)] = tau_matrix[t, i]
                    else:
                        treatment_effects[(uid, tid)] = np.nan

        return att, treatment_effects, tau_values

    def _loocv_score_global(
        self,
        Y: np.ndarray,
        D: np.ndarray,
        control_obs: List[Tuple[int, int]],
        lambda_time: float,
        lambda_unit: float,
        lambda_nn: float,
        treated_periods: int,
        n_units: int,
        n_periods: int,
    ) -> float:
        """
        Compute LOOCV score for global method with specific parameter combination.

        Following paper's Equation 5:
        Q(lambda) = sum_{j,s: D_js=0} [tau_js^loocv(lambda)]^2

        For global method, we exclude each control observation, fit the global model
        on remaining data, and compute the pseudo-treatment effect at the excluded obs.

        Parameters
        ----------
        Y : np.ndarray
            Outcome matrix (n_periods x n_units).
        D : np.ndarray
            Treatment indicator matrix (n_periods x n_units).
        control_obs : List[Tuple[int, int]]
            List of (t, i) control observations for LOOCV.
        lambda_time : float
            Time weight decay parameter.
        lambda_unit : float
            Unit weight decay parameter.
        lambda_nn : float
            Nuclear norm regularization parameter.
        treated_periods : int
            Number of post-treatment periods.
        n_units : int
            Number of units.
        n_periods : int
            Number of periods.

        Returns
        -------
        float
            LOOCV score (sum of squared pseudo-treatment effects).
        """
        # Compute global weights (same for all LOOCV iterations)
        delta = self._compute_global_weights(
            Y, D, lambda_time, lambda_unit, treated_periods, n_units, n_periods
        )

        tau_sq_sum = 0.0
        n_valid = 0
        nonconverg_tracker: List[int] = []

        for t_ex, i_ex in control_obs:
            # Create modified delta with excluded observation zeroed out
            delta_ex = delta.copy()
            delta_ex[t_ex, i_ex] = 0.0

            try:
                alpha, beta, L = self._solve_global_model(
                    Y,
                    delta_ex,
                    lambda_nn,
                    _nonconvergence_tracker=nonconverg_tracker,
                )

                # Pseudo treatment effect, summed in the order of _extract_posthoc_tau
                if np.isfinite(Y[t_ex, i_ex]):
                    tau_loocv = Y[t_ex, i_ex] - (alpha[i_ex] + beta[t_ex] + L[t_ex, i_ex])
                    tau_sq_sum += tau_loocv**2
                    n_valid += 1

            except (np.linalg.LinAlgError, ValueError):
                # Any failure means this lambda combination is invalid per Equation 5
                return np.inf

        if nonconverg_tracker:
            warn_if_not_converged(
                False,
                f"TROP global LOOCV: {len(nonconverg_tracker)} of {len(control_obs)} "
                f"per-observation fits did not converge "
                f"(\u03bb=({lambda_time}, {lambda_unit}, {lambda_nn}))",
                self.max_iter,
                self.tol,
            )

        if n_valid == 0:
            return np.inf

        return tau_sq_sum

    def _solve_global_no_lowrank(
        self,
        Y: np.ndarray,
        delta: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Solve TWFE via weighted least squares on control data (no low-rank).

        Solves: min sum (1-W)*delta_{it}(Y_{it} - alpha_i - beta_t)^2

        The (1-W) masking is already applied to delta by _compute_global_weights,
        so treated observations have zero weight and do not affect the fit.

        Kernel weights can differ by hundreds of orders of magnitude, so a
        least-squares routine with a rank cutoff relative to the largest weight
        drops identified effects. The normal equations are solved by elimination
        instead: first the unit effects, then the periods one at a time. Eliminating
        a node replaces its links by links between its neighbours, which only adds
        and multiplies positive weights, so no link is lost to cancellation and no
        cutoff is needed, however small its weight.

        Parameters
        ----------
        Y : np.ndarray
            Outcome matrix (n_periods x n_units).
        delta : np.ndarray
            Weight matrix (n_periods x n_units), already (1-W) masked.

        Returns
        -------
        Tuple[np.ndarray, np.ndarray]
            (alpha, beta) with beta[0] = 0; alpha includes the level. Only the reported
            unit effects are taken relative to the first unit, so that no fitted value
            goes through another unit's effect. What the weighted cells do not identify
            is set by convention: in each further connected component the earliest
            period has beta = 0, and a unit without weight gets the mean effect of the
            units with weight. Neither depends on the units' labels, so the LOOCV score,
            which can hold out a unit's only cell, does not either.
        """
        valid = np.isfinite(Y) & np.isfinite(delta) & (delta > 0)
        if not valid.any():
            raise ValueError("All weights are zero - cannot estimate")
        w = np.where(valid, delta, 0.0)
        w /= w.max()
        y = np.where(valid, Y, 0.0)
        n_periods, n_units = Y.shape

        # Eliminate the units. share[t, i] is period t's share of unit i's weight;
        # link[t, s] is the resulting weight between periods t and s, and flow[t, s]
        # is that weight times the outcome difference it carries, so that
        # sum_s link[t, s] * (beta[t] - beta[s]) = sum_s flow[t, s].
        unit_weight = w.sum(axis=0)
        has_weight = unit_weight > 0
        share = w / np.where(has_weight, unit_weight, 1.0)
        centered = y - (share * y).sum(axis=0)
        link = w @ share.T
        flow = (w * centered) @ share.T - w @ (share * centered).T

        # Eliminate the periods from last to first, then substitute back. A period
        # with no link to an earlier one is the first of its component (beta = 0).
        total = np.zeros(n_periods)
        for k in range(n_periods - 1, 0, -1):
            total[k] = link[k, :k].sum()
            if total[k] > 0:
                into_k = link[:k, k] / total[k]
                flow[:k, :k] += np.outer(flow[:k, k], link[k, :k] / total[k])
                flow[:k, :k] += np.outer(into_k, flow[k, :k])
                link[:k, :k] += np.outer(into_k, link[k, :k])
        beta = np.zeros(n_periods)
        for k in range(1, n_periods):
            if total[k] > 0:
                beta[k] = (link[k, :k] @ beta[:k] + flow[k, :k].sum()) / total[k]

        alpha = (share * (y - beta[:, np.newaxis])).sum(axis=0)
        alpha[~has_weight] = alpha[has_weight].mean()
        return alpha, beta

    def _solve_global_with_lowrank(
        self,
        Y: np.ndarray,
        delta: np.ndarray,
        lambda_nn: float,
        max_iter: int = 100,
        tol: float = 1e-6,
        _nonconvergence_tracker: Optional[List[int]] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Solve TWFE + low-rank on control data via alternating minimization.

        Solves: min sum (1-W)*delta_{it}(Y_{it} - alpha_i - beta_t - L_{it})^2 + lambda_nn||L||_*

        The (1-W) masking is already applied to delta by _compute_global_weights,
        so treated observations have zero weight and do not affect the fit.

        Parameters
        ----------
        Y : np.ndarray
            Outcome matrix (n_periods x n_units).
        delta : np.ndarray
            Weight matrix (n_periods x n_units), already (1-W) masked.
        lambda_nn : float
            Nuclear norm regularization parameter.
        max_iter : int, default=100
            Maximum iterations for alternating minimization.
        tol : float, default=1e-6
            Convergence tolerance.

        Returns
        -------
        Tuple[np.ndarray, np.ndarray, np.ndarray]
            (alpha, beta, L) estimated parameters.
        """
        n_periods, n_units = Y.shape

        # Handle NaN values: impute with 0 for computations
        # The solver will also zero weights for NaN observations
        Y_safe = np.where(np.isfinite(Y), Y, 0.0)

        # Mask delta to exclude NaN outcomes from estimation
        # This ensures NaN observations don't contribute to the gradient step
        nan_mask = ~np.isfinite(Y)
        delta_masked = delta.copy()
        delta_masked[nan_mask] = 0.0

        # Precompute normalized weights and threshold (constant across iterations)
        delta_max = np.max(delta_masked)
        if delta_max > 0:
            delta_norm = delta_masked / delta_max
        else:
            delta_norm = delta_masked
        threshold = lambda_nn / (2.0 * delta_max) if delta_max > 0 else lambda_nn / 2.0

        # Initialize L = 0
        L = np.zeros((n_periods, n_units))

        _FISTA_MAX_ITER = 20
        inner_nonconverged_count = 0
        outer_converged = False
        for iteration in range(max_iter):
            L_old = L.copy()

            # Step 1: Fix L, solve for (alpha, beta)
            Y_adj = Y_safe - L
            alpha, beta = self._solve_global_no_lowrank(Y_adj, delta_masked)

            # Step 2: Fix (alpha, beta), update L with FISTA acceleration
            R = Y_safe - alpha[np.newaxis, :] - beta[:, np.newaxis]

            # For delta=0 observations (treated/NaN), keep L rather than R
            R_masked = np.where(delta_masked > 0, R, L)

            # Inner FISTA loop for L update
            L_inner = L.copy()
            L_inner_prev = L_inner  # share reference initially (no copy needed)
            t_fista = 1.0

            inner_converged = False
            for _ in range(_FISTA_MAX_ITER):
                # FISTA momentum
                t_fista_new = (1.0 + np.sqrt(1.0 + 4.0 * t_fista**2)) / 2.0
                momentum = (t_fista - 1.0) / t_fista_new
                L_momentum = L_inner + momentum * (L_inner - L_inner_prev)

                # Gradient step from momentum point
                gradient_step = L_momentum + delta_norm * (R_masked - L_momentum)

                # Proximal step: soft-threshold singular values
                L_inner_prev = L_inner
                L_inner = _soft_threshold_svd(gradient_step, threshold)
                t_fista = t_fista_new

                # Convergence check (L_inner_prev holds the pre-SVD value)
                if np.max(np.abs(L_inner - L_inner_prev)) < tol:
                    inner_converged = True
                    break
            if not inner_converged:
                inner_nonconverged_count += 1

            L = L_inner

            # Outer convergence check
            if np.max(np.abs(L - L_old)) < tol:
                outer_converged = True
                break

        if not outer_converged:
            if _nonconvergence_tracker is not None:
                _nonconvergence_tracker.append(inner_nonconverged_count)
            else:
                detail = (
                    f"TROP global alternating minimization "
                    f"(inner FISTA non-converged in {inner_nonconverged_count}/{max_iter} "
                    f"outer iterations, FISTA max_iter={_FISTA_MAX_ITER})"
                )
                warn_if_not_converged(False, detail, max_iter, tol)

        # Final re-solve with converged L (match Rust behavior)
        Y_adj = Y_safe - L
        alpha, beta = self._solve_global_no_lowrank(Y_adj, delta_masked)

        return alpha, beta, L

    def _fit_global(
        self,
        data: pd.DataFrame,
        outcome: str,
        treatment: str,
        unit: str,
        time: str,
        resolved_survey=None,
        survey_metadata=None,
        survey_design=None,
    ) -> TROPResults:
        """
        Fit TROP using global weighted least squares method.

        Fits a single model on control observations using (1-W) masked weights,
        then extracts per-observation treatment effects as post-hoc residuals.
        ATT is the mean of these heterogeneous effects.

        Parameters
        ----------
        data : pd.DataFrame
            Panel data.
        outcome : str
            Outcome variable column name.
        treatment : str
            Treatment indicator column name.
        unit : str
            Unit identifier column name.
        time : str
            Time period column name.

        Returns
        -------
        TROPResults
            Estimation results.

        Notes
        -----
        Bootstrap variance estimation assumes simultaneous treatment adoption
        (fixed `treated_periods` across resamples). The treatment timing is
        inferred from the data once and held constant for all bootstrap
        iterations. For staggered adoption designs where treatment timing varies
        across units, use `method="local"` which computes observation-specific
        weights that naturally handle heterogeneous timing.
        """
        # The global method's post-hoc weighting and bootstrap bake in a
        # contiguous, simultaneous treated block (see Notes above), which is
        # incompatible with general on/off assignment. Non-absorbing support is
        # local-method only (Athey et al. 2025 Eq. 12 / Algorithm 2).
        if getattr(self, "non_absorbing", False):
            raise ValueError(
                "non_absorbing=True requires method='local'; the global method "
                "requires block (simultaneous) treatment assignment. Use "
                "TROP(method='local', non_absorbing=True) for on/off treatment."
            )

        # Data setup (shared with local method via _setup_trop_data helper). The
        # global path always validates absorbing-state (non_absorbing=False); it
        # additionally requires simultaneous block adoption (checked below).
        _ctx = _setup_trop_data(
            data, outcome, treatment, unit, time, resolved_survey, survey_design
        )
        n_units = _ctx["n_units"]
        n_periods = _ctx["n_periods"]
        idx_to_unit = _ctx["idx_to_unit"]
        idx_to_period = _ctx["idx_to_period"]
        unit_weight_arr = _ctx["unit_weight_arr"]
        Y = _ctx["Y"]
        D = _ctx["D"]
        missing_mask = _ctx["missing_mask"]
        n_treated_obs = _ctx["n_treated_obs"]
        treated_unit_idx = _ctx["treated_unit_idx"]
        control_unit_idx = _ctx["control_unit_idx"]
        first_treat_period = _ctx["first_treat_period"]
        n_pre_periods = _ctx["n_pre_periods"]
        n_post_periods = _ctx["n_post_periods"]
        treated_periods = n_periods - first_treat_period

        # Check for staggered adoption (global method requires simultaneous treatment)
        # Use only observed periods (skip missing) to avoid false positives on unbalanced panels
        first_treat_by_unit = []
        for i in treated_unit_idx:
            observed_mask = ~missing_mask[:, i]
            # Get D values for observed periods only
            observed_d = D[observed_mask, i]
            observed_periods = np.where(observed_mask)[0]
            # Find first treatment among observed periods
            treated_idx = np.where(observed_d == 1)[0]
            if len(treated_idx) > 0:
                first_treat_by_unit.append(observed_periods[treated_idx[0]])

        unique_starts = sorted(set(first_treat_by_unit))
        if len(unique_starts) > 1:
            raise ValueError(
                f"method='global' requires simultaneous treatment adoption, but your data "
                f"shows staggered adoption (units first treated at periods {unique_starts}). "
                f"Use method='local' which properly handles staggered adoption designs."
            )

        # LOOCV grid search for tuning parameters
        # Use Rust backend when available for parallel LOOCV (5-10x speedup)
        best_lambda = None
        best_score = np.inf
        control_mask = D == 0

        if HAS_RUST_BACKEND and _rust_loocv_grid_search_global is not None:
            try:
                # Prepare inputs for Rust function
                control_mask_u8 = control_mask.astype(np.uint8)

                lambda_time_arr = np.array(self.lambda_time_grid, dtype=np.float64)
                lambda_unit_arr = np.array(self.lambda_unit_grid, dtype=np.float64)
                lambda_nn_arr = np.array(self.lambda_nn_grid, dtype=np.float64)

                result = _rust_loocv_grid_search_global(
                    Y,
                    D.astype(np.float64),
                    control_mask_u8,
                    lambda_time_arr,
                    lambda_unit_arr,
                    lambda_nn_arr,
                    self.max_iter,
                    self.tol,
                )
                # Unpack result - 7 values including optional first_failed_obs
                best_lt, best_lu, best_ln, best_score, n_valid, n_attempted, first_failed_obs = (
                    result
                )
                # Only accept finite scores - infinite means all fits failed
                if np.isfinite(best_score):
                    best_lambda = (best_lt, best_lu, best_ln)
                # Emit warnings consistent with Python implementation
                if n_valid == 0:
                    obs_info = ""
                    if first_failed_obs is not None:
                        t_idx, i_idx = first_failed_obs
                        obs_info = f" First failure at observation ({t_idx}, {i_idx})."
                    warnings.warn(
                        f"LOOCV: All {n_attempted} fits failed for "
                        f"\u03bb=({best_lt}, {best_lu}, {best_ln}). "
                        f"Returning infinite score.{obs_info}",
                        UserWarning,
                    )
                elif n_attempted > 0 and (n_attempted - n_valid) > 0.1 * n_attempted:
                    n_failed = n_attempted - n_valid
                    obs_info = ""
                    if first_failed_obs is not None:
                        t_idx, i_idx = first_failed_obs
                        obs_info = f" First failure at observation ({t_idx}, {i_idx})."
                    warnings.warn(
                        f"LOOCV: {n_failed}/{n_attempted} fits failed for "
                        f"\u03bb=({best_lt}, {best_lu}, {best_ln}). "
                        f"This may indicate numerical instability.{obs_info}",
                        UserWarning,
                    )
            except Exception as e:
                # Fall back to Python implementation on error
                logger.debug(
                    "Rust LOOCV grid search (global) failed, falling back to Python: %s", e
                )
                warnings.warn(
                    f"Rust backend failed for LOOCV grid search (global); "
                    f"falling back to Python. Performance may be reduced. "
                    f"Error: {e}",
                    UserWarning,
                    stacklevel=2,
                )
                best_lambda = None
                best_score = np.inf

        # Fall back to Python implementation if Rust unavailable or failed
        if best_lambda is None:
            # Get control observations for LOOCV
            control_obs = [
                (t, i)
                for t in range(n_periods)
                for i in range(n_units)
                if control_mask[t, i] and not np.isnan(Y[t, i])
            ]

            # Grid search with true LOOCV
            for lambda_time_val in self.lambda_time_grid:
                for lambda_unit_val in self.lambda_unit_grid:
                    for lambda_nn_val in self.lambda_nn_grid:
                        # Convert lambda_nn=inf -> large finite value (factor model disabled)
                        lt = lambda_time_val
                        lu = lambda_unit_val
                        ln = 1e10 if np.isinf(lambda_nn_val) else lambda_nn_val

                        try:
                            score = self._loocv_score_global(
                                Y, D, control_obs, lt, lu, ln, treated_periods, n_units, n_periods
                            )

                            if score < best_score:
                                best_score = score
                                best_lambda = (lambda_time_val, lambda_unit_val, lambda_nn_val)

                        except (np.linalg.LinAlgError, ValueError):
                            continue

        if best_lambda is None:
            warnings.warn("All tuning parameter combinations failed. Using defaults.", UserWarning)
            best_lambda = (1.0, 1.0, 0.1)
            best_score = np.nan

        # Final estimation with best parameters
        lambda_time, lambda_unit, lambda_nn = best_lambda
        original_lambda_nn = lambda_nn

        # Convert lambda_nn=inf -> large finite value (factor model disabled, L~0)
        # lambda_time and lambda_unit use 0.0 for uniform weights directly (no conversion needed)
        if np.isinf(lambda_nn):
            lambda_nn = 1e10

        # Compute final weights and fit
        delta = self._compute_global_weights(
            Y, D, lambda_time, lambda_unit, treated_periods, n_units, n_periods
        )

        if not np.any(np.isfinite(Y) & np.isfinite(delta) & (delta > 0)):
            # Empty support graph: no observed control cell carries weight (e.g.
            # every treated pre-period outcome is missing, so no unit has a
            # distance to the treated trajectory). No treated cell is estimable;
            # skip the solve so the fit returns NaN effects with the warning
            # below instead of raising.
            alpha = np.full(n_units, np.nan)
            beta = np.full(n_periods, np.nan)
            L = np.zeros((n_periods, n_units))
        else:
            alpha, beta, L = self._solve_global_model(Y, delta, lambda_nn)

        # Post-hoc tau extraction (per paper Eq. 2)
        att, treatment_effects, tau_values = self._extract_posthoc_tau(
            Y,
            D,
            alpha,
            beta,
            L,
            idx_to_unit,
            idx_to_period,
            unit_weights=unit_weight_arr,
            delta=delta,
        )

        # Use count of estimable treated cells (finite outcome with identified
        # control support) for df and metadata
        n_valid_treated = len(tau_values)
        n_finite_treated = int(np.sum((D == 1) & np.isfinite(Y)))
        if n_finite_treated == 0:
            warnings.warn(
                "All treated outcomes are NaN/missing. Cannot estimate ATT.",
                UserWarning,
            )
        elif n_valid_treated == 0:
            warnings.warn(
                f"None of the {n_finite_treated} treated cells with a finite outcome is "
                "estimable: no target period is connected to the observed control "
                "outcomes, so the counterfactual is not identified. ATT is NaN.",
                UserWarning,
            )
        elif not np.isfinite(att):
            reason = (
                "have zero total survey weight"
                if unit_weight_arr is not None
                else "gave no finite effect"
            )
            warnings.warn(
                f"The {n_valid_treated} estimable treated cell(s) {reason}, so the "
                "ATT is not computed (NaN).",
                UserWarning,
            )
        if 0 < n_valid_treated < n_treated_obs:
            n_unsupported = n_finite_treated - n_valid_treated
            detail = (
                f" ({n_unsupported} with a finite outcome have no identified control "
                "support, e.g. a period with no observed control outcome, and get no "
                "effect)"
                if n_unsupported
                else ""
            )
            warnings.warn(
                f"Only {n_valid_treated} of {n_treated_obs} treated outcomes are finite "
                f"and estimable{detail}. df and n_treated_obs reflect estimable "
                "observations only.",
                UserWarning,
            )

        # Compute effective rank of L
        _, s, _ = np.linalg.svd(L, full_matrices=False)
        if s[0] > 0:
            effective_rank = np.sum(s) / s[0]
        else:
            effective_rank = 0.0

        # Bootstrap variance estimation
        effective_lambda = (lambda_time, lambda_unit, lambda_nn)

        if np.isfinite(att):
            se, bootstrap_dist = self._bootstrap_variance_global(
                data,
                outcome,
                treatment,
                unit,
                time,
                effective_lambda,
                treated_periods,
                survey_design=survey_design,
                unit_weight_arr=unit_weight_arr,
                resolved_survey=resolved_survey,
            )
        else:
            # No ATT (no estimable treated cell, or zero survey mass on them): a
            # bootstrap would only measure the spread of resampled estimates of a
            # quantity the full sample does not define. Withhold all inference.
            se, bootstrap_dist = np.nan, np.array([])

        # Compute test statistics
        df_trop = max(1, n_valid_treated - 1)
        t_stat, p_value, conf_int = safe_inference(att, se, alpha=self.alpha, df=df_trop)
        in_fit = _outcomes_in_fit(
            Y, D, treatment_effects, idx_to_unit, idx_to_period, unit_weight_arr
        )
        screen = RoundingScreen(outcome_scale([in_fit]))
        se, t_stat, p_value, conf_int = screen.scalar("overall", se, t_stat, p_value, conf_int)
        if screen.withheld:
            bootstrap_dist = np.array([])  # its spread is the withheld SE
        screen.warn("TROP", ("overall",))

        # Create results dictionaries
        unit_effects_dict = {idx_to_unit[i]: alpha[i] - alpha[0] for i in range(n_units)}
        time_effects_dict = {idx_to_period[t]: beta[t] for t in range(n_periods)}

        self.results_ = TROPResults(
            att=float(att),
            se=float(se),
            t_stat=float(t_stat) if np.isfinite(t_stat) else t_stat,
            p_value=float(p_value) if np.isfinite(p_value) else p_value,
            conf_int=conf_int,
            n_obs=len(data),
            n_treated=len(treated_unit_idx),
            n_control=len(control_unit_idx),
            n_treated_obs=int(n_valid_treated),
            unit_effects=unit_effects_dict,
            time_effects=time_effects_dict,
            treatment_effects=treatment_effects,
            lambda_time=lambda_time,
            lambda_unit=lambda_unit,
            lambda_nn=original_lambda_nn,
            factor_matrix=L,
            effective_rank=effective_rank,
            loocv_score=best_score,
            alpha=self.alpha,
            n_pre_periods=n_pre_periods,
            n_post_periods=n_post_periods,
            n_bootstrap=self.n_bootstrap,
            bootstrap_distribution=bootstrap_dist if len(bootstrap_dist) > 0 else None,
            survey_metadata=survey_metadata,
            # Global method requires block assignment (non_absorbing=True is
            # rejected at the top of _fit_global), so this is always absorbing.
            non_absorbing=False,
        )

        self.results_._headline_se_withheld = bool(screen.withheld)
        self.is_fitted_ = True
        return self.results_

    def _bootstrap_variance_global(
        self,
        data: pd.DataFrame,
        outcome: str,
        treatment: str,
        unit: str,
        time: str,
        optimal_lambda: Tuple[float, float, float],
        treated_periods: int,
        survey_design=None,
        unit_weight_arr: Optional[np.ndarray] = None,
        resolved_survey=None,
    ) -> Tuple[float, np.ndarray]:
        """
        Compute bootstrap standard error for global method.

        Uses Rust backend when available for parallel bootstrap (5-15x speedup).
        When a full survey design (strata/PSU/FPC) is present, uses Rao-Wu
        rescaled bootstrap instead, which skips the Rust path.

        Parameters
        ----------
        data : pd.DataFrame
            Original data.
        outcome : str
            Outcome column name.
        treatment : str
            Treatment column name.
        unit : str
            Unit column name.
        time : str
            Time column name.
        optimal_lambda : tuple
            Optimal tuning parameters.
        treated_periods : int
            Number of post-treatment periods.
        survey_design : SurveyDesign, optional
            Survey design specification.
        unit_weight_arr : np.ndarray, optional
            Unit-level survey weights.
        resolved_survey : ResolvedSurveyDesign, optional
            Resolved survey design (observation-level).

        Returns
        -------
        Tuple[float, np.ndarray]
            (se, bootstrap_estimates).
        """
        lambda_time, lambda_unit, lambda_nn = optimal_lambda

        # Check for full survey design (strata/PSU/FPC present)
        _has_full_design = resolved_survey is not None and (
            resolved_survey.strata is not None
            or resolved_survey.psu is not None
            or resolved_survey.fpc is not None
        )

        # Full survey design: use Python Rao-Wu rescaled bootstrap
        if _has_full_design:
            return self._bootstrap_rao_wu_global(
                data,
                outcome,
                treatment,
                unit,
                time,
                optimal_lambda,
                treated_periods,
                resolved_survey,
                survey_design,
            )

        # Stratified bootstrap pools (shared by Rust and Python paths)
        unit_ever_treated = data.groupby(unit)[treatment].max()
        # Keep the unit index's dtype: rebuilding each pool from a Python list infers
        # it per stratum (int64 vs uint64), and their concatenation in the Python
        # bootstrap would then cast to float64 and merge IDs above 2**53 (IC-07).
        treated_units = unit_ever_treated[unit_ever_treated == 1].index.to_numpy()
        control_units = unit_ever_treated[unit_ever_treated == 0].index.to_numpy()
        n_treated_units = len(treated_units)
        n_control_units = len(control_units)

        # Pre-generate stratified bootstrap indices via numpy (Python-canonical RNG).
        # Both backends consume these indices so SE is identical under the same seed
        # (silent-failures finding #23, bootstrap half).
        rng = np.random.default_rng(self.seed)
        control_idx, treated_idx = stratified_bootstrap_indices(
            rng, n_control_units, n_treated_units, self.n_bootstrap
        )

        draws: Optional[Tuple[np.ndarray, int]] = None  # (estimates, non-converged fits)
        context = "TROP global bootstrap"

        # Try Rust backend for parallel bootstrap (5-15x speedup)
        # Only used for pweight-only designs (no strata/PSU/FPC)
        if HAS_RUST_BACKEND and _rust_bootstrap_trop_variance_global is not None:
            try:
                # Create matrices for Rust function
                all_units = sorted(data[unit].unique())
                all_periods = sorted_periods(data[time])

                Y = (
                    data.pivot(index=time, columns=unit, values=outcome)
                    .reindex(index=all_periods, columns=all_units)
                    .values
                )
                D = (
                    data.pivot(index=time, columns=unit, values=treatment)
                    .reindex(index=all_periods, columns=all_units)
                    .fillna(0)
                    .astype(np.float64)
                    .values
                )

                draws = _rust_bootstrap_trop_variance_global(
                    Y,
                    D,
                    lambda_time,
                    lambda_unit,
                    lambda_nn,
                    self.n_bootstrap,
                    self.max_iter,
                    self.tol,
                    control_idx,
                    treated_idx,
                    unit_weight_arr,
                )
                context += " (Rust)"
            except Exception as e:
                logger.debug("Rust bootstrap (global) failed, falling back to Python: %s", e)
                warnings.warn(
                    f"Rust backend failed for bootstrap variance (global); "
                    f"falling back to Python. Performance may be reduced. "
                    f"Error: {e}",
                    UserWarning,
                    stacklevel=2,
                )

        if draws is None:
            # Python fallback: consume the same indices the Rust branch would have used.
            # Each draw keeps the full sample's calendar.
            full_periods = sorted_periods(data[time])
            bootstrap_estimates_list, nonconverg_tracker = _run_trop_bootstrap_loop(
                data,
                unit,
                control_units,
                treated_units,
                control_idx,
                treated_idx,
                n_control_units,
                n_treated_units,
                self.n_bootstrap,
                lambda boot_data, tracker: self._fit_global_with_fixed_lambda(
                    boot_data,
                    outcome,
                    treatment,
                    unit,
                    time,
                    optimal_lambda,
                    treated_periods,
                    survey_design=survey_design,
                    _nonconvergence_tracker=tracker,
                    all_periods=full_periods,
                ),
            )
            draws = np.array(bootstrap_estimates_list), len(nonconverg_tracker)
        bootstrap_estimates, n_nonconverged = draws

        if n_nonconverged:
            warn_if_not_converged(
                False,
                f"TROP global bootstrap: {n_nonconverged} of "
                f"{self.n_bootstrap} replicate fits did not converge",
                self.max_iter,
                self.tol,
            )

        warn_bootstrap_failure_rate(
            n_success=len(bootstrap_estimates),
            n_attempted=self.n_bootstrap,
            context=context,
        )
        if len(bootstrap_estimates) == 0:
            return np.nan, np.array([])

        return _bootstrap_se(bootstrap_estimates), bootstrap_estimates

    def _bootstrap_rao_wu_global(
        self,
        data: pd.DataFrame,
        outcome: str,
        treatment: str,
        unit: str,
        time: str,
        optimal_lambda: Tuple[float, float, float],
        treated_periods: int,
        resolved_survey,
        survey_design,
    ) -> Tuple[float, np.ndarray]:
        """
        Rao-Wu rescaled bootstrap for global method with full survey design.

        Instead of physically resampling units, each iteration generates
        rescaled observation weights (Rao, Wu & Yue 1992, Eq. 3.4; with an FPC
        also the factor of Rao & Wu 1984, Eq. 4.1).
        Cross-classifies survey strata with treatment group to preserve
        the stratified resampling structure.

        Parameters
        ----------
        data : pd.DataFrame
            Original data.
        outcome, treatment, unit, time : str
            Column names.
        optimal_lambda : tuple
            Optimal tuning parameters (lambda_time, lambda_unit, lambda_nn).
        treated_periods : int
            Number of post-treatment periods.
        resolved_survey : ResolvedSurveyDesign
            Resolved survey design (observation-level).
        survey_design : SurveyDesign
            Original survey design specification.

        Returns
        -------
        Tuple[float, np.ndarray]
            (se, bootstrap_estimates).
        """
        lambda_time, lambda_unit, lambda_nn = optimal_lambda
        rng = np.random.default_rng(self.seed)
        arm_draws = _rao_wu_arm_draws(data, unit, treatment, resolved_survey, survey_design)
        if arm_draws is None:
            return np.nan, np.array([])
        treatment_group, draw_weights = arm_draws

        # Bootstrap loop with Rao-Wu rescaled weights
        all_units = sorted(data[unit].unique())
        n_units = len(all_units)
        all_periods = sorted_periods(data[time])
        n_periods = len(all_periods)

        Y = (
            data.pivot(index=time, columns=unit, values=outcome)
            .reindex(index=all_periods, columns=all_units)
            .values
        )
        D = (
            data.pivot(index=time, columns=unit, values=treatment)
            .reindex(index=all_periods, columns=all_units)
            .fillna(0)
            .astype(int)
            .values
        )

        bootstrap_estimates_list: List[float] = []
        nonconverg_tracker: List[int] = []

        for _ in range(self.n_bootstrap):
            try:
                # Generate Rao-Wu rescaled weights (unit-level)
                boot_weights = draw_weights(rng)

                # No ATT without treated weight. The control weights do not enter
                # it, so a draw without any is kept.
                if boot_weights[treatment_group == 1].sum() == 0:
                    continue

                # Compute global weights and fit model
                delta = self._compute_global_weights(
                    Y, D, lambda_time, lambda_unit, treated_periods, n_units, n_periods
                )
                alpha, beta, L = self._solve_global_model(
                    Y,
                    delta,
                    lambda_nn,
                    _nonconvergence_tracker=nonconverg_tracker,
                )

                # Extract weighted ATT using Rao-Wu rescaled weights
                att, _, _ = self._extract_posthoc_tau(
                    Y, D, alpha, beta, L, unit_weights=boot_weights, delta=delta
                )

                if np.isfinite(att):
                    bootstrap_estimates_list.append(att)
            except (ValueError, np.linalg.LinAlgError, KeyError):
                continue

        bootstrap_estimates = np.array(bootstrap_estimates_list)

        if nonconverg_tracker:
            warn_if_not_converged(
                False,
                f"TROP global Rao-Wu bootstrap: {len(nonconverg_tracker)} of "
                f"{self.n_bootstrap} replicate fits did not converge",
                self.max_iter,
                self.tol,
            )

        warn_bootstrap_failure_rate(
            n_success=len(bootstrap_estimates),
            n_attempted=self.n_bootstrap,
            context="TROP global Rao-Wu bootstrap",
        )
        if len(bootstrap_estimates) == 0:
            return np.nan, np.array([])

        return _bootstrap_se(bootstrap_estimates), bootstrap_estimates

    def _fit_global_with_fixed_lambda(
        self,
        data: pd.DataFrame,
        outcome: str,
        treatment: str,
        unit: str,
        time: str,
        fixed_lambda: Tuple[float, float, float],
        treated_periods: int,
        survey_design=None,
        _nonconvergence_tracker: Optional[List[int]] = None,
        all_periods: Optional[List[Any]] = None,
    ) -> float:
        """
        Fit global model with fixed tuning parameters.

        Returns the ATT (mean of post-hoc per-observation treatment effects).
        ``all_periods`` is the full sample's period index: a bootstrap draw is
        reindexed on it, so a draw that happens to contain no row for some period
        keeps the original calendar (and the pre/post split ``treated_periods``
        refers to) instead of a shortened one.
        """
        lambda_time, lambda_unit, lambda_nn = fixed_lambda

        all_units = sorted(data[unit].unique())
        if all_periods is None:
            all_periods = sorted_periods(data[time])

        # Extract per-unit survey weights for weighted ATT in bootstrap
        if survey_design is not None and survey_design.weights is not None:
            from diff_diff.survey import _extract_unit_survey_weights

            local_weight_arr = _extract_unit_survey_weights(data, unit, survey_design, all_units)
        else:
            local_weight_arr = None

        n_units = len(all_units)
        n_periods = len(all_periods)

        Y = (
            data.pivot(index=time, columns=unit, values=outcome)
            .reindex(index=all_periods, columns=all_units)
            .values
        )
        D = (
            data.pivot(index=time, columns=unit, values=treatment)
            .reindex(index=all_periods, columns=all_units)
            .fillna(0)
            .astype(int)
            .values
        )

        # Compute weights (includes (1-W) masking)
        delta = self._compute_global_weights(
            Y, D, lambda_time, lambda_unit, treated_periods, n_units, n_periods
        )

        # Fit model on control data and extract post-hoc tau
        alpha, beta, L = self._solve_global_model(
            Y,
            delta,
            lambda_nn,
            _nonconvergence_tracker=_nonconvergence_tracker,
        )
        att, _, _ = self._extract_posthoc_tau(
            Y, D, alpha, beta, L, unit_weights=local_weight_arr, delta=delta
        )
        return att
