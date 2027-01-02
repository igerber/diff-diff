"""Aggregation + Theorem-3 variance engine for the BJS imputation estimator.

Shared by the estimator and the post-fit ``aggregate()`` path:
``diff_diff/imputation.py`` imports ``imputation_results.py`` (and
``imputation_bootstrap.py`` imports it too), so the results module can import
neither -- the shared machinery lives here, an import-leaf module both sides
can reach.

Contents:

- module helpers ``_compute_target_weights`` (``imputation_bootstrap.py``
  re-imports it; hosting it here keeps the module graph acyclic), ``_UntreatedProjection``,
  ``_LSMRUnconvergedError`` and ``_lsmr_minnorm_normal_solve``;
- :class:`_ImputationAggregationMixin` -- the event-study / group
  aggregators, the Theorem-3 conservative-variance stack they recompute
  through, the pretrends lead regression, the pre-trend test, and the
  replicate-weight inference override replay. Inherited by ``ImputationDiD`` and hosted
  post-fit by the throwaway ``_ImputationKitAggregator``
  (``imputation_results.py``).
"""

import warnings
from typing import Any, Callable, Dict, List, Mapping, NamedTuple, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd
from scipy import sparse, stats
from scipy.sparse.linalg import factorized as sparse_factorized

from diff_diff._covariate_support import (
    EffectCoverage,
    covered_rows,
    first_stage_coefficients,
    may_lack_directions,
    uncovered_after_effects,
)
from diff_diff._lone_clusters import ImputedSides, imputed_sides
from diff_diff._treated_support import EventSupport, support_from_rows, variance_use
from diff_diff._working_names import _unused_names
from diff_diff.linalg import _LSTSQ_CUTOFF, solve_ols
from diff_diff.utils import (
    ROUNDING_SE_RTOL,
    RoundingScreen,
    _covariates_net_of_effects,
    _FixedEffectSystem,
    _identified_fe_levels,
    _iterative_fe_solve,
    _linked_through_untreated,
    _warn_replicates_lost_cells,
    absorbed_fe_cr1_k_increment,
    absorbed_fe_rank,
    demean_by_groups,
    last_pre_event_time,
    outcome_scale,
    pre_demean_norms,
    resolve_tail_df,
    safe_inference,
    snap_absorbed_regressors,
    stacklevel_outside_package,
)


def _compute_target_weights(
    tau_hat: np.ndarray,
    target_mask: np.ndarray,
) -> "tuple[np.ndarray, int]":
    """
    Equal weights for finite tau_hat observations within target_mask.

    Used by both aggregation and bootstrap paths to avoid weight logic
    duplication.

    Parameters
    ----------
    tau_hat : np.ndarray
        Per-observation treatment effects (may contain NaN).
    target_mask : np.ndarray
        Boolean mask selecting the target subset within tau_hat.

    Returns
    -------
    weights : np.ndarray
        Weight array (same length as tau_hat). 1/n_valid for finite
        observations in target_mask, 0 elsewhere.
    n_valid : int
        Number of finite observations in the target subset.
    """
    finite_target = np.isfinite(tau_hat) & target_mask
    n_valid = int(finite_target.sum())
    weights = np.zeros(len(tau_hat))
    if n_valid > 0:
        weights[np.where(finite_target)[0]] = 1.0 / n_valid
    return weights, n_valid


class _UntreatedProjection(NamedTuple):
    """Cached, target-invariant pieces of the untreated imputation projection
    ``v_untreated = -A_0 (A_0' [W] A_0)^{-1} A_1' w`` (BJS 2024 Theorem 3).

    Within a single ``fit()`` the untreated design (``df_0``/``df_1``, covariates,
    survey weights) is identical across every estimand target (overall ATT, each
    event-study horizon, each group, and the bootstrap precompute) -- only the
    treated aggregation ``weights`` (the RHS ``A_1' w``) vary. So ``A_0``, ``A_1``
    and the factorization of ``A_0'[W]A_0`` are built once and reused across
    targets (factorize-once / solve-many), mirroring the TwoStageDiD GMM-sandwich
    ``sparse_factorized`` pattern.
    """

    A_0: sparse.csr_matrix
    A_1: sparse.csr_matrix
    # solver(rhs) -> z; None when the factorization was exactly singular (the
    # solve path then routes to the sparse LSMR least-squares fallback).
    solver: Optional[Callable[[np.ndarray], np.ndarray]]
    A0tA0_csc: sparse.csc_matrix  # retained for the LSMR fallback
    survey_weights_0: Optional[np.ndarray]
    singular: bool


class _LSMRUnconvergedError(RuntimeError):
    """LSMR failed to certify a solution on the singular-variance fallback.

    Raised (not returned as NaN) so the variance boundary can fail closed:
    a NaN vector would be laundered into zeros by the missing-FE
    ``nan_to_num`` in the psi product — producing a finite, WRONG variance —
    whereas this exception is caught in ``_compute_conservative_variance``
    and converted to a NaN SE (the all-or-nothing NaN inference convention).
    """


def _lsmr_minnorm_normal_solve(A0tA0_csc, rhs: np.ndarray) -> np.ndarray:
    """Least-squares solve of the (possibly singular) normal equations
    ``(A_0'[W]A_0) z = rhs`` WITHOUT densifying the sparse matrix.

    Replaces the previous ``np.linalg.lstsq(A0tA0.toarray(), ...)`` fallback,
    whose dense materialization scales ``O((U+T+K)^2)`` — an OOM risk on
    large panels (the TODO row this resolves). ``scipy.sparse.linalg.lsmr``
    handles singular symmetric systems, converging to the minimum-norm
    least-squares solution (the same solution family as ``lstsq``'s
    pseudo-inverse solution).

    Solver choice cannot change the estimator output: any two least-squares
    solutions differ by a ``null(A_0'[W]A_0) = null(sqrt(W) A_0)`` component,
    which the downstream projection ``v_untreated = -[W_0] A_0 z``
    annihilates (unweighted: ``null = null(A_0)`` so ``A_0 z`` is invariant;
    weighted: the weight multiplication zeroes exactly the rows where the
    null component can be nonzero). Locked by the singular-system parity
    test against a dense-lstsq oracle.

    CONVERGENCE IS VALIDATED (fail-closed): ``istop`` in ``{0, 1, 2, 4, 5}``
    means LSMR certified an (approximate) solution / least-squares solution
    within ``atol``/``btol`` (4 and 5 are the machine-precision analogues of
    1 and 2 per SciPy's documentation); anything else (condition-limit stop,
    max-iteration exhaustion) gets ONE retry with an uncapped condition
    limit and a generous iteration budget, and if still uncertified raises
    :class:`_LSMRUnconvergedError` — caught at the variance boundary and
    converted to a NaN SE — rather than feeding a finite-but-unverified
    solution into the Theorem 3 weights.
    """
    import scipy.sparse.linalg as spla

    _certified = (0, 1, 2, 4, 5)
    result = spla.lsmr(A0tA0_csc, rhs, atol=1e-14, btol=1e-14)
    z, istop = result[0], int(result[1])
    if istop not in _certified or not np.all(np.isfinite(z)):
        dim = A0tA0_csc.shape[0]
        result = spla.lsmr(
            A0tA0_csc, rhs, atol=1e-14, btol=1e-14, conlim=1e16, maxiter=max(50 * dim, 10_000)
        )
        z, istop = result[0], int(result[1])
        if istop not in _certified or not np.all(np.isfinite(z)):
            warnings.warn(
                "ImputationDiD variance: the LSMR fallback solve of "
                f"(A_0'[W]A_0) z = rhs did not converge (istop={istop}); "
                "the affected variance is reported as NaN rather than from "
                "an unverified solution.",
                UserWarning,
                stacklevel=3,
            )
            raise _LSMRUnconvergedError(f"LSMR uncertified (istop={istop})")
    return z


# Readable names of the working columns ImputationDiD.fit() adds to its copy of the
# data. fit() takes free names with ``_unused_names`` (a user column may already use
# one of these) and passes them to the methods below as ``working_cols``; the
# defaults serve direct callers and results pickled before the names were stored.
_IMP_WORKING_COLS: Dict[str, str] = {
    "never_treated": "_never_treated",
    "rel_time": "_rel_time",
    "tau_hat": "_tau_hat",
}


# A lead that adds no more than this share of its size to the other columns is tied to them:
# the demeaning stops at 1e-10, and exact ties were found to add up to 7e-10.
_TIED_LEAD = 1e-9


def lead_support(
    fit_data: Mapping[str, Any],
    effects: Mapping[Any, Mapping[str, Any]],
    anticipation: int,
    lone: Optional[ImputedSides],
) -> EventSupport:
    """Units behind each lead of ``effects`` (``balance_e=None``).

    The leads are fitted on the untreated rows, where the cohorts still untreated
    help to estimate the time effects, as in ``TwoStageDiD``.
    """
    df, untreated = fit_data["df"], fit_data["omega_0_mask"].to_numpy()
    event_time = (df[fit_data["time"]] - df[fit_data["first_treat"]]).to_numpy()
    leads = [h for h, row in effects.items() if h < -anticipation and not row.get("is_reference")]
    never = (fit_data.get("working_cols") or _IMP_WORKING_COLS)["never_treated"]
    weights = fit_data["survey_weights"]
    return support_from_rows(
        event_time,
        df[fit_data["time"]].to_numpy(),
        df[fit_data["first_treat"]].to_numpy(),
        np.ones(len(df), dtype=bool) if weights is None else np.asarray(weights) > 0,
        untreated & ~df[never].to_numpy(dtype=bool) & np.isin(event_time, leads),
        untreated,
        untreated,
        df[fit_data["cluster_var"]].to_numpy(),
        df[fit_data["unit"]].to_numpy(),
        variance_use(fit_data["resolved_survey"]),
    ).with_lone(() if lone is None else lone.withheld)


def _independent_leads(
    r: np.ndarray, basis: np.ndarray, order: Sequence[int]
) -> Tuple[List[int], np.ndarray]:
    """The columns of ``r`` (of length 1) that add a direction, and ``basis`` with these.

    The columns are taken in the given order; ``basis`` is orthonormal.
    """
    kept = []
    for j in order:
        rest = r[:, j]
        for _ in range(2):
            rest = rest - basis @ (basis.T @ rest)
        if np.linalg.norm(rest) > _TIED_LEAD:
            kept.append(j)
            basis = np.column_stack([basis, rest / np.linalg.norm(rest)])
    return kept, basis


class _ImputationAggregationMixin:
    """Shared aggregation/variance methods (moved verbatim from ``ImputationDiD``).

    HOST-ATTRIBUTE CONTRACT -- the complete ``self.`` surface the moved
    methods read (typed class-level declarations, not docstring prose:
    ``mypy diff_diff`` at zero errors needs the attributes declared on the
    mixin for both hosts). Zero methods WRITE to ``self`` -- the post-fit
    throwaway host exists for estimator-mutation isolation only.
    """

    alpha: float
    anticipation: int
    horizon_max: Optional[int]
    pretrends: bool
    aux_partition: str
    leave_one_out: bool
    rank_deficient_action: str
    df_convention: str

    def _iterative_fe(
        self,
        y: np.ndarray,
        unit_vals: np.ndarray,
        time_vals: np.ndarray,
        idx: pd.Index,
        max_iter: int = 10_000,
        tol: float = 1e-10,
        weights: Optional[np.ndarray] = None,
    ) -> Tuple[Dict[Any, float], Dict[Any, float]]:
        """
        Estimate unit and time FE via iterative alternating projection (Gauss-Seidel).

        Thin wrapper over the shared bincount solver
        (``diff_diff.utils._iterative_fe_solve``): factorize unit/time once,
        solve on integer codes, map the level arrays back to dicts.
        Converges to the exact (W)LS solution for balanced and unbalanced
        panels; balanced panels converge in 1-2 iterations.

        Parameters
        ----------
        idx : pd.Index
            Unused; retained for call-site stability.
        weights : np.ndarray, optional
            Survey weights (weighted group means ``sum(w*x)/sum(w)``). A
            unit/period whose observations ALL carry zero weight has no
            identifying contribution and gets ``NaN`` FE (its key is kept so
            the rank-condition membership check still sees the group).

        Returns
        -------
        unit_fe : dict
            Mapping from unit -> unit fixed effect.
        time_fe : dict
            Mapping from time -> time fixed effect.
        """
        unit_codes, unit_uniques = pd.factorize(unit_vals, sort=False)
        time_codes, time_uniques = pd.factorize(time_vals, sort=False)
        if (unit_codes < 0).any() or (time_codes < 0).any():
            raise ValueError(
                "ImputationDiD: unit or time column contains NaN. Drop or "
                "impute missing group keys before fitting."
            )
        unit_fe_arr, time_fe_arr = _iterative_fe_solve(
            np.asarray(y, dtype=np.float64),
            unit_codes.astype(np.intp, copy=False),
            time_codes.astype(np.intp, copy=False),
            len(unit_uniques),
            len(time_uniques),
            weights=weights,
            max_iter=max_iter,
            tol=tol,
            method_name="ImputationDiD iterative FE solver",
        )
        unit_fe = dict(zip(unit_uniques, unit_fe_arr))
        time_fe = dict(zip(time_uniques, time_fe_arr))
        return unit_fe, time_fe

    @staticmethod
    def _compute_balanced_cohort_mask(
        df_treated: pd.DataFrame,
        first_treat: str,
        all_horizons: List[int],
        balance_e: int,
        cohort_rel_times: Dict[Any, Set[int]],
    ) -> np.ndarray:
        """Compute boolean mask selecting treated obs from balanced cohorts.

        A cohort is 'balanced' if it has observations at every relative time
        in [-balance_e, max(all_horizons)].

        Parameters
        ----------
        df_treated : pd.DataFrame
            Post-treatment observations (Omega_1).
        first_treat : str
            Column name for cohort identifier.
        all_horizons : list of int
            Post-treatment horizons in the event study.
        balance_e : int
            Number of pre-treatment periods to require.
        cohort_rel_times : dict
            Maps each cohort value to the set of all observed relative times
            (including pre-treatment) from the full panel. Built by
            _build_cohort_rel_times().
        """
        if not all_horizons:
            return np.ones(len(df_treated), dtype=bool)

        balanced_cohorts = _ImputationAggregationMixin._balanced_cohorts(
            all_horizons, balance_e, cohort_rel_times
        )
        return df_treated[first_treat].isin(balanced_cohorts).values

    @staticmethod
    def _balanced_cohorts(
        all_horizons: List[int],
        balance_e: int,
        cohort_rel_times: Dict[Any, Set[int]],
    ) -> Set[Any]:
        """Cohorts observed at every occurring relative time in [-balance_e, last horizon].

        The last horizon is the largest of ``all_horizons`` that some cohort in
        ``cohort_rel_times`` has. When it is before ``-balance_e`` (a window of
        anticipation only), there is nothing to balance on and no cohort qualifies.
        Nor does one when no cohort is observed as far back as ``-balance_e``.
        """
        occurring = set().union(*cohort_rel_times.values())
        observed = occurring.intersection(all_horizons)
        if not observed or min(occurring) > -balance_e:
            return set()
        # Only event times that occur in the data: periods two apart have no odd ones.
        last = max(observed)
        required_range = {h for h in occurring if -balance_e <= h <= last}
        if not required_range:
            return set()
        return {g for g, times in cohort_rel_times.items() if required_range.issubset(times)}

    @staticmethod
    def _build_cohort_rel_times(
        df: pd.DataFrame,
        first_treat: str,
        working_cols: Optional[Mapping[str, str]] = None,
        survey_weights: Optional[np.ndarray] = None,
        anticipation: int = 0,
    ) -> Dict[Any, Set[int]]:
        """Build mapping of cohort -> set of observed relative times from full panel.

        Rows of survey weight zero are outside the estimation domain and do not count.
        A cohort with no untreated period (before ``-anticipation``) has no
        identified effect and is left out.

        Precondition: df must have the never-treated and relative-time working
        columns named in ``working_cols`` (set by fit() before any aggregation
        calls).
        """
        wc = working_cols or _IMP_WORKING_COLS
        treated_mask = ~df[wc["never_treated"]].values.astype(bool)
        if survey_weights is not None:
            treated_mask = treated_mask & (survey_weights > 0)
        treated_df = df.loc[treated_mask]
        result: Dict[Any, Set[int]] = {}
        ft_vals = treated_df[first_treat].values
        rt_vals = treated_df[wc["rel_time"]].values
        for i in range(len(treated_df)):
            h = rt_vals[i]
            if np.isfinite(h):
                result.setdefault(ft_vals[i], set()).add(int(h))
        return {g: times for g, times in result.items() if min(times) < -anticipation}

    def _fit_untreated_model(
        self,
        df: pd.DataFrame,
        outcome: str,
        unit: str,
        time: str,
        covariates: Optional[List[str]],
        omega_0_mask: pd.Series,
        weights: Optional[np.ndarray] = None,
        rank_deficient_action: Optional[str] = None,
    ) -> Tuple[
        Dict[Any, float],
        Dict[Any, float],
        float,
        Optional[np.ndarray],
        Optional[np.ndarray],
        Optional[EffectCoverage],
    ]:
        """
        Step 1: Estimate unit + time FE on untreated observations.

        Uses iterative alternating projection (Gauss-Seidel) to compute exact
        OLS fixed effects for both balanced and unbalanced panels. For balanced
        panels, converges in 1-2 iterations (identical to one-pass demeaning).

        Parameters
        ----------
        weights : np.ndarray, optional
            Full-panel survey weights (same length as df). The untreated subset
            is extracted internally via omega_0_mask. When None, unweighted.
        rank_deficient_action : str, optional
            Instead of the estimator's own.

        Returns
        -------
        unit_fe : dict
            Unit fixed effects {unit_id: alpha_i}.
        time_fe : dict
            Time fixed effects {time_period: beta_t}.
        grand_mean : float
            Grand mean (0.0 — absorbed into iterative FE).
        delta_hat : np.ndarray or None
            Covariate coefficients (if covariates provided).
        kept_cov_mask : np.ndarray or None
            Boolean mask of shape (n_covariates,) indicating which covariates
            have finite coefficients. None if no covariates.
        coverage : EffectCoverage or None
            Treated rows whose covariates the untreated rows do not cover. None if the
            solve used every covariate direction, so that nothing had to be checked.
        """
        df_0 = df.loc[omega_0_mask]
        w_0 = weights[omega_0_mask.values] if weights is not None else None
        # With no positive weight on Omega_0 there is no regression to run and no
        # effect to impute, so report it as without covariates (rank condition).
        no_support = w_0 is not None and not np.any(w_0 > 0)

        if covariates is None or len(covariates) == 0 or no_support:
            # No covariates: estimate FE via iterative alternating projection
            # (exact OLS for both balanced and unbalanced panels)
            y = df_0[outcome].values.copy()
            unit_fe, time_fe = self._iterative_fe(
                y, df_0[unit].values, df_0[time].values, df_0.index, weights=w_0
            )
            # grand_mean = 0: iterative FE absorb the intercept
            return unit_fe, time_fe, 0.0, None, None, None

        else:
            # With covariates: iteratively demean Y and X, OLS for delta,
            # then recover FE from covariate-adjusted outcome
            y = df_0[outcome].values.copy()
            X_raw = df_0[covariates].values.copy()
            units = df_0[unit].values
            times = df_0[time].values

            # Step A: within-transform Y and all X columns through the shared
            # MAP engine (factorize-once + bincount + optional Rust kernel),
            # one dispatch for every column. within_transform pins
            # [unit, time]; [time, unit] here preserves the historical
            # time-then-unit sweep order of the per-estimator loops.
            narrow = df_0[[outcome, *covariates, time, unit]].copy()
            pre_norms = pre_demean_norms(narrow, covariates, weights=w_0)
            demeaned, _ = demean_by_groups(
                narrow,
                [outcome, *covariates],
                [time, unit],
                inplace=True,
                weights=w_0,
                max_iter=10_000,
                tol=1e-10,
                # Precise to each column's size when there are covariates
                # (REGISTRY "Absorbed Fixed Effects with Survey Weights").
                rescaled_pass=bool(covariates),
            )
            # A covariate that unit and time effects fully explain on Omega_0
            # demeans to rounding noise, not exact zero. Unsnapped, the solver
            # fits a huge coefficient to that noise, which is then applied to
            # the treated rows, where the covariate can vary.
            snap_absorbed_regressors(
                demeaned,
                covariates,
                pre_norms,
                absorbed_desc="unit and time fixed effects among untreated observations",
                group_vars=[time, unit],
                rank_deficient_action=rank_deficient_action or self.rank_deficient_action,
                weights=w_0,
            )
            y_dm = demeaned[outcome].to_numpy(dtype=np.float64)
            X_dm = demeaned[covariates].to_numpy(dtype=np.float64)

            # Step B: OLS for covariate coefficients on demeaned data
            delta_hat = first_stage_coefficients(
                X_dm,
                y_dm,
                covariates,
                rank_deficient_action or self.rank_deficient_action,
                w_0,
            )

            # Mask of covariates with finite coefficients (before cleaning)
            # Used to exclude rank-deficient covariates from variance design matrices
            kept_cov_mask = np.isfinite(delta_hat)

            # Replace NaN coefficients with 0 for adjustment
            # (rank-deficient covariates are dropped)
            delta_hat_clean = np.where(np.isfinite(delta_hat), delta_hat, 0.0)

            # Step C: Recover FE from covariate-adjusted outcome using iterative FE
            y_adj = y - np.dot(X_raw, delta_hat_clean)
            unit_fe, time_fe = self._iterative_fe(y_adj, units, times, df_0.index, weights=w_0)

            # grand_mean = 0: iterative FE absorb the intercept
            coverage = None
            if may_lack_directions(X_dm, kept_cov_mask, w_0):
                coverage = uncovered_after_effects(
                    df[covariates].to_numpy(dtype=np.float64),
                    df[unit].values,
                    df[time].values,
                    omega_0_mask.values,
                    weights,
                    kept_cov_mask,
                )
            return unit_fe, time_fe, 0.0, delta_hat_clean, kept_cov_mask, coverage

    def _impute_treatment_effects(
        self,
        df: pd.DataFrame,
        outcome: str,
        unit: str,
        time: str,
        covariates: Optional[List[str]],
        omega_1_mask: pd.Series,
        unit_fe: Dict[Any, float],
        time_fe: Dict[Any, float],
        grand_mean: float,
        delta_hat: Optional[np.ndarray],
        *,
        linked: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Step 2: Impute Y(0) for treated observations and compute tau_hat.

        Parameters
        ----------
        linked : np.ndarray of bool, one entry per row of ``df``
            From ``_linked_through_untreated``. Where it is False, the
            untreated rows do not identify Y(0) and both outputs are NaN.

        Returns
        -------
        tau_hat : np.ndarray
            Imputed treatment effects for each treated observation.
        y_hat_0 : np.ndarray
            Imputed counterfactual Y(0).
        """
        df_1 = df.loc[omega_1_mask]

        # Look up unit and time FE
        alpha_i = df_1[unit].map(unit_fe).values
        beta_t = df_1[time].map(time_fe).values

        # Handle missing FE (set to NaN)
        alpha_i = np.where(pd.isna(alpha_i), np.nan, alpha_i).astype(float)
        beta_t = np.where(pd.isna(beta_t), np.nan, beta_t).astype(float)

        y_hat_0 = grand_mean + alpha_i + beta_t

        if delta_hat is not None and covariates:
            X_1 = df_1[covariates].values
            y_hat_0 = y_hat_0 + np.dot(X_1, delta_hat)

        y_hat_0 = np.where(linked[omega_1_mask.values], y_hat_0, np.nan)
        tau_hat = df_1[outcome].values - y_hat_0

        return tau_hat, y_hat_0

    def _compute_cluster_psi_sums(
        self,
        df: pd.DataFrame,
        outcome: str,
        unit: str,
        time: str,
        first_treat: str,
        covariates: Optional[List[str]],
        omega_0_mask: pd.Series,
        omega_1_mask: pd.Series,
        unit_fe: Dict[Any, float],
        time_fe: Dict[Any, float],
        grand_mean: float,
        delta_hat: Optional[np.ndarray],
        weights: np.ndarray,
        cluster_var: str,
        kept_cov_mask: Optional[np.ndarray] = None,
        survey_weights_0: Optional[np.ndarray] = None,
        proj_cache: Optional[Dict[Any, _UntreatedProjection]] = None,
        working_cols: Optional[Mapping[str, str]] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Compute cluster-level influence function sums (Theorem 3).

        psi_i = sum_t v_it * epsilon_tilde_it, summed within each cluster.

        Returns
        -------
        cluster_psi_sums : np.ndarray
            Array of cluster-level psi sums.
        cluster_ids_unique : np.ndarray
            Unique cluster identifiers (matching order of psi sums).
        """
        df_0 = df.loc[omega_0_mask]
        df_1 = df.loc[omega_1_mask]

        # ---- Compute v_it for treated observations ----
        v_treated = weights.copy()

        # ---- Compute v_it for untreated observations ----
        # Exact two-way-FE imputation projection
        # v_untreated = -A_0 (A_0' [W] A_0)^{-1} A_1' w_treated  (Theorem 3 / the
        # implied weights of Supplementary Proposition A3), used for BOTH the
        # FE-only and the covariate case. The earlier FE-only closed form
        # -(w_i/n0_i + w_t/n0_t - w/N_0) is exact only for a *balanced* untreated
        # panel; Omega_0 is generically unbalanced in staggered designs (treated
        # observations are removed), which biased the analytical SE downward
        # (~27% on the parity panel). The projection matches R `didimputation`
        # exactly -- see tests/test_methodology_imputation.py::TestImputationDiDParityR.
        # Build the target-invariant projection design + factorization once per
        # fit() (cached in proj_cache), then solve only the target-specific RHS.
        # survey_weights is DELIBERATELY excluded from the key: the cache is a
        # fit-LOCAL dict, and within one fit() survey_weights is a single fixed
        # object, so the masks deterministically map to one sw_0 =
        # survey_weights[omega_0_mask]. The masks + covariates + kept_cov_mask
        # therefore FULLY identify the design (sw_0 itself is a fresh-sliced array
        # per call -- keying on its id() would miss every time and balloon the
        # cache to 1+H+G full A_0/A_1/factorization entries). id()-keys are safe:
        # the masks are fit() locals alive for the whole fit and the cache is a
        # fit-local dict, so no cross-fit leak / id reuse.
        cov_list = covariates if covariates is not None else []
        ctx: Optional[_UntreatedProjection] = None
        if proj_cache is not None:
            key = (
                id(omega_0_mask),
                id(omega_1_mask),
                tuple(cov_list),
                kept_cov_mask.tobytes() if kept_cov_mask is not None else None,
            )
            ctx = proj_cache.get(key)
        if ctx is None:
            ctx = self._build_untreated_projection(
                df_0,
                df_1,
                unit,
                time,
                cov_list,
                kept_cov_mask=kept_cov_mask,
                survey_weights_0=survey_weights_0,
            )
            if proj_cache is not None:
                proj_cache[key] = ctx
        v_untreated = self._solve_untreated_v(ctx, weights)

        # ---- Compute auxiliary model residuals (Equation 8) ----
        epsilon_treated = self._compute_auxiliary_residuals_treated(
            df_1,
            outcome,
            unit,
            time,
            first_treat,
            covariates,
            unit_fe,
            time_fe,
            grand_mean,
            delta_hat,
            v_treated,
            working_cols=working_cols,
        )
        epsilon_untreated = self._compute_residuals_untreated(
            df_0, outcome, unit, time, covariates, unit_fe, time_fe, grand_mean, delta_hat
        )

        # ---- psi_it = v_it * epsilon_tilde_it ----
        v_all = np.empty(len(df))
        v_all[omega_1_mask.values] = v_treated
        v_all[omega_0_mask.values] = v_untreated

        eps_all = np.empty(len(df))
        eps_all[omega_1_mask.values] = epsilon_treated
        eps_all[omega_0_mask.values] = epsilon_untreated

        ve_product = v_all * eps_all
        # NaN eps from missing FE (rank condition violation). Zero their variance
        # contribution — matches R's did_imputation which drops unimputable obs.
        np.nan_to_num(ve_product, copy=False, nan=0.0)

        # Sum within clusters
        cluster_ids = df[cluster_var].values
        ve_series = pd.Series(ve_product, index=df.index)
        cluster_sums = ve_series.groupby(cluster_ids).sum()

        return cluster_sums.values, cluster_sums.index.values, ve_product

    def _compute_conservative_variance(
        self,
        df: pd.DataFrame,
        outcome: str,
        unit: str,
        time: str,
        first_treat: str,
        covariates: Optional[List[str]],
        omega_0_mask: pd.Series,
        omega_1_mask: pd.Series,
        unit_fe: Dict[Any, float],
        time_fe: Dict[Any, float],
        grand_mean: float,
        delta_hat: Optional[np.ndarray],
        weights: np.ndarray,
        cluster_var: str,
        kept_cov_mask: Optional[np.ndarray] = None,
        survey_weights: Optional[np.ndarray] = None,
        resolved_survey=None,
        proj_cache: Optional[Dict[Any, _UntreatedProjection]] = None,
        working_cols: Optional[Mapping[str, str]] = None,
    ) -> float:
        """
        Compute conservative clustered variance (Theorem 3, Equation 7).

        Parameters
        ----------
        weights : np.ndarray
            Aggregation weights w_it for treated observations.
            Shape: (n_treated,), must sum to 1.
        survey_weights : np.ndarray, optional
            Full-panel survey weights. When provided, they enter the untreated
            v_it WLS projection (weighted normal equations plus the left
            per-observation weight factor) and the design-based variance path.
        resolved_survey : ResolvedSurveyDesign, optional
            When provided, uses design-based variance via
            ``compute_survey_if_variance()`` (supports strata, PSU, FPC).

        Returns
        -------
        float
            Standard error.
        """
        sw_0 = survey_weights[omega_0_mask.values] if survey_weights is not None else None
        try:
            cluster_psi_sums, _, ve_product = self._compute_cluster_psi_sums(
                df=df,
                outcome=outcome,
                unit=unit,
                time=time,
                first_treat=first_treat,
                covariates=covariates,
                omega_0_mask=omega_0_mask,
                omega_1_mask=omega_1_mask,
                unit_fe=unit_fe,
                time_fe=time_fe,
                grand_mean=grand_mean,
                delta_hat=delta_hat,
                weights=weights,
                cluster_var=cluster_var,
                kept_cov_mask=kept_cov_mask,
                survey_weights_0=sw_0,
                proj_cache=proj_cache,
                working_cols=working_cols,
            )
        except _LSMRUnconvergedError:
            # Solver failure is GLOBAL (the untreated projection is invalid),
            # unlike per-observation missing-FE NaNs — fail the whole SE
            # closed instead of letting nan_to_num launder it to zeros.
            return np.nan

        if resolved_survey is not None:
            # Design-based variance with strata/PSU/FPC support
            from diff_diff.survey import compute_survey_if_variance

            variance = compute_survey_if_variance(ve_product, resolved_survey)
            if np.isnan(variance):
                return np.nan
            return np.sqrt(max(variance, 0.0))

        sigma_sq = float((cluster_psi_sums**2).sum())
        return np.sqrt(max(sigma_sq, 0.0))

    def _build_untreated_projection(
        self,
        df_0: pd.DataFrame,
        df_1: pd.DataFrame,
        unit: str,
        time: str,
        covariates: List[str],
        kept_cov_mask: Optional[np.ndarray] = None,
        survey_weights_0: Optional[np.ndarray] = None,
    ) -> _UntreatedProjection:
        """
        Build the target-INVARIANT pieces of the exact imputation projection
        ``v_untreated = -A_0 (A_0' [W] A_0)^{-1} A_1' w_treated`` and factorize the
        normal-equations matrix once. The result is cached per ``fit()`` (see
        ``_compute_cluster_psi_sums``) and reused across all estimand targets;
        only the target-specific RHS ``A_1' w`` is solved per target in
        ``_solve_untreated_v``.

        This is the GENERAL path -- used for both the FE-only and the covariate
        cases (an empty ``covariates`` list builds a pure two-way-FE design;
        ``n_cov == 0`` is the FE-only path). When survey_weights_0 is provided,
        uses the weighted normal equations ``A_0' W A_0`` (the per-observation
        survey weight is reapplied to the solved v in ``_solve_untreated_v``).

        Uses scipy.sparse for FE dummy columns to reduce memory from O(N*(U+T))
        to O(N) for the FE portion. An exactly singular ``A_0'[W]A_0`` makes
        ``sparse_factorized`` raise ``RuntimeError``; we emit a UserWarning (once
        per fit) and record ``singular=True`` so the solve routes to the sparse
        LSMR least-squares fallback (no dense materialization; see
        :func:`_lsmr_minnorm_normal_solve`).
        """
        # Exclude rank-deficient covariates from design matrices
        if kept_cov_mask is not None and not np.all(kept_cov_mask):
            covariates = [c for c, k in zip(covariates, kept_cov_mask) if k]

        units_0 = df_0[unit].values
        times_0 = df_0[time].values
        units_1 = df_1[unit].values
        times_1 = df_1[time].values

        all_units = np.unique(np.concatenate([units_0, units_1]))
        all_times = np.unique(np.concatenate([times_0, times_1]))
        unit_to_idx = {u: i for i, u in enumerate(all_units)}
        time_to_idx = {t: i for i, t in enumerate(all_times)}
        n_units = len(all_units)
        n_times = len(all_times)
        n_cov = len(covariates)
        # Two-way FE design = all unit dummies (their sum spans the intercept) +
        # time dummies dropping the first (identification). Dropping the first
        # unit dummy too -- with no intercept column -- would omit the baseline
        # level dimension and project onto a space one rank short of the true
        # two-way-FE span, biasing the imputation weights (and hence the SE).
        # Columns the untreated rows do not identify are removed below. The
        # covariates enter net of both effects, which changes no fitted value.
        n_fe_cols = n_units + (n_times - 1)

        # Keep the columns the positive-weight untreated rows identify, so the
        # fixed-effect part of A_0'[W]A_0 has full rank. This leaves the column
        # space of A_0 and the rows of linked treated cells unchanged; the other
        # treated cells have a NaN effect and zero weight.
        n_0 = len(df_0)
        edge = np.ones(n_0, dtype=bool) if survey_weights_0 is None else survey_weights_0 > 0
        unit_codes = pd.Index(all_units).get_indexer(np.concatenate([units_0, units_1]))
        time_codes = pd.Index(all_times).get_indexer(np.concatenate([times_0, times_1]))
        keep_units, keep_times = _identified_fe_levels(
            unit_codes[:n_0][edge], time_codes[:n_0][edge], n_units, n_times
        )

        if n_cov > 0:
            no_weight = np.zeros(len(df_1))
            X_cov = _covariates_net_of_effects(
                np.concatenate([df_0[covariates].to_numpy(), df_1[covariates].to_numpy()]),
                unit_codes,
                time_codes,
                n_units,
                n_times,
                np.concatenate([edge, no_weight > 0]),
                None if survey_weights_0 is None else np.concatenate([survey_weights_0, no_weight]),
                method_name="ImputationDiD variance: fixed effects of the covariates",
            )
            cov_0, cov_1 = X_cov[:n_0], X_cov[n_0:]
        else:
            cov_0 = cov_1 = None

        def _build_A_sparse(cov, unit_vals, time_vals):
            n = len(unit_vals)

            # Unit dummies, none dropped (together they span the intercept).
            u_indices = np.array([unit_to_idx[u] for u in unit_vals])
            u_rows = np.arange(n)
            u_cols = u_indices

            # Time dummies (drop first) — vectorized
            t_indices = np.array([time_to_idx[t] for t in time_vals])
            t_mask = t_indices > 0
            t_rows = np.arange(n)[t_mask]
            t_cols = n_units + (t_indices[t_mask] - 1)

            rows = np.concatenate([u_rows, t_rows])
            cols = np.concatenate([u_cols, t_cols])
            data = np.ones(len(rows))

            A_fe = sparse.csr_matrix((data, (rows, cols)), shape=(n, n_fe_cols))

            # Covariates (dense, typically few columns)
            if cov is not None:
                A_cov = sparse.csr_matrix(cov)
                A = sparse.hstack([A_fe, A_cov], format="csr")
            else:
                A = A_fe

            return A

        A_0 = _build_A_sparse(cov_0, units_0, times_0)
        A_1 = _build_A_sparse(cov_1, units_1, times_1)

        keep = np.concatenate([keep_units, keep_times[1:], np.ones(n_cov, dtype=bool)])
        if not keep.all():
            A_0 = A_0[:, np.flatnonzero(keep)]
            A_1 = A_1[:, np.flatnonzero(keep)]

        # Form (A_0' [W] A_0). When survey weights present, use the weighted
        # normal equations A_0' W A_0.
        if survey_weights_0 is not None:
            A0tA0_sparse = A_0.T @ A_0.multiply(survey_weights_0[:, None])
        else:
            A0tA0_sparse = A_0.T @ A_0  # stays sparse
        A0tA0_csc = A0tA0_sparse.tocsc()

        # Factorize once (factorize-once / solve-many). An exactly singular
        # matrix makes sparse_factorized raise RuntimeError -- the same condition
        # that previously surfaced as spsolve's MatrixRankWarning -> non-finite
        # solution. Warn once and fall back to the sparse LSMR least-squares
        # solve per target (no dense materialization). (The factorized path is
        # bit-identical to the prior per-target spsolve for a single dense
        # RHS -- both use the SuperLU simple driver with the same defaults.)
        try:
            solver: Optional[Callable[[np.ndarray], np.ndarray]] = sparse_factorized(A0tA0_csc)
            singular = False
        except RuntimeError as exc:
            # Silent-failure audit axis C: emit a UserWarning on fallback instead
            # of swallowing the error. Keep the "sparse LSMR" substring (asserted
            # by tests).
            warnings.warn(
                "ImputationDiD variance: sparse factorization of (A_0' [W] A_0) "
                f"failed ({type(exc).__name__}); falling back to a sparse LSMR "
                "least-squares solve (no dense materialization). This may "
                "indicate a rank-deficient or near-singular normal-equations "
                "matrix and variance estimates may be less reliable.",
                UserWarning,
                stacklevel=2,
            )
            solver = None
            singular = True

        return _UntreatedProjection(
            A_0=A_0,
            A_1=A_1,
            solver=solver,
            A0tA0_csc=A0tA0_csc,
            survey_weights_0=survey_weights_0,
            singular=singular,
        )

    def _solve_untreated_v(self, ctx: _UntreatedProjection, weights: np.ndarray) -> np.ndarray:
        """
        Solve the target-SPECIFIC RHS of the untreated imputation projection using
        the cached design + factorization in ``ctx``:
        ``v_untreated = -[W_0] A_0 (A_0'[W]A_0)^{-1} A_1' w_treated``.
        """
        A1_w = ctx.A_1.T @ weights  # (p,)

        if ctx.singular:
            # Factorization was singular at build time (warned once already).
            z = _lsmr_minnorm_normal_solve(ctx.A0tA0_csc, A1_w)
        else:
            assert ctx.solver is not None
            z = ctx.solver(A1_w)
            if not np.all(np.isfinite(z)):
                # Defensive, target-specific: a non-finite solve on an otherwise
                # factorizable matrix routes this RHS to the LSMR fallback. Warn per
                # target (silent-failure audit axis C) -- distinct from the
                # once-per-fit build-time singular warning.
                warnings.warn(
                    "ImputationDiD variance: sparse solve of (A_0' [W] A_0) z = "
                    "A_1' w returned a non-finite solution; falling back to a "
                    "sparse LSMR least-squares solve for this target. Variance "
                    "estimates may be less reliable.",
                    UserWarning,
                    stacklevel=2,
                )
                z = _lsmr_minnorm_normal_solve(ctx.A0tA0_csc, A1_w)

        # v_untreated = -[W_0] A_0 z (WLS projection requires per-obs weight)
        v_untreated = -(ctx.A_0 @ z)
        if ctx.survey_weights_0 is not None:
            v_untreated = v_untreated * ctx.survey_weights_0
        return v_untreated

    def _compute_auxiliary_residuals_treated(
        self,
        df_1: pd.DataFrame,
        outcome: str,
        unit: str,
        time: str,
        first_treat: str,
        covariates: Optional[List[str]],
        unit_fe: Dict[Any, float],
        time_fe: Dict[Any, float],
        grand_mean: float,
        delta_hat: Optional[np.ndarray],
        v_treated: np.ndarray,
        working_cols: Optional[Mapping[str, str]] = None,
    ) -> np.ndarray:
        """
        Compute auxiliary residuals for treated obs (Theorem 3, Equation 8).

        Implements the paper's *unit-clustered* group aggregator (Borusyak,
        Jaravel & Spiess 2024, eq. 8, p. 3272), which minimizes the excess
        variance of the conservative estimator under a within-group
        constant-effect auxiliary model (Supplementary Appendix A.8):

            tau_tilde_g = sum_i (sum_{t in G_g,i} v_it)(sum_{t in G_g,i} v_it * tau_hat_it)
                          ----------------------------------------------------------------
                                          sum_i (sum_{t in G_g,i} v_it)^2

        i.e. for each unit i form the within-unit weight sum a_{i,g} and the
        within-unit weighted-effect sum b_{i,g} over the unit's observations in
        group g, then combine across units. At the default cohort x event-time
        partition (<=1 obs/unit/group) this reduces to sum(v^2 * tau_hat) /
        sum(v^2) -- the form the R `didimputation` package implements -- and
        equals the naive observation-level mean sum(v * tau_hat) / sum(v) only
        when within-group weights are uniform. Under coarser `cohort` / `horizon`
        partitions (a unit contributes several observations to a group) or
        non-uniform v_it (e.g. survey weights) the two genuinely differ.

        epsilon_tilde_it = Y_it - alpha_i - beta_t [- X'delta] - tau_tilde_g
        """
        n_1 = len(df_1)

        # Compute base residuals (Y - Y_hat(0) = tau_hat)
        # NaN for missing FE (consistent with _impute_treatment_effects)
        alpha_i = df_1[unit].map(unit_fe).values.astype(float)  # NaN for missing
        beta_t = df_1[time].map(time_fe).values.astype(float)  # NaN for missing
        y_hat_0 = grand_mean + alpha_i + beta_t

        if delta_hat is not None and covariates:
            y_hat_0 = y_hat_0 + np.dot(df_1[covariates].values, delta_hat)

        tau_hat = df_1[outcome].values - y_hat_0

        # Partition Omega_1 into groups G_g
        rel_col = (working_cols or _IMP_WORKING_COLS)["rel_time"]
        if self.aux_partition == "cohort_horizon":
            group_keys = list(zip(df_1[first_treat].values, df_1[rel_col].values))
        elif self.aux_partition == "cohort":
            group_keys = list(df_1[first_treat].values)
        elif self.aux_partition == "horizon":
            group_keys = list(df_1[rel_col].values)
        else:
            group_keys = list(range(n_1))  # each obs is its own group

        # Factorize group keys to integer codes (robust to tuple-valued keys).
        group_codes = pd.factorize(pd.Series(group_keys), sort=False)[0]
        gc_series = pd.Series(group_codes, index=df_1.index)
        tau_series = pd.Series(tau_hat, index=df_1.index)

        # Unit-clustered Equation 8. Only v_it != 0 observations contribute: a
        # zero-weight row adds exactly 0 to both a_{i,g} and b_{i,g}, so dropping
        # it is exact for finite tau_hat AND avoids letting an unimputable row
        # (NaN tau_hat, which always carries v_it == 0 by construction in
        # _compute_target_weights) poison its whole group via 0 * NaN = NaN. The
        # previous observation-level pandas sum relied on skipna to drop them.
        contrib = (v_treated != 0.0) & np.isfinite(tau_hat)
        if contrib.any():
            g_c, v_c = group_codes[contrib], v_treated[contrib]
            # Equation 8 does not depend on the scale of a group's weights. Divide
            # them by a power of 2 near their maximum: no rounding, and a group with
            # a tiny share of the total weight keeps its squared weights.
            v_max = pd.Series(np.abs(v_c)).groupby(g_c).transform("max").to_numpy()
            v_c = np.ldexp(v_c, -np.frexp(v_max)[1])
            inner = pd.DataFrame(
                {
                    "g": g_c,
                    "u": df_1[unit].values[contrib],
                    "v": v_c,
                    "vt": v_c * tau_hat[contrib],
                }
            )
            # Per (group, unit): a_{i,g} = sum v_it, b_{i,g} = sum v_it * tau_hat
            per_unit = inner.groupby(["g", "u"], sort=False).agg(a=("v", "sum"), b=("vt", "sum"))
            # Per group: numerator sum_i a*b, denominator sum_i a^2
            per_group = (
                per_unit.assign(ab=per_unit["a"] * per_unit["b"], a2=per_unit["a"] ** 2)
                .groupby(level="g")
                .agg(num=("ab", "sum"), den=("a2", "sum"))
            )
            tau_tilde_map = per_group["num"] / per_group["den"]
        else:
            tau_tilde_map = pd.Series(dtype=float)

        tau_tilde_per_obs = gc_series.map(tau_tilde_map)

        # Groups with no contributing (v_it != 0, finite tau_hat) observations --
        # e.g. off-target horizons in an event-study SE -- are a variance no-op
        # (psi_g = sum_t v_it * eps_tilde_it = 0 there regardless of tau_tilde_g),
        # so fall back to the unweighted group mean of tau_hat for a finite value.
        if tau_tilde_per_obs.isna().any():
            simple_means = tau_series.groupby(gc_series).mean()
            tau_tilde_per_obs = tau_tilde_per_obs.fillna(gc_series.map(simple_means))

        tau_tilde = tau_tilde_per_obs.values

        # Auxiliary residuals
        epsilon_treated = tau_hat - tau_tilde

        # Leave-one-out refinement (BJS 2024 App. A.9): center each unit at the
        # aggregate of the other units of its group. Non-contributing rows
        # (v_it == 0, psi == 0 anyway) and groups with a single positive-weight
        # unit (LOO undefined, fn. 51) keep the full-group center. The aggregate is
        # taken over the residuals, not tau_hat, so that it is not rounded at the
        # level of tau_hat.
        if self.leave_one_out and contrib.any():
            inner["vt"] = v_c * epsilon_treated[contrib]
            per_unit = inner.groupby(["g", "u"], sort=False).agg(a=("v", "sum"), b=("vt", "sum"))
            centers, n_single_loo = self._leave_one_out_centers(per_unit)
            obs_index = pd.MultiIndex.from_arrays(
                [group_codes, df_1[unit].values], names=["g", "u"]
            )
            epsilon_treated = epsilon_treated - centers.reindex(obs_index).fillna(0.0).to_numpy()
            if n_single_loo > 0:
                warnings.warn(
                    f"leave_one_out=True: {n_single_loo} auxiliary group(s) have a single "
                    f"positive-weight unit, where the leave-one-out variance is undefined "
                    f"(Borusyak, Jaravel & Spiess 2024, Supp. App. A.9 fn. 51); those groups "
                    f"keep the non-leave-out residual. A coarser aux_partition reduces "
                    f"singleton groups.",
                    UserWarning,
                    stacklevel=2,
                )

        return epsilon_treated

    def _compute_residuals_untreated(
        self,
        df_0: pd.DataFrame,
        outcome: str,
        unit: str,
        time: str,
        covariates: Optional[List[str]],
        unit_fe: Dict[Any, float],
        time_fe: Dict[Any, float],
        grand_mean: float,
        delta_hat: Optional[np.ndarray],
    ) -> np.ndarray:
        """Compute Step 1 residuals for untreated observations."""
        # Preserve NaN for any missing FE, symmetric with the treated path in
        # _compute_auxiliary_residuals_treated. On valid data this is inert --
        # every untreated observation's unit and period appear in the Step 1 FE
        # dicts (the dicts are estimated FROM Omega_0) -- but it stops a missing
        # FE from silently becoming a 0 residual, which would mask a rank-
        # condition logic error. Any NaN is zeroed downstream in the variance
        # product (np.nan_to_num), exactly like the treated path.
        alpha_i = df_0[unit].map(unit_fe).values.astype(float)
        beta_t = df_0[time].map(time_fe).values.astype(float)
        y_hat = grand_mean + alpha_i + beta_t

        if delta_hat is not None and covariates:
            y_hat = y_hat + np.dot(df_0[covariates].values, delta_hat)

        return df_0[outcome].values - y_hat

    def _aggregate_event_study(
        self,
        df: pd.DataFrame,
        outcome: str,
        unit: str,
        time: str,
        first_treat: str,
        covariates: Optional[List[str]],
        omega_0_mask: pd.Series,
        omega_1_mask: pd.Series,
        unit_fe: Dict[Any, float],
        time_fe: Dict[Any, float],
        grand_mean: float,
        delta_hat: Optional[np.ndarray],
        cluster_var: str,
        treatment_groups: List[Any],
        balance_e: Optional[int] = None,
        kept_cov_mask: Optional[np.ndarray] = None,
        survey_weights: Optional[np.ndarray] = None,
        survey_df: Optional[int] = None,
        resolved_survey=None,
        proj_cache: Optional[Dict[Any, _UntreatedProjection]] = None,
        working_cols: Optional[Mapping[str, str]] = None,
        lone: Optional[ImputedSides] = None,
        screen: Optional[RoundingScreen] = None,
    ) -> Dict[int, Dict[str, Any]]:
        """Aggregate treatment effects by event-study horizon.

        ``lone`` records the horizons that rest on one cluster or unit; the caller
        withholds their inference (leads lose it here) and warns. ``screen`` records the
        leads withheld here because their standard error is at rounding level; the caller
        judges the other horizons with it and warns.
        """
        wc = working_cols or _IMP_WORKING_COLS
        df_1 = df.loc[omega_1_mask]
        tau_hat = df[wc["tau_hat"]].loc[omega_1_mask].values
        rel_times = df_1[wc["rel_time"]].values

        # Get all horizons
        all_horizons = sorted(set(int(h) for h in rel_times if np.isfinite(h)))

        # Apply horizon_max filter
        if self.horizon_max is not None:
            all_horizons = [h for h in all_horizons if abs(h) <= self.horizon_max]

        # Apply balance_e filter
        balanced_cohorts: Optional[Set[Any]] = None
        if balance_e is not None:
            cohort_rel_times = self._build_cohort_rel_times(
                df, first_treat, wc, survey_weights, self.anticipation
            )
            balanced_cohorts = self._balanced_cohorts(all_horizons, balance_e, cohort_rel_times)
            balanced_mask = pd.Series(
                self._compute_balanced_cohort_mask(
                    df_1, first_treat, all_horizons, balance_e, cohort_rel_times
                ),
                index=df_1.index,
            )
        else:
            balanced_mask = pd.Series(True, index=df_1.index)

        # Check Proposition 5: no never-treated units
        has_never_treated = df[wc["never_treated"]].any()
        h_bar = np.inf
        if not has_never_treated and len(treatment_groups) > 1:
            h_bar = max(treatment_groups) - min(treatment_groups)

        # Reference period of each group of cohorts, among the cohorts that get
        # leads (all cohorts when balance_e leaves none).
        references, pre_rel_times = self._reference_and_leads(
            df,
            time,
            first_treat,
            omega_0_mask,
            wc,
            cohorts=balanced_cohorts or None,
            survey_weights=survey_weights,
        )

        event_study_effects: Dict[int, Dict[str, Any]] = {}

        # Add the reference period rows: the normalization anchors, marked
        # EXPLICITLY (4.0, ledger row M-093 item 8a) - no count key; the 3.x
        # ``n_obs == 0`` sentinel is retired.
        for ref_period in references:
            event_study_effects[ref_period] = {
                "effect": 0.0,
                "se": 0.0,
                "t_stat": np.nan,
                "p_value": np.nan,
                "conf_int": (0.0, 0.0),
                "is_reference": True,
            }

        # Pre-period coefficients via BJS Test 1 lead regression
        if self.pretrends:
            df_0 = df.loc[omega_0_mask].copy()

            # Determine which cohorts' lead indicators to include.
            # balance_e restricts which cohorts contribute lead dummies,
            # but the full Omega_0 sample (including never-treated controls)
            # is kept for the within-transformed OLS (BJS Test 1, Equation 9).
            # No leads at all when no cohort qualifies.
            if balanced_cohorts is None or balanced_cohorts:
                if self.horizon_max is not None:
                    pre_rel_times = [h for h in pre_rel_times if abs(h) <= self.horizon_max]
                if pre_rel_times:
                    self._warn_several_references(references)
                    # Survey pretrends: pass full design (subpopulation approach)
                    _sw_0_pre = None
                    _rs_full_pre = None
                    _n_full_pre = None
                    _o0_idx_pre = None
                    if survey_weights is not None and resolved_survey is not None:
                        _sw_0_pre = survey_weights[omega_0_mask.values]
                        _rs_full_pre = resolved_survey
                        _n_full_pre = len(df)
                        _o0_idx_pre = np.where(omega_0_mask.values)[0]
                    _survey_df_pre = (
                        resolved_survey.df_survey if resolved_survey is not None else None
                    )
                    pre_effects, *_ = self._compute_lead_coefficients(
                        df_0,
                        outcome,
                        unit,
                        time,
                        first_treat,
                        covariates,
                        cluster_var,
                        pre_rel_times,
                        alpha=self.alpha,
                        balanced_cohorts=balanced_cohorts,
                        survey_weights_0=_sw_0_pre,
                        resolved_survey_full=_rs_full_pre,
                        n_obs_full=_n_full_pre,
                        omega_0_indices=_o0_idx_pre,
                        survey_df=_survey_df_pre,
                        working_cols=wc,
                        lone=lone,
                        screen=screen,
                    )
                    event_study_effects.update(pre_effects)

        # Collect horizons with Proposition 5 violations
        prop5_horizons = []

        for h in all_horizons:
            if h in references:
                continue

            # Select treated obs at this horizon from balanced cohorts
            h_mask = (rel_times == h) & balanced_mask.values
            n_h = int(h_mask.sum())

            if n_h == 0:
                continue

            # Proposition 5 check
            if not has_never_treated and h >= h_bar:
                prop5_horizons.append(h)
                event_study_effects[h] = {
                    "effect": np.nan,
                    "se": np.nan,
                    "t_stat": np.nan,
                    "p_value": np.nan,
                    "conf_int": (np.nan, np.nan),
                    "n_obs": n_h,
                }
                continue

            tau_h = tau_hat[h_mask]
            finite_h = np.isfinite(tau_h)
            valid_tau = tau_h[finite_h]

            if len(valid_tau) == 0:
                event_study_effects[h] = {
                    "effect": np.nan,
                    "se": np.nan,
                    "t_stat": np.nan,
                    "p_value": np.nan,
                    "conf_int": (np.nan, np.nan),
                    "n_obs": n_h,
                }
                continue

            if lone is not None:
                of_h = omega_1_mask.to_numpy(copy=True)
                of_h[of_h] = h_mask
                lone.check(("event", h), of_h)

            # Survey-weighted or simple mean for per-horizon effect
            if survey_weights is not None:
                treated_sw = survey_weights[omega_1_mask.values]
                sw_h = treated_sw[h_mask]
                sw_valid = sw_h[finite_h]
                effect = float(np.average(valid_tau, weights=sw_valid))
            else:
                effect = float(np.mean(valid_tau))

            # Compute SE via conservative variance with horizon-specific weights
            # When survey, aggregation weights are proportional to survey weights
            if survey_weights is not None:
                treated_sw = survey_weights[omega_1_mask.values]
                n_1 = len(tau_hat)
                weights_h = np.zeros(n_1)
                sw_h = treated_sw[h_mask]
                finite_in_h = np.isfinite(tau_h)
                sw_finite = sw_h[finite_in_h]
                # Set weights proportional to survey weights, summing to 1
                if sw_finite.sum() > 0:
                    h_indices = np.where(h_mask)[0]
                    finite_indices = h_indices[finite_in_h]
                    weights_h[finite_indices] = sw_finite / sw_finite.sum()
                n_valid = int(finite_in_h.sum())
            else:
                weights_h, n_valid = _compute_target_weights(tau_hat, h_mask)

            se = self._compute_conservative_variance(
                df=df,
                outcome=outcome,
                unit=unit,
                time=time,
                first_treat=first_treat,
                covariates=covariates,
                omega_0_mask=omega_0_mask,
                omega_1_mask=omega_1_mask,
                unit_fe=unit_fe,
                time_fe=time_fe,
                grand_mean=grand_mean,
                delta_hat=delta_hat,
                weights=weights_h,
                cluster_var=cluster_var,
                kept_cov_mask=kept_cov_mask,
                survey_weights=survey_weights,
                resolved_survey=resolved_survey,
                proj_cache=proj_cache,
                working_cols=wc,
            )

            t_stat, p_value, conf_int = safe_inference(effect, se, alpha=self.alpha, df=survey_df)

            event_study_effects[h] = {
                "effect": effect,
                "se": se,
                "t_stat": t_stat,
                "p_value": p_value,
                "conf_int": conf_int,
                "n_obs": n_h,
            }

        # Proposition 5 warning
        if prop5_horizons:
            warnings.warn(
                f"Horizons {prop5_horizons} are not identified without "
                f"never-treated units (Proposition 5). Set to NaN.",
                UserWarning,
                stacklevel=3,
            )

        # Check for empty result set after filtering
        real_effects = [
            h
            for h, v in event_study_effects.items()
            if h not in references and v.get("n_obs", 0) > 0
        ]
        if len(real_effects) == 0:
            filter_info = []
            if balance_e is not None:
                filter_info.append(f"balance_e={balance_e}")
            if self.horizon_max is not None:
                filter_info.append(f"horizon_max={self.horizon_max}")
            filter_str = " and ".join(filter_info) if filter_info else "filters"
            warnings.warn(
                f"Event study aggregation produced no horizons with observations "
                f"after applying {filter_str}. The result contains only the "
                f"reference period marker. Consider relaxing filter parameters.",
                UserWarning,
                stacklevel=3,
            )

        return event_study_effects

    def _aggregate_group(
        self,
        df: pd.DataFrame,
        outcome: str,
        unit: str,
        time: str,
        first_treat: str,
        covariates: Optional[List[str]],
        omega_0_mask: pd.Series,
        omega_1_mask: pd.Series,
        unit_fe: Dict[Any, float],
        time_fe: Dict[Any, float],
        grand_mean: float,
        delta_hat: Optional[np.ndarray],
        cluster_var: str,
        treatment_groups: List[Any],
        kept_cov_mask: Optional[np.ndarray] = None,
        survey_weights: Optional[np.ndarray] = None,
        survey_df: Optional[int] = None,
        resolved_survey=None,
        proj_cache: Optional[Dict[Any, _UntreatedProjection]] = None,
        working_cols: Optional[Mapping[str, str]] = None,
        lone: Optional[ImputedSides] = None,
    ) -> Dict[Any, Dict[str, Any]]:
        """Aggregate treatment effects by cohort (``lone`` as in the event study)."""
        wc = working_cols or _IMP_WORKING_COLS
        df_1 = df.loc[omega_1_mask]
        tau_hat = df[wc["tau_hat"]].loc[omega_1_mask].values
        cohorts = df_1[first_treat].values

        group_effects: Dict[Any, Dict[str, Any]] = {}

        for g in treatment_groups:
            g_mask = cohorts == g
            n_g = int(g_mask.sum())

            if n_g == 0:
                continue

            tau_g = tau_hat[g_mask]
            finite_g = np.isfinite(tau_g)
            valid_tau = tau_g[finite_g]

            if len(valid_tau) == 0:
                group_effects[g] = {
                    "effect": np.nan,
                    "se": np.nan,
                    "t_stat": np.nan,
                    "p_value": np.nan,
                    "conf_int": (np.nan, np.nan),
                    "n_obs": n_g,
                }
                continue

            if lone is not None:
                of_g = omega_1_mask.to_numpy(copy=True)
                of_g[of_g] = g_mask
                lone.check(("group", g), of_g)

            # Survey-weighted or simple mean for per-group effect
            if survey_weights is not None:
                treated_sw = survey_weights[omega_1_mask.values]
                sw_g = treated_sw[g_mask]
                sw_valid = sw_g[finite_g]
                effect = float(np.average(valid_tau, weights=sw_valid))
            else:
                effect = float(np.mean(valid_tau))

            # Compute SE with group-specific weights
            # When survey, aggregation weights proportional to survey weights
            if survey_weights is not None:
                treated_sw = survey_weights[omega_1_mask.values]
                n_1 = len(tau_hat)
                weights_g = np.zeros(n_1)
                sw_g = treated_sw[g_mask]
                sw_finite = sw_g[finite_g]
                if sw_finite.sum() > 0:
                    g_indices = np.where(g_mask)[0]
                    finite_indices = g_indices[finite_g]
                    weights_g[finite_indices] = sw_finite / sw_finite.sum()
            else:
                weights_g, _ = _compute_target_weights(tau_hat, g_mask)

            se = self._compute_conservative_variance(
                df=df,
                outcome=outcome,
                unit=unit,
                time=time,
                first_treat=first_treat,
                covariates=covariates,
                omega_0_mask=omega_0_mask,
                omega_1_mask=omega_1_mask,
                unit_fe=unit_fe,
                time_fe=time_fe,
                grand_mean=grand_mean,
                delta_hat=delta_hat,
                weights=weights_g,
                cluster_var=cluster_var,
                kept_cov_mask=kept_cov_mask,
                survey_weights=survey_weights,
                resolved_survey=resolved_survey,
                proj_cache=proj_cache,
                working_cols=wc,
            )

            t_stat, p_value, conf_int = safe_inference(effect, se, alpha=self.alpha, df=survey_df)

            group_effects[g] = {
                "effect": effect,
                "se": se,
                "t_stat": t_stat,
                "p_value": p_value,
                "conf_int": conf_int,
                "n_obs": n_g,
                # Per-row df provenance (M-021): the exact df THIS row's
                # safe_inference received. Capture-at-use — the replicate
                # override rewrites it (with the row's se/t/p/CI) and the
                # bootstrap override clears it; the all-NaN cohort branch
                # above writes no key (consumers read via .get).
                "df_used": survey_df,
            }

        return group_effects

    def _reference_and_leads(
        self,
        df: pd.DataFrame,
        time: str,
        first_treat: str,
        omega_0_mask: pd.Series,
        working_cols: Mapping[str, str],
        *,
        cohorts: Optional[Set[Any]] = None,
        survey_weights: Optional[np.ndarray] = None,
    ) -> Tuple[Dict[int, List[Any]], List[int]]:
        """Reference event times and the other pre-treatment event times (Equation 9).

        Cohorts linked through common pre-treatment event times form a group. The
        leads of a group sum to unit effects, so each group needs one omitted
        event time: its last one before the treatment and the anticipation window
        that occurs in the data (``utils.last_pre_event_time``). ``cohorts``
        restricts the rows to the cohorts that get lead indicators
        (``balance_e``).

        Returns
        -------
        references : dict
            Reference event time -> cohorts of the group, latest reference first.
            One entry unless some cohorts share no event time with the others.
        leads : list of int
            The other pre-treatment event times, ascending.
        """
        rows = omega_0_mask.values & ~df[working_cols["never_treated"]].values.astype(bool)
        if cohorts is not None:
            rows = rows & df[first_treat].isin(cohorts).values
        if survey_weights is not None:
            # Rows of weight zero are outside the estimation domain.
            rows = rows & (survey_weights > 0)
        cells = pd.DataFrame(
            {
                "cohort": df[first_treat].values[rows],
                "event_time": (df[time] - df[first_treat]).values[rows],
            }
        ).drop_duplicates()
        times_by_cohort = {
            g: {int(h) for h in times} for g, times in cells.groupby("cohort")["event_time"]
        }
        groups: List[Tuple[List[Any], Set[int]]] = []
        for g, times in times_by_cohort.items():
            linked = [group for group in groups if group[1] & times]
            groups = [group for group in groups if not group[1] & times]
            groups.append(
                (
                    sorted([g, *(c for members, _ in linked for c in members)]),
                    times.union(*(t for _, t in linked)),
                )
            )
        if not groups:
            return {last_pre_event_time([], self.anticipation): []}, []
        by_reference = {last_pre_event_time(list(t), self.anticipation): c for c, t in groups}
        references = {ref: by_reference[ref] for ref in sorted(by_reference, reverse=True)}
        all_times = set().union(*times_by_cohort.values())
        return references, sorted(all_times - set(references))

    @staticmethod
    def _warn_several_references(references: Dict[int, List[Any]]) -> None:
        """Name the groups of cohorts whose leads have different references."""
        if len(references) < 2:
            return
        described = "; ".join(
            f"cohort{'s' if len(cohorts) > 1 else ''} "
            f"{', '.join(f'{g:g}' for g in cohorts[:5])}{', ...' if len(cohorts) > 5 else ''}: "
            f"event time {ref}"
            for ref, cohorts in references.items()
        )
        warnings.warn(
            f"ImputationDiD: the treated cohorts form {len(references)} groups that have no "
            "pre-treatment event time in common, so each group has its own reference period "
            f"({described}). Leads of different groups are measured from different periods: "
            "compare leads within a group only. The joint pre-trend test covers the "
            "leads of all groups.",
            UserWarning,
            stacklevel=4,
        )

    # =========================================================================
    # Pre-trend test (Equation 9) & pre-period lead coefficients
    # =========================================================================

    def _pretrend_test(
        self, fit_data: Mapping[str, Any], n_leads: Optional[int] = None
    ) -> Dict[str, Any]:
        """
        Run pre-trend test (Equation 9).

        Adds pre-treatment lead indicators to the Step 1 OLS on Omega_0
        and tests their joint significance via Wald F-test (cluster-robust
        or design-based survey VCV when survey_design is present).
        ``fit_data`` is the bookkeeping of the result's own aggregation kit.
        """
        fd = fit_data
        resolved_survey = fd.get("resolved_survey")
        if resolved_survey is not None and resolved_survey.uses_replicate_variance:
            raise NotImplementedError(
                "pretrend_test() is not yet supported for replicate-weight "
                "survey designs. Per-replicate Equation 9 lead regression "
                "refits are not implemented. Use analytical survey designs "
                "(strata/PSU/FPC) or call pretrend_test() without survey."
            )

        df = fd["df"]
        outcome = fd["outcome"]
        unit = fd["unit"]
        time = fd["time"]
        first_treat = fd["first_treat"]
        covariates = fd["covariates"]
        omega_0_mask = fd["omega_0_mask"]
        cluster_var = fd["cluster_var"]
        resolved_survey = fd.get("resolved_survey")
        survey_weights = fd.get("survey_weights")

        df_0 = df.loc[omega_0_mask].copy()

        # Older pickled fits predate stored names: they used the defaults.
        working_cols = fd.get("working_cols")
        references, pre_rel_times = self._reference_and_leads(
            df,
            time,
            first_treat,
            omega_0_mask,
            working_cols or _IMP_WORKING_COLS,
            survey_weights=survey_weights,
        )

        if n_leads is not None:
            pre_rel_times = sorted(pre_rel_times, reverse=True)[:n_leads]
            pre_rel_times = sorted(pre_rel_times)

        if len(pre_rel_times) == 0:
            return {
                "f_stat": np.nan,
                "p_value": np.nan,
                "df": 0,
                "n_leads": 0,
                "lead_coefficients": {},
            }
        self._warn_several_references(references)

        # Survey pretrends: pass full design (subpopulation approach)
        _sw_0_pt = None
        _rs_full_pt = None
        _n_full_pt = None
        _o0_idx_pt = None
        if survey_weights is not None and resolved_survey is not None:
            _sw_0_pt = survey_weights[omega_0_mask.values]
            _rs_full_pt = resolved_survey
            _n_full_pt = len(fd["df"])
            _o0_idx_pt = np.where(omega_0_mask.values)[0]

        lone = imputed_sides(fd, "tau_hat", _IMP_WORKING_COLS)

        # Use shared lead coefficient computation
        effects, gamma, V_gamma, joint = self._compute_lead_coefficients(
            df_0,
            outcome,
            unit,
            time,
            first_treat,
            covariates,
            cluster_var,
            pre_rel_times,
            alpha=self.alpha,
            survey_weights_0=_sw_0_pt,
            resolved_survey_full=_rs_full_pt,
            n_obs_full=_n_full_pt,
            omega_0_indices=_o0_idx_pt,
            survey_df=(resolved_survey.df_survey if resolved_survey is not None else None),
            working_cols=working_cols,
            lone=lone,
            joint_test=True,
        )

        # Test the leads that the regression identifies. They span the same space
        # whichever of the tied leads it leaves out, so the test does not depend on that.
        requested = pre_rel_times
        identified = np.isfinite(gamma)
        if not identified.all():
            pre_rel_times = [h for h, kept in zip(requested, identified) if kept]
            V_gamma = V_gamma[np.ix_(identified, identified)]
        n_leads_actual = len(pre_rel_times)

        # Wald F-test: F = (gamma' V^{-1} gamma) / n_leads
        cluster_ids = df_0[cluster_var].values
        if resolved_survey is not None and resolved_survey.df_survey is not None:
            df_denom = resolved_survey.df_survey
        else:
            df_denom = max(len(np.unique(cluster_ids)) - 1, 1)
        try:
            no_variance = ~np.isfinite(np.diag(V_gamma))
            missing = [h for h, m in zip(pre_rel_times, no_variance) if m]
            rests = [] if lone is None else [h for h in missing if ("event", h) in lone]
            missing = [h for h in missing if h not in rests]
            if df_denom <= 0 and not missing:
                warnings.warn(
                    "pretrend_test: the survey design has no degrees of freedom (as many "
                    "strata as PSUs), so the joint test is undefined and f_stat and p_value "
                    "are NaN.",
                    UserWarning,
                    stacklevel=3,
                )
                raise np.linalg.LinAlgError("no degrees of freedom")
            if n_leads_actual == 0:
                raise np.linalg.LinAlgError("no lead is identified")  # with a warning above
            if not np.isfinite(V_gamma).all():
                if lone is not None and rests:
                    advice = " The joint test is undefined: f_stat and p_value are NaN."
                    if pre_rel_times[-1] not in rests:
                        advice += " Test only the latest leads, without these (n_leads=)."
                    elif n_leads_actual < len(requested):
                        advice += " Testing fewer leads (n_leads=) can avoid this."
                    lone.warn("ImputationDiD.pretrend_test", ["event"], advice)
                if missing:
                    warnings.warn(
                        f"pretrend_test: no variance is available for the lead(s) {missing}, "
                        "so the joint test is undefined and f_stat and p_value are NaN.",
                        UserWarning,
                        stacklevel=3,
                    )
                raise np.linalg.LinAlgError("the covariance of the leads is not finite")
            self._require_full_rank_leads(
                *joint[1:], cluster_var, cluster_ids, _sw_0_pt, _rs_full_pt, _o0_idx_pt
            )
            wald_stat = float(joint[0] @ np.linalg.solve(joint[1], joint[0]))
            f_stat = wald_stat / n_leads_actual
        except np.linalg.LinAlgError:
            f_stat = np.nan

        # P-value from F distribution (survey df when available)
        if np.isfinite(f_stat) and f_stat >= 0:
            p_value = float(stats.f.sf(f_stat, n_leads_actual, df_denom))
        else:
            p_value = np.nan

        lead_coefficients = {h: effects[h]["effect"] for h in requested}

        return {
            "f_stat": f_stat,
            "p_value": p_value,
            "df": n_leads_actual,
            "n_leads": n_leads_actual,
            "lead_coefficients": lead_coefficients,
        }

    @staticmethod
    def _require_full_rank_leads(
        V: np.ndarray,
        noise: np.ndarray,
        cluster_var: str,
        cluster_ids: np.ndarray,
        survey_weights_0: Optional[np.ndarray],
        resolved_survey: Any,
        omega_0_indices: Optional[np.ndarray],
    ) -> None:
        """Warn and raise LinAlgError when the joint test of the leads is undefined.

        ``V`` is their covariance in an orthonormal basis, so its eigenvalues do not depend on
        which of the tied leads are left out. ``noise`` is the covariance that rounding error of the
        outcome can give; a variance up to that in any direction is rounding error.
        """
        from diff_diff.linalg import effective_cluster_count
        from diff_diff.survey import _design_variance_rank

        k = len(V)
        if resolved_survey is None:
            n_groups = effective_cluster_count(cluster_ids, survey_weights_0)
            max_rank = n_groups - 1  # the scores sum to zero over the clusters
            level = f"{n_groups} clusters in '{cluster_var}'"
        else:
            rows = np.asarray(omega_0_indices)[np.asarray(survey_weights_0) > 0]
            max_rank = _design_variance_rank(resolved_survey, rows)
            level = "a survey design without PSUs"
            if resolved_survey.psu is not None:
                level = f"{resolved_survey.n_psu} PSUs"
                if resolved_survey.strata is not None:
                    level += f" in {resolved_survey.n_strata} strata"

        # Singular ones reach 2e-16 of the largest; at 1e-14 F still has two correct digits.
        spread, directions = np.linalg.eigh(V)
        limit = np.maximum(
            max(1e-14, k * np.finfo(float).eps) * spread[-1],
            np.einsum("ji,jk,ki->i", directions, noise, directions),
        )
        max_rank = min(max_rank, int((spread > limit).sum()))
        if k <= max_rank:
            return
        reason = (
            f"the covariance of the {k} tested pre-period coefficients is singular "
            f"(rank {max_rank} of {k} at most)"
        )
        warnings.warn(
            f"ImputationDiD: the joint pre-trend test is undefined: {reason}. The variance "
            f"is based on {level}. f_stat and p_value are NaN; the coefficients of the "
            "single leads are still reported. Test fewer leads (n_leads=) or use more "
            "clusters or PSUs.",
            UserWarning,
            stacklevel=4,
        )
        raise np.linalg.LinAlgError(reason)

    def _compute_lead_coefficients(
        self,
        df_0: pd.DataFrame,
        outcome: str,
        unit: str,
        time: str,
        first_treat: str,
        covariates: Optional[List[str]],
        cluster_var: str,
        pre_rel_times: List[int],
        alpha: float = 0.05,
        balanced_cohorts: Optional[set] = None,
        survey_weights_0: Optional[np.ndarray] = None,
        resolved_survey_full=None,
        n_obs_full: Optional[int] = None,
        omega_0_indices: Optional[np.ndarray] = None,
        survey_df: Optional[int] = None,
        working_cols: Optional[Mapping[str, str]] = None,
        lone: Optional[ImputedSides] = None,
        screen: Optional[RoundingScreen] = None,
        joint_test: bool = False,
    ) -> Tuple[
        Dict[int, Dict[str, Any]], np.ndarray, np.ndarray, Tuple[np.ndarray, np.ndarray, float]
    ]:
        """
        Compute pre-period lead coefficients via within-transformed OLS (Test 1).

        Adds lead indicator dummies W_it(h) = 1[K_it = h] to the untreated
        model and estimates their coefficients. Uses cluster-robust SEs by
        default, or design-based survey VCV when ``resolved_survey_full``
        is provided (subpopulation approach: scores zero-padded to full
        panel length to preserve PSU/strata structure).

        The full Omega_0 sample (including never-treated controls) is always
        used for within-transformation. When balanced_cohorts is provided,
        lead indicators are restricted to observations from those cohorts only.

        A lead that the regression cannot identify has a NaN coefficient, with one
        warning that names it (``joint_test`` words it for ``pretrend_test()``). Where
        leads and covariates are collinear, leads are left out, not covariates.

        Returns
        -------
        effects : dict
            Per-horizon event_study_effects entries.
        gamma : ndarray
            Lead coefficient vector.
        V_gamma : ndarray
            Sub-VCV matrix for lead coefficients.
        joint : tuple of ndarray
            Coefficients and VCV of the same leads in an orthonormal basis, for the joint test,
            and the size up to which a SE there is rounding error.
        """
        rel_time_0 = np.where(
            ~df_0[(working_cols or _IMP_WORKING_COLS)["never_treated"]],
            df_0[time] - df_0[first_treat],
            np.nan,
        )

        # Build lead indicators — restrict to balanced cohorts if specified
        if balanced_cohorts is not None:
            is_balanced = df_0[first_treat].isin(balanced_cohorts).values
        else:
            is_balanced = None

        # Lead columns take names df_0 does not use (a user column may be "_lead_-2").
        lead_cols = _unused_names([f"_lead_{h}" for h in pre_rel_times], df_0)
        for h, col_name in zip(pre_rel_times, lead_cols):
            indicator = (rel_time_0 == h).astype(float)
            if is_balanced is not None:
                indicator = indicator * is_balanced  # zero out non-balanced cohorts
            df_0[col_name] = indicator

        all_x_cols = lead_cols[:]
        if covariates:
            all_x_cols.extend(covariates)

        # Within-transform through the shared MAP engine (survey-weighted when
        # present), one dispatch for outcome + leads + covariates. Demean into
        # a narrow copy: df_0's raw lead indicators must survive for the
        # per-horizon n_obs counts below. within_transform pins [unit, time];
        # [time, unit] here preserves the historical time-then-unit sweep order.
        narrow = df_0[[outcome, *all_x_cols, time, unit]].copy()
        _pre_norms = pre_demean_norms(narrow, all_x_cols, weights=survey_weights_0)
        # The unit effects absorb one value per unit. Without this, demeaning rounds a
        # covariate at the size of its unit levels, which can hide an exact fit. The value
        # closest to zero (of -v and v the first) does not depend on the row order. Units
        # where the subtraction itself would round (one huge value among small ones) stay
        # as they are. The norms are those of the column as given: what counts as absorbed
        # is the same as in Step 1.
        codes = pd.factorize(narrow[unit])[0]
        for col in covariates or []:
            x = narrow[col].to_numpy(dtype=np.float64)
            order = np.lexsort((x, np.abs(x), codes))
            first = order[np.diff(codes[order], prepend=-1) > 0]
            level = x[first][codes]
            shifted = x - level
            rounded = np.bincount(codes, weights=x - shifted != level) > 0
            narrow[col] = np.where(rounded[codes], x, shifted)
        # The size at which the first sweep rounds each covariate: net of the period means
        if covariates:
            w = np.ones(len(narrow)) if survey_weights_0 is None else survey_weights_0
            used = w > 0
            x, w = narrow[covariates].to_numpy(dtype=np.float64)[used], w[used]
            period = pd.factorize(narrow[time].to_numpy()[used])[0]
            swing = np.array(
                [
                    np.abs(v - (np.bincount(period, w * v) / np.bincount(period, w))[period]).max()
                    for v in x.T
                ]
            )
        demeaned, _ = demean_by_groups(
            narrow,
            [outcome, *all_x_cols],
            [time, unit],
            inplace=True,
            weights=survey_weights_0,
            max_iter=10_000,
            tol=1e-10,
            # Precise to each column's size: a variance that is zero by construction
            # then comes out at the rounding level and is screened below
            # (REGISTRY "Absorbed Fixed Effects with Survey Weights").
            rescaled_pass=True,
        )
        # The iterations stop with a residue that grows as units and periods are linked more
        # weakly. A lead that others explain must not look identified because of it.
        codes, levels = zip(*(pd.factorize(df_0[g]) for g in (time, unit)))
        system = _FixedEffectSystem(
            list(codes), [len(found) for found in levels], survey_weights_0, 10_000
        )
        for col in [outcome, *all_x_cols]:
            exact = system.remove(demeaned[col].to_numpy(dtype=np.float64))
            if exact is not None:
                demeaned[col] = exact
        # FE-spanned regressors demean to numerical junk, not exact zero;
        # snap them so rank handling drops them deterministically (NaN
        # coefficient for that horizon) instead of the junk direction
        # perturbing the identified lead coefficients. Lead indicators are
        # the most plausible FE-spanned regressors here: with a single
        # (balanced-restricted) cohort a lead h collapses to a calendar-time
        # dummy on Omega_0, which lies exactly in the span of the absorbed
        # time FE.
        # Leads left out are named in one warning below.
        for columns, action in (
            (lead_cols, "silent"),
            (list(covariates or []), self.rank_deficient_action),
        ):
            snap_absorbed_regressors(
                demeaned,
                columns,
                _pre_norms,
                absorbed_desc="unit and time fixed effects (pretrends lead model)",
                group_vars=[time, unit],
                rank_deficient_action=action,
                weights=survey_weights_0,
            )
        y_dm = demeaned[outcome].to_numpy(dtype=np.float64)
        X_dm = demeaned[all_x_cols].to_numpy(dtype=np.float64)
        root_w = np.ones(len(X_dm)) if survey_weights_0 is None else np.sqrt(survey_weights_0)
        # The covariates belong to the model of the untreated outcome, so they come first: all
        # their directions above the solver's cutoff. Then the leads, the closest to the
        # treatment first: of tied leads the later ones stay. None of this depends on the row
        # order, the order of the covariates or the units.
        Xw = X_dm * root_w[:, None]
        k = len(lead_cols)
        size = np.linalg.norm(Xw, axis=0)
        q, r = np.linalg.qr(Xw / np.where(size > 0, size, 1.0))  # r has the geometry of Xw
        u, s, vt = np.linalg.svd(r[:, k:], full_matrices=False)
        strong = s > _LSTSQ_CUTOFF
        kept_idx, basis = _independent_leads(r[:, :k], u[:, strong], range(k - 1, -1, -1))
        n_kept = len(kept_idx)
        design = np.column_stack([r[:, k:] @ vt[strong].T, r[:, kept_idx]])
        _, s_design, vt_design = np.linalg.svd(design, full_matrices=False)
        # The smallest one is what the whole design leaves of a column. Rounding error is
        # divided by it, and at the cutoff the leads cannot be told apart from the rest.
        smallest = s_design.min(initial=1.0)
        unclear = n_kept > 0 and smallest <= _LSTSQ_CUTOFF
        if self.rank_deficient_action != "silent" and root_w.any():
            names = pre_rel_times, list(covariates or [])
            reason = consequence = ""
            if unclear:
                weak = vt_design[s_design <= _LSTSQ_CUTOFF]  # with signs: terms may cancel
                share = np.zeros((len(weak), r.shape[1]))
                share[:, kept_idx] = weak[:, -n_kept:] / np.abs(weak[:, -n_kept:]).max()
                share[:, k:] = weak[:, :-n_kept] @ vt[strong]
                part = (np.abs(share) > 1e-3).any(axis=0)
                reason, consequence = self._not_separable(part, *names)
            else:
                redundant = (size[k:] > 0) & (np.abs(vt[~strong]) > 1e-3).any(axis=0)
                if n_kept < k or redundant.any():
                    reason, consequence = self._left_out(
                        r,
                        kept_idx,
                        redundant,
                        *names,
                        has_never_treated=bool(np.isnan(rel_time_0[root_w > 0]).any()),
                        joint_test=joint_test,
                    )
            if reason and self.rank_deficient_action == "error":
                raise ValueError(f"The regression of the leads is rank-deficient. {reason}")
            if reason:
                warnings.warn(f"{reason} {consequence}".strip(), UserWarning, stacklevel=3)
        # From coefficients in the basis back to those of the scaled columns
        inverse = np.linalg.inv(basis.T @ design)
        back = inverse[-n_kept:, -n_kept:]
        basis = q @ basis
        X_dm = np.divide(
            basis, root_w[:, None], out=np.zeros_like(basis), where=root_w[:, None] > 0
        )

        # OLS for point estimates + VCV. When survey VCV will replace the
        # cluster-robust VCV, skip cluster_ids to avoid errors on domains
        # with few PSUs (the cluster-robust VCV is discarded anyway).
        cluster_ids = df_0[cluster_var].values
        _ols_weights = survey_weights_0
        _ols_weight_type = "pweight" if survey_weights_0 is not None else None
        _use_survey_vcov = resolved_survey_full is not None
        # Clustered-CR1 K_reference increment (variance-conventions.md D2):
        # the demeaned lead design carries NO intercept column, so the
        # absorbed constant contributes the +1 term. Survey fits pass 0
        # (cluster_ids is None there and the survey vcov replaces CR1).
        _cr1_k_adj_imp = 0
        if not _use_survey_vcov:
            _cr1_k_adj_imp = absorbed_fe_cr1_k_increment(
                df_0,
                [time, unit],
                cluster_ids,
                has_intercept_col=False,
                weights=survey_weights_0,
            )
        try:
            if unclear or not n_kept:
                raise np.linalg.LinAlgError("no lead to estimate")
            result = solve_ols(
                X_dm,
                y_dm,
                weights=_ols_weights,
                weight_type=_ols_weight_type,
                cluster_ids=None if _use_survey_vcov else cluster_ids,
                cluster_k_adjustment=_cr1_k_adj_imp,
                return_vcov=True,
            )
        except (IndexError, np.linalg.LinAlgError):
            # No weight, no lead that the data identify, or one that cannot be told apart
            effects: Dict[int, Dict[str, Any]] = {}
            for h, col in zip(pre_rel_times, lead_cols):
                n_obs = int(df_0[col].sum())
                effects[h] = {
                    "effect": np.nan,
                    "se": np.nan,
                    "t_stat": np.nan,
                    "p_value": np.nan,
                    "conf_int": (np.nan, np.nan),
                    "n_obs": n_obs,
                }
            for col in lead_cols:
                df_0.drop(columns=col, inplace=True)
            return (
                effects,
                np.full(len(pre_rel_times), np.nan),
                np.full((len(pre_rel_times), len(pre_rel_times)), np.nan),
                (np.empty(0), np.empty((0, 0)), np.empty((0, 0))),
            )

        coefficients = result[0]
        vcov = result[2]
        assert vcov is not None
        # Replace cluster-robust VCV with survey design-based VCV.
        # Use the FULL survey design (subpopulation approach): zero-pad
        # the Omega_0 scores back to full-panel length so PSU/strata
        # structure is preserved for variance estimation.
        if resolved_survey_full is not None:
            from diff_diff.survey import compute_survey_vcov

            # Zero-pad to full panel length (subpopulation approach):
            # observations outside Omega_0 contribute zero to the score,
            # but preserve PSU/strata structure for design-based variance.
            # The survey full-design path always supplies the full obs count.
            assert n_obs_full is not None
            n_full_obs = n_obs_full
            X_full = np.zeros((n_full_obs, X_dm.shape[1]), dtype=np.float64)
            res_full = np.zeros(n_full_obs, dtype=np.float64)
            X_full[omega_0_indices] = X_dm
            res_full[omega_0_indices] = result[1]

            vcov = compute_survey_vcov(X_full, res_full, resolved_survey_full)

        # The last n_kept columns of the basis belong to the kept leads, closest first.
        joint = coefficients[-n_kept:], vcov[-n_kept:, -n_kept:]
        to_leads = back / size[kept_idx, None]
        gamma = np.full(k, np.nan)
        V_gamma = np.full((k, k), np.nan)
        gamma[kept_idx] = to_leads @ joint[0]
        V_leads = to_leads @ joint[1] @ to_leads.T
        # A variance that is rounding error of terms that cancel is 0 (limit of the joint test).
        # Such a lead is withheld below, unless the terms are 0 themselves (a full census).
        terms = np.einsum("ij,jk,ik->i", np.abs(to_leads), np.abs(joint[1]), np.abs(to_leads))
        cancelled = np.diag(V_leads) <= 1e-14 * terms
        V_leads[cancelled, cancelled] = 0.0
        lost = {pre_rel_times[j] for j, c in zip(kept_idx, cancelled & (terms > 0)) if c}
        V_gamma[np.ix_(kept_idx, kept_idx)] = V_leads
        # How much that magnifies an SE, and rounding error with it (1 for an orthogonal lead)
        magnified = np.ones(k)
        magnified[kept_idx] = np.linalg.norm(back, axis=1)

        lead_ses = np.sqrt(np.maximum(np.diag(V_gamma), 0.0))

        # Resolve the per-lead tail df: the full-design survey df keeps
        # precedence on survey fits; otherwise resolve through the
        # df_convention knob (3.9 fix: previously df=None → silent
        # normal-theory z on plain clustered fits). Residual df = n −
        # k_kept − absorbed [time, unit] rank (the demeaned lead design
        # carries no intercept column); the "cluster" G counts
        # positive-weight clusters on the SAME raw cluster ids the CR1
        # vcov partitioned on. NOTE this resolution serves BOTH callers —
        # the fit-time pretrends event-study path and the post-fit public
        # ``pretrend_test()`` (which consumes only gamma/V_gamma; its
        # joint Wald F denominator is knob-independent).
        if _use_survey_vcov:
            _df = survey_df
        else:
            _k_kept_imp = len(coefficients)
            _df_res_imp = float(
                len(df_0)
                - _k_kept_imp
                - absorbed_fe_rank(
                    df_0,
                    [time, unit],
                    has_intercept_col=False,
                    weights=survey_weights_0,
                )
            )
            from diff_diff.linalg import effective_cluster_count

            _df = resolve_tail_df(
                self.df_convention,
                residual_df=_df_res_imp,
                n_clusters=effective_cluster_count(cluster_ids, survey_weights_0),
            )

        # Build per-horizon effects
        effects = {}
        for j, h in enumerate(pre_rel_times):
            effect = float(gamma[j])
            se = float(lead_ses[j])
            # n_obs from the lead indicator (respects balanced_cohorts restriction)
            n_obs = int(df_0[lead_cols[j]].sum())
            t_stat, p_value, conf_int = safe_inference(effect, se, alpha=alpha, df=_df)
            effects[h] = {
                "effect": effect,
                "se": se,
                "t_stat": t_stat,
                "p_value": p_value,
                "conf_int": conf_int,
                "n_obs": n_obs,
            }

        # A lead that the data do not identify without some one cluster or unit
        if lone is not None:
            kept = [(h, c) for h, c, b in zip(pre_rel_times, lead_cols, gamma) if np.isfinite(b)]
            which = np.zeros(len(df_0), dtype=np.int64)
            for number, (_, col) in enumerate(kept, start=1):
                which[df_0[col].to_numpy() != 0] = number
            for number, (h, _) in enumerate(kept, start=1):
                is_h = which == number
                lone.check_lead(("event", h), is_h, np.where(is_h, 0, which))
            lone.withhold("event", effects)
            rests = np.array([("event", h) in lone for h in pre_rel_times])
            V_gamma[rests, :] = np.nan
            V_gamma[:, rests] = np.nan

        # A variance at the rounding level of the outcome (one cluster per arm, or
        # an outcome the model explains exactly) carries no inference.
        y_0 = df_0[outcome].to_numpy(dtype=float)
        if survey_weights_0 is not None:
            y_0 = y_0[survey_weights_0 > 0]
        level = outcome_scale([y_0])
        net = outcome_scale([y_dm[root_w > 0]])
        # A design close to collinear leaves rounding error in the residuals too, relative to
        # the outcome net of the fixed effects
        excess = net / level if level and net else 0.0
        magnified *= max(1.0, excess / smallest)
        # The joint test must not depend on which tied leads are left out: take all of them
        s_all = np.linalg.svd(
            np.column_stack([r[:, k:] @ vt[strong].T, r[:, :k]]), compute_uv=False
        )
        weakest = s_all[s_all > _TIED_LEAD].min(initial=1.0)
        # Independent errors of this size in the outcome give the coefficients of the basis the
        # covariance noise @ noise.T: the identity times its square without weights
        noise = ROUNDING_SE_RTOL * (level or 0.0) * max(1.0, excess / weakest)
        noise = noise * (basis[:, -n_kept:] * root_w[:, None]).T
        own = RoundingScreen(level)
        plain = {h: {**effects[h], "se": effects[h]["se"] / m} for h, m in zip(effects, magnified)}
        rounding = own.rows(plain, "event")
        effects.update({h: plain[h] for h in rounding})  # without SE and inference
        # Not left to the screen: it passes over an SE of 0 and rows without degrees of freedom
        for h in [h for h in effects if h in lost and effects[h]["se"] == 0]:
            effects[h].update(se=np.nan, t_stat=np.nan, p_value=np.nan, conf_int=(np.nan, np.nan))
            rounding.append(h)
            own.withheld.append(("event", h))
        # Rounding a covariate reaches the residuals times its slope. If they are not larger
        # than that (2**-53 is the relative error of one operation), they are rounding error.
        left = [h for h in effects if np.isfinite(effects[h]["p_value"])]
        if covariates and left and own.scale is not None:
            slopes = vt[strong].T @ (inverse[:-n_kept] @ coefficients)
            error = 2.0**-53 * swing * np.abs(slopes) / np.where(size[k:] > 0, size[k:], np.inf)
            if 0 < np.sqrt(np.mean(result[1][root_w > 0] ** 2)) <= error.sum():
                rounding = [*rounding, *left]
                for h in left:
                    effects[h].update(
                        se=np.nan, t_stat=np.nan, p_value=np.nan, conf_int=(np.nan, np.nan)
                    )
                named = [c for c, e in zip(covariates, error) if e >= 0.1 * error.max()]
                warnings.warn(
                    "ImputationDiD: the residuals of the regression of the pre-treatment leads "
                    f"are at the rounding level of covariate(s) {named}, so the inference of all "
                    "leads and of the joint pre-trend test is NaN. The point estimates are "
                    "unaffected. Usually the covariates explain the outcome exactly; if one is "
                    "very large relative to its variation, subtract its level or trend from it.",
                    RuntimeWarning,
                    stacklevel=stacklevel_outside_package(),
                )
        withheld = np.isin(pre_rel_times, rounding)
        V_gamma[withheld, :] = np.nan
        V_gamma[:, withheld] = np.nan
        if screen is None:
            own.warn("ImputationDiD", ["event"])
        else:  # the caller warns
            screen.withheld.extend(own.withheld)

        # Clean up temporary columns
        for col in lead_cols:
            df_0.drop(columns=col, inplace=True)

        return effects, gamma, V_gamma, (*joint, noise @ noise.T)

    @staticmethod
    def _not_separable(
        named: np.ndarray, leads: List[int], covariates: List[str]
    ) -> Tuple[str, str]:
        """Name the leads and covariates that are too close to collinear, and the result."""
        k = len(leads)
        what = f"event times {[h for h, n in zip(leads, named) if n]}"
        if named[k:].any():
            what += f" and covariate(s) {[c for c, n in zip(covariates, named[k:]) if n]}"
        return (
            f"ImputationDiD: {what} are too close to collinear to be told apart, given the unit "
            "and period effects.",
            "The coefficients of all leads, their standard errors and the joint pre-trend test "
            "are NaN; the ATT is unaffected.",
        )

    @staticmethod
    def _left_out(
        r: np.ndarray,
        kept: List[int],
        redundant: np.ndarray,
        leads: List[int],
        covariates: List[str],
        *,
        has_never_treated: bool,
        joint_test: bool,
    ) -> Tuple[str, str]:
        """Name the leads (and covariates) that are not identified, and what follows.

        ``r`` has the geometry of the leads and the covariates net of unit and period effects,
        ``kept`` are the leads in the regression, ``redundant`` marks collinear covariates.
        """
        k = len(leads)
        name = "ImputationDiD.pretrend_test" if joint_test else "ImputationDiD"
        some = np.asarray((r != 0).any(axis=0))
        parts: List[str] = []
        then: List[str] = []
        if redundant.any():
            parts.append(
                f"covariate(s) {[c for c, m in zip(covariates, redundant) if m]} are collinear "
                "with each other; what is redundant in them was dropped from the regression of "
                "the pre-treatment leads."
            )
        absorbed = [h for h, s in zip(leads, some) if not s]
        if absorbed:
            parts.append(
                f"event times {absorbed} are left out: unit and period effects explain them "
                "completely, so the data say nothing about them."
            )
        used = [leads[j] for j in sorted(kept)]
        tied = [j for j in range(k) if some[j] and j not in kept]
        relative: List[int] = []
        if len(tied):
            # A lead that is tied without the covariates too is not left out due to them.
            alone, _ = _independent_leads(r[:, :k], r[:, :0], range(k - 1, -1, -1))
            in_model = [*kept, *range(k, r.shape[1])]
            shares = np.zeros((r.shape[1], len(tied)))
            shares[in_model] = np.linalg.lstsq(r[:, in_model], r[:, tied], rcond=None)[0]
            part = np.asarray((np.abs(shares) > 1e-6).any(axis=1))
            with_leads = [leads[j] for j in tied if j not in alone]
            with_covariates = [leads[j] for j in tied if j in alone]
            if with_leads:
                parts.append(
                    f"event times {with_leads} are left out: unit and period effects tie them "
                    "to other leads, so the data do not identify all of these."
                )
            if with_covariates:
                parts.append(
                    f"event times {with_covariates} are left out: they are collinear with "
                    f"covariate(s) {[c for c, p in zip(covariates, part[k:]) if p]}, given the "
                    "unit and period effects and the other leads."
                )
            relative = [h for h, p in zip(leads, part) if p]
            if relative:
                then.append(
                    f"The coefficients of {relative} are relative to the leads left out, not "
                    "changes from the reference period alone."
                )
        if joint_test and used and len(used) < k:
            text = f"The joint test uses the other {len(used)} lead(s) {used}"
            if relative:
                text += ", with the same result whichever of the tied leads are left out"
            then.append(text + ".")
            if not has_never_treated:
                then.append(
                    "Without never-treated units it cannot detect a trend that is the same "
                    "linear function of event time in every cohort."
                )
        elif joint_test and not used:
            then.append("No lead is left to test, so f_stat and p_value are NaN.")
        return f"{name}: {' Also, '.join(parts)}", " ".join(then)

    @staticmethod
    def _leave_one_out_centers(per_unit: pd.DataFrame) -> Tuple[pd.Series, int]:
        """Per-(group, unit) leave-one-out aggregate (BJS 2024 A.9).

        ``tau_tilde_ig^LO = sum_{j != i} a_j b_j / sum_{j != i} a_j^2`` from the
        columns ``a`` (sum of v_it) and ``b`` (sum of v_it * effect_it) of
        ``per_unit``, indexed (g, u). Each sum over the other units adds the units
        before and after ``i``, so no term is subtracted: the paper's shortcut,
        rescaling the residual by ``1 / (1 - v_ig^2 / sum_j v_jg^2)``, gives the
        same cluster sum but multiplies rounding error when one unit dominates.
        A group with a single positive-weight unit has no such aggregate (App. A.9
        fn. 51) and gets NaN.

        Returns
        -------
        (centers : pd.Series indexed like ``per_unit``, n_single_unit_groups : int)
        """

        def _sum_of_others(x: pd.Series) -> pd.Series:
            before = x.groupby(level="g").cumsum().groupby(level="g").shift(fill_value=0.0)
            rev = x.iloc[::-1]
            after = rev.groupby(level="g").cumsum().groupby(level="g").shift(fill_value=0.0)
            return before + after.iloc[::-1]

        a2 = per_unit["a"] ** 2
        den = _sum_of_others(a2)
        n_positive = (a2 > 0.0).groupby(level="g").transform("sum")
        centers = (_sum_of_others(per_unit["a"] * per_unit["b"]) / den.where(den > 0.0)).where(
            n_positive >= 2
        )
        n_single = int((n_positive < 2).groupby(level="g").any().sum())
        return centers, n_single

    def _replicate_override_aggregates(
        self,
        *,
        df: pd.DataFrame,
        outcome: str,
        unit: str,
        time: str,
        first_treat: str,
        covariates: Optional[List[str]],
        kept_cov_mask: Optional[np.ndarray],
        omega_0_mask: pd.Series,
        omega_1_mask: pd.Series,
        resolved_survey: Any,
        overall_att: float,
        event_study_effects: Optional[Dict[int, Dict[str, Any]]],
        group_effects: Optional[Dict[Any, Dict[str, Any]]],
        balance_e: Optional[int],
        survey_df_seed: Optional[int],
        working_cols: Optional[Mapping[str, str]] = None,
    ) -> Tuple[np.ndarray, int, Optional[int]]:
        """Replicate-weight inference override for the aggregation surfaces.

        Extracted verbatim from ``fit()``'s replicate block so the post-fit
        ``aggregate()`` path can replay it from the kit payload. The stacked
        layout is ``[overall, es..., grp...]`` built from whichever family
        dicts are non-None: post-fit ``aggregate('event_study')`` replays
        ``[overall, ES]`` and ``aggregate('group')`` replays
        ``[overall, groups]``. A row that some replicate cannot estimate gets
        a NaN SE and does not affect the other rows
        (``compute_replicate_refit_variance_by_row``). The df is shared: the
        smaller of the design df and one less than the fewest replicate
        estimates behind any row that has an SE.

        Overrides ``se``/``t_stat``/``p_value``/``conf_int`` (and, on group
        rows, the ``df_used`` provenance key) IN PLACE on the passed dicts
        and returns ``(vcov, n_valid, survey_df_final)``. The fit-only tail
        -- the overall-row quintet and the ``survey_metadata.df_survey``
        write -- deliberately stays in ``fit()``: this method must never
        mutate results-owned metadata (post-fit ``aggregate()`` calls it on
        kit refs and a throwaway host). Cost: one full per-replicate refit
        pass per call (R refits), the same work the fit-time path does.
        """
        from diff_diff.survey import compute_replicate_refit_variance_by_row

        # Refit with the covariates the full-sample fit kept. One it dropped is
        # already reported; one that only a replicate loses follows
        # ``rank_deficient_action`` ("error" fails that replicate).
        if covariates and kept_cov_mask is not None:
            covariates = [c for c, kept in zip(covariates, kept_cov_mask) if kept]

        wc = working_cols or _IMP_WORKING_COLS
        _rel_times_treated = df.loc[omega_1_mask, wc["rel_time"]].values
        _cohorts_treated = df.loc[omega_1_mask, first_treat].values

        # Derive keys from actual outputs (excludes filtered/Prop5/ref)
        _es_effects = event_study_effects or {}
        _grp_effects = group_effects or {}
        _sorted_rel_times = sorted(
            e
            for e in _es_effects.keys()
            if np.isfinite(_es_effects[e]["effect"])
            and not _es_effects[e].get("is_reference", False)
            and _es_effects[e].get("n_obs", 1) > 0
        )
        _sorted_groups = sorted(
            g for g in _grp_effects.keys() if np.isfinite(_grp_effects[g]["effect"])
        )
        _n_es = len(_sorted_rel_times)

        # Pre-compute balanced cohort mask for balance_e
        _balanced_mask_treated = None
        if balance_e is not None and _sorted_rel_times:
            df_1 = df.loc[omega_1_mask]
            rel_times_all = df_1[wc["rel_time"]].values
            all_horizons_full = sorted(set(int(h) for h in rel_times_all if np.isfinite(h)))
            if self.horizon_max is not None:
                all_horizons_full = [h for h in all_horizons_full if abs(h) <= self.horizon_max]
            # Balance is a property of the full sample, not of a replicate.
            cohort_rel_times = self._build_cohort_rel_times(
                df, first_treat, wc, resolved_survey.weights, self.anticipation
            )
            _balanced_mask_treated = self._compute_balanced_cohort_mask(
                df_1, first_treat, all_horizons_full, balance_e, cohort_rel_times
            )

        _unit_vals, _time_vals = df[unit].values, df[time].values
        _finite_full = np.isfinite(df.loc[omega_1_mask, wc["tau_hat"]].values)
        # A replicate never uses a treated row that the full sample left out.
        _usable = np.ones(len(df), dtype=bool)
        _usable[omega_1_mask.values] = _finite_full
        kept_covariates = covariates

        covariates_cost_rows = False  # in any replicate

        # Single vectorized refit: [overall, es_e0..., grp_g0...]
        def _refit_imp(w_r, covariates=covariates):
            nonlocal covariates_cost_rows
            ufe_r, tfe_r, gm_r, delta_r, _, coverage_r = self._fit_untreated_model(
                df,
                outcome,
                unit,
                time,
                covariates,
                omega_0_mask,
                weights=w_r,
            )
            if covariates is None and kept_covariates:
                # After a refit that raised: which rows would it have covered?
                coverage_r = self._fit_untreated_model(
                    df,
                    outcome,
                    unit,
                    time,
                    kept_covariates,
                    omega_0_mask,
                    weights=w_r,
                    rank_deficient_action="silent",
                )[5]
            linked_r = _linked_through_untreated(_unit_vals, _time_vals, omega_0_mask.values, w_r)
            covered_r = covered_rows(coverage_r, len(df))
            lost = omega_1_mask.values & _usable & linked_r & ~covered_r & (w_r > 0)
            covariates_cost_rows = covariates_cost_rows or bool(lost.any())
            tau_r, _ = self._impute_treatment_effects(
                df,
                outcome,
                unit,
                time,
                covariates,
                omega_1_mask,
                ufe_r,
                tfe_r,
                gm_r,
                delta_r,
                linked=linked_r & _usable & covered_r,
            )
            fin = np.isfinite(tau_r)
            treated_w = w_r[omega_1_mask.values]
            results = []
            # [0] Overall ATT
            tw_fin = treated_w[fin]
            tw_sum = np.sum(tw_fin)
            results.append(float(np.sum(tau_r[fin] * tw_fin) / tw_sum) if tw_sum > 0 else np.nan)
            # [1..n_es] Event-study (identified only)
            for e in _sorted_rel_times:
                mask_e = fin & (_rel_times_treated == e)
                if _balanced_mask_treated is not None:
                    mask_e = mask_e & _balanced_mask_treated
                tw_e = treated_w[mask_e]
                s = np.sum(tw_e)
                results.append(float(np.sum(tau_r[mask_e] * tw_e) / s) if s > 0 else np.nan)
            # [n_es+1..] Group (identified only)
            for g in _sorted_groups:
                mask_g = fin & (_cohorts_treated == g)
                tw_g = treated_w[mask_g]
                s = np.sum(tw_g)
                results.append(float(np.sum(tau_r[mask_g] * tw_g) / s) if s > 0 else np.nan)
            return np.array(results), bool(np.any(_finite_full & ~fin & (treated_w > 0)))

        # Build full-sample estimate from actual effects
        _full_est = [overall_att]
        _full_est.extend([_es_effects[e]["effect"] for e in _sorted_rel_times])
        _full_est.extend([_grp_effects[g]["effect"] for g in _sorted_groups])

        _vcov_rep_imp, _n_valid_rep_imp, _n_lost_rows, _n_partial = (
            compute_replicate_refit_variance_by_row(
                _refit_imp,
                np.array(_full_est),
                resolved_survey,
                support_fn=lambda w_r: _refit_imp(w_r, covariates=None),
            )
        )
        # "silent" keeps quiet about lost links, not about covariates, as at fit.
        if self.rank_deficient_action != "silent" or covariates_cost_rows:
            _rows = [
                "overall ATT",
                *(f"event time {e}" for e in _sorted_rel_times),
                *(f"cohort {g}" for g in _sorted_groups),
            ]
            _warn_replicates_lost_cells(_n_partial, _rows, _n_lost_rows, resolved_survey)

        # Override df if replicates were dropped
        # Replicate-refit path is only reached with a resolved design.
        assert resolved_survey is not None
        survey_df_final = survey_df_seed
        if _n_valid_rep_imp < resolved_survey.n_replicates:
            # Dropped replicates CAP the df at min(df, n_valid - 1); they never
            # replace it (a rank-deficient replicate matrix has df < n_valid - 1).
            from diff_diff.survey import cap_replicate_df

            survey_df_final = cap_replicate_df(survey_df_seed, _n_valid_rep_imp)

        # Override event-study SEs from vcov diagonal
        for i, e in enumerate(_sorted_rel_times):
            if event_study_effects is not None and e in event_study_effects:
                se_e = float(np.sqrt(max(_vcov_rep_imp[1 + i, 1 + i], 0.0)))
                eff_e = event_study_effects[e]["effect"]
                t_e, p_e, ci_e = safe_inference(eff_e, se_e, alpha=self.alpha, df=survey_df_final)
                event_study_effects[e]["se"] = se_e
                event_study_effects[e]["t_stat"] = t_e
                event_study_effects[e]["p_value"] = p_e
                event_study_effects[e]["conf_int"] = ci_e

        # Override group SEs from vcov diagonal
        for j, g in enumerate(_sorted_groups):
            if group_effects is not None and g in group_effects:
                se_g = float(np.sqrt(max(_vcov_rep_imp[1 + _n_es + j, 1 + _n_es + j], 0.0)))
                eff_g = group_effects[g]["effect"]
                t_g, p_g, ci_g = safe_inference(eff_g, se_g, alpha=self.alpha, df=survey_df_final)
                group_effects[g]["se"] = se_g
                group_effects[g]["t_stat"] = t_g
                group_effects[g]["p_value"] = p_g
                group_effects[g]["conf_int"] = ci_g
                # the override rewrote se/t/p/CI under the final df --
                # the per-row provenance key follows the rewrite
                group_effects[g]["df_used"] = survey_df_final

        return _vcov_rep_imp, _n_valid_rep_imp, survey_df_final
