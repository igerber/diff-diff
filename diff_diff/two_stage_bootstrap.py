"""
Bootstrap inference methods for the Two-Stage DiD estimator.

This module contains TwoStageDiDBootstrapMixin, which provides multiplier
bootstrap inference on the GMM influence function. Extracted from two_stage.py
for module size management.
"""

import warnings
from typing import TYPE_CHECKING, Any, Dict, List, Mapping, Optional, Set, Tuple

import numpy as np
import pandas as pd
from scipy.sparse.linalg import factorized as sparse_factorized

from diff_diff.bootstrap_utils import (
    compute_effect_bootstrap_stats as _compute_effect_bootstrap_stats,
)
from diff_diff.bootstrap_utils import (
    generate_bootstrap_weights_batch as _generate_bootstrap_weights_batch,
)
from diff_diff.bootstrap_utils import (
    generate_survey_multiplier_weights_batch as _generate_survey_multiplier_weights_batch,
)
from diff_diff.linalg import _rank_guarded_inv
from diff_diff.two_stage_aggregation import _TS_WORKING_COLS
from diff_diff.two_stage_results import TwoStageBootstrapResults

# Maximum number of elements before falling back to per-column sparse aggregation.
# Keep in sync with two_stage.py.
_SPARSE_DENSE_THRESHOLD = 10_000_000

__all__ = [
    "TwoStageDiDBootstrapMixin",
]


class TwoStageDiDBootstrapMixin:
    """Mixin providing bootstrap inference methods for TwoStageDiD."""

    # Type hints for attributes accessed from the main class
    n_bootstrap: int
    bootstrap_weights: str
    alpha: float
    seed: Optional[int]
    horizon_max: Optional[int]
    pretrends: bool
    rank_deficient_action: str

    if TYPE_CHECKING:
        from scipy import sparse

        def _build_fe_design(
            self,
            df: pd.DataFrame,
            unit: str,
            time: str,
            covariates: Optional[List[str]],
            omega_0_mask: pd.Series,
            weights: Optional[np.ndarray] = None,
        ) -> Tuple["sparse.csr_matrix", "sparse.csr_matrix", Dict[Any, int], Dict[Any, int]]: ...

        @staticmethod
        def _compute_gmm_scores(
            c_by_cluster: np.ndarray,
            gamma_hat: np.ndarray,
            s2_by_cluster: np.ndarray,
        ) -> np.ndarray: ...

        # Provided by _TwoStageAggregationMixin on the estimator MRO
        # (moved there with the M-022 aggregate() migration).
        @staticmethod
        def _exact_gmm_residuals(
            X_1_sparse: Any,
            theta_exact: np.ndarray,
            y_vals_clean: np.ndarray,
            identified: np.ndarray,
            omega_0: np.ndarray,
            y_tilde: np.ndarray,
            X_2: np.ndarray,
            survey_weights: Optional[np.ndarray],
            warn_singular: bool = True,
        ) -> Tuple[np.ndarray, np.ndarray]: ...

        @staticmethod
        def _build_cohort_rel_times(
            df: pd.DataFrame,
            first_treat: str,
            working_cols: Optional[Mapping[str, str]] = None,
            survey_weights: Optional[np.ndarray] = None,
            treated: Optional[np.ndarray] = None,
        ) -> Dict[Any, Set[int]]: ...

        @staticmethod
        def _balanced_cohorts(
            cohort_rel_times: Dict[Any, Set[int]],
            balance_e: int,
            horizons: List[int],
            rel_times: np.ndarray,
            treated: np.ndarray,
            survey_weights: Optional[np.ndarray],
        ) -> Set[Any]: ...

        @staticmethod
        def _reference_of_balanced(
            ref_period: int,
            horizons: List[int],
            rel_times: np.ndarray,
            survey_weights: Optional[np.ndarray],
            balance_mask: np.ndarray,
        ) -> Tuple[int, List[int]]: ...

        @staticmethod
        def _drop_leads_of_weight_zero(
            horizons: List[int],
            rel_times: np.ndarray,
            treated: np.ndarray,
            survey_weights: Optional[np.ndarray],
        ) -> List[int]: ...

    def _compute_cluster_S_scores(
        self,
        df: pd.DataFrame,
        unit: str,
        time: str,
        covariates: Optional[List[str]],
        omega_0_mask: pd.Series,
        unit_fe: Dict[Any, float],
        time_fe: Dict[Any, float],
        delta_hat: Optional[np.ndarray],
        kept_cov_mask: Optional[np.ndarray],
        X_2: np.ndarray,
        cluster_ids: np.ndarray,
        survey_weights: Optional[np.ndarray] = None,
        working_cols: Optional[Mapping[str, str]] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Compute per-cluster S_g scores for bootstrap.

        Returns
        -------
        S : np.ndarray, shape (G, k)
            Per-cluster influence scores, signed so that ``S @ bread`` is each
            cluster's contribution to the estimate. The sandwich does not depend
            on the sign, but draws from skewed (Mammen) multipliers do.
        bread : np.ndarray, shape (k, k)
            (X'_2 X_2)^{-1} (rank-guarded; zero-filled rows/cols for any dropped,
            unidentified Stage-2 coordinate).
        unique_clusters : np.ndarray
            Unique cluster identifiers.
        dropped : np.ndarray of bool, shape (k,)
            Mask of dropped (unidentified) Stage-2 coordinates; callers NaN the
            corresponding bootstrap coefficient columns so their SE is NaN, not 0.
        """
        k = X_2.shape[1]

        cov_list = covariates
        if covariates and kept_cov_mask is not None and not np.all(kept_cov_mask):
            cov_list = [c for c, k_ in zip(covariates, kept_cov_mask) if k_]

        X_1_sparse, X_10_sparse, _, _ = self._build_fe_design(
            df, unit, time, cov_list, omega_0_mask, survey_weights
        )
        p = X_1_sparse.shape[1]

        # Reconstruct Y = y_tilde + fitted_1 (the iterative FE cancel, so y_vals == Y).
        alpha_i = df[unit].map(unit_fe).values
        beta_t = df[time].map(time_fe).values
        # Obs whose unit AND time FE are both identified by the untreated Stage-1
        # fit; unidentified obs fall back to the iterative residual in the helper.
        identified = np.isfinite(np.asarray(alpha_i, dtype=float)) & np.isfinite(
            np.asarray(beta_t, dtype=float)
        )
        alpha_i = np.where(pd.isna(alpha_i), 0.0, alpha_i).astype(float)
        beta_t = np.where(pd.isna(beta_t), 0.0, beta_t).astype(float)
        fitted_1 = alpha_i + beta_t
        if delta_hat is not None and cov_list:
            if kept_cov_mask is not None and not np.all(kept_cov_mask):
                fitted_1 = fitted_1 + np.dot(df[cov_list].values, delta_hat[kept_cov_mask])
            else:
                fitted_1 = fitted_1 + np.dot(df[cov_list].values, delta_hat)

        y_tilde = df[(working_cols or _TS_WORKING_COLS)["y_tilde"]].values
        y_vals_clean = np.nan_to_num(y_tilde + fitted_1, nan=0.0)
        omega_0 = omega_0_mask.values

        # gamma_hat — with survey weights, both cross-products need W. The same
        # (X'_{10} W X_{10}) factorization also yields the EXACT Stage-1 FE
        # coefficients theta_exact for the exact-residual helper below.
        if survey_weights is not None:
            XtX_10 = X_10_sparse.T @ X_10_sparse.multiply(survey_weights[:, None])
            Xt1_X2 = X_1_sparse.T @ (X_2 * survey_weights[:, None])
            rhs_fe = X_10_sparse.T @ (survey_weights * y_vals_clean)
        else:
            XtX_10 = X_10_sparse.T @ X_10_sparse
            Xt1_X2 = X_1_sparse.T @ X_2
            rhs_fe = X_10_sparse.T @ y_vals_clean

        try:
            solve_XtX = sparse_factorized(XtX_10.tocsc())
            if Xt1_X2.ndim == 1:
                gamma_hat = solve_XtX(Xt1_X2).reshape(-1, 1)
            else:
                gamma_hat = np.column_stack(
                    [solve_XtX(Xt1_X2[:, j]) for j in range(Xt1_X2.shape[1])]
                )
            theta_exact = np.asarray(solve_XtX(np.asarray(rhs_fe).ravel())).ravel()
        except RuntimeError as exc:
            # Silent-failure audit axis C: emit a UserWarning on fallback instead
            # of swallowing the error.
            warnings.warn(
                "TwoStageDiD bootstrap: sparse factorization of X_10' X_10 "
                f"failed ({type(exc).__name__}); falling back to sparse LSMR. "
                "This may indicate a rank-deficient or near-singular Stage 1 "
                "design matrix and bootstrap SE estimates may be less reliable.",
                UserWarning,
                stacklevel=2,
            )
            from diff_diff.two_stage import _lsmr_certified_normal_solve

            XtX_10_csc = XtX_10.tocsc()
            gamma_hat = _lsmr_certified_normal_solve(
                XtX_10_csc, Xt1_X2, context="TwoStageDiD bootstrap"
            )
            theta_exact = _lsmr_certified_normal_solve(
                XtX_10_csc, np.asarray(rhs_fe).ravel(), context="TwoStageDiD bootstrap"
            ).ravel()

        # Exact Stage-1 / Stage-2 residuals (shared with the analytical variance) so
        # the bootstrap influence function uses the same exact residuals as
        # _compute_gmm_variance (not the ~1e-7 iterative residualized outcome).
        eps_10, eps_2 = self._exact_gmm_residuals(
            X_1_sparse,
            theta_exact,
            y_vals_clean,
            identified,
            omega_0,
            y_tilde,
            X_2,
            survey_weights,
            warn_singular=self.rank_deficient_action != "silent",
        )

        # Per-cluster aggregation — survey weights multiply eps_10 before sparse multiply
        if survey_weights is not None:
            weighted_eps_10 = survey_weights * eps_10
        else:
            weighted_eps_10 = eps_10
        weighted_X10 = X_10_sparse.multiply(weighted_eps_10[:, None])
        unique_clusters, cluster_indices = np.unique(cluster_ids, return_inverse=True)
        G = len(unique_clusters)

        n_elements = weighted_X10.shape[0] * weighted_X10.shape[1]
        c_by_cluster = np.zeros((G, p))
        if n_elements > _SPARSE_DENSE_THRESHOLD:
            # Per-column path: limits peak memory for large FE matrices
            weighted_X10_csc = weighted_X10.tocsc()
            for j_col in range(p):
                col_data = weighted_X10_csc.getcol(j_col).toarray().ravel()
                np.add.at(c_by_cluster[:, j_col], cluster_indices, col_data)
        else:
            # Dense path: faster for moderate-size matrices
            weighted_X10_dense = weighted_X10.toarray()
            for j_col in range(p):
                np.add.at(c_by_cluster[:, j_col], cluster_indices, weighted_X10_dense[:, j_col])

        if survey_weights is not None:
            weighted_eps_2 = survey_weights * eps_2
        else:
            weighted_eps_2 = eps_2
        weighted_X2 = X_2 * weighted_eps_2[:, None]
        s2_by_cluster = np.zeros((G, k))
        for j_col in range(k):
            np.add.at(s2_by_cluster[:, j_col], cluster_indices, weighted_X2[:, j_col])

        S = -self._compute_gmm_scores(c_by_cluster, gamma_hat, s2_by_cluster)

        # Bread — (X'_2 W X_2)^{-1} with survey weights
        with np.errstate(invalid="ignore", over="ignore", divide="ignore"):
            if survey_weights is not None:
                XtX_2 = X_2.T @ (X_2 * survey_weights[:, None])
            else:
                XtX_2 = np.dot(X_2.T, X_2)
        # np.linalg.solve only raises on an *exactly* singular Gram; a *near*-
        # singular X_2'WX_2 would otherwise flow a garbage inverse (~1e13) into
        # the bootstrap SE. `_rank_guarded_inv` truncates redundant directions on
        # the equilibrated Gram -> finite SE on the identified subspace (NaN at
        # rank 0) — the cross-surface twin of the analytical TSL bread guard in
        # two_stage.py. Sibling of finding #17 (axis A): the prior fallback fired
        # only on an exactly-singular matrix.
        bread, n_dropped, _, dropped = _rank_guarded_inv(XtX_2, return_dropped=True)
        if n_dropped and self.rank_deficient_action != "silent":
            warnings.warn(
                "Rank-deficient second-stage design matrix X_2'WX_2 in "
                "TwoStageDiD multiplier bootstrap bread; rank-reducing to a "
                f"finite SE on the identified subspace ({n_dropped} redundant "
                "direction(s) dropped, NaN if rank 0). The Stage-2 design is "
                "built from treatment, event-time, or group indicators, so this "
                "typically indicates a zero-weight or all-zero indicator column "
                "(e.g. an aggregation path with no qualifying observations).",
                UserWarning,
                stacklevel=2,
            )

        return S, bread, unique_clusters, dropped

    def _build_nan_bootstrap_results(
        self,
        original_event_study: Optional[Dict[int, Dict[str, Any]]],
        original_group: Optional[Dict[Any, Dict[str, Any]]],
    ) -> TwoStageBootstrapResults:
        """Build an all-NaN TwoStageBootstrapResults for degenerate-design
        bootstrap paths (n_clusters<2 / n_psu<2).

        Per-horizon and per-group dicts are populated with NaN entries keyed by
        the SAME horizons/groups as the analytical originals so the downstream
        post-bootstrap override loop in :meth:`TwoStageDiD.fit` iterates over
        them and propagates NaN to ``event_study_effects[h]["se"]`` /
        ``group_effects[g]["se"]`` (rather than silently no-oping by finding
        ``None``).
        """
        n_nan = float("nan")
        ci_nan: Tuple[float, float] = (n_nan, n_nan)

        es_ses: Optional[Dict[int, float]] = None
        es_cis: Optional[Dict[int, Tuple[float, float]]] = None
        es_ps: Optional[Dict[int, float]] = None
        if original_event_study:
            es_ses = {h: n_nan for h in original_event_study}
            es_cis = {h: ci_nan for h in original_event_study}
            es_ps = {h: n_nan for h in original_event_study}

        g_ses: Optional[Dict[Any, float]] = None
        g_cis: Optional[Dict[Any, Tuple[float, float]]] = None
        g_ps: Optional[Dict[Any, float]] = None
        if original_group:
            g_ses = {g: n_nan for g in original_group}
            g_cis = {g: ci_nan for g in original_group}
            g_ps = {g: n_nan for g in original_group}

        return TwoStageBootstrapResults(
            n_bootstrap=self.n_bootstrap,
            weight_type=self.bootstrap_weights,
            alpha=self.alpha,
            overall_att_se=n_nan,
            overall_att_ci=ci_nan,
            overall_att_p_value=n_nan,
            event_study_ses=es_ses,
            event_study_cis=es_cis,
            event_study_p_values=es_ps,
            group_ses=g_ses,
            group_cis=g_cis,
            group_p_values=g_ps,
            bootstrap_distribution=None,
        )

    def _run_bootstrap(
        self,
        df: pd.DataFrame,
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
        kept_cov_mask: Optional[np.ndarray],
        treatment_groups: List[Any],
        ref_period: int,
        balance_e: Optional[int],
        original_att: float,
        original_event_study: Optional[Dict[int, Dict[str, Any]]],
        original_group: Optional[Dict[Any, Dict[str, Any]]],
        aggregate: Optional[str],
        resolved_survey: Optional[Any] = None,
        survey_weights: Optional[np.ndarray] = None,
        working_cols: Optional[Mapping[str, str]] = None,
        scale: Optional[float] = None,
    ) -> Optional[TwoStageBootstrapResults]:
        """Run multiplier bootstrap on GMM influence function.

        ``scale`` is the largest magnitude of the outcome (ties at zero of the
        p-values).

        ``survey_weights`` has one entry per row of ``df``. ``resolved_survey``
        covers the full sample, always-treated units included, and supplies the
        PSU multipliers.
        """
        from diff_diff.two_stage import _LSMRUnconvergedError as _TS_LSMRUnconverged

        if self.n_bootstrap < 50:
            warnings.warn(
                f"n_bootstrap={self.n_bootstrap} is low. Consider n_bootstrap >= 199 "
                "for reliable inference.",
                UserWarning,
                stacklevel=3,
            )

        rng = np.random.default_rng(self.seed)

        wc = working_cols or _TS_WORKING_COLS
        y_tilde = df[wc["y_tilde"]].values.copy()  # .copy() to avoid mutating df column
        n = len(df)
        cluster_ids = df[cluster_var].values

        # Handle NaN y_tilde (from unidentified FEs) — matches _stage2_static logic
        nan_mask = ~np.isfinite(y_tilde)
        if nan_mask.any():
            y_tilde[nan_mask] = 0.0

        # --- Static specification bootstrap ---
        D = omega_1_mask.values.astype(float)  # .astype() already creates a copy
        D[nan_mask] = 0.0  # Exclude NaN y_tilde obs from bootstrap estimation

        # With no treated obs left there is no overall ATT to bootstrap, but
        # pre-treatment leads can still be estimable.
        has_overall = bool(D.sum() > 0)
        if not has_overall and not (
            original_event_study
            and aggregate in ("event_study", "all")
            and any(
                np.isfinite(e["effect"]) and not e.get("is_reference", False)
                for e in original_event_study.values()
            )
        ):
            return None

        S_static = bread_static = None
        if has_overall:
            # Uncertified LSMR Stage-1 fallback -> degenerate (None/NaN)
            # bootstrap contract rather than unverified scores.
            try:
                S_static, bread_static, _, _ = self._compute_cluster_S_scores(
                    df=df,
                    unit=unit,
                    time=time,
                    covariates=covariates,
                    omega_0_mask=omega_0_mask,
                    unit_fe=unit_fe,
                    time_fe=time_fe,
                    delta_hat=delta_hat,
                    kept_cov_mask=kept_cov_mask,
                    X_2=D.reshape(-1, 1),
                    cluster_ids=cluster_ids,
                    survey_weights=survey_weights,
                    working_cols=wc,
                )
            except _TS_LSMRUnconverged:
                return None

        # The order of the rows of every S from _compute_cluster_S_scores.
        unique_clusters = np.unique(cluster_ids)
        n_clusters = len(unique_clusters)

        # Degenerate-design guard (load-bearing). The bootstrap perturbs exactly
        # `n_clusters` cluster scores: `boot_att_vec = all_weights @ S_static`
        # with `all_weights` shape (B, n_clusters) and `S_static` shape
        # (n_clusters, k). With <2 clusters the multiplier draws collapse to
        # constants and BLAS roundoff yields a ~0 SE (NOT NaN), producing
        # near-infinite t-stats for inference that is actually undefined. Fail
        # closed with all-NaN bootstrap results. `n_clusters` is the POST-DROP
        # effective cluster count and dominates the survey generator's PSU count
        # (post-drop clusters are a subset of the full-domain PSUs), so this also
        # catches the Wave E.3 always-treated-drop-collapse case where the
        # full-domain resolved_survey still retains >=2 PSUs. See
        # feedback_bootstrap_g_less_than_2_blas_roundoff.
        if n_clusters < 2:
            warnings.warn(
                f"TwoStageDiD bootstrap: n_clusters={n_clusters} (<2). Cluster "
                "variance is unidentified with fewer than 2 clusters; returning "
                "NaN bootstrap inference so downstream statistics NaN-propagate.",
                UserWarning,
                stacklevel=3,
            )
            return self._build_nan_bootstrap_results(original_event_study, original_group)

        # Generate bootstrap weights — PSU-level when survey design is present
        _use_survey_bootstrap = resolved_survey is not None and (
            resolved_survey.strata is not None
            or resolved_survey.psu is not None
            or resolved_survey.fpc is not None
        )

        if _use_survey_bootstrap:
            # center_unstratified=False: on designs with neither strata nor
            # FPC the analytical GMM sandwich uses the uncentered did2s meat
            # S'S (no G/(G-1)), so the bootstrap keeps raw draws there to
            # target the same variance. Stratified / FPC designs are
            # centered, matching the stratified meat.
            psu_weights, psu_ids = _generate_survey_multiplier_weights_batch(
                self.n_bootstrap,
                resolved_survey,
                self.bootstrap_weights,
                rng,
                center_unstratified=False,
            )
            # Defense-in-depth + ImputationDiD-precedent parity
            # (imputation_bootstrap.py:387): NaN-out when the survey generator
            # itself yields <2 PSUs. Dominated by the ungated n_clusters guard
            # above (post-drop clusters are a subset of the full-domain PSUs, so
            # n_clusters<2 already fired whenever len(psu_ids)<2), but kept
            # explicit so the survey path's degeneracy is self-evident.
            if len(psu_ids) < 2:
                warnings.warn(
                    f"TwoStageDiD survey-PSU bootstrap: n_psu={len(psu_ids)} "
                    "(<2). Cluster variance is unidentified; returning NaN "
                    "bootstrap inference.",
                    UserWarning,
                    stacklevel=3,
                )
                return self._build_nan_bootstrap_results(original_event_study, original_group)
            # Map unique_clusters (PSU values) to PSU weight columns.
            # When survey+PSU is active, cluster_var is the survey-cluster
            # working column (default name "_survey_cluster"), so
            # unique_clusters are the PSU ids used in S-score aggregation.
            psu_id_to_col = {int(p): c for c, p in enumerate(psu_ids)}
            cluster_to_psu_col = np.array([psu_id_to_col[int(cl)] for cl in unique_clusters])
            all_weights = psu_weights[:, cluster_to_psu_col]
        else:
            all_weights = _generate_bootstrap_weights_batch(
                self.n_bootstrap, n_clusters, self.bootstrap_weights, rng
            )

        # T_b = bread @ (sum_g w_bg * S_g) = bread @ (W @ S)'  per boot
        # IF_b = bread @ S_g for each cluster, then perturb
        # boot_coef = all_weights @ S_static @ bread_static.T  -> (B, k)
        # For static (k=1): boot_att = all_weights @ S_static @ bread_static.T
        overall_se = overall_p = np.nan
        overall_ci: Tuple[float, float] = (np.nan, np.nan)
        boot_overall_shifted: Optional[np.ndarray] = None
        if S_static is not None and bread_static is not None:
            boot_att_vec = np.dot(all_weights, S_static)  # (B, 1)
            boot_att_vec = np.dot(boot_att_vec, bread_static.T)  # (B, 1)
            boot_overall = boot_att_vec[:, 0]

            boot_overall_shifted = boot_overall + original_att
            overall_se, overall_ci, overall_p = _compute_effect_bootstrap_stats(
                original_att,
                boot_overall_shifted,
                alpha=self.alpha,
                context="TwoStageDiD overall ATT",
                scale=scale,
            )

        # --- Event study bootstrap ---
        event_study_ses = None
        event_study_cis = None
        event_study_p_values = None

        if original_event_study and aggregate in ("event_study", "all"):
            # Recompute S scores for event study specification
            rel_times = df[wc["rel_time"]].values
            if self.pretrends:
                evt_rel = rel_times[~df[wc["never_treated"]].values]
            else:
                evt_rel = rel_times[omega_1_mask.values]
            all_horizons = sorted(set(int(h) for h in evt_rel if np.isfinite(h)))
            all_horizons = self._drop_leads_of_weight_zero(
                all_horizons, rel_times, omega_1_mask.values, survey_weights
            )
            if self.horizon_max is not None:
                all_horizons = [h for h in all_horizons if abs(h) <= self.horizon_max]

            if balance_e is not None:
                cohort_rel_times = self._build_cohort_rel_times(
                    df, first_treat, wc, survey_weights, omega_1_mask.values
                )
                balanced_cohorts = self._balanced_cohorts(
                    cohort_rel_times,
                    balance_e,
                    all_horizons,
                    rel_times,
                    omega_1_mask.values,
                    survey_weights,
                )
                if not balanced_cohorts:
                    all_horizons = []  # No qualifying cohorts -> skip event study bootstrap
                else:
                    balance_mask = df[first_treat].isin(balanced_cohorts).values
                    ref_period, all_horizons = self._reference_of_balanced(
                        ref_period,
                        all_horizons,
                        rel_times[balance_mask],
                        survey_weights,
                        balance_mask,
                    )
            else:
                balance_mask = np.ones(n, dtype=bool)

            est_horizons = [h for h in all_horizons if h != ref_period]

            # Filter out Prop 5 horizons (same logic as _stage2_event_study)
            has_never_treated = df[wc["never_treated"]].any()
            h_bar_boot = np.inf
            if not has_never_treated and len(treatment_groups) > 1:
                h_bar_boot = max(treatment_groups) - min(treatment_groups)
            if h_bar_boot < np.inf:
                est_horizons = [h for h in est_horizons if h < h_bar_boot]

            if est_horizons:
                horizon_to_col = {h: j for j, h in enumerate(est_horizons)}
                k_es = len(est_horizons)
                X_2_es = np.zeros((n, k_es))
                for i in range(n):
                    if not balance_mask[i]:
                        continue
                    if nan_mask[i]:
                        continue  # NaN y_tilde -> exclude from bootstrap event study
                    h = rel_times[i]
                    if np.isfinite(h):
                        h_int = int(h)
                        if h_int in horizon_to_col:
                            X_2_es[i, horizon_to_col[h_int]] = 1.0

                # Uncertified LSMR Stage-1 fallback -> degenerate (None/NaN)
                # bootstrap contract rather than unverified scores.
                try:
                    S_es, bread_es, _, dropped_es = self._compute_cluster_S_scores(
                        df=df,
                        unit=unit,
                        time=time,
                        covariates=covariates,
                        omega_0_mask=omega_0_mask,
                        unit_fe=unit_fe,
                        time_fe=time_fe,
                        delta_hat=delta_hat,
                        kept_cov_mask=kept_cov_mask,
                        X_2=X_2_es,
                        cluster_ids=cluster_ids,
                        survey_weights=survey_weights,
                        working_cols=wc,
                    )
                except _TS_LSMRUnconverged:
                    return None

                # boot_coef_es: (B, k_es)
                boot_coef_es = np.dot(np.dot(all_weights, S_es), bread_es.T)
                # A dropped (unidentified) event-time coefficient is zero-filled in
                # bread_es -> a 0 bootstrap column -> se=0. NaN it (via the explicit
                # dropped mask) so the per-horizon SE is NaN, not 0. (Defensive: a
                # coefficient the point estimate also drops already has a NaN effect
                # and is skipped below; this guards the inconsistent case.)
                boot_coef_es[:, dropped_es] = np.nan

                event_study_ses = {}
                event_study_cis = {}
                event_study_p_values = {}
                for h in original_event_study:
                    if original_event_study[h].get("is_reference", False):
                        continue  # the normalization anchor carries no draws
                    if original_event_study[h].get("n_obs", 0) == 0:
                        continue  # genuine zero-observation horizon
                    if np.isnan(original_event_study[h]["effect"]):
                        continue  # Skip Prop 5 and other NaN-effect horizons
                    if h not in horizon_to_col:
                        continue
                    j = horizon_to_col[h]
                    orig_eff = original_event_study[h]["effect"]
                    boot_h = boot_coef_es[:, j]
                    shifted_h = boot_h + orig_eff
                    se_h, ci_h, p_h = _compute_effect_bootstrap_stats(
                        orig_eff,
                        shifted_h,
                        alpha=self.alpha,
                        context=f"TwoStageDiD event study (h={h})",
                        scale=scale,
                    )
                    event_study_ses[h] = se_h
                    event_study_cis[h] = ci_h
                    event_study_p_values[h] = p_h

        # --- Group bootstrap ---
        group_ses = None
        group_cis = None
        group_p_values = None

        # Without an overall ATT no cohort has an estimate either.
        if has_overall and original_group and aggregate in ("group", "all"):
            group_to_col = {g: j for j, g in enumerate(treatment_groups)}
            k_grp = len(treatment_groups)
            X_2_grp = np.zeros((n, k_grp))
            ft_vals = df[first_treat].values
            treated_mask = omega_1_mask.values
            for i in range(n):
                if treated_mask[i]:
                    if nan_mask[i]:
                        continue  # NaN y_tilde -> exclude from group bootstrap
                    g = ft_vals[i]
                    if g in group_to_col:
                        X_2_grp[i, group_to_col[g]] = 1.0

            # Uncertified LSMR Stage-1 fallback -> degenerate (None/NaN)
            # bootstrap contract rather than unverified scores.
            try:
                S_grp, bread_grp, _, dropped_grp = self._compute_cluster_S_scores(
                    df=df,
                    unit=unit,
                    time=time,
                    covariates=covariates,
                    omega_0_mask=omega_0_mask,
                    unit_fe=unit_fe,
                    time_fe=time_fe,
                    delta_hat=delta_hat,
                    kept_cov_mask=kept_cov_mask,
                    X_2=X_2_grp,
                    cluster_ids=cluster_ids,
                    survey_weights=survey_weights,
                    working_cols=wc,
                )
            except _TS_LSMRUnconverged:
                return None

            boot_coef_grp = np.dot(np.dot(all_weights, S_grp), bread_grp.T)
            # NaN any dropped (unidentified) group coefficient (via the explicit
            # dropped mask) so its per-group SE is NaN, not 0 (see event-study note).
            boot_coef_grp[:, dropped_grp] = np.nan

            group_ses = {}
            group_cis = {}
            group_p_values = {}
            for g in original_group:
                if g not in group_to_col:
                    continue
                j = group_to_col[g]
                orig_eff = original_group[g]["effect"]
                boot_g = boot_coef_grp[:, j]
                shifted_g = boot_g + orig_eff
                se_g, ci_g, p_g = _compute_effect_bootstrap_stats(
                    orig_eff,
                    shifted_g,
                    alpha=self.alpha,
                    context=f"TwoStageDiD group effect (g={g})",
                    scale=scale,
                )
                group_ses[g] = se_g
                group_cis[g] = ci_g
                group_p_values[g] = p_g

        return TwoStageBootstrapResults(
            n_bootstrap=self.n_bootstrap,
            weight_type=self.bootstrap_weights,
            alpha=self.alpha,
            overall_att_se=overall_se,
            overall_att_ci=overall_ci,
            overall_att_p_value=overall_p,
            event_study_ses=event_study_ses,
            event_study_cis=event_study_cis,
            event_study_p_values=event_study_p_values,
            group_ses=group_ses,
            group_cis=group_cis,
            group_p_values=group_p_values,
            bootstrap_distribution=boot_overall_shifted,
        )

    # =========================================================================
    # Utility
    # =========================================================================
