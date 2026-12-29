"""
Result container for the classic Synthetic Control Method (SCM) estimator.

This module contains the ``SyntheticControlResults`` dataclass, extracted from
``synthetic_control.py`` to mirror the TROP estimator/results split.

The classic synthetic control of Abadie, Diamond & Hainmueller (2010) produces a
gap path and donor/predictor weights but **no analytical standard error**.
Accordingly ``se``/``t_stat``/``p_value``/``conf_int`` are always NaN on this
object; the point estimate ``att`` (average post-period gap) is the reported
quantity. Significance comes from in-space placebo permutation inference via
:meth:`SyntheticControlResults.in_space_placebo` (a separate ``placebo_p_value``
field, not the NaN ``p_value``).
"""

import warnings
from dataclasses import dataclass, field
from math import comb
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from diff_diff import _input_boundary
from diff_diff.results import _format_survey_block, _get_significance_stars
from diff_diff.results_base import BaseResults, _require_fit_alpha

__all__ = ["SyntheticControlResults"]


@dataclass
class _SyntheticControlFitSnapshot:
    """Panel state retained for post-hoc in-space placebo refits.

    Holds everything ``SyntheticControlResults.in_space_placebo()`` needs to
    refit ANY donor as the pseudo-treated unit without re-reading the original
    DataFrame. Built in ``SyntheticControl.fit()`` and excluded from pickling by
    ``SyntheticControlResults.__getstate__`` (it retains the full treated+donor
    outcome/predictor panel — a privacy/size hazard if serialized).

    ``specs`` is annotated ``List[Any]`` rather than ``List[_PredictorSpec]`` to
    avoid an import cycle (``_PredictorSpec`` lives in ``synthetic_control.py``,
    which imports this module). ``donor_ids`` is an ORDERED list so the placebo
    iteration order — and therefore the rank / p-value — is deterministic.
    """

    pivots: Dict[str, pd.DataFrame]
    specs: List[Any]
    outcome: str
    all_periods: List[Any]
    pre_periods: List[Any]
    post_periods: List[Any]
    donor_ids: List[Any]
    # The treated unit's reportably-weighted donor support (donor ids with weight above
    # the 1e-6 interpretability floor), FROZEN at fit time and ordered by donor_ids.
    # leave_one_out() iterates this immutable list — NOT the mutable, presentation-level
    # results.donor_weights dict — so post-fit mutation cannot change which donors are
    # dropped, and the robustness result depends only on the fit.
    weighted_donor_ids: List[Any]
    treated_id: Any
    standardize: str
    v_method: str
    custom_v: Optional[Any]
    n_starts: int
    seed: Optional[int]
    optimizer_options: Optional[Dict[str, Any]]
    # Training/validation split index for v_method="cv" (positional into pre_periods);
    # None → len(pre_periods)//2 default. Carried so in-space/LOO/in-time placebo refits
    # reproduce the same CV split as the treated fit.
    v_cv_t0: Optional[int]
    # The exact predictor matrices + diagonal V that produced the treated unit's FINAL
    # donor weights, in the space the inner solve used (standardized for nested/custom,
    # raw for inverse_variance, validation-window standardized for cv). Held FIXED (no
    # re-search) by the ADH-2015 §4 regression_weights() / sparse_synthetic_control()
    # diagnostics. Optional + nulled in _truncate_snapshot_in_time (a backdated in-time
    # snapshot must never pair these full-pre matrices with truncated specs). fit_X1s is
    # (k,), fit_X0s is (k, J), fit_v is (k,).
    fit_X1s: Optional[np.ndarray] = None
    fit_X0s: Optional[np.ndarray] = None
    fit_v: Optional[np.ndarray] = None


def _empty_confidence_set_text(family: str, gamma: float) -> str:
    """Why a Firpo-Possebom confidence set is empty (warning, summary, DiagnosticReport)."""
    return f"no {family} effect examined has p > gamma={gamma:.3g}"


def _require_finite_bounds_width(bounds: Any) -> None:
    """Reject a ``(lo, hi)`` whose width overflows float64 (``linspace`` would yield NaN)."""
    with np.errstate(over="ignore"):
        width = np.float64(bounds[1]) - np.float64(bounds[0])
    if not np.isfinite(width):
        raise ValueError(
            f"bounds must have a finite width (hi - lo overflows float64), got {bounds!r}"
        )


def _validate_conformal_bounds(
    bounds: Optional[Tuple[float, float]], n_grid: int
) -> Optional[np.ndarray]:
    """Validate an optional ``(lo, hi)`` conformal-CI grid; return the ``linspace`` grid (or None for auto)."""
    if bounds is None:
        return None
    if (
        not isinstance(bounds, (tuple, list, np.ndarray))
        or len(bounds) != 2
        or not all(isinstance(b, (int, float, np.integer, np.floating)) for b in bounds)
        or not all(np.isfinite(float(b)) for b in bounds)
    ):
        raise ValueError(f"bounds must be a finite (lo, hi) pair, got {bounds!r}")
    if float(bounds[1]) <= float(bounds[0]):
        raise ValueError(f"bounds must satisfy hi > lo, got {bounds!r}")
    _require_finite_bounds_width(bounds)
    return np.linspace(float(bounds[0]), float(bounds[1]), int(n_grid))


def _warn_conformal_ci_status(res: Dict[str, Any], method_name: str) -> None:
    """Emit the standard conformal-CI status warning (empty / grid-limited / non-contiguous)."""
    status = res["status"]
    if status == "empty":
        warnings.warn(
            f"{method_name}: confidence interval is empty (every candidate evaluated is "
            "rejected at this alpha); endpoints are NaN.",
            UserWarning,
            stacklevel=3,
        )
    elif status == "grid_limited":
        warnings.warn(
            f"{method_name}: the accepted set reaches the edge of the scanned range, so the "
            "interval may extend beyond it (grid-limited). With explicit bounds=, pass a "
            "(lo, hi) wide enough to contain the set; on the automatic range this means an "
            "edge candidate's proxy fit did not converge (see n_grid_nonconverged).",
            UserWarning,
            stacklevel=3,
        )
    elif not res["contiguous"]:
        warnings.warn(
            f"{method_name}: the accepted set is non-contiguous; [lower, upper] is the hull. "
            "Inspect get_conformal_grid_df().",
            UserWarning,
            stacklevel=3,
        )


@dataclass
class SyntheticControlResults(BaseResults):
    """
    Results from a classic Synthetic Control Method (SCM) estimation.

    Implements Abadie, Diamond & Hainmueller (2010), "Synthetic Control Methods
    for Comparative Case Studies." A single treated unit's counterfactual is the
    convex combination ``Σ_j w_j · Y_jt`` of donor units chosen to match the
    treated unit's pre-period outcomes and predictors; the treatment effect path
    is the gap ``α̂_1t = Y_1t − Σ_j w_j · Y_jt`` over the post periods.

    Attributes
    ----------
    att : float
        Average post-period gap (the reported point estimate). The per-period
        gaps are in ``gap_path``.
    se : float
        Always NaN — classic SCM has no analytical standard error (inference is
        permutation/placebo based; see Abadie-Diamond-Hainmueller 2010 §2.4).
    t_stat, p_value : float
        Always NaN (no analytical SE).
    conf_int : tuple[float, float]
        Always (NaN, NaN) (no analytical SE).
    n_obs : int
        Number of observations (treated + donor rows over all periods) used.
    n_donors : int
        Number of donor units in the (post-filter) donor pool.
    n_pre_periods : int
        Number of pre-treatment periods.
    n_post_periods : int
        Number of post-treatment periods.
    donor_weights : dict
        Mapping ``{donor_unit_id: weight}`` on the unit simplex. Weights below
        the interpretability floor (1e-6) are dropped.
    v_weights : dict
        Mapping ``{predictor_label: v}`` — the diagonal predictor-importance
        matrix V, trace-normalized to sum to 1. On the degenerate **single-donor**
        path (one donor forces ``w=[1]``) V is unidentified — every V yields the same
        synthetic — so ``v_weights`` is **uniform** for every ``v_method`` (including
        ``cv`` / ``inverse_variance``), with a ``UserWarning`` emitted at fit time.
    predictor_balance : pandas.DataFrame
        Predictor-balance table: for each predictor, the treated value, the
        synthetic value (donor-weighted), and the donor-pool mean. Under
        ``v_method="cv"`` the reported ``donor_weights`` come from the ADH-2015 step-4
        refit on the **validation-window** re-aggregated predictors, so the ``treated`` /
        ``synthetic`` / ``donor_mean`` values are reported on that same validation-window
        basis (each spec re-aggregated over ``pre[v_cv_t0:]``) — the row's ``predictor``
        label remains the full spec identity, so it stays aligned with ``v_weights``. For
        every other ``v_method`` the values are the full-pre-period predictor aggregates.
    gap_path : dict
        Mapping ``{period: gap}`` for ALL periods (pre periods carry the fit
        residual used for ``pre_rmspe``; post periods carry the effect path).
    pre_rmspe : float
        Root mean squared prediction error over the pre-treatment periods (the
        primary fit diagnostic).
    mspe_v : float, optional
        The outer-objective value of the selected ``V``: the **pre-period** outcome
        MSPE of ``W*(V*)`` under ``v_method="nested"``, or the held-out
        **validation-window** outcome MSPE under ``v_method="cv"`` (the CV selection
        criterion). None when there is no outer search — the ``v_method="custom"``
        and ``"inverse_variance"`` paths and the degenerate single-donor path. Not
        comparable across ``v_method`` values (different objective windows).
    treated_unit : Any
        The treated unit's identifier.
    pre_periods, post_periods : list
        Calendar-sorted pre / post period values.
    v_method : str
        ``"nested"`` (data-driven V), ``"custom"`` (user-supplied V), ``"cv"``
        (out-of-sample cross-validation V), or ``"inverse_variance"`` (closed-form
        ``1/Var(X)`` V).
    v_cv_t0 : int, optional
        The training/validation split index actually used under ``v_method="cv"``
        (the resolved value — equals ``n_pre_periods // 2`` when the constructor's
        ``v_cv_t0`` was None). None for every other ``v_method``. Survives pickling.
    standardize : str
        ``"std"`` (per-row SD scaling) or ``"none"``.
    alpha : float
        Significance level recorded at fit time for signature uniformity.
        Placebo and test-inversion entry points take their own independent
        ``gamma``/``alpha`` arguments; this field feeds only
        ``is_significant`` (always False here, since the Wald fields are
        NaN by design).
    rmspe_ratio : float
        The treated unit's post/pre RMSPE ratio = ``sqrt(MSPE_post / MSPE_pre)`` —
        the in-space placebo test statistic (ADH 2010 §2.4), computed at fit time.
    placebo_p_value : float
        In-space placebo permutation p-value (``rank / (n_placebos + 1)``), NaN
        until :meth:`in_space_placebo` is run. SEPARATE from the (always-NaN)
        analytical ``p_value``; ``is_significant`` stays bound to ``p_value``.
    n_placebos, n_failed, n_infeasible : int
        Donor placebos that entered the permutation reference set / were excluded
        for solver non-convergence / were excluded as structurally infeasible (under
        ``v_method="cv"``, a re-aggregated window with no cross-donor variation once
        that donor is pseudo-treated). All 0 until :meth:`in_space_placebo` is run.
        ``n_infeasible`` mirrors the split :meth:`in_time_placebo` already reports; the
        permutation ``placebo_p_value`` uses only the ``n_placebos`` that entered the
        rank, so it is unaffected by how the excluded remainder is attributed.
    survey_metadata : Any, optional
        Reserved; always None.

    Significance for classic SCM comes from :meth:`in_space_placebo` (opt-in
    in-space placebo permutation inference); :meth:`get_placebo_df` returns the
    per-unit RMSPE-ratio table used for the rank.
    """

    att: float
    se: float
    t_stat: float
    p_value: float
    conf_int: Tuple[float, float]
    n_obs: int
    n_donors: int
    n_pre_periods: int
    n_post_periods: int
    donor_weights: Dict[Any, float]
    v_weights: Dict[str, float]
    predictor_balance: pd.DataFrame
    gap_path: Dict[Any, float]
    pre_rmspe: float
    treated_unit: Any
    pre_periods: List[Any]
    post_periods: List[Any]
    v_method: str
    standardize: str
    alpha: float = 0.05
    mspe_v: Optional[float] = None
    v_cv_t0: Optional[int] = None
    survey_metadata: Optional[Any] = field(default=None)
    # In-space placebo permutation inference (Abadie-Diamond-Hainmueller 2010
    # Section 2.4), populated by ``in_space_placebo()``. ``rmspe_ratio`` (the
    # treated unit's post/pre RMSPE ratio) is computed at fit time; the rest stay
    # at their no-inference defaults until a placebo run. NOTE: the permutation
    # ``placebo_p_value`` is deliberately SEPARATE from ``p_value`` (which stays
    # NaN) — it is not an analytical p-value, has no SE / t-stat, and does not
    # flow through ``safe_inference``. ``is_significant`` likewise stays bound to
    # the (NaN) ``p_value``, NOT ``placebo_p_value``.
    placebo_p_value: float = np.nan
    rmspe_ratio: float = np.nan
    n_placebos: int = 0
    n_failed: int = 0
    # Donor placebos excluded as STRUCTURALLY infeasible (distinct from n_failed's solver
    # non-convergence): under v_method="cv", pseudo-treating a donor can leave a
    # re-aggregated CV window with no cross-donor variation, so the weights are
    # unidentified. 0 until in_space_placebo() runs. Mirrors the split in_time_placebo
    # reports via _in_time_n_infeasible. Excluded from the permutation rank just like
    # n_failed, so placebo_p_value is unaffected by the attribution.
    n_infeasible: int = 0
    # Confidence set for the treatment-effect path by test inversion (Firpo & Possebom
    # 2018, "Synthetic Control Method: Inference, Sensitivity Analysis and Confidence
    # Sets," J. Causal Inference 6(2), §4), populated by ``confidence_set()``. A small
    # summary dict ``{family, parameter, gamma, lower, upper, contiguous, boundary,
    # point_estimate, n_grid, n_placebos, status}``; None until ``confidence_set()`` runs.
    # DELIBERATELY SEPARATE from the always-NaN analytical ``conf_int`` (the Wald interval
    # classic SCM does not have): this is a PERMUTATION set at level ``1-gamma`` (with
    # ``gamma`` granular in ``1/(J+1)``), and may be a set / unbounded / non-contiguous —
    # mirrors how ``placebo_p_value`` is kept distinct from the (NaN) ``p_value``.
    effect_confidence_set: Optional[Dict[str, Any]] = None

    def __post_init__(self) -> None:
        # Internal state set per instance by ``fit()`` / ``in_space_placebo()``.
        # Declared here (not as dataclass fields) so ``dataclasses.fields()`` /
        # ``dataclasses.asdict()`` cannot reach the retained panel state.
        # ``_fit_snapshot`` (full panel) and ``_placebo_gaps`` (per-unit gap paths)
        # are panel-derived and nulled on pickle by ``__getstate__``; ``_placebo_df``
        # holds the small per-unit aggregate table returned by ``get_placebo_df()``.
        self._fit_snapshot: Optional[_SyntheticControlFitSnapshot] = None
        self._placebo_gaps: Optional[Dict[Any, Dict[Any, float]]] = None
        self._placebo_df: Optional[pd.DataFrame] = None
        # Whether the treated unit's own fit converged (inner weight solve and outer V search).
        # in_space_placebo() fails closed when this is False: a truncated treated
        # fit makes the ranked statistic (rmspe_ratio) not a valid SCM optimum.
        self._fit_converged: bool = True
        # Explicit reason an in-space placebo run was infeasible/absent, set by
        # in_space_placebo(). summary() / _scm_native render THIS instead of
        # reconstructing the cause from counts — n_placebos/n_failed alone cannot
        # tell a non-converged treated fit ("treated_fit_nonconverged", n_failed=0)
        # apart from too few donors ("too_few_donors", also n_failed=0). Values:
        # None (not run), "ran", "treated_fit_nonconverged", "too_few_donors",
        # "all_placebos_failed" (every excluded donor was a solver non-convergence),
        # "all_placebos_infeasible" (every excluded donor was structurally infeasible),
        # "all_placebos_unusable" (a MIX of failed + infeasible with none usable) —
        # mirrors the in_time_placebo split. A small string, so it survives pickling.
        self._placebo_status: Optional[str] = None
        # Per-unit floored pre-period denominators (treated + each converged placebo),
        # captured by in_space_placebo() so the sharp-null test inversion
        # (test_sharp_null / confidence_set, Firpo & Possebom 2018) re-ranks against the
        # SAME denominators the placebo run used (the test_sharp_null(0) == placebo_p_value
        # anchor). Each value uses that unit's OWN pre-outcome scale; the pre window is
        # f-free so the denominator is grid-invariant. Small dict → survives pickling.
        self._placebo_pre_denoms: Optional[Dict[Any, float]] = None
        # Each converged placebo's weight w_j1 on the real treated unit (which is in every
        # placebo's donor pool), captured by in_space_placebo() so the sharp-null re-ranking
        # can use the treated unit's untreated outcome Y_1 - f inside each placebo's
        # synthetic control. Small dict → survives pickling.
        self._placebo_treated_weights: Optional[Dict[Any, float]] = None

        # --- ADH 2015 §4 robustness diagnostics (opt-in, populated by ---
        # --- leave_one_out() / in_time_placebo()). Same panel-vs-scalar split as ---
        # --- the in-space placebo: the small per-row tables (_loo_df / _in_time_df), ---
        # --- scalar summaries and status strings survive pickling; the per-refit ---
        # --- gap-path dicts (_loo_gaps / _in_time_gaps) are panel-derived and nulled ---
        # --- by __getstate__. analytical se/t/p/ci stay NaN throughout.
        self._loo_df: Optional[pd.DataFrame] = None
        self._loo_gaps: Optional[Dict[Any, Dict[Any, float]]] = None
        # Reason a leave-one-out run was infeasible/absent. Values: None (not run),
        # "ran", "treated_fit_nonconverged", "too_few_donors", "all_refits_failed"
        # (all excluded drops were solver non-convergences), "all_refits_infeasible"
        # (all excluded drops were structurally infeasible), "all_refits_unusable" (a
        # MIX with none usable) — mirrors the in_time_placebo split.
        self._loo_status: Optional[str] = None
        # (min, max) ATT across the successful leave-one-out refits (the absolute
        # spread of counterfactual ATTs); None until run.
        self._loo_att_range: Optional[Tuple[float, float]] = None
        # The headline single-donor-dependence number: max |att_loo - baseline_att|
        # over the successful drops. Baseline-RELATIVE, so a uniform shift of every
        # drop away from the baseline is NOT masked the way a narrow raw att_range
        # would be. None until run.
        self._loo_max_abs_delta_att: Optional[float] = None
        self._loo_n_failed: int = 0
        # Leave-one-out drops excluded as STRUCTURALLY infeasible (cv donor-pool
        # indistinguishability), distinct from _loo_n_failed's solver non-convergence.
        # Mirrors _in_time_n_infeasible. 0 until leave_one_out() runs.
        self._loo_n_infeasible: int = 0
        self._in_time_df: Optional[pd.DataFrame] = None
        self._in_time_gaps: Optional[Dict[Any, Dict[Any, float]]] = None
        # Reason an in-time placebo run was infeasible/absent. Values: None (not run),
        # "ran", "treated_fit_nonconverged", "too_few_pre_periods",
        # "all_dates_infeasible", "all_dates_failed", "all_dates_unusable" (a mix of
        # failed + infeasible dates with none usable).
        self._in_time_status: Optional[str] = None
        self._in_time_n_failed: int = 0
        # Number of placebo dates that were dimensionally infeasible (too few pre-fake
        # periods, all predictors dropped, or a zero-mass surviving custom_v). Surfaced
        # alongside _in_time_n_failed so a mixed no-success run reports an accurate mix.
        self._in_time_n_infeasible: int = 0
        # Firpo & Possebom (2018) §4 test-inversion confidence set (opt-in, populated by
        # confidence_set()). The grid table {param, p_value, in_set} is small / NOT
        # panel-derived, so it survives pickling by default (NOT nulled by __getstate__);
        # the public ``effect_confidence_set`` summary dataclass field likewise survives.
        self._confidence_set_df: Optional[pd.DataFrame] = None

        # --- Chernozhukov-Wüthrich-Zhu (2021) conformal inference (opt-in, populated by ---
        # --- conformal_test() / conformal_confidence_intervals() / conformal_average_effect()). ---
        # The public ``conformal_inference`` summary dict + the small ``_conformal_ci_df``
        # (pointwise CI table) and ``_conformal_grid_df`` (inversion grid) are NOT
        # panel-derived, so they survive pickling (NOT nulled by __getstate__). The
        # conformal layer reads the donor outcome panel from ``_fit_snapshot`` (already
        # nulled on pickle), so an unpickled result fails closed in those methods. The
        # analytical ``se``/``t_stat``/``p_value``/``conf_int`` stay NaN — the conformal
        # p-value / CI is a separate permutation object (mirrors ``effect_confidence_set``).
        self.conformal_inference: Optional[Dict[str, Any]] = None
        self._conformal_ci_df: Optional[pd.DataFrame] = None
        self._conformal_grid_df: Optional[pd.DataFrame] = None

        # --- ADH 2015 §4 "tail" diagnostics (opt-in, populated by regression_weights() / ---
        # --- sparse_synthetic_control()). Both read the fit snapshot's captured (X1s, X0s, V) ---
        # --- triple; an unpickled result (snapshot nulled) fails closed in those methods. The ---
        # --- small summary tables survive pickling; the per-size sparse gap paths ---
        # --- (_sparse_gaps) are panel-derived and nulled by __getstate__. analytical ---
        # --- se/t/p/ci stay NaN throughout.
        # Regression-weight extrapolation diagnostic:
        self._regw_df: Optional[pd.DataFrame] = None
        # Status: None (not run), "ran", "treated_fit_nonconverged", "too_few_donors".
        self._regw_status: Optional[str] = None
        # True if the intercept-augmented predictor matrix was not full ROW rank (a min-norm
        # W^reg is reported; the sum-to-1 property then need not hold — see _regw_weight_sum).
        self._regw_rank_deficient: bool = False
        # Number of donors whose implied regression weight falls outside [0, 1] — the
        # extrapolation signal (regression weights are unrestricted, unlike the SC simplex).
        self._regw_n_extrapolating: int = 0
        # Σ W^reg — a numerical self-check: ~1 under full row rank (the intercept forces
        # ι'W^reg = 1), may deviate from 1 when _regw_rank_deficient. None until run.
        self._regw_weight_sum: Optional[float] = None
        # Sparse-SC subset search:
        self._sparse_df: Optional[pd.DataFrame] = None
        # Status: None (not run), "ran", "treated_fit_nonconverged", "too_few_donors".
        self._sparse_status: Optional[str] = None
        # Headline: max |att_sparse - baseline_att| over the searched sizes. None until run.
        self._sparse_max_abs_delta_att: Optional[float] = None
        # Per-size winning gap paths {size: {period: gap}} for the overlay plot; panel-
        # derived, nulled by __getstate__.
        self._sparse_gaps: Optional[Dict[int, Dict[Any, float]]] = None

    def __getstate__(self) -> Dict[str, Any]:
        """Exclude panel-derived internal state from pickling.

        ``_fit_snapshot`` retains the full treated+donor panel and ``_placebo_gaps``
        the per-unit gap paths — both panel-derived, a privacy/size hazard if the
        pickle is sent elsewhere. The scalar placebo fields (``placebo_p_value``,
        ``rmspe_ratio``, ``n_placebos``, ``n_failed``, ``n_infeasible``) and the small
        ``_placebo_df`` aggregate table survive. An unpickled result keeps all public
        fields; a diagnostic call that needs the snapshot (``in_space_placebo``) then
        raises a ValueError directing the user to re-fit. Mirrors ``SyntheticDiDResults``.
        """
        state = self.__dict__.copy()
        state["_fit_snapshot"] = None
        state["_placebo_gaps"] = None
        # ADH-2015 diagnostic gap paths are panel-derived (same hazard as
        # _placebo_gaps); the small _loo_df / _in_time_df tables + scalar summaries
        # survive so a round-tripped result still reports the diagnostic, but the
        # overlay gap accessors raise (re-fit to recompute).
        state["_loo_gaps"] = None
        state["_in_time_gaps"] = None
        # Sparse-SC per-size winning gap paths are panel-derived (same hazard); the small
        # _sparse_df / _regw_df summary tables survive so a round-tripped result still
        # reports the diagnostic, but get_sparse_synthetic_control_gaps() raises (re-fit).
        state["_sparse_gaps"] = None
        return state

    def __setstate__(self, state: Dict[str, Any]) -> None:
        """Restore pickled state, backfilling scalar diagnostic fields added later.

        Unpickling bypasses ``__init__`` / ``__post_init__``, so a pickle written by an
        OLDER version (before ``n_infeasible`` / ``_loo_n_infeasible`` existed) would
        otherwise leave those attributes unset and make ``summary()`` / ``to_dict()`` /
        ``DiagnosticReport`` raise ``AttributeError``. Default any missing counter to 0
        (the "no infeasible refits recorded" state) so a legacy result reports cleanly.
        """
        self.__dict__.update(state)
        for _attr, _default in (
            ("n_infeasible", 0),
            ("_loo_n_infeasible", 0),
            # ADH-2015 §4 tail diagnostics (added later): default so a pre-feature pickle
            # does not AttributeError in the accessors / DiagnosticReport.
            ("_regw_df", None),
            ("_regw_status", None),
            ("_regw_rank_deficient", False),
            ("_regw_n_extrapolating", 0),
            ("_regw_weight_sum", None),
            ("_sparse_df", None),
            ("_sparse_status", None),
            ("_sparse_max_abs_delta_att", None),
            ("_sparse_gaps", None),
        ):
            if not hasattr(self, _attr):
                setattr(self, _attr, _default)

    def __repr__(self) -> str:
        """Concise string representation."""
        return (
            f"SyntheticControlResults(ATT={self.att:.4f}, "
            f"pre_RMSPE={self.pre_rmspe:.4f}, "
            f"n_donors={self.n_donors}, "
            f"v_method={self.v_method!r})"
        )

    @property
    def coef_var(self) -> float:
        """Coefficient of variation: SE / abs(ATT). NaN here (SE is always NaN)."""
        if not (np.isfinite(self.se) and self.se >= 0):
            return np.nan
        if not np.isfinite(self.att) or self.att == 0:
            return np.nan
        return self.se / abs(self.att)

    @property
    def is_significant(self) -> bool:
        """Always False — classic SCM produces no analytical p-value."""
        return bool(np.isfinite(self.p_value) and self.p_value < self.alpha)

    @property
    def significance_stars(self) -> str:
        """Significance stars based on p-value (empty here — p_value is NaN)."""
        return _get_significance_stars(self.p_value)

    def summary(self, alpha: Optional[float] = None) -> str:
        """
        Generate a formatted summary of the estimation results.

        Parameters
        ----------
        alpha : float, optional
            Accepted for signature uniformity; must equal the stored fit
            ``alpha`` (None = fit alpha) or ValueError is raised. This
            summary reports no alpha-based interval (the Wald inference
            fields are NaN by design); the displayed confidence set is
            keyed on its own stored ``gamma``.

        Returns
        -------
        str
            Formatted summary table.
        """
        # Tailored message: this class stores NO alpha-based interval (Wald
        # fields NaN by design; the confidence set is gamma-keyed), so the
        # shared messages' "stores intervals computed at alpha=..." would be
        # factually wrong here.
        alpha = _require_fit_alpha(
            alpha,
            self.alpha,
            message=(
                "This summary reports no alpha-based interval (Wald inference "
                "fields are NaN by design; the displayed confidence set uses "
                "its own stored gamma) and never recomputes stored inference "
                "(requested alpha={alpha}, fit alpha={fit_alpha})."
            ),
        )

        n_top = min(5, len(self.donor_weights))
        top_donors = sorted(self.donor_weights.items(), key=lambda kv: kv[1], reverse=True)[:n_top]

        lines = [
            "=" * 75,
            "Synthetic Control Method (SCM) Estimation Results".center(75),
            "Abadie, Diamond & Hainmueller (2010)".center(75),
            "=" * 75,
            "",
            f"{'Observations:':<28} {self.n_obs:>10}",
            f"{'Donor units:':<28} {self.n_donors:>10}",
            f"{'Pre-treatment periods:':<28} {self.n_pre_periods:>10}",
            f"{'Post-treatment periods:':<28} {self.n_post_periods:>10}",
            f"{'Treated unit:':<28} {str(self.treated_unit):>10}",
            "",
            "-" * 75,
            "Fit Diagnostics".center(75),
            "-" * 75,
            f"{'Pre-treatment RMSPE:':<28} {self.pre_rmspe:>10.4f}",
            f"{'V selection:':<28} {self.v_method:>10}",
            f"{'Standardization:':<28} {self.standardize:>10}",
        ]
        if self.mspe_v is not None and np.isfinite(self.mspe_v):
            # Under cv, mspe_v is the held-out VALIDATION-window MSPE (the CV selection
            # criterion), not the pre-period objective minimized on the nested path.
            _mspe_label = "Validation MSPE:" if self.v_method == "cv" else "Outer-objective MSPE:"
            lines.append(f"{_mspe_label:<28} {self.mspe_v:>10.6f}")
        if self.v_method == "cv" and self.v_cv_t0 is not None:
            lines.append(f"{'CV train/val split (t0):':<28} {self.v_cv_t0:>10d}")

        if self.survey_metadata is not None:
            lines.extend(_format_survey_block(self.survey_metadata, 75))

        lines.extend(
            [
                "",
                "-" * 75,
                f"{'Top donor weights (w_j)':<40}",
                "-" * 75,
            ]
        )
        for unit_id, w in top_donors:
            lines.append(f"{'  ' + str(unit_id):<40} {w:>10.4f}")

        lines.extend(
            [
                "",
                "-" * 75,
                f"{'Parameter':<15} {'Estimate':>12} {'Std. Err.':>12} "
                f"{'t-stat':>10} {'P>|t|':>10}",
                "-" * 75,
                f"{'ATT (avg gap)':<15} {self.att:>12.4f} {'n/a':>12} " f"{'n/a':>10} {'n/a':>10}",
                "-" * 75,
                "",
            ]
        )
        # Test-inversion confidence set (Firpo & Possebom 2018, §4), if computed. Like the
        # placebo p-value this is permutation-based; the analytical conf_int stays n/a.
        ecs = self.effect_confidence_set
        if ecs is not None:
            fam = ecs["family"]
            param = ecs["parameter"]
            conf_pct = 100.0 * (1.0 - ecs["gamma"])
            lines.append(
                f"Confidence set by test inversion (Firpo-Possebom 2018; {fam} effect "
                f"f(t), parameter {param}):"
            )
            if ecs["status"] == "ran":
                note = "" if ecs["contiguous"] else "  (non-contiguous; [lower, upper] hull)"
                lines.append(
                    f"  {conf_pct:.1f}% set:".ljust(34)
                    + f"[{ecs['lower']:.4f}, {ecs['upper']:.4f}]{note}"
                )
            elif ecs["status"] == "unbounded":
                tail = (
                    " and NON-CONTIGUOUS (hull shown; see get_confidence_set_df())"
                    if not ecs["contiguous"]
                    else ""
                )
                lines.append(
                    "  Unbounded (gamma below the 1/(J+1) granularity, or p stays above "
                    f"gamma however large the effect){tail}."
                )
            else:  # "empty"
                lines.append(
                    "  Empty: " + _empty_confidence_set_text(ecs["family"], ecs["gamma"]) + "."
                )
            lines.extend(
                [
                    "(Permutation-based; the analytical conf_int above stays n/a.)",
                    "-" * 75,
                    "",
                ]
            )
        # Three states: (1) placebo never run -> point to in_space_placebo();
        # (2) run with a valid reference set -> show the permutation p-value;
        # (3) run but infeasible (no placebo entered the rank, e.g. J<2 or all
        # donors failed) -> say so explicitly rather than implying it was not run.
        # ``_placebo_df is not None`` is the "attempted" signal (survives pickling).
        placebo_attempted = self._placebo_df is not None
        if placebo_attempted and np.isfinite(self.placebo_p_value):
            # The classic analytical fields above stay n/a (no SE); this is the
            # permutation p-value of the post/pre RMSPE ratio, p = rank/(n_placebos+1).
            # Excluded donors split into solver failures + structural cv infeasibilities;
            # show the breakdown when any donor was infeasible so the two are not conflated.
            n_excluded = self.n_failed + self.n_infeasible
            if n_excluded and self.n_infeasible:
                excluded_suffix = (
                    f"  ({n_excluded} excluded: {self.n_failed} failed, "
                    f"{self.n_infeasible} infeasible)"
                )
            elif n_excluded:
                excluded_suffix = f"  ({n_excluded} excluded)"
            else:
                excluded_suffix = ""
            lines.extend(
                [
                    "In-space placebo permutation inference "
                    "(Abadie-Diamond-Hainmueller 2010, Section 2.4):",
                    f"{'  RMSPE ratio (post/pre):':<34} {self.rmspe_ratio:>10.4f}",
                    f"{'  Permutation p-value:':<34} {self.placebo_p_value:>10.4f}",
                    f"{'  Placebos in reference set:':<34} {self.n_placebos:>10d}"
                    + excluded_suffix,
                    "",
                    "(Analytical SE is still undefined for classic SCM; the "
                    "p-value above is permutation-based.)",
                    "=" * 75,
                ]
            )
        elif placebo_attempted:
            # Render the SPECIFIC reason recorded by in_space_placebo(); the count
            # fields (n_placebos=0, n_failed=0) cannot tell a non-converged treated
            # fit apart from too-few-donors, so do not reconstruct it from counts.
            status = getattr(self, "_placebo_status", None)
            if status == "treated_fit_nonconverged":
                reason = [
                    "In-space placebo was skipped: the treated unit's own SCM fit "
                    "did not converge at fit time (the outer V search, or the inner",
                    "weight solve's step guard), so its RMSPE ratio is not a valid "
                    "optimum to rank against placebos. placebo_p_value is undefined",
                    "— for an outer V search, re-fit with a larger "
                    "optimizer_options['maxiter'] / more n_starts.",
                ]
            elif status == "too_few_donors":
                reason = [
                    "In-space placebo inference requires at least 2 donors (with one, the "
                    "treated unit and the donor are each other's synthetic control); too few were",
                    "available. placebo_p_value is undefined. Inspect " "get_placebo_df().",
                ]
            elif status == "all_placebos_infeasible":
                reason = [
                    "In-space placebo permutation inference was attempted but every "
                    "donor refit was structurally infeasible",
                    f"({self.n_infeasible} of {self.n_donors}; under v_method='cv' the "
                    "pseudo-treated donor pool is indistinguishable in a",
                    "re-aggregated CV window). placebo_p_value is undefined — adjust the "
                    "predictors / v_cv_t0 / donor pool. Inspect get_placebo_df().",
                ]
            elif status == "all_placebos_unusable":
                reason = [
                    "In-space placebo permutation inference was attempted but no donor "
                    "refit was usable",
                    f"({self.n_failed} failed to converge, {self.n_infeasible} "
                    "structurally infeasible under v_method='cv').",
                    "placebo_p_value is undefined. Inspect get_placebo_df().",
                ]
            else:  # "all_placebos_failed" (or a legacy unpickle without the status)
                reason = [
                    "In-space placebo permutation inference was attempted but "
                    "produced no valid reference set",
                    f"(0 placebos entered the rank; {self.n_failed} failed to "
                    "converge). placebo_p_value is undefined — all donor refits",
                    "failed. Inspect get_placebo_df().",
                ]
            lines.extend([*reason, "=" * 75])
        else:
            lines.extend(
                [
                    "Inference: classic SCM has no analytical standard error.",
                    "Run in_space_placebo() for in-space permutation inference",
                    "(Abadie-Diamond-Hainmueller 2010, Section 2.4).",
                    "=" * 75,
                ]
            )

        return "\n".join(lines)

    def print_summary(self, alpha: Optional[float] = None) -> None:
        """Print the summary to stdout."""
        print(self.summary(alpha))

    def to_dict(self) -> Dict[str, Any]:
        """
        Convert scalar results to a dictionary.

        Returns
        -------
        Dict[str, Any]
            Dictionary of the scalar estimation results (weights/balance/gaps
            are available via the ``get_*_df`` accessors).
        """
        result = {
            "att": self.att,
            "se": self.se,
            "t_stat": self.t_stat,
            "p_value": self.p_value,
            "conf_int_lower": self.conf_int[0],
            "conf_int_upper": self.conf_int[1],
            "n_obs": self.n_obs,
            "n_donors": self.n_donors,
            "n_pre_periods": self.n_pre_periods,
            "n_post_periods": self.n_post_periods,
            "pre_rmspe": self.pre_rmspe,
            "mspe_v": self.mspe_v,
            "treated_unit": self.treated_unit,
            "v_method": self.v_method,
            "v_cv_t0": self.v_cv_t0,
            "standardize": self.standardize,
            # In-space placebo permutation inference. rmspe_ratio is set at fit;
            # placebo_p_value / n_placebos / n_failed / n_infeasible stay at their
            # no-inference defaults (NaN / 0) until in_space_placebo() runs.
            "rmspe_ratio": self.rmspe_ratio,
            "placebo_p_value": self.placebo_p_value,
            "n_placebos": self.n_placebos,
            "n_failed": self.n_failed,
            "n_infeasible": self.n_infeasible,
        }
        # Test-inversion confidence set (Firpo & Possebom 2018), flattened to scalars so
        # to_dataframe() stays a single row of scalars; all None until confidence_set()
        # runs. The analytical conf_int_lower/upper above stay NaN (no Wald interval).
        ecs = self.effect_confidence_set
        result["effect_ci_family"] = ecs["family"] if ecs else None
        result["effect_ci_parameter"] = ecs["parameter"] if ecs else None
        result["effect_ci_gamma"] = ecs["gamma"] if ecs else None
        result["effect_ci_lower"] = ecs["lower"] if ecs else None
        result["effect_ci_upper"] = ecs["upper"] if ecs else None
        result["effect_ci_contiguous"] = ecs["contiguous"] if ecs else None
        result["effect_ci_status"] = ecs["status"] if ecs else None
        if self.survey_metadata is not None:
            sm = self.survey_metadata
            result["weight_type"] = sm.weight_type
            result["effective_n"] = sm.effective_n
            result["design_effect"] = sm.design_effect
        return result

    def to_dataframe(self) -> pd.DataFrame:
        """Convert scalar results to a single-row pandas DataFrame."""
        return pd.DataFrame([self.to_dict()])

    def get_gap_df(self) -> pd.DataFrame:
        """
        Get the gap (effect) path as a DataFrame, in calendar order.

        Rebuilt period-keyed from ``gap_path`` using the canonical
        ``pre_periods + post_periods`` order so the row order is independent of
        any dict-insertion order. Columns: ``period``, ``gap``, ``phase``.

        Returns
        -------
        pandas.DataFrame
        """
        rows = []
        for period in list(self.pre_periods) + list(self.post_periods):
            if period in self.gap_path:
                phase = "post" if period in self.post_periods else "pre"
                rows.append({"period": period, "gap": self.gap_path[period], "phase": phase})
        return pd.DataFrame(rows, columns=["period", "gap", "phase"])

    def get_weights_df(self) -> pd.DataFrame:
        """
        Get donor weights as a DataFrame, sorted by weight descending.

        Returns
        -------
        pandas.DataFrame
            Columns: ``unit``, ``weight``.
        """
        items = sorted(self.donor_weights.items(), key=lambda kv: kv[1], reverse=True)
        return pd.DataFrame(
            [{"unit": unit, "weight": w} for unit, w in items],
            columns=["unit", "weight"],
        )

    _PLACEBO_COLS = ["unit", "pre_mspe", "post_mspe", "rmspe_ratio", "is_treated", "status"]

    def get_placebo_df(self) -> pd.DataFrame:
        """
        Get the in-space placebo distribution as a DataFrame (one row per unit).

        This is a per-unit SUMMARY table (one row per unit), enough to reproduce
        the permutation rank and a ratio-distribution plot — NOT the per-period
        placebo gap paths needed for the classic "spaghetti" plot (those are
        retained internally on ``_placebo_gaps`` for the successful placebos).
        Columns: ``unit``, ``pre_mspe``, ``post_mspe``, ``rmspe_ratio``,
        ``is_treated``, ``status`` (``"treated"`` / ``"placebo"`` / ``"failed"``).
        The treated unit is always present as a single ``is_treated=True,
        status="treated"`` row (its ratio is the original J-donor fit). After a
        placebo run **that produced a reference set** (``>= 2`` donors AND a
        converged treated fit), the table has ``n_donors + 1`` rows — every donor
        appears, including those whose refit did not converge (``status="failed"``
        with NaN metrics, excluded from the rank). In the degenerate / fail-closed
        cases (fewer than 2 donors, or a treated fit that did not converge) the
        placebo loop does not run, so only the treated row is returned.

        Populated by :meth:`in_space_placebo`; the summary table is retained on
        pickling, so it is still returned after a round-trip. Before any placebo
        run — including on an unpickled result that never ran one — only the
        treated row is returned.

        Returns
        -------
        pandas.DataFrame
        """
        if self._placebo_df is not None:
            return self._placebo_df.copy()
        from diff_diff.synthetic_control import _mspe

        pre = _mspe(self.gap_path, self.pre_periods)
        post = _mspe(self.gap_path, self.post_periods)
        return pd.DataFrame(
            [
                {
                    "unit": self.treated_unit,
                    "pre_mspe": pre,
                    "post_mspe": post,
                    "rmspe_ratio": self.rmspe_ratio,
                    "is_treated": True,
                    "status": "treated",
                }
            ],
            columns=self._PLACEBO_COLS,
        )

    def in_space_placebo(
        self,
        n_starts: Optional[int] = None,
    ) -> pd.DataFrame:
        """
        In-space placebo permutation inference (Abadie-Diamond-Hainmueller 2010,
        Section 2.4).

        Reassigns the treatment to each donor in turn, re-estimates a synthetic
        control for that pseudo-treated donor against ALL the other units, and ranks
        the real treated unit's post/pre RMSPE ratio among all units. Populates
        ``placebo_p_value``, ``n_placebos``, ``n_failed`` and ``n_infeasible`` on
        this object (``rmspe_ratio`` — the treated unit's own ratio — is set at fit
        time) and returns the placebo distribution via :meth:`get_placebo_df`.

        The real treated unit is **in every placebo's donor pool**: each placebo is
        fit against the other ``J`` units, as the treated unit is fit against its
        ``J`` donors (ADH 2010 §3.4, journal p. 501: each placebo run reassigns the
        intervention to a control state, "shifting California to the donor pool").
        All ``J+1`` statistics then come from one construction that does not depend
        on which unit is treated, so under the null of no effect (and random
        assignment) the permutation p-value is exact whenever every placebo refit
        enters the reference set (a failed or infeasible refit is excluded and
        shrinks the effective denominator; see ``n_failed`` / ``n_infeasible``).
        (``SCtools::generate.placebos`` instead drops the treated unit from every
        placebo's pool - the reading Firpo & Possebom's fn 10 attributes to ADH -
        and that reference set changes with the treated unit, so its p-value is
        not exact.) The ranking set
        is the ``J+1`` units ``{treated} ∪ {J placebos}``. The post/pre RMSPE ratio
        normalizes by pre-treatment fit, which obviates the pre-fit-cutoff
        filtering of ADH Figures 5-7 (journal p. 502), so no pre-fit filter is
        offered — every converged placebo enters the rank.

        The permutation ``placebo_p_value`` is intentionally distinct from
        ``p_value`` (which stays NaN — classic SCM has no analytical SE) and from
        ``is_significant`` (which also stays bound to the NaN ``p_value``).

        A placebo is **excluded** from the reference set for one of two reasons,
        counted separately. A **solver non-convergence** (counted in ``n_failed``,
        ``status="failed"``) is an outer ``V`` search that did not converge (an
        under-optimized ``V`` fits the pre-period worse, shrinking its RMSPE ratio and
        biasing the permutation p-value anti-conservatively) or an inner weight solve
        that exhausted its step guard or hit a non-finite intermediate (the exact
        active-set solve terminates in finitely many steps, so neither is reached in
        practice). A
        **structural cv infeasibility** (counted in ``n_infeasible``,
        ``status="infeasible"``; ``v_method="cv"`` only) is a pseudo-treated donor
        pool that is indistinguishable in a re-aggregated CV window, so the weights are
        unidentified — remedied by adjusting the predictors / ``v_cv_t0`` / donor pool,
        NOT the optimizer budget. Both are excluded from the rank identically, so
        ``placebo_p_value`` is unaffected by the attribution. Each placebo refit
        **inherits the original fit's
        ``optimizer_options`` / ``n_starts``**, so valid inference requires settings
        adequate for the outer ``V`` search to converge: production defaults do;
        with cheap settings, re-fit with a larger ``n_starts`` or
        ``optimizer_options['maxiter']`` (otherwise placebos are dropped as failed).
        The treated unit's own fit is held to the same standard — if its inner OR
        outer search did not converge, the whole run fails closed (see below).

        Parameters
        ----------
        n_starts : int, optional
            Multistart count for each placebo's outer V search. Default None inherits
            the original fit's ``n_starts``. Under ``v_method="nested"`` / ``"cv"`` a
            value different from the fit's is **rejected** (``ValueError``): the
            treated unit's ratio was produced with the fit's ``n_starts``, and the
            permutation is exact only when every one of the ``J+1`` statistics comes
            from the same procedure. To change the budget, re-fit with the new
            ``n_starts``. Under ``"custom"`` / ``"inverse_variance"`` there is no V
            search and the value is inert.

        Returns
        -------
        pandas.DataFrame
            The placebo distribution (see :meth:`get_placebo_df`).

        Raises
        ------
        ValueError
            If the fit snapshot is unavailable (e.g. this result was unpickled).
        """
        if self._fit_snapshot is None:
            raise ValueError(
                "in_space_placebo() requires the fit snapshot on the results "
                "object. This result appears to have been loaded from "
                "serialization (which excludes the snapshot) or produced by an "
                "older estimator version. Re-fit to enable in-space placebo "
                "inference."
            )
        from diff_diff.synthetic_control import _floored_pre_mspe, _mspe, _placebo_fit_unit

        snap = self._fit_snapshot
        donors = list(snap.donor_ids)
        n_donors = len(donors)
        if n_starts is None:
            n_starts_eff = snap.n_starts
        else:
            # Mirror the estimator constructor's validation (synthetic_control.py)
            # so a bad override fails fast instead of silently coercing (e.g. via
            # int(0)/int(-1)) into a degenerate or invalid permutation procedure.
            if not isinstance(n_starts, (int, np.integer)) or n_starts < 1:
                raise ValueError(f"n_starts override must be a positive integer, got {n_starts!r}")
            n_starts_eff = int(n_starts)
            # The permutation is exact only if every one of the J+1 statistics is the
            # output of the SAME procedure. Under a nested / cv V search the multistart
            # count is part of that procedure (more starts can land on a different V
            # optimum even when every fit converges), and the treated unit's ratio was
            # produced at fit time with snap.n_starts - so a different placebo budget
            # would rank a treated statistic against references computed by another
            # rule. Reject it; the remedy is one re-fit with the larger n_starts.
            # custom / inverse_variance run no V search, so n_starts is inert there.
            if snap.v_method in ("nested", "cv") and n_starts_eff != snap.n_starts:
                raise ValueError(
                    f"in_space_placebo(n_starts={n_starts_eff}) differs from the fit's "
                    f"n_starts={snap.n_starts} under v_method={snap.v_method!r}. Every "
                    "placebo must be fit by the same procedure as the treated unit for "
                    "the permutation p-value to be exact, so the override is rejected. "
                    f"Re-fit with SyntheticControl(n_starts={n_starts_eff}) and call "
                    "in_space_placebo() without an override."
                )

        # Every argument check has passed, so the reference set IS about to be rebuilt on
        # every exit below. A rebuilt reference set invalidates any previously computed
        # confidence set (test_sharp_null / confidence_set re-rank against THIS reference
        # set), so drop the cached confidence-set outputs here - a stale set must never be
        # reported after an explicit in_space_placebo() re-run. The clear sits AFTER the
        # validation so a rejected override (ValueError above) leaves a valid cached set
        # untouched: nothing was rebuilt, so nothing is stale.
        self.effect_confidence_set = None
        self._confidence_set_df = None

        treated_pre = _mspe(self.gap_path, snap.pre_periods)
        treated_post = _mspe(self.gap_path, snap.post_periods)
        treated_ratio = self.rmspe_ratio

        rows: List[Dict[str, Any]] = [
            {
                "unit": snap.treated_id,
                "pre_mspe": treated_pre,
                "post_mspe": treated_post,
                "rmspe_ratio": treated_ratio,
                "is_treated": True,
                "status": "treated",
            }
        ]

        # Fail closed when the treated unit's OWN fit did not converge at fit time
        # (inner weight solve OR outer V search): ranking a statistic
        # from a truncated / under-optimized treated fit would not be a valid ADH
        # 2010 §2.4 permutation (placebos already fail-closed on non-convergence, so
        # the treated unit must too). ``_fit_converged`` folds both failure modes; only
        # the outer search has knobs, so the remediation is scoped to it.
        if not self._fit_converged:
            warnings.warn(
                "In-space placebo skipped: the treated unit's own SCM fit did not "
                "converge at fit time (the outer V search, or the inner weight solve's "
                "step guard), so its RMSPE ratio is not a valid optimum to rank against "
                "placebos. placebo_p_value is NaN — for an outer V search, re-fit with a "
                "larger optimizer_options['maxiter'] / more n_starts.",
                UserWarning,
                stacklevel=2,
            )
            self.placebo_p_value = np.nan
            self.n_placebos = 0
            self.n_failed = 0
            self.n_infeasible = 0
            self._placebo_gaps = {}
            self._placebo_pre_denoms = {}
            self._placebo_treated_weights = {}
            self._placebo_status = "treated_fit_nonconverged"
            self._placebo_df = pd.DataFrame(rows, columns=self._PLACEBO_COLS)
            return self._placebo_df.copy()

        if n_donors < 2:
            warnings.warn(
                "In-space placebo inference requires at least 2 donors (with one, the "
                "treated unit and the donor are each other's synthetic control); only "
                f"{n_donors} available. placebo_p_value is NaN.",
                UserWarning,
                stacklevel=2,
            )
            self.placebo_p_value = np.nan
            self.n_placebos = 0
            self.n_failed = 0
            self.n_infeasible = 0
            self._placebo_gaps = {}
            self._placebo_pre_denoms = {}
            self._placebo_treated_weights = {}
            self._placebo_status = "too_few_donors"
            self._placebo_df = pd.DataFrame(rows, columns=self._PLACEBO_COLS)
            return self._placebo_df.copy()

        if n_donors == 2:
            warnings.warn(
                "In-space placebo with 2 donors: only 2 placebos enter the "
                "reference set, so the permutation p-value is coarse (the "
                "smallest attainable p-value is 1/3).",
                UserWarning,
                stacklevel=2,
            )

        placebo_gaps: Dict[Any, Dict[Any, float]] = {}
        treated_weights: Dict[Any, float] = {}
        ranked_ratios: List[float] = []
        n_failed = 0
        n_infeasible = 0

        # Every unit but the placebo, the real treated unit included, in the pivot's sorted
        # order: a unit's refit sees the same pool in the same order whichever unit is
        # treated, as a fresh default-pool fit() treating it would.
        units = list(snap.pivots[snap.outcome].columns)
        for j in donors:
            pool = [u for u in units if u != j]
            fitted, fit_status = _placebo_fit_unit(snap, j, pool, n_starts_eff)
            if fitted is None:
                # Excluded from BOTH the numerator and the denominator (never rank a
                # non-optimal fit). "failed" (a truncated inner W / outer V search) and
                # "infeasible" (a structural cv donor-indistinguishability for this
                # pseudo-treated pool) are dropped alike but COUNTED separately, mirroring
                # the split in_time_placebo reports. Still record the donor with NaN
                # metrics so get_placebo_df() returns the full treated + every-donor set.
                if fit_status == "infeasible":
                    n_infeasible += 1
                else:
                    n_failed += 1
                rows.append(
                    {
                        "unit": j,
                        "pre_mspe": np.nan,
                        "post_mspe": np.nan,
                        "rmspe_ratio": np.nan,
                        "is_treated": False,
                        "status": fit_status,
                    }
                )
                continue
            gap_path_j, ratio_j, weights_j = fitted
            placebo_gaps[j] = gap_path_j
            treated_weights[j] = weights_j[snap.treated_id]
            pre_j = _mspe(gap_path_j, snap.pre_periods)
            post_j = _mspe(gap_path_j, snap.post_periods)
            ranked_ratios.append(ratio_j)
            rows.append(
                {
                    "unit": j,
                    "pre_mspe": pre_j,
                    "post_mspe": post_j,
                    "rmspe_ratio": ratio_j,
                    "is_treated": False,
                    "status": "placebo",
                }
            )

        n_placebos = len(ranked_ratios)
        if n_placebos == 0:
            warnings.warn(
                "No in-space placebo entered the reference set (all donors failed to "
                "converge, were structurally infeasible, or were filtered out of "
                f"{n_donors}); placebo_p_value is NaN.",
                UserWarning,
                stacklevel=2,
            )
            p_value = np.nan
        else:
            # Upper-tail rank on the (unsigned) RMSPE ratio, treated unit included
            # as the "+1". Ties counted via ``>=`` so the p-value is conservative.
            # (The ratio squares the gaps -> direction-agnostic, NOT a signed test.)
            rank = 1 + sum(1 for r in ranked_ratios if r >= treated_ratio)
            p_value = rank / (n_placebos + 1)

        # Two distinct exclusion causes, warned separately (mirrors in_time_placebo) so a
        # structural cv exclusion is not mis-attributed to a solver budget the user could
        # raise. Both remain out of the permutation rank; placebo_p_value uses n_placebos.
        if n_infeasible > 0:
            warnings.warn(
                f"{n_infeasible} of {n_donors} in-space placebos were STRUCTURALLY "
                "infeasible under v_method='cv' (the pseudo-treated donor pool is "
                "indistinguishable in a re-aggregated CV window, so the weights are "
                "unidentified) and were excluded with status='infeasible'; remedy by "
                "adjusting the predictors, v_cv_t0, or the donor pool (NOT n_starts). "
                f"placebo_p_value uses the remaining {n_placebos}.",
                UserWarning,
                stacklevel=2,
            )
        if n_failed > 0:
            warnings.warn(
                f"{n_failed} of {n_donors} in-space placebos failed to reach a valid "
                "optimum (a non-converged inner weight solve or outer V search) and were "
                "excluded with status='failed'; re-fit with a larger n_starts or loosen the "
                f"optimizer tolerances. placebo_p_value uses the remaining {n_placebos}.",
                UserWarning,
                stacklevel=2,
            )

        # Persist each unit's floored pre-period denominator (treated + every converged
        # placebo) so the sharp-null test inversion (test_sharp_null / confidence_set,
        # Firpo & Possebom 2018) re-ranks against the SAME denominators this run used —
        # the test_sharp_null(0) == placebo_p_value anchor. The pre window is f-free so the
        # denominator is grid-invariant; each unit's floor uses its OWN pre-outcome scale.
        outcome_pivot = snap.pivots[snap.outcome]
        pre_denoms: Dict[Any, float] = {}
        for unit, gp in [(snap.treated_id, self.gap_path), *placebo_gaps.items()]:
            pre_gaps_u = np.array([gp[p] for p in snap.pre_periods], dtype=float)
            z1_u = outcome_pivot.loc[snap.pre_periods, unit].to_numpy(dtype=float)
            scale_u = float(np.max(np.abs(z1_u))) if z1_u.size else 0.0
            pre_denoms[unit] = _floored_pre_mspe(pre_gaps_u, scale_u)
        self._placebo_pre_denoms = pre_denoms

        self.placebo_p_value = float(p_value)
        self.n_placebos = int(n_placebos)
        self.n_failed = int(n_failed)
        self.n_infeasible = int(n_infeasible)
        self._placebo_gaps = placebo_gaps
        self._placebo_treated_weights = treated_weights
        # Classify a no-reference-set run by cause (mirrors in_time_placebo): a pure
        # solver failure ("all_placebos_failed", actionable via n_starts / tolerances) and
        # pure structural infeasibility ("all_placebos_infeasible", actionable via
        # predictors / v_cv_t0 / donor pool) are distinct; a MIX gets "all_placebos_unusable"
        # (both counters surfaced). By this point too-few-donors / non-converged-treated-fit
        # have already returned, so >=1 donor was attempted.
        if n_placebos > 0:
            self._placebo_status = "ran"
        elif n_failed > 0 and n_infeasible > 0:
            self._placebo_status = "all_placebos_unusable"
        elif n_infeasible > 0:
            self._placebo_status = "all_placebos_infeasible"
        else:
            self._placebo_status = "all_placebos_failed"
        self._placebo_df = pd.DataFrame(rows, columns=self._PLACEBO_COLS)
        return self._placebo_df.copy()

    _LOO_COLS = [
        "dropped_unit",
        "att",
        "pre_rmspe",
        "post_rmspe",
        "rmspe_ratio",
        "delta_att",
        "status",
    ]

    def leave_one_out(self, n_starts: Optional[int] = None) -> pd.DataFrame:
        """
        Leave-one-out donor robustness (Abadie-Diamond-Hainmueller 2015, Section 4).

        Drops each **reportably-weighted** donor, one at a time, and re-fits the
        treated unit's synthetic control against the remaining donor pool. The
        per-drop ATTs reveal whether the estimated effect is driven by any single
        donor (ADH 2015 overlay the leave-one-out counterfactual trajectories for
        this purpose; :meth:`get_leave_one_out_gaps` returns those paths). This is a
        thin re-run of the validated SCM solver — it has **no analytical standard
        error**; ``se``/``t_stat``/``p_value``/``conf_int`` and ``is_significant``
        are unaffected (still bound to the NaN analytical ``p_value``).

        The drop set is exactly the donors in ``donor_weights`` — those above the
        ``1e-6`` interpretability floor (``synthetic_control._MIN_REPORT_WEIGHT``).
        A donor with negligible weight ``0 < w ≤ 1e-6`` is excluded (its removal
        moves the ATT by ~the weight, so its ``delta_att`` would be ~0 — an
        uninformative row), keeping the LOO table aligned with the reported support;
        a zero-weight donor's removal leaves the synthetic unchanged. (This `1e-6`
        approximation of "positive weight" is documented in REGISTRY §SyntheticControl.)
        A donor that carries ALL the weight is still dropped (the others absorb its
        mass on re-fit); its large ``delta_att`` is exactly the single-donor-dependence
        signal this diagnostic exists to surface, NOT a failure.

        Parameters
        ----------
        n_starts : int, optional
            Override the multistart count for each leave-one-out refit's outer V
            search (nested/cv). Default None inherits the original fit's ``n_starts``.

        Returns
        -------
        pandas.DataFrame
            One ``status="baseline"`` row (the full fit, ``delta_att=0``) followed by
            one row per dropped donor: ``status="loo"``, or — with NaN metrics — an
            excluded drop that is ``"failed"`` (its refit did not converge) or
            ``"infeasible"`` (under ``v_method="cv"`` the reduced donor pool is
            indistinguishable in a re-aggregated CV window). Rows are sorted by
            ``|delta_att|`` descending, with the excluded (``"failed"`` /
            ``"infeasible"``) rows last. Columns: ``dropped_unit``, ``att``,
            ``pre_rmspe``, ``post_rmspe``, ``rmspe_ratio``, ``delta_att``
            (``att_loo - full_att``), ``status``.

        Raises
        ------
        ValueError
            If the fit snapshot is unavailable (e.g. this result was unpickled).
        """
        if self._fit_snapshot is None:
            raise ValueError(
                "leave_one_out() requires the fit snapshot on the results object. "
                "This result appears to have been loaded from serialization (which "
                "excludes the snapshot) or produced by an older estimator version. "
                "Re-fit to enable leave-one-out donor robustness."
            )
        from diff_diff.synthetic_control import _mspe, _placebo_fit_unit

        snap = self._fit_snapshot
        if n_starts is None:
            n_starts_eff = snap.n_starts
        else:
            # Mirror the estimator constructor's validation so a bad override fails
            # fast instead of silently coercing into a degenerate refit (cf.
            # in_space_placebo()).
            if not isinstance(n_starts, (int, np.integer)) or n_starts < 1:
                raise ValueError(f"n_starts override must be a positive integer, got {n_starts!r}")
            n_starts_eff = int(n_starts)

        # Baseline row: read DIRECTLY from the full fit (do NOT re-fit), so the
        # reference ATT — and therefore delta_att=0.0 — is exact.
        baseline_row = {
            "dropped_unit": None,
            "att": float(self.att),
            "pre_rmspe": float(self.pre_rmspe),
            "post_rmspe": float(np.sqrt(_mspe(self.gap_path, snap.post_periods))),
            "rmspe_ratio": float(self.rmspe_ratio),
            "delta_att": 0.0,
            "status": "baseline",
        }

        # Fail closed when the treated unit's own fit did not converge: a truncated /
        # under-optimized baseline ATT makes every leave-one-out delta meaningless.
        if not self._fit_converged:
            warnings.warn(
                "Leave-one-out skipped: the treated unit's own SCM fit did not "
                "converge at fit time (the outer V search, or the inner weight solve's "
                "step guard), so the baseline ATT is not a valid optimum to compare "
                "leave-one-out refits against. For an outer V search, re-fit with a "
                "larger optimizer_options['maxiter'] / more n_starts.",
                UserWarning,
                stacklevel=2,
            )
            self._loo_status = "treated_fit_nonconverged"
            self._loo_att_range = None
            self._loo_n_failed = 0
            self._loo_n_infeasible = 0
            self._loo_gaps = {}
            self._loo_df = pd.DataFrame([baseline_row], columns=self._LOO_COLS)
            return self._loo_df.copy()

        # Dropping any donor requires at least one donor left in the pool.
        if len(snap.donor_ids) < 2:
            warnings.warn(
                "Leave-one-out donor robustness requires at least 2 donors (dropping "
                f"one must leave a non-empty pool); only {len(snap.donor_ids)} "
                "available. Returning the baseline fit only.",
                UserWarning,
                stacklevel=2,
            )
            self._loo_status = "too_few_donors"
            self._loo_att_range = None
            self._loo_n_failed = 0
            self._loo_n_infeasible = 0
            self._loo_gaps = {}
            self._loo_df = pd.DataFrame([baseline_row], columns=self._LOO_COLS)
            return self._loo_df.copy()

        # Drop the FROZEN reportably-weighted support captured at fit time (donor ids
        # with weight above the 1e-6 floor, in donor_ids order). Reading the snapshot —
        # NOT the mutable presentation-level self.donor_weights — makes the result
        # depend only on the fit and immune to post-fit mutation of donor_weights.
        pos_donors = list(snap.weighted_donor_ids)
        loo_gaps: Dict[Any, Dict[Any, float]] = {}
        loo_rows: List[Dict[str, Any]] = []
        atts: List[float] = []
        n_failed = 0
        n_infeasible = 0

        for d in pos_donors:
            pool = [x for x in snap.donor_ids if x != d]
            fitted, fit_status = _placebo_fit_unit(snap, snap.treated_id, pool, n_starts_eff)
            if fitted is None:
                # "infeasible" (structural cv donor-indistinguishability of the reduced
                # pool) vs "failed" (solver non-convergence): counted separately, both
                # excluded from the ATT range. Mirrors the in_time_placebo split.
                if fit_status == "infeasible":
                    n_infeasible += 1
                else:
                    n_failed += 1
                loo_rows.append(
                    {
                        "dropped_unit": d,
                        "att": np.nan,
                        "pre_rmspe": np.nan,
                        "post_rmspe": np.nan,
                        "rmspe_ratio": np.nan,
                        "delta_att": np.nan,
                        "status": fit_status,
                    }
                )
                continue
            gap_path_d, ratio_d, _ = fitted
            loo_gaps[d] = gap_path_d
            att_d = float(np.mean([gap_path_d[p] for p in snap.post_periods]))
            atts.append(att_d)
            loo_rows.append(
                {
                    "dropped_unit": d,
                    "att": att_d,
                    "pre_rmspe": float(np.sqrt(_mspe(gap_path_d, snap.pre_periods))),
                    "post_rmspe": float(np.sqrt(_mspe(gap_path_d, snap.post_periods))),
                    "rmspe_ratio": ratio_d,
                    "delta_att": att_d - float(self.att),
                    "status": "loo",
                }
            )

        # Sort successful drops by |delta_att| desc (most influential donor first);
        # excluded drops (failed OR infeasible) sort last.
        finite_rows = sorted(
            (r for r in loo_rows if r["status"] == "loo"),
            key=lambda r: abs(r["delta_att"]),
            reverse=True,
        )
        excluded_rows = [r for r in loo_rows if r["status"] != "loo"]
        ordered = [baseline_row] + finite_rows + excluded_rows

        # Two exclusion causes, warned separately (mirrors in_time_placebo) so a structural
        # cv exclusion is not mis-attributed to a solver budget. Both drop out of the ATT range.
        if n_infeasible > 0:
            warnings.warn(
                f"{n_infeasible} of {len(pos_donors)} leave-one-out refits were STRUCTURALLY "
                "infeasible under v_method='cv' (the reduced donor pool is indistinguishable "
                "in a re-aggregated CV window) and were excluded with status='infeasible'; "
                "remedy by adjusting the predictors, v_cv_t0, or the donor pool (NOT "
                "n_starts); the ATT range uses the remaining refits.",
                UserWarning,
                stacklevel=2,
            )
        if n_failed > 0:
            warnings.warn(
                f"{n_failed} of {len(pos_donors)} leave-one-out refits were excluded with "
                "NaN metrics (status='failed'; the refit did not reach a valid optimum — a "
                "non-converged inner weight solve or outer V search); the ATT range uses "
                "the remaining refits.",
                UserWarning,
                stacklevel=2,
            )

        self._loo_gaps = loo_gaps
        self._loo_n_failed = int(n_failed)
        self._loo_n_infeasible = int(n_infeasible)
        self._loo_att_range = (min(atts), max(atts)) if atts else None
        # Baseline-relative headline: the largest swing of any single donor-drop from
        # the full-fit ATT (max |delta_att|). Robust to a uniform shift that a raw
        # att_range would understate.
        self._loo_max_abs_delta_att = max(abs(a - float(self.att)) for a in atts) if atts else None
        # Distinguish a real run from "no valid leave-one-out estimate produced" (so DR/BR
        # do not report an empty diagnostic as completed) AND classify the no-success cause
        # by solver-failure vs structural-infeasibility vs a mix (mirrors in_time_placebo).
        # (pos_donors empty — a converged fit always has >=1 positive weight — falls through
        # to "ran": baseline-only, benign.)
        if atts or not pos_donors:
            self._loo_status = "ran"
        elif n_failed > 0 and n_infeasible > 0:
            self._loo_status = "all_refits_unusable"
        elif n_infeasible > 0:
            self._loo_status = "all_refits_infeasible"
        else:
            self._loo_status = "all_refits_failed"
        self._loo_df = pd.DataFrame(ordered, columns=self._LOO_COLS)
        # object: next to the baseline's None, integer ids would become floats, which merge
        # ids above 2**53.
        self._loo_df["dropped_unit"] = pd.Series([r["dropped_unit"] for r in ordered], dtype=object)
        return self._loo_df.copy()

    def get_leave_one_out_df(self) -> pd.DataFrame:
        """
        Get the leave-one-out donor-robustness table (see :meth:`leave_one_out`).

        Survives pickling. Raises if :meth:`leave_one_out` has not been run.

        Returns
        -------
        pandas.DataFrame
        """
        if self._loo_df is None:
            raise ValueError("No leave-one-out results yet; call leave_one_out() first.")
        return self._loo_df.copy()

    def get_leave_one_out_gaps(self) -> pd.DataFrame:
        """
        Long-form leave-one-out gap paths, for the overlay ("spaghetti") plot.

        One row per (dropped donor, period) for every converged leave-one-out refit.
        Columns: ``dropped_unit``, ``period``, ``gap``, ``phase`` (``"pre"``/
        ``"post"``) — mirroring :meth:`get_gap_df`. These per-period paths are
        panel-derived and are NOT retained after pickling.

        Returns
        -------
        pandas.DataFrame

        Raises
        ------
        ValueError
            If :meth:`leave_one_out` has not been run, or if the gap paths were
            dropped on pickling (re-fit and re-run to recompute them).
        """
        if self._loo_df is None:
            raise ValueError("No leave-one-out results yet; call leave_one_out() first.")
        if self._loo_gaps is None:
            raise ValueError(
                "Leave-one-out gap paths are not retained after pickling "
                "(panel-derived); re-run leave_one_out() on a freshly fitted result "
                "to recompute them."
            )
        rows: List[Dict[str, Any]] = []
        for unit, gap_path in self._loo_gaps.items():
            for period in list(self.pre_periods) + list(self.post_periods):
                if period in gap_path:
                    phase = "post" if period in self.post_periods else "pre"
                    rows.append(
                        {
                            "dropped_unit": unit,
                            "period": period,
                            "gap": gap_path[period],
                            "phase": phase,
                        }
                    )
        return pd.DataFrame(rows, columns=["dropped_unit", "period", "gap", "phase"])

    _IN_TIME_COLS = [
        "placebo_period",
        "placebo_att",
        "pre_fit_rmspe",
        "rmspe_ratio",
        "n_pre_fake",
        "n_post_fake",
        "n_dropped_specs",
        "status",
    ]

    def in_time_placebo(
        self,
        placebo_periods: Optional[Any] = None,
        n_starts: Optional[int] = None,
    ) -> pd.DataFrame:
        """
        In-time (backdating) placebo (Abadie-Diamond-Hainmueller 2015, Section 4).

        Reassigns the intervention to an earlier pre-treatment date ``t_f`` and re-fits
        the synthetic control using ONLY pre-``t_f`` information, then measures the
        "effect" over the held-out window ``[t_f, T0)``. A credible synthetic control
        should show **no spurious gap** there (ADH 2015 Figure 4, German reunification
        backdated to 1975). This is a thin re-run of the validated SCM solver — it has
        **no analytical standard error**; ``se``/``t_stat``/``p_value``/``conf_int`` and
        ``is_significant`` are unaffected.

        **Windowing convention (TRUNCATE).** The placebo fit uses only periods strictly
        before ``t_f``: pre-period-outcome predictors become the pre-``t_f`` outcomes,
        and covariate / special predictor windows are intersected with the pre-``t_f``
        window. A predictor window lying ENTIRELY in the held-out region ``[t_f, T0)``
        is dropped (surfaced in ``n_dropped_specs`` + an aggregated warning). For
        outcome-predictor fits this equals the literal "lag the predictors" re-run of a
        manual ``Synth::synth`` (R has no in-time-placebo function); see
        ``docs/methodology/REGISTRY.md`` for the recognized deviation note.

        Parameters
        ----------
        placebo_periods : period value or list of period values, optional
            The pseudo-intervention date(s), each a member of ``pre_periods``. Default
            None sweeps every feasible interior pre-date (at least 2 pre-fake periods to
            fit + at least 1 post-fake period to measure the gap). A date that is a true
            post-treatment period, or not a pre-period at all, raises ``ValueError``; a
            valid pre-date that is dimensionally infeasible (too few pre-fake periods, or
            all predictors dropped) yields a ``status="infeasible"`` row (no raise).
        n_starts : int, optional
            Override the multistart count for each placebo refit's outer V search (nested/cv).
            Default None inherits the original fit's ``n_starts``.

        Returns
        -------
        pandas.DataFrame
            One row per placebo date. Columns: ``placebo_period``, ``placebo_att`` (mean
            gap over the held-out window — should be ~0 if no real pre-period effect),
            ``pre_fit_rmspe``, ``rmspe_ratio`` (post-fake/pre-fake), ``n_pre_fake``,
            ``n_post_fake``, ``n_dropped_specs``, ``status`` (``"ran"`` / ``"infeasible"``
            / ``"failed"``).

        Raises
        ------
        ValueError
            If the fit snapshot is unavailable (e.g. this result was unpickled), or an
            explicit ``placebo_periods`` entry is a post-treatment period / not a
            pre-period.
        """
        if self._fit_snapshot is None:
            raise ValueError(
                "in_time_placebo() requires the fit snapshot on the results object. "
                "This result appears to have been loaded from serialization (which "
                "excludes the snapshot) or produced by an older estimator version. "
                "Re-fit to enable the in-time placebo."
            )
        from diff_diff.synthetic_control import (
            _mspe,
            _placebo_fit_unit,
            _truncate_snapshot_in_time,
        )

        snap = self._fit_snapshot
        if n_starts is None:
            n_starts_eff = snap.n_starts
        else:
            if not isinstance(n_starts, (int, np.integer)) or n_starts < 1:
                raise ValueError(f"n_starts override must be a positive integer, got {n_starts!r}")
            n_starts_eff = int(n_starts)

        pre = list(snap.pre_periods)
        empty = pd.DataFrame([], columns=self._IN_TIME_COLS)

        # Fail closed when the treated unit's own fit did not converge: a truncated /
        # under-optimized baseline makes the placebo comparison meaningless.
        if not self._fit_converged:
            warnings.warn(
                "In-time placebo skipped: the treated unit's own SCM fit did not "
                "converge at fit time (the outer V search, or the inner weight solve's "
                "step guard). For an outer V search, re-fit with a larger "
                "optimizer_options['maxiter'] / more n_starts.",
                UserWarning,
                stacklevel=2,
            )
            self._in_time_status = "treated_fit_nonconverged"
            self._in_time_n_failed = 0
            self._in_time_gaps = {}
            self._in_time_df = empty
            return empty.copy()

        # A feasible date needs >=2 pre-fake + >=1 post-fake period -> >=3 pre periods.
        # The >=2 pre-fake rule is a deliberate Note-documented restriction (an auto-
        # swept single-pre-fake placebo is a non-credible pre-fit; see REGISTRY).
        if len(pre) < 3:
            warnings.warn(
                "In-time placebo requires at least 3 pre-treatment periods (a feasible "
                "placebo date needs >=2 pre-fake periods to fit and >=1 post-fake period "
                f"to measure the gap); only {len(pre)} available.",
                UserWarning,
                stacklevel=2,
            )
            self._in_time_status = "too_few_pre_periods"
            self._in_time_n_failed = 0
            self._in_time_gaps = {}
            self._in_time_df = empty
            return empty.copy()

        if placebo_periods is None:
            # Sweep every feasible pre-date (positional: idx>=2 gives >=2 pre-fake +
            # >=1 post-fake; idx<2 would leave fewer than 2 pre-fake periods).
            dates: List[Any] = [pre[i] for i in range(2, len(pre))]
        else:
            if isinstance(placebo_periods, (list, tuple, set, np.ndarray, pd.Index, pd.Series)):
                dates = list(placebo_periods)
            else:
                dates = [placebo_periods]
            # An explicit but EMPTY container is a malformed request (NOT "every date
            # was infeasible") — fail fast, consistent with the post-date / non-pre
            # date raises below. Pass None to sweep all feasible pre-dates.
            if not dates:
                raise ValueError(
                    "placebo_periods is empty; pass None to sweep all feasible "
                    "pre-dates, or a non-empty list of pre-period date(s)."
                )
            pre_set = set(pre)
            post_set = set(snap.post_periods)
            for d in dates:
                if d in post_set:
                    raise ValueError(
                        f"placebo_period {d!r} is a true post-treatment period; an "
                        "in-time placebo date must lie in the pre-treatment window."
                    )
                if d not in pre_set:
                    raise ValueError(
                        f"placebo_period {d!r} is not a pre-treatment period "
                        f"(pre_periods = {pre})."
                    )
            # De-duplicate + canonicalize to pre-period order (mirrors _resolve_periods):
            # duplicate / unordered explicit dates must not trigger duplicate refits or
            # inflate n_dates.
            _requested = set(dates)
            dates = [p for p in pre if p in _requested]

        in_time_gaps: Dict[Any, Dict[Any, float]] = {}
        rows: List[Dict[str, Any]] = []
        dropped_all: set = set()
        n_failed = 0
        n_infeasible = 0
        n_ran = 0

        for t_f in dates:
            idx = pre.index(t_f)
            n_pre_fake = idx
            n_post_fake = len(pre) - idx
            snap_mod, dropped = _truncate_snapshot_in_time(snap, t_f)
            dropped_all.update(dropped)
            if snap_mod is None:
                n_infeasible += 1
                rows.append(
                    {
                        "placebo_period": t_f,
                        "placebo_att": np.nan,
                        "pre_fit_rmspe": np.nan,
                        "rmspe_ratio": np.nan,
                        "n_pre_fake": n_pre_fake,
                        "n_post_fake": n_post_fake,
                        "n_dropped_specs": len(dropped),
                        "status": "infeasible",
                    }
                )
                continue
            fitted, fit_status = _placebo_fit_unit(
                snap_mod, snap.treated_id, snap.donor_ids, n_starts_eff
            )
            if fitted is None:
                # _truncate_snapshot_in_time already applied the cv structural checks to the
                # truncated snapshot, so a None here is normally a solver non-convergence
                # ("failed"); defensively honor an "infeasible" status if the solve still
                # reports one (counts it alongside the truncation-level n_infeasible).
                if fit_status == "infeasible":
                    n_infeasible += 1
                else:
                    n_failed += 1
                rows.append(
                    {
                        "placebo_period": t_f,
                        "placebo_att": np.nan,
                        "pre_fit_rmspe": np.nan,
                        "rmspe_ratio": np.nan,
                        "n_pre_fake": n_pre_fake,
                        "n_post_fake": n_post_fake,
                        "n_dropped_specs": len(dropped),
                        "status": fit_status,
                    }
                )
                continue
            gap_path, ratio, _ = fitted
            in_time_gaps[t_f] = gap_path
            placebo_att = float(np.mean([gap_path[p] for p in snap_mod.post_periods]))
            rows.append(
                {
                    "placebo_period": t_f,
                    "placebo_att": placebo_att,
                    "pre_fit_rmspe": float(np.sqrt(_mspe(gap_path, snap_mod.pre_periods))),
                    "rmspe_ratio": ratio,
                    "n_pre_fake": n_pre_fake,
                    "n_post_fake": n_post_fake,
                    "n_dropped_specs": len(dropped),
                    "status": "ran",
                }
            )
            n_ran += 1

        if dropped_all:
            warnings.warn(
                "In-time placebo (TRUNCATE convention): predictor(s) "
                f"{sorted(map(str, dropped_all))} fell entirely in the held-out "
                "post-fake window for some placebo date(s) and were dropped from those "
                "refits (see the n_dropped_specs column).",
                UserWarning,
                stacklevel=2,
            )
        if n_infeasible > 0:
            warnings.warn(
                f"{n_infeasible} in-time placebo date(s) were structurally infeasible "
                "(too few pre-fake periods, all predictors dropped, or — under "
                "v_method='cv' — a kept predictor no longer spans both windows, or a "
                "re-aggregated window loses cross-donor variation, after truncation) and "
                "are reported with status='infeasible' (NaN metrics).",
                UserWarning,
                stacklevel=2,
            )
        if n_failed > 0:
            warnings.warn(
                f"{n_failed} in-time placebo refit(s) failed to converge and are "
                "reported with status='failed' (NaN metrics).",
                UserWarning,
                stacklevel=2,
            )

        self._in_time_gaps = in_time_gaps
        self._in_time_n_failed = int(n_failed)
        self._in_time_n_infeasible = int(n_infeasible)
        # When no date ran, classify the cause precisely so the downstream reason text
        # is never false: a pure convergence failure ("all_dates_failed", actionable —
        # raise n_starts / loosen tolerances) and pure dimensional infeasibility
        # ("all_dates_infeasible", structural) are distinct; a MIX of both gets its own
        # "all_dates_unusable" code (both counters are surfaced) rather than being
        # mislabeled as exclusively one or the other.
        if n_ran > 0:
            self._in_time_status = "ran"
        elif n_failed > 0 and n_infeasible > 0:
            self._in_time_status = "all_dates_unusable"
        elif n_failed > 0:
            self._in_time_status = "all_dates_failed"
        else:
            self._in_time_status = "all_dates_infeasible"
        self._in_time_df = pd.DataFrame(rows, columns=self._IN_TIME_COLS)
        return self._in_time_df.copy()

    def get_in_time_placebo_df(self) -> pd.DataFrame:
        """
        Get the in-time placebo table (see :meth:`in_time_placebo`).

        Survives pickling. Raises if :meth:`in_time_placebo` has not been run.

        Returns
        -------
        pandas.DataFrame
        """
        if self._in_time_df is None:
            raise ValueError("No in-time placebo results yet; call in_time_placebo() first.")
        return self._in_time_df.copy()

    def get_in_time_placebo_gaps(self) -> pd.DataFrame:
        """
        Long-form in-time placebo gap paths, for the backdating overlay plot.

        One row per (placebo date, period) for every converged in-time refit. Columns:
        ``placebo_period``, ``period``, ``gap``, ``phase`` (``"pre_fake"`` for periods
        before the placebo date, ``"post_fake"`` for the held-out window from it on).
        These per-period paths are panel-derived and are NOT retained after pickling.

        Returns
        -------
        pandas.DataFrame

        Raises
        ------
        ValueError
            If :meth:`in_time_placebo` has not been run, or if the gap paths were
            dropped on pickling (re-fit and re-run to recompute them).
        """
        if self._in_time_df is None:
            raise ValueError("No in-time placebo results yet; call in_time_placebo() first.")
        if self._in_time_gaps is None:
            raise ValueError(
                "In-time placebo gap paths are not retained after pickling "
                "(panel-derived); re-run in_time_placebo() on a freshly fitted result "
                "to recompute them."
            )
        pre = list(self.pre_periods)
        rows: List[Dict[str, Any]] = []
        for t_f, gap_path in self._in_time_gaps.items():
            split = pre.index(t_f)
            for period in pre:
                if period in gap_path:
                    phase = "post_fake" if pre.index(period) >= split else "pre_fake"
                    rows.append(
                        {
                            "placebo_period": t_f,
                            "period": period,
                            "gap": gap_path[period],
                            "phase": phase,
                        }
                    )
        return pd.DataFrame(rows, columns=["placebo_period", "period", "gap", "phase"])

    # =====================================================================
    # ADH-2015 §4 "tail" diagnostics: regression-weight extrapolation +
    # sparse-SC subset search (opt-in; analytical inference unchanged)
    # =====================================================================

    _REGW_COLS = [
        "donor_id",
        "w_reg",
        "w_sc",
        "extrapolates",
        "abs_extrapolation",
    ]

    def regression_weights(self) -> pd.DataFrame:
        """
        Regression-weight extrapolation diagnostic (ADH 2015 §4, journal pp. 498-499).

        Computes the implied donor weights ``W^reg = X0a'(X0a X0a')^{-1} X1a`` of the
        REGRESSION counterfactual ``B̂'X_1`` — the same predictor matrices the synthetic
        control matched on, augmented with an intercept row of ones. Because a constant is
        included, ``ι'W^reg = 1`` (under full row rank), so regression is ALSO a weighting
        estimator summing to one — but with UNRESTRICTED weights (can be negative or exceed
        1), i.e. it extrapolates outside the donors' convex hull. The simplex-constrained
        synthetic control cannot; comparing the two quantifies how much a regression
        counterfactual would have to extrapolate. (In ADH's application regression assigned
        negative weights to Greece/Italy/Portugal/Spain.)

        Pure linear algebra — NO solver re-fit — leaving the analytical inference contract
        unchanged: ``se``/``t_stat``/``p_value``/``conf_int``/``is_significant`` stay bound
        to the NaN analytical ``p_value``.

        Returns
        -------
        pandas.DataFrame
            One row per donor (all ``J`` donors), sorted by ``abs_extrapolation``
            descending. Columns: ``donor_id``, ``w_reg`` (implied regression weight),
            ``w_sc`` (the synthetic-control weight, 0 if below the reporting floor),
            ``extrapolates`` (bool: ``w_reg < 0`` or ``w_reg > 1``), ``abs_extrapolation``
            (``max(0, -w_reg, w_reg - 1)`` — the distance outside ``[0, 1]``).

        Raises
        ------
        ValueError
            If the fit snapshot is unavailable (e.g. this result was unpickled).

        Notes
        -----
        When the intercept-augmented predictor matrix is not full ROW rank (``k+1 > J`` —
        realistic with the default per-period outcome lags when ``T0 > J`` — or collinear
        predictors), the reported ``W^reg`` is the MIN-NORM least-squares solution, a
        ``UserWarning`` is emitted, and ``self._regw_rank_deficient`` is set True; it is
        still an informative extrapolation witness, but ``Σ W^reg``
        (``self._regw_weight_sum``) need not equal 1 in that case.
        """
        if self._fit_snapshot is None:
            raise ValueError(
                "regression_weights() requires the fit snapshot on the results object. "
                "This result appears to have been loaded from serialization (which "
                "excludes the snapshot) or produced by an older estimator version. "
                "Re-fit to enable the regression-weight extrapolation diagnostic."
            )
        from diff_diff.synthetic_control import _regression_weights

        snap = self._fit_snapshot
        # Fail closed on a non-converged treated fit for CONSISTENCY with the other ADH-2015
        # diagnostics. (W^reg itself is well-defined regardless — pure linear algebra on the
        # captured predictor matrices — so this is a uniform-behaviour POLICY, not a
        # correctness necessity: a non-converged treated fit is untrustworthy overall.)
        if not self._fit_converged:
            warnings.warn(
                "regression_weights() skipped: the treated unit's own SCM fit did not "
                "converge at fit time, so the synthetic control it is compared against is "
                "not a valid optimum. Re-fit with a larger optimizer_options['maxiter'] / more "
                "n_starts.",
                UserWarning,
                stacklevel=2,
            )
            self._regw_status = "treated_fit_nonconverged"
            self._regw_df = pd.DataFrame([], columns=self._REGW_COLS)
            return self._regw_df.copy()

        donor_ids = snap.donor_ids
        if len(donor_ids) < 2:
            warnings.warn(
                "regression_weights() requires at least 2 donors to be informative (with a "
                f"single donor W^reg is trivially [1]); only {len(donor_ids)} available. "
                "Returning an empty table.",
                UserWarning,
                stacklevel=2,
            )
            self._regw_status = "too_few_donors"
            self._regw_df = pd.DataFrame([], columns=self._REGW_COLS)
            return self._regw_df.copy()

        # The fit snapshot exists (guarded above) and a converged J>=2 fit always captured the
        # matrices, so these are non-None here (narrow for the type checker).
        assert snap.fit_X1s is not None and snap.fit_X0s is not None
        w_reg, rank_deficient, weight_sum = _regression_weights(snap.fit_X1s, snap.fit_X0s)
        if rank_deficient:
            warnings.warn(
                "regression_weights(): the intercept-augmented predictor matrix is not full "
                "row rank (more predictors+intercept than donors, or collinear predictors), so "
                "the ADH Gram-inverse form is unavailable; W^reg is the MIN-NORM least-squares "
                "solution and need not sum to 1 (and, being an inexact fit, can differ across "
                "predictor spaces). It still witnesses extrapolation (weights outside [0, 1]); "
                "uniqueness of the least-squares solution depends on the predictor COLUMN rank. "
                "Reduce the predictor set or enlarge the donor pool for a full-row-rank W^reg.",
                UserWarning,
                stacklevel=2,
            )
        rows: List[Dict[str, Any]] = []
        for j, d in enumerate(donor_ids):
            wj = float(w_reg[j])
            extra = max(0.0, -wj, wj - 1.0)
            rows.append(
                {
                    "donor_id": d,
                    "w_reg": wj,
                    "w_sc": float(self.donor_weights.get(d, 0.0)),
                    "extrapolates": bool(wj < 0.0 or wj > 1.0),
                    "abs_extrapolation": float(extra),
                }
            )
        # Most-extrapolating donor first (the flagged donors surface at the top).
        rows.sort(key=lambda r: r["abs_extrapolation"], reverse=True)
        self._regw_rank_deficient = bool(rank_deficient)
        self._regw_n_extrapolating = int(sum(1 for r in rows if r["extrapolates"]))
        self._regw_weight_sum = float(weight_sum)
        self._regw_status = "ran"
        self._regw_df = pd.DataFrame(rows, columns=self._REGW_COLS)
        return self._regw_df.copy()

    def get_regression_weights_df(self) -> pd.DataFrame:
        """
        Get the regression-weight extrapolation table (see :meth:`regression_weights`).

        Survives pickling. Raises if :meth:`regression_weights` has not been run.

        Returns
        -------
        pandas.DataFrame
        """
        if self._regw_df is None:
            raise ValueError("No regression-weight results yet; call regression_weights() first.")
        return self._regw_df.copy()

    _SPARSE_COLS = [
        "size",
        "donor_ids",
        "weights",
        "pre_rmspe",
        "post_rmspe",
        "rmspe_ratio",
        "att",
        "delta_att",
        "n_subsets_evaluated",
        "n_failed",
        "status",
    ]

    def sparse_synthetic_control(
        self, sizes: Optional[Any] = None, max_subsets: int = 50000
    ) -> pd.DataFrame:
        """
        Sparse synthetic-control subset search (ADH 2015 §4, journal pp. 506-507).

        For each target size ``l < J`` (the donor count), exhaustively searches ALL
        ``C(J, l)`` donor subsets — HOLDING ``V`` FIXED at the baseline fit's V (ADH hold V
        fixed to make the combinatorial search tractable, footnote 20) — refits the inner
        simplex weight solve on each subset, and reports the best-fitting size-``l``
        synthetic (lowest pre-period outcome MSPE). This shows how the fit degrades and the
        ATT moves as the synthetic is forced to be sparse (ADH: reducing to ``l = 4, 3, 2``
        degrades fit "moderately", ``l = 1`` much worse — a single-match design close to
        DiD). A thin re-run of the validated inner solver: the analytical inference contract
        is unchanged (``se``/``t_stat``/``p_value``/``conf_int``/``is_significant`` stay NaN).

        Parameters
        ----------
        sizes : int or sequence of int, optional
            Target sparsity size(s) ``l``. Default None sweeps ``[1, 2, 3]`` (clipped to
            ``l < J``). A DEFAULTED size whose ``C(J, l)`` exceeds ``max_subsets`` is SKIPPED
            with a warning (a defaulted call never raises); an EXPLICITLY requested ``l`` with
            ``C(J, l) > max_subsets`` raises ValueError instead. Each explicit ``l`` must
            satisfy ``1 <= l <= J - 1``.
        max_subsets : int, default 50000
            Guard on the exhaustive search. An explicitly requested size exceeding it raises
            ValueError with guidance (lower ``l``, curate the donor pool, or raise this cap).

        Returns
        -------
        pandas.DataFrame
            A ``status="baseline"`` row first (the full fit; ``size`` = the baseline support
            count, ``delta_att = 0``), then one ``status="ran"`` row per searched size (or a
            ``status="all_subsets_failed"`` row with NaN metrics if every subset of that size
            failed to converge). Columns: ``size``, ``donor_ids`` (winning subset, a tuple),
            ``weights`` (dict), ``pre_rmspe``, ``post_rmspe``, ``rmspe_ratio``, ``att``,
            ``delta_att`` (``att_sparse - full_att``), ``n_subsets_evaluated``, ``n_failed``,
            ``status``.

        Raises
        ------
        ValueError
            If the fit snapshot is unavailable (unpickled result); if ``max_subsets`` is not
            a positive integer; if ``sizes`` is an empty sequence; or if an explicitly
            requested size is out of range or exceeds ``max_subsets``.

        Notes
        -----
        Pre-fit typically degrades as ``l`` shrinks, but strict monotonicity is NOT
        guaranteed: subsets are ranked by the uniform-outcome pre-period MSPE while each
        subset's weights are V-optimal on the *predictor* objective. The diagnostic's signal
        is the degradation of fit and the movement of the ATT as you sparsify.
        """
        if self._fit_snapshot is None:
            raise ValueError(
                "sparse_synthetic_control() requires the fit snapshot on the results "
                "object. This result appears to have been loaded from serialization (which "
                "excludes the snapshot) or produced by an older estimator version. Re-fit "
                "to enable the sparse-SC subset search."
            )
        from diff_diff.synthetic_control import _mspe, _sparse_search_size

        # Validate the search budget up front (before any work): a non-positive or non-integer
        # max_subsets would otherwise silently mis-behave — e.g. NaN makes every `comb > NaN`
        # comparison False, bypassing the cap entirely; <= 0 skips every default size.
        if not isinstance(max_subsets, (int, np.integer)) or bool(max_subsets < 1):
            raise ValueError(f"max_subsets must be a positive integer, got {max_subsets!r}.")

        snap = self._fit_snapshot
        J = len(snap.donor_ids)

        # Baseline row: read DIRECTLY from the full fit (do NOT re-fit) so delta_att=0 is exact.
        baseline_row = {
            "size": len(snap.weighted_donor_ids),
            "donor_ids": tuple(snap.weighted_donor_ids),
            "weights": dict(self.donor_weights),
            "pre_rmspe": float(self.pre_rmspe),
            "post_rmspe": float(np.sqrt(_mspe(self.gap_path, snap.post_periods))),
            "rmspe_ratio": float(self.rmspe_ratio),
            "att": float(self.att),
            "delta_att": 0.0,
            "n_subsets_evaluated": 0,
            "n_failed": 0,
            "status": "baseline",
        }

        # Fail closed on a non-converged treated fit: an under-optimized baseline ATT makes
        # every sparse delta_att meaningless (mirrors leave_one_out()).
        if not self._fit_converged:
            warnings.warn(
                "sparse_synthetic_control() skipped: the treated unit's own SCM fit did not "
                "converge at fit time, so the baseline ATT is not a valid optimum to compare "
                "sparse refits against. Re-fit with a larger optimizer_options['maxiter'] / more "
                "n_starts.",
                UserWarning,
                stacklevel=2,
            )
            self._sparse_status = "treated_fit_nonconverged"
            self._sparse_gaps = {}
            self._sparse_df = pd.DataFrame([baseline_row], columns=self._SPARSE_COLS)
            return self._sparse_df.copy()

        if J < 2:
            warnings.warn(
                "sparse_synthetic_control requires at least 2 donors (a sparse subset must "
                f"be smaller than the pool); only {J} available. Returning the baseline "
                "fit only.",
                UserWarning,
                stacklevel=2,
            )
            self._sparse_status = "too_few_donors"
            self._sparse_gaps = {}
            self._sparse_df = pd.DataFrame([baseline_row], columns=self._SPARSE_COLS)
            return self._sparse_df.copy()

        # Resolve the requested sizes: default sweep [1,2,3] (skip over-cap), or explicit.
        explicit = sizes is not None
        if sizes is None:
            requested = [size for size in (1, 2, 3) if size < J]
        else:
            # Normalize a scalar to a 1-list; anything else must be a sequence.
            raw = [sizes] if isinstance(sizes, (int, np.integer, float)) else None
            if raw is None:
                try:
                    raw = list(sizes)
                except TypeError:
                    raise ValueError(f"sizes must be an int or a sequence of ints, got {sizes!r}.")
            if not raw:
                raise ValueError(
                    "sizes must be a non-empty int or sequence of ints (got an empty "
                    "sequence); pass e.g. sizes=[1, 2, 3] or leave sizes=None for the default."
                )
            requested = []
            for s in raw:
                # Reject bool (an int subclass) and non-integral values: int(2.9) would
                # silently truncate to a DIFFERENT requested size than the caller intended.
                if isinstance(s, bool) or not isinstance(s, (int, np.integer)):
                    raise ValueError(
                        f"sparse_synthetic_control sizes must be integer(s); got {s!r} "
                        f"(type {type(s).__name__})."
                    )
                requested.append(int(s))

        search_sizes: List[int] = []
        for size in requested:
            if not (1 <= size <= J - 1):
                if explicit:
                    raise ValueError(
                        f"sparse_synthetic_control size l={size} is out of range; each size "
                        f"must satisfy 1 <= l <= J-1 = {J - 1}."
                    )
                continue  # defaulted sizes are pre-clipped; belt-and-suspenders
            n_sub = comb(J, size)
            if n_sub > max_subsets:
                if explicit:
                    raise ValueError(
                        f"sparse_synthetic_control size l={size} requires "
                        f"C({J},{size})={n_sub} inner solves, exceeding "
                        f"max_subsets={max_subsets}. Lower l, curate the donor pool, or raise "
                        "max_subsets (the search is exhaustive by design)."
                    )
                warnings.warn(
                    f"sparse_synthetic_control: skipping default size l={size} — "
                    f"C({J},{size})={n_sub} exceeds max_subsets={max_subsets}. Pass "
                    f"sizes=[{size}] with a larger max_subsets to force it.",
                    UserWarning,
                    stacklevel=2,
                )
                continue
            search_sizes.append(size)

        sparse_rows: List[Dict[str, Any]] = [baseline_row]
        sparse_gaps: Dict[int, Dict[Any, float]] = {}
        deltas: List[float] = []
        for size in search_sizes:
            res = _sparse_search_size(snap, size)
            if res["all_failed"]:
                warnings.warn(
                    f"sparse_synthetic_control: all C({J},{size})="
                    f"{res['n_subsets_evaluated']} size-{size} subsets failed to converge; "
                    "row reported with status='all_subsets_failed' and NaN metrics.",
                    UserWarning,
                    stacklevel=2,
                )
                sparse_rows.append(
                    {
                        "size": size,
                        "donor_ids": None,
                        "weights": None,
                        "pre_rmspe": np.nan,
                        "post_rmspe": np.nan,
                        "rmspe_ratio": np.nan,
                        "att": np.nan,
                        "delta_att": np.nan,
                        "n_subsets_evaluated": res["n_subsets_evaluated"],
                        "n_failed": res["n_failed"],
                        "status": "all_subsets_failed",
                    }
                )
                continue
            delta = float(res["att"]) - float(self.att)
            deltas.append(delta)
            sparse_gaps[size] = res["gap_path"]
            sparse_rows.append(
                {
                    "size": size,
                    "donor_ids": res["donor_ids"],
                    "weights": res["weights"],
                    "pre_rmspe": res["pre_rmspe"],
                    "post_rmspe": res["post_rmspe"],
                    "rmspe_ratio": res["rmspe_ratio"],
                    "att": float(res["att"]),
                    "delta_att": delta,
                    "n_subsets_evaluated": res["n_subsets_evaluated"],
                    "n_failed": res["n_failed"],
                    "status": "ran",
                }
            )

        self._sparse_gaps = sparse_gaps
        self._sparse_max_abs_delta_att = max((abs(d) for d in deltas), default=None)
        self._sparse_status = "ran"
        self._sparse_df = pd.DataFrame(sparse_rows, columns=self._SPARSE_COLS)
        return self._sparse_df.copy()

    def get_sparse_synthetic_control_df(self) -> pd.DataFrame:
        """
        Get the sparse synthetic-control table (see :meth:`sparse_synthetic_control`).

        Survives pickling. Raises if :meth:`sparse_synthetic_control` has not been run.

        Returns
        -------
        pandas.DataFrame
        """
        if self._sparse_df is None:
            raise ValueError(
                "No sparse synthetic-control results yet; call sparse_synthetic_control() first."
            )
        return self._sparse_df.copy()

    def get_sparse_synthetic_control_gaps(self) -> pd.DataFrame:
        """
        Long-form per-size sparse gap paths, for the overlay ("spaghetti") plot.

        One row per (size, period) for every searched size's winning subset. Columns:
        ``size``, ``period``, ``gap``, ``phase`` (``"pre"``/``"post"``) — mirroring
        :meth:`get_gap_df`. These per-period paths are panel-derived and are NOT retained
        after pickling.

        Returns
        -------
        pandas.DataFrame

        Raises
        ------
        ValueError
            If :meth:`sparse_synthetic_control` has not been run, or if the gap paths were
            dropped on pickling (re-fit and re-run to recompute them).
        """
        if self._sparse_df is None:
            raise ValueError(
                "No sparse synthetic-control results yet; call sparse_synthetic_control() first."
            )
        if self._sparse_gaps is None:
            raise ValueError(
                "Sparse synthetic-control gap paths are not retained after pickling "
                "(panel-derived); re-run sparse_synthetic_control() on a freshly fitted "
                "result to recompute them."
            )
        rows: List[Dict[str, Any]] = []
        for size, gap_path in self._sparse_gaps.items():
            for period in list(self.pre_periods) + list(self.post_periods):
                if period in gap_path:
                    phase = "post" if period in self.post_periods else "pre"
                    rows.append(
                        {
                            "size": size,
                            "period": period,
                            "gap": gap_path[period],
                            "phase": phase,
                        }
                    )
        return pd.DataFrame(rows, columns=["size", "period", "gap", "phase"])

    # =====================================================================
    # Confidence sets by test inversion (Firpo & Possebom 2018, §4)
    # =====================================================================

    def _require_placebo_reference(self, n_starts: Optional[int]) -> None:
        """Ensure an in-space placebo reference set is available for test inversion.

        Lazily runs :meth:`in_space_placebo` when no reference set has been built yet
        (raising the same ValueError as that method if the fit snapshot is missing, e.g.
        on an unpickled result). If a reference set already exists, a non-None ``n_starts``
        is **ignored with a UserWarning** — the test inversion reuses the single stored set
        (every sharp null re-ranks the SAME gaps), so honouring ``n_starts`` would mean an
        expensive O(J) re-fit that the caller did not ask for. Raises ValueError when no
        valid reference set could be produced (fewer than 2 donors, a non-converged treated
        fit, or all donor refits failed / were structurally infeasible) — there is then no
        permutation distribution to invert.
        """
        if self._placebo_gaps is None:
            # Builds the reference set; raises ValueError if the snapshot is unavailable.
            self.in_space_placebo(n_starts=n_starts)
        elif n_starts is not None:
            warnings.warn(
                "n_starts is ignored: the in-space placebo reference set was already "
                "computed and is reused (every sharp null / grid value re-ranks the same "
                "placebo gaps). Re-fit with a different n_starts to rebuild it with another "
                "multistart count (the placebos must use the fit's own n_starts).",
                UserWarning,
                stacklevel=3,
            )
        if not self._placebo_gaps or self._placebo_status != "ran":
            reasons = {
                "treated_fit_nonconverged": (
                    "the treated unit's own SCM fit did not converge at fit time, so its "
                    "RMSPE ratio is not a valid optimum to rank against placebos"
                ),
                "too_few_donors": (
                    "fewer than 2 donors are available (with one, the treated unit and "
                    "the donor are each other's synthetic control)"
                ),
                "all_placebos_failed": (
                    "every donor refit failed to converge, so no placebo entered the "
                    "reference set"
                ),
                "all_placebos_infeasible": (
                    "every donor refit was structurally infeasible (under v_method='cv' "
                    "the pseudo-treated donor pool is indistinguishable in a re-aggregated "
                    "CV window), so no placebo entered the reference set"
                ),
                "all_placebos_unusable": (
                    "no donor refit was usable — some failed to converge and some were "
                    "structurally infeasible — so no placebo entered the reference set"
                ),
            }
            default_reason = "no valid in-space placebo reference set was produced"
            status = self._placebo_status
            reason = reasons.get(status, default_reason) if status is not None else default_reason
            raise ValueError(
                "Confidence set / sharp-null test requires a valid in-space placebo "
                f"reference set, but {reason}. (See the in_space_placebo() warning above.)"
            )

    @staticmethod
    def _coerce_effect_path(effect: Any, n_post: int) -> np.ndarray:
        """Coerce ``effect`` to a length-``n_post`` post-period effect path ``f(t)``.

        A scalar broadcasts to a constant path (Eq 11 with ``f(t) = c``); a 1-D array must
        have one finite value per post period, aligned to the calendar-sorted
        ``post_periods``. Fails closed on a wrong length or any non-finite value.
        """
        arr = np.asarray(effect, dtype=float)
        if arr.ndim == 0:
            f = np.full(n_post, float(arr), dtype=float)
        elif arr.ndim == 1:
            if arr.shape[0] != n_post:
                raise ValueError(
                    f"effect path has length {arr.shape[0]} but there are {n_post} "
                    "post-treatment periods; pass a scalar (a constant-in-time effect) or "
                    f"a length-{n_post} array aligned to post_periods (calendar order)."
                )
            f = arr
        else:
            raise ValueError(
                "effect must be a scalar (constant effect) or a 1-D array (one value per "
                f"post period), got a {arr.ndim}-D array."
            )
        if not np.all(np.isfinite(f)):
            raise ValueError("effect contains non-finite (NaN/inf) values.")
        return f

    def test_sharp_null(
        self,
        effect: Any,
        *,
        gamma: float = 0.1,
        n_starts: Optional[int] = None,
    ) -> pd.Series:
        """Test a sharp null hypothesis on the treatment-effect path (Firpo & Possebom 2018, §4.1).

        Tests ``H_0^f``: whichever unit is treated, its post-period effect is ``f(t)``
        (Eq 11). The treated unit's post-period residual is its gap minus ``f(t)``. The
        residual of placebo ``j`` is its gap plus ``w_j1·f(t)``, where ``w_j1`` is the weight
        its synthetic control puts on the treated unit: had ``j`` been the treated one, the
        treated unit would have had ``Y_1t − f(t)`` and ``j`` itself ``Y_jt + f(t)``, and the
        statistic subtracts ``f(t)`` again. The treated unit's modified RMSPE ratio is then
        ranked against the placebos' (Eqs 12–13 at ``φ = 0``, ``v = (1,…,1)`` — the
        equal-weights benchmark). The
        synthetic controls are NOT refit: the weights use pre-period data only, so this
        reuses the gap paths and per-unit
        denominators :meth:`in_space_placebo` already computed (run lazily here if needed).
        At ``effect = 0`` the p-value is identically the benchmark ``placebo_p_value``
        (Eq 5 = Eq 13 with ``f ≡ 0``).

        Parameters
        ----------
        effect : float or array-like
            The hypothesized post-period effect ``f(t)``: a scalar (a constant-in-time
            effect, Eq 11), or a length-``n_post_periods`` array aligned to ``post_periods``
            in calendar order (an arbitrary path — e.g. an intervention cost path or a
            theory-predicted shape).
        gamma : float, default 0.1
            Test level; the null is rejected when ``p^f < gamma`` (strictly). The permutation
            p-value is granular in ``1/(J+1)`` (Firpo & Possebom fn 8), so not every nominal
            level is attainable: at ``gamma = 1/(J+1)`` nothing is ever rejected. An effect with
            ``p^f = gamma`` is not rejected but is outside :meth:`confidence_set` (Eq 14).
            If every unit was equally likely to be the treated one and every placebo refit is
            in the reference set, then in exact arithmetic the p-value of the true effect is at
            most ``k/(J+1)`` with probability ``k/(J+1)``, or less with ties. Rounding can break
            a tie and make it more (see REGISTRY.md).
        n_starts : int, optional
            Multistart count for the lazy :meth:`in_space_placebo` run; ignored (with a
            warning) if the reference set already exists.

        Returns
        -------
        pandas.Series
            ``p_value`` (``p^f``), ``reject`` (``p^f < gamma``), ``gamma``,
            ``rmspe_f_treated`` (the treated unit's modified RMSPE ratio), ``n_placebos``
            (reference-set size), ``n_failed``.

        Raises
        ------
        ValueError
            If ``gamma`` is not in ``(0, 1)``, ``effect`` has the wrong shape / non-finite
            values, or no valid placebo reference set is available (see
            :meth:`in_space_placebo`).
        """
        from diff_diff.synthetic_control import _sharp_null_pvalue

        if not (0.0 < float(gamma) < 1.0):
            raise ValueError(f"gamma must be in (0, 1), got {gamma!r}")
        self._require_placebo_reference(n_starts)
        post_periods = list(self.post_periods)
        f_post = self._coerce_effect_path(effect, len(post_periods))
        assert (
            self._placebo_gaps is not None
            and self._placebo_pre_denoms is not None
            and self._placebo_treated_weights is not None
        )
        p, r1, n_ref = _sharp_null_pvalue(
            self.gap_path,
            self._placebo_gaps,
            post_periods,
            f_post,
            self._placebo_pre_denoms,
            self.treated_unit,
            treated_weights=self._placebo_treated_weights,
        )
        return pd.Series(
            {
                "p_value": float(p),
                "reject": bool(p < float(gamma)),
                "gamma": float(gamma),
                "rmspe_f_treated": float(r1),
                "n_placebos": int(n_ref),
                "n_failed": int(self.n_failed),
            }
        )

    def confidence_set(
        self,
        *,
        family: str = "constant",
        gamma: float = 0.1,
        bounds: Optional[Tuple[float, float]] = None,
        n_grid: int = 200,
        n_starts: Optional[int] = None,
    ) -> pd.DataFrame:
        """Confidence set for the treatment-effect path by test inversion (Firpo & Possebom 2018, §4.2).

        Inverts the sharp-null test (:meth:`test_sharp_null`) over a one-parameter effect
        family: the confidence set is every parameter value whose sharp null is **not
        rejected**, ``{ param : p^param > gamma }`` (Eq 14, **strict** inequality). Two
        families are supported:

        - ``family="constant"`` — ``f(t) = c`` (Eq 15); the set is a confidence **interval**
          for a constant-in-time effect (Eq 16). The parameter column is ``c``.
        - ``family="linear"`` — ``f(t) = c̃·(t − T0)`` with the 1-based post-period index
          ``(t − T0)`` (Eq 17); the set is a confidence **set** over the slope ``c̃``
          (Eq 18). The parameter column is ``c_tilde``.

        The inversion is a pure re-ranking of the stored placebo gaps (no synthetic-control
        refits): :meth:`in_space_placebo` is run lazily if needed, then each value only
        recomputes ``p^param``. With ``bounds=None`` the set is recovered **exactly**:
        ``p^param`` is piecewise-constant (each placebo's indicator flips only at the real
        roots of a quadratic in ``param``), so each placebo counts on closed intervals between
        its roots (closed, because a tie counts under ``≥``), and the set is where enough of
        them overlap for ``p`` to exceed ``gamma`` — with NO centering or monotonicity
        assumption (accepted tails, disjoint components and isolated points are handled).
        The set is exact for the stored gaps, weights and denominators; :meth:`test_sharp_null`
        and the returned table work in floating point, so they can differ from it within
        rounding of an endpoint, and anywhere if a placebo ties the treated unit up to rounding.
        A rejected gap is reported only if a float lies strictly inside it, and an endpoint
        beyond the range of a float is reported as infinite.
        With explicit ``bounds`` a fixed ``linspace(*bounds, n_grid)`` grid is scanned instead
        (grid-limited membership).

        **Boundary convention (paper-sourced, Eq 14):** membership is the *strict* inequality
        ``p^param > gamma``. The permutation p-value is discrete (a multiple of ``1/(J+1)``),
        so ``p = gamma`` is reachable and is **excluded** from the set.

        The result is stored on the object: the summary on
        :attr:`effect_confidence_set` (``{family, parameter, gamma, lower, upper,
        contiguous, boundary, point_estimate, n_grid, n_placebos, status}``, surviving
        pickling) and an inspection grid on :meth:`get_confidence_set_df`. The analytical
        ``conf_int`` / ``se`` stay NaN — this is a separate permutation object.

        Parameters
        ----------
        family : {"constant", "linear"}, default "constant"
            The one-parameter effect family to invert over.
        gamma : float, default 0.1
            Confidence level is ``1 − gamma``; ``p^param > gamma`` defines membership.
        bounds : (float, float), optional
            Fixed ``(lo, hi)`` grid for the parameter. Default None uses exact breakpoint
            inversion (a fixed grid is used only when ``bounds`` is supplied).
        n_grid : int, default 200
            Number of grid points evaluated for the returned table (>= 2).
        n_starts : int, optional
            Multistart count for the lazy :meth:`in_space_placebo` run; ignored (with a
            warning) if the reference set already exists.

        Returns
        -------
        pandas.DataFrame
            Columns ``param`` (``c`` for constant, ``c̃`` for linear), ``p_value``
            (``p^param``), ``in_set`` (``p^param > gamma``). Empty for an ``"empty"`` set;
            an ``"unbounded"`` exact set with finite breakpoints still returns an inspection
            grid over a padded breakpoint range (see :attr:`effect_confidence_set`
            ``status``). The grid is for inspection: with ``bounds=None`` its first and last
            accepted points need not be the endpoints of the set.

        Raises
        ------
        ValueError
            If ``family`` is unknown, ``gamma`` not in ``(0, 1)``, ``n_grid < 2``, ``bounds``
            malformed, no valid placebo reference set is available, or every effect in the
            set is beyond the range of a float.
        """
        from diff_diff.synthetic_control import _invert_sharp_null

        if family not in ("constant", "linear"):
            raise ValueError(f"family must be 'constant' or 'linear', got {family!r}")
        if not (0.0 < float(gamma) < 1.0):
            raise ValueError(f"gamma must be in (0, 1), got {gamma!r}")
        if not isinstance(n_grid, (int, np.integer)) or n_grid < 2:
            raise ValueError(f"n_grid must be an integer >= 2, got {n_grid!r}")
        if bounds is not None:
            # Guard the type/length BEFORE indexing so a malformed scalar raises the
            # documented ValueError (not a bare TypeError from len()/subscription).
            if (
                not isinstance(bounds, (tuple, list, np.ndarray))
                or len(bounds) != 2
                or not all(isinstance(b, (int, float, np.integer, np.floating)) for b in bounds)
                or not all(np.isfinite(float(b)) for b in bounds)
            ):
                raise ValueError(f"bounds must be a finite (lo, hi) pair, got {bounds!r}")
            if float(bounds[1]) <= float(bounds[0]):
                raise ValueError(f"bounds must satisfy hi > lo, got {bounds!r}")
            _require_finite_bounds_width(bounds)
        self._require_placebo_reference(n_starts)
        assert (
            self._placebo_gaps is not None
            and self._placebo_pre_denoms is not None
            and self._placebo_treated_weights is not None
        )
        res = _invert_sharp_null(
            self.gap_path,
            self._placebo_gaps,
            list(self.post_periods),
            self._placebo_pre_denoms,
            self.treated_unit,
            family,
            float(gamma),
            bounds=(None if bounds is None else (float(bounds[0]), float(bounds[1]))),
            n_grid=int(n_grid),
            treated_weights=self._placebo_treated_weights,
        )
        status = res["status"]
        if status == "unbounded":
            extra = (
                " The accepted set is ALSO non-contiguous (e.g. two accepted tails with a "
                "rejected middle, NOT the whole line), so [lower, upper] is only the hull — "
                "inspect get_confidence_set_df() for the structure."
                if not res["contiguous"]
                else ""
            )
            warnings.warn(
                "Confidence set is unbounded: either gamma is below the permutation "
                "granularity 1/(J+1) (so no effect is ever excluded — Firpo & Possebom "
                "fn 8), or enough placebos keep an RMSPE ratio at least as large as the "
                "treated unit's however large the hypothesized effect is on that side, so "
                "its p-value stays above gamma. Reported endpoint(s) are +/-inf (also if an "
                "endpoint is beyond the range of a float)." + extra,
                UserWarning,
                stacklevel=2,
            )
        elif status == "empty":
            warnings.warn(
                f"Confidence set is empty: {_empty_confidence_set_text(family, gamma)}. "
                "Endpoints are NaN.",
                UserWarning,
                stacklevel=2,
            )
        elif not res["contiguous"]:
            warnings.warn(
                "Confidence set is non-contiguous (the permutation p-value does not "
                "exceed gamma at some effects inside it); [lower, upper] is reported as the "
                "hull. Inspect get_confidence_set_df() for the p-values on a grid.",
                UserWarning,
                stacklevel=2,
            )
        self.effect_confidence_set = {
            "family": family,
            "parameter": "c" if family == "constant" else "c_tilde",
            "gamma": float(gamma),
            "lower": float(res["lower"]),
            "upper": float(res["upper"]),
            "contiguous": bool(res["contiguous"]),
            "boundary": "strict",
            "point_estimate": float(res["point_estimate"]),
            "n_grid": int(n_grid),
            "n_placebos": int(res["n_ref"]),
            "status": status,
        }
        self._confidence_set_df = pd.DataFrame(res["grid"], columns=["param", "p_value", "in_set"])
        return self._confidence_set_df.copy()

    def get_confidence_set_df(self) -> pd.DataFrame:
        """Get the confidence set's inspection grid (see :meth:`confidence_set`).

        Columns: ``param`` (``c`` constant / ``c̃`` linear), ``p_value`` (``p^param``),
        ``in_set`` (``p^param > gamma``). Survives pickling. Raises if
        :meth:`confidence_set` has not been run.

        Returns
        -------
        pandas.DataFrame
        """
        if self._confidence_set_df is None:
            raise ValueError("No confidence set yet; call confidence_set() first.")
        return self._confidence_set_df.copy()

    # =====================================================================
    # Conformal inference (Chernozhukov-Wüthrich-Zhu 2021) — opt-in.
    # A self-contained inference layer that fits its OWN permutation-invariant
    # constrained-LS proxy (CWZ §2.3 eqs 3-4) under the null on all periods and
    # permutes residuals OVER TIME for the single treated unit. Independent of the
    # cross-unit in-space placebo (that is the Firpo path). The analytical
    # se/t/p/ci stay NaN throughout. See diff_diff/conformal.py and the
    # ## SyntheticControl section of docs/methodology/REGISTRY.md.
    # =====================================================================

    @staticmethod
    def _coerce_q(q: Any) -> Any:
        """Validate the ``S_q`` norm order — must be ``1``, ``2``, or ``inf``."""
        from diff_diff.conformal import _INF

        if isinstance(q, str):
            if q.strip().lower() in ("inf", "infinity"):
                return _INF
            raise ValueError(f"q must be 1, 2, or inf, got {q!r}")
        if q == _INF:
            return _INF
        try:
            qf = float(q)
        except (TypeError, ValueError):
            raise ValueError(f"q must be 1, 2, or inf, got {q!r}")
        if qf == _INF:
            return _INF
        if qf == 1.0:
            return 1
        if qf == 2.0:
            return 2
        raise ValueError(f"q must be 1, 2, or inf, got {q!r}")

    def _conformal_panel(self) -> Tuple[np.ndarray, np.ndarray, int, int, List[Any]]:
        """Extract the calendar-ordered (treated, donor) outcome panel for the CWZ layer.

        Returns ``(y1, Y0, n_pre, n_post, donors)`` where ``y1`` ``(T,)`` /
        ``Y0`` ``(T, J)`` are in strict calendar order (sorted pre-period prefix +
        sorted post-period suffix — :attr:`pre_periods` / :attr:`post_periods` are
        built that way in ``fit()``), so the moving-block cyclic shift respects time
        adjacency. Fails closed if the snapshot is
        unavailable (unpickled result), the panel has non-finite cells, or there are
        no donors / too few periods; warns on a single donor (degenerate proxy).
        """
        if self._fit_snapshot is None:
            raise ValueError(
                "conformal inference requires the fit snapshot on the results object. "
                "This result appears to have been loaded from serialization (which "
                "excludes the snapshot) or produced by an older estimator version. "
                "Re-fit to enable conformal inference."
            )
        snap = self._fit_snapshot
        donors = list(snap.donor_ids)
        if len(donors) < 1:
            raise ValueError("conformal inference requires at least one donor unit.")
        pre = list(snap.pre_periods)
        post = list(snap.post_periods)
        n_pre, n_post = len(pre), len(post)
        if n_pre + n_post < 2:
            raise ValueError("conformal inference requires at least 2 time periods.")
        if n_post < 1:
            raise ValueError("conformal inference requires at least one post period.")
        cal = pre + post  # calendar order
        Y = snap.pivots[snap.outcome]
        y1 = Y.loc[cal, snap.treated_id].to_numpy(dtype=float)
        Y0 = Y.loc[cal, _input_boundary._labels_like(donors, Y.columns)].to_numpy(dtype=float)
        if not (np.all(np.isfinite(y1)) and np.all(np.isfinite(Y0))):
            raise ValueError(
                "conformal inference: the outcome panel has non-finite (NaN/inf) cells."
            )
        if len(donors) == 1:
            warnings.warn(
                "conformal inference with a single donor: the synthetic control is forced "
                "to that donor (w=[1]), so the proxy is degenerate and the inference is not "
                "meaningful. Provide >= 2 donors.",
                UserWarning,
                stacklevel=3,
            )
        return y1, Y0, n_pre, n_post, donors

    @staticmethod
    def _coerce_alternative(alternative: str, q: Any = 1) -> str:
        """Validate ``alternative`` and its interaction with ``q``.

        One-sided alternatives use the SIGNED average-effect statistic (CWZ
        Remark 1 — the permutation framework is statistic-agnostic; the paper
        has no dedicated one-sided section), for which the ``S_q`` norm order
        does not apply: ``q`` must be left at its default 1.
        """
        if alternative not in ("two-sided", "greater", "less"):
            raise ValueError(
                "alternative must be 'two-sided', 'greater', or 'less', " f"got {alternative!r}"
            )
        if alternative != "two-sided" and q != 1:
            raise ValueError(
                "q applies only to the two-sided S_q statistic; one-sided "
                "alternatives use the signed average-effect statistic "
                f"(CWZ Remark 1). Got q={q!r} with alternative={alternative!r}."
            )
        return alternative

    def _conformal_covariate_rows(
        self, covariates: Optional[List[str]], cal_periods: List[Any]
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """Build stacked covariate-matching rows for the CWZ proxy (eq 4 note).

        ``covariates`` names variables retained in the fit snapshot's pivots
        (any variable the estimator pivoted — predictors or additional
        columns). For each variable the treated column and donor columns over
        ``cal_periods`` are stacked as extra matching rows. Rows are stacked
        RAW — the paper's "(transformations of) covariates" delegates scaling
        to the caller, so pre-scale variables of very different magnitudes.
        Returns ``(None, None)`` when ``covariates`` is None/empty.
        """
        if not covariates:
            return None, None
        # CWZ builds Z(θ0) by null-imputing ONLY the outcome; covariates
        # enter as their NO-INTERVENTION values. Pulling observed pivot
        # values is therefore only valid for covariates unaffected by the
        # policy — a policy-affected covariate leaks treated post-period
        # intervention information into the proxy weights and the p-value
        # silently conditions on it. Warn on every covariate run so the
        # assumption is on the record (no-silent-failures contract).
        warnings.warn(
            "conformal covariate matching assumes the covariates are "
            "UNAFFECTED by the intervention (their observed post-period "
            "values are used as no-intervention values in Z(theta0); only "
            "the outcome is null-imputed). A policy-affected covariate "
            "leaks treatment information into the proxy. Pass only "
            "exogenous covariates.",
            UserWarning,
            stacklevel=3,
        )
        snap = self._fit_snapshot
        assert snap is not None
        donors = list(snap.donor_ids)
        x1_parts: List[np.ndarray] = []
        X0_parts: List[np.ndarray] = []
        for var in covariates:
            if var == snap.outcome:
                raise ValueError(
                    f"covariates must not include the outcome ({var!r}); the "
                    "outcome rows are always in the proxy objective."
                )
            if var not in snap.pivots:
                raise ValueError(
                    f"covariate {var!r} is not in the fit snapshot's pivoted "
                    f"variables {sorted(snap.pivots.keys())!r}. Pass a variable "
                    "the SyntheticControl fit pivoted (e.g. a predictor)."
                )
            piv = snap.pivots[var]
            missing = [c for c in cal_periods if c not in piv.index]
            if missing:
                raise ValueError(
                    f"covariate {var!r} is missing periods {missing[:5]!r} in the " "fitted panel."
                )
            x1 = piv.loc[cal_periods, snap.treated_id].to_numpy(dtype=float)
            X0 = piv.loc[cal_periods, _input_boundary._labels_like(donors, piv.columns)].to_numpy(
                dtype=float
            )
            if not (np.all(np.isfinite(x1)) and np.all(np.isfinite(X0))):
                raise ValueError(
                    f"covariate {var!r} has non-finite cells over the requested "
                    "periods; conformal covariate matching requires a complete "
                    "finite panel."
                )
            x1_parts.append(x1)
            X0_parts.append(X0)
        return np.concatenate(x1_parts), np.vstack(X0_parts)

    def conformal_test(
        self,
        effect: Any,
        *,
        q: Any = 1,
        alternative: str = "two-sided",
        covariates: Optional[List[str]] = None,
        scheme: str = "moving_block",
        n_iid: int = 10000,
        seed: Optional[int] = None,
    ) -> pd.Series:
        """Joint sharp-null conformal test ``H0: θ = effect`` (Chernozhukov-Wüthrich-Zhu 2021, §2.2).

        Imputes the counterfactual treated outcomes under the null (subtracts the
        hypothesized post-period effect path), fits the canonical CWZ constrained-LS
        synthetic-control proxy on **all** periods under that null (eqs 3-4 — simplex
        weights on raw outcomes, NO V-matrix; distinct from the headline ADH
        V-matrix weights, as the exactness theory requires a time-permutation-invariant
        proxy), and computes the permutation p-value (eq 2) of the statistic
        ``S_q(û) = ((1/√T*)·Σ_{t>T0}|û_t|^q)^{1/q}`` by reshuffling residuals over
        time. The proxy is fit ONCE (footnote 7); only residuals are permuted.

        This is a SEPARATE permutation object from the analytical inference: ``se`` /
        ``t_stat`` / ``p_value`` / ``conf_int`` / ``is_significant`` stay NaN.

        Parameters
        ----------
        effect : float or array-like
            The hypothesized post-period effect trajectory ``θ0``: a scalar (a
            constant-in-time effect) or a length-``n_post_periods`` array aligned to
            ``post_periods`` in calendar order.
        q : {1, 2, inf}, default 1
            The ``S_q`` norm order. ``1`` (robust to heavy tails — the paper's
            application default), ``2`` (permanent effects), ``inf`` (= ``max|û_t|``,
            large temporary effects). Two-sided only; one-sided alternatives
            fix ``q=1`` (signed statistic).
        alternative : {"two-sided", "greater", "less"}, default "two-sided"
            ``"two-sided"`` uses the paper's ``S_q`` magnitude statistic.
            One-sided alternatives use the SIGNED average-effect statistic
            ``S(û) = T_*^{-1/2}·Σ_{t>T0} û_t`` (CWZ Remark 1 — the
            permutation framework is valid for any statistic; the paper has
            no dedicated one-sided section): ``"greater"`` rejects when the
            treated outcomes sit ABOVE the counterfactual proxy (``θ > θ0``),
            ``"less"`` mirrors it. Requires ``q=1``. On the CI surfaces the
            inversion yields half-lines: ``[lower, +inf)`` for
            ``"greater"``, ``(-inf, upper]`` for ``"less"``.
        covariates : list of str, optional
            Variable names (pivoted by the fit — e.g. ``predictors``) whose
            treated/donor series are stacked as covariate-matching rows in
            the CWZ proxy objective (the paper after eq 6: "straightforward
            to incorporate (transformations of) covariates X_jt into the
            estimation problems (4) and (6)"). Rows are stacked RAW — no
            internal standardization; pre-scale covariates of very different
            magnitudes. Residuals and the permutation p-value remain
            outcome-only, so exactness is preserved (covariate rows are
            fixed features of every permuted dataset). **Exogeneity
            assumption (warned on every run):** ``Z(θ0)`` null-imputes ONLY
            the outcome — covariate values enter as observed, i.e. as
            no-intervention paths, so covariates must be unaffected by the
            policy; a policy-affected covariate leaks treated post-period
            information into the proxy.
        scheme : {"moving_block", "iid"}, default "moving_block"
            The permutation set. ``"moving_block"`` (``Π_→``, ``T`` cyclic shifts) is
            valid under serially-dependent / stationary weakly-dependent errors
            (Assumption 2.2) — the robust default; ``"iid"`` (``Π_all``, sampled) is
            valid under i.i.d. errors (Assumption 2.1) and gives finer p-values.
        n_iid : int, default 10000
            Number of random permutations drawn for ``scheme="iid"`` (ignored for
            moving-block, which is the exact ``T``-element set). Exact ``T!``
            enumeration is used when ``T! <= n_iid``.
        seed : int, optional
            RNG seed for ``scheme="iid"`` sampling. Default uses the fit's seed.
            Moving-block is deterministic.

        Returns
        -------
        pandas.Series
            ``p_value``, ``S_observed``, ``q``, ``scheme``, ``n_perms`` (``|Π|``),
            ``n_post``, ``proxy_converged``.

        Raises
        ------
        ValueError
            If ``q`` / ``scheme`` / ``n_iid`` are invalid, ``effect`` has the wrong
            shape / non-finite values, or the fit snapshot is unavailable.
        """
        from diff_diff.conformal import _INF, _make_perms, _single_null_pvalue

        q = self._coerce_q(q)
        alternative = self._coerce_alternative(alternative, q)
        if scheme not in ("moving_block", "iid"):
            raise ValueError(f"scheme must be 'moving_block' or 'iid', got {scheme!r}")
        if not isinstance(n_iid, (int, np.integer)) or n_iid < 1:
            raise ValueError(f"n_iid must be a positive integer, got {n_iid!r}")
        y1, Y0, n_pre, n_post, _ = self._conformal_panel()
        snap0 = self._fit_snapshot
        assert snap0 is not None
        cal = list(snap0.pre_periods) + list(snap0.post_periods)
        x1_rows, X0_rows = self._conformal_covariate_rows(covariates, cal)
        f_post = self._coerce_effect_path(effect, n_post)
        if n_post >= n_pre:
            warnings.warn(
                "CWZ conformal validity is driven by a large pre-period (T0) relative to "
                f"a short post-period (T*); here T0={n_pre} <= T*={n_post}, so the "
                "finite-sample size guarantee is weak. Interpret with caution.",
                UserWarning,
                stacklevel=2,
            )
        snap = self._fit_snapshot
        assert snap is not None  # _conformal_panel already guarded
        n_t = n_pre + n_post
        post_mask = np.zeros(n_t, dtype=bool)
        post_mask[n_pre:] = True
        rng = np.random.default_rng(snap.seed if seed is None else seed)
        perms = _make_perms(n_t, scheme, int(n_iid), rng)
        res = _single_null_pvalue(
            y1,
            Y0,
            post_mask,
            f_post,
            perms,
            q,
            alternative=alternative,
            x1_rows=x1_rows,
            X0_rows=X0_rows,
        )
        if not res["converged"]:
            warnings.warn(
                "conformal proxy did not fully converge; the p-value uses a near-optimal proxy.",
                UserWarning,
                stacklevel=2,
            )
        q_out: Any = float("inf") if q == _INF else int(q)
        self.conformal_inference = {
            "kind": "joint",
            "scheme": scheme,
            "q": q_out,
            "alternative": alternative,
            "covariates": list(covariates) if covariates else None,
            "alpha": None,
            "n_perms": int(res["n_perms"]),
            "n_post": int(n_post),
            "joint_p_value": float(res["p_value"]),
            "proxy_converged": bool(res["converged"]),
            "status": "ran",
        }
        return pd.Series(
            {
                "p_value": float(res["p_value"]),
                "S_observed": float(res["s_observed"]),
                "q": q_out,
                "alternative": alternative,
                "scheme": scheme,
                "n_perms": int(res["n_perms"]),
                "n_post": int(n_post),
                "proxy_converged": bool(res["converged"]),
            }
        )

    def conformal_average_effect(
        self,
        *,
        alpha: float = 0.1,
        alternative: str = "two-sided",
        covariates: Optional[List[str]] = None,
        scheme: str = "moving_block",
        n_iid: int = 10000,
        bounds: Optional[Tuple[float, float]] = None,
        n_grid: int = 200,
        seed: Optional[int] = None,
    ) -> pd.Series:
        """Confidence interval for the AVERAGE post-period effect (Chernozhukov-Wüthrich-Zhu 2021, Appendix A.1).

        Tests ``H0: T*^{-1}·Σ_{t>T0} θ_t = θ̄0`` by **collapsing** the panel into
        non-overlapping ``T*``-blocks (each a per-unit block average), fitting the CWZ
        proxy on the collapsed series, and permuting the **block** residuals — the
        ``T/T*``-block analog of :meth:`conformal_test` (a single post-block). The CI
        is every ``θ̄0`` not rejected at level ``alpha`` (test inversion). The earliest
        ``T0 mod T*`` pre-periods are dropped so the pre-block count is integral (the
        paper assumes ``T/T*`` integer).

        Because the effective sample is only ``T/T*`` blocks and the collapsed series
        has ONE post block, the p-value cannot fall below the share of block
        permutations that leave that block in place: ``T*/T`` for the moving-block set
        and for an exact i.i.d. enumeration alike (the statistic depends only on which
        block residual lands in the post slot, so a larger i.i.d. permutation set does
        NOT lower this floor). When ``alpha`` is below it no value can be rejected and
        the interval is the whole line (``status="unbounded"``); the remedy is a
        larger ``alpha`` or more pre-period blocks. Analytical ``se`` / ``conf_int``
        stay NaN.

        Parameters
        ----------
        alpha : float, default 0.1
            The confidence level is ``1 − alpha``; membership is ``p^θ̄0 > alpha``.
        alternative : {"two-sided", "greater", "less"}, default "two-sided"
            One-sided alternatives use the signed statistic (CWZ Remark 1)
            and invert to a HALF-LINE: ``[lower, +inf)`` for ``"greater"``,
            ``(-inf, upper]`` for ``"less"`` (the infinite side is genuinely
            accepted, not grid-limited). See :meth:`conformal_test`.
        covariates : list of str, optional
            Covariate-matching rows stacked into the CWZ proxy objective
            (raw — pre-scale as needed). See :meth:`conformal_test`.
        scheme : {"moving_block", "iid"}, default "moving_block"
            Permutation set over the collapsed blocks.
        n_iid : int, default 10000
            Random block-permutation draws for ``scheme="iid"`` (exact ``(T/T*)!``
            enumeration when it fits).
        bounds : (float, float), optional
            Fixed ``(lo, hi)`` range for ``θ̄0``, scanned at ``n_grid`` points
            (membership outside it is not certified — an accepted edge is flagged
            ``status="grid_limited"``). Default None scans a range derived from the
            data that contains the finite boundary of the set (the proxy weights lie
            on the simplex, which bounds every residual), then refines it.
        n_grid : int, default 200
            Points per scan (>= 2). The interval's endpoints do not sit on this
            grid: each is located by bisection between the outermost accepted
            candidate and the rejected candidate beyond it, to ``1e-6`` of the
            interval width. ``n_grid`` sets the resolution at which a rejected
            pocket inside the interval (``contiguous=False``) can be detected.
        seed : int, optional
            RNG seed for ``scheme="iid"``. Default uses the fit's seed.

        Returns
        -------
        pandas.Series
            ``lower``, ``upper``, ``point_estimate`` (the average-effect estimate),
            ``status`` (``"ran"``/``"grid_limited"``/``"empty"``/``"unbounded"``), ``contiguous``,
            ``n_perms``, ``n_blocks``, ``n_dropped_pre``, ``n_grid_nonconverged`` (the
            number of candidates evaluated whose proxy fit did not converge; such a
            candidate is kept in the set). Every candidate evaluated is on
            :meth:`get_conformal_grid_df`.

        Raises
        ------
        ValueError
            If ``alpha`` / ``scheme`` / ``n_iid`` / ``n_grid`` / ``bounds`` are invalid,
            ``T0 < T*`` (no full pre-block), or the fit snapshot is unavailable.
        """
        from diff_diff.conformal import (
            _apply_one_sided_endpoints,
            _block_collapse,
            _invert_single_post,
            _make_perms,
            _single_slot_p_floor,
        )

        if scheme not in ("moving_block", "iid"):
            raise ValueError(f"scheme must be 'moving_block' or 'iid', got {scheme!r}")
        if not isinstance(n_iid, (int, np.integer)) or n_iid < 1:
            raise ValueError(f"n_iid must be a positive integer, got {n_iid!r}")
        if not (0.0 < float(alpha) < 1.0):
            raise ValueError(f"alpha must be in (0, 1), got {alpha!r}")
        if not isinstance(n_grid, (int, np.integer)) or n_grid < 2:
            raise ValueError(f"n_grid must be an integer >= 2, got {n_grid!r}")
        alternative = self._coerce_alternative(alternative)
        grid = _validate_conformal_bounds(bounds, int(n_grid))
        y1, Y0, n_pre, n_post, _ = self._conformal_panel()
        if n_pre < n_post:
            raise ValueError(
                f"conformal_average_effect requires T0 >= T* to form at least one full "
                f"pre-block, got T0={n_pre} < T*={n_post}."
            )
        if n_post >= n_pre:
            warnings.warn(
                "CWZ conformal validity is driven by a large pre-period (T0) relative to "
                f"a short post-period (T*); here T0={n_pre} <= T*={n_post}, so the "
                "finite-sample size guarantee is weak. Interpret with caution.",
                UserWarning,
                stacklevel=2,
            )
        y1b, Y0b, n_dropped = _block_collapse(y1, Y0, n_pre, n_post)
        x1b_rows: Optional[np.ndarray] = None
        X0b_rows: Optional[np.ndarray] = None
        if covariates:
            snap_cov = self._fit_snapshot
            assert snap_cov is not None
            cal_cov = list(snap_cov.pre_periods) + list(snap_cov.post_periods)
            x1_rows, X0_rows = self._conformal_covariate_rows(covariates, cal_cov)
            # covariates is non-None on this branch, so rows were built.
            assert x1_rows is not None and X0_rows is not None
            # Covariate rows collapse with the SAME T*-block structure so the
            # collapsed panel remains a coherent Z (each block-averaged
            # covariate row enters the proxy like a block-averaged outcome).
            n_vars = x1_rows.shape[0] // len(cal_cov)
            xb_parts, Xb_parts = [], []
            T_cal = len(cal_cov)
            for v in range(n_vars):
                xv = x1_rows[v * T_cal : (v + 1) * T_cal]
                Xv = X0_rows[v * T_cal : (v + 1) * T_cal]
                xvb, Xvb, _ = _block_collapse(xv, Xv, n_pre, n_post)
                xb_parts.append(xvb)
                Xb_parts.append(Xvb)
            x1b_rows = np.concatenate(xb_parts)
            X0b_rows = np.vstack(Xb_parts)
        if n_dropped:
            warnings.warn(
                f"conformal_average_effect: T0={n_pre} is not a multiple of T*={n_post}; "
                f"dropping the earliest {n_dropped} pre-period(s) to form integral T*-blocks "
                "(CWZ Appendix A.1).",
                UserWarning,
                stacklevel=2,
            )
        n_blocks = int(y1b.shape[0])
        snap = self._fit_snapshot
        assert snap is not None
        rng = np.random.default_rng(snap.seed if seed is None else seed)
        perms = _make_perms(n_blocks, scheme, int(n_iid), rng)
        n_perms = int(perms.shape[0])
        p_floor = _single_slot_p_floor(perms, n_blocks - 1)
        if float(alpha) < p_floor:
            warnings.warn(
                f"alpha={alpha:.3g} is below the permutation granularity of this test: the "
                f"average effect collapses to {n_blocks} blocks with one post block, so the "
                f"p-value cannot fall below {p_floor:.3g} (the share of block permutations "
                "that leave the post block in place; scheme='iid' does not lower it). No "
                "value is ever rejected and the interval is the whole line (unbounded). Use "
                "a larger alpha, or a longer pre-period (more blocks).",
                UserWarning,
                stacklevel=2,
            )
        res = _invert_single_post(
            y1b,
            Y0b,
            n_blocks - 1,
            float(alpha),
            perms,
            grid=grid,
            n_grid=int(n_grid),
            alternative=alternative,
            x1_rows=x1b_rows,
            X0_rows=X0b_rows,
        )
        res = _apply_one_sided_endpoints(res, alternative)
        _warn_conformal_ci_status(res, "conformal_average_effect")
        self.conformal_inference = {
            "kind": "average",
            "scheme": scheme,
            "alpha": float(alpha),
            "alternative": alternative,
            "covariates": list(covariates) if covariates else None,
            "n_perms": n_perms,
            "n_post": int(n_post),
            "n_blocks": n_blocks,
            "n_dropped_pre": int(n_dropped),
            "lower": float(res["lower"]),
            "upper": float(res["upper"]),
            "point_estimate": float(res["point_estimate"]),
            "contiguous": bool(res["contiguous"]),
            "status": res["status"],
        }
        self._conformal_grid_df = pd.DataFrame(
            res["grid"], columns=["param", "p_value", "in_set", "converged"]
        )
        return pd.Series(
            {
                "lower": float(res["lower"]),
                "upper": float(res["upper"]),
                "point_estimate": float(res["point_estimate"]),
                "status": res["status"],
                "contiguous": bool(res["contiguous"]),
                "n_perms": n_perms,
                "n_blocks": n_blocks,
                "n_dropped_pre": int(n_dropped),
                "n_grid_nonconverged": int(res["n_nonconverged"]),
            }
        )

    def get_conformal_grid_df(self) -> pd.DataFrame:
        """Get the conformal test-inversion grid table (see :meth:`conformal_average_effect` / :meth:`conformal_confidence_intervals`).

        One row per DISTINCT candidate value the test was evaluated at, sorted: the
        ``n_grid`` scan rows of each scan made, the point estimate (two-sided
        inversions), and the endpoint-refinement candidates. So the reported
        ``lower`` / ``upper`` are rows of this table, and ``contiguous``,
        ``n_grid_in_set`` and ``n_grid_nonconverged`` are computed from exactly these
        rows. The row count is therefore not ``n_grid`` (it is usually larger).

        Columns: ``param`` (the candidate value), ``p_value`` (``p^param``), ``in_set``
        (``= not (converged and p_value <= alpha)`` — a non-converged candidate is
        indeterminate and stays in the set, so ``in_set`` can be ``True`` even when the
        displayed ``p_value`` is not ``> alpha``), and ``converged`` (the proxy
        solve's convergence flag for that candidate). For pointwise CIs the table is
        the concatenation across post periods (with a ``period`` column). An
        ``unbounded`` interval (``alpha`` below the single-slot p-value floor — see
        :meth:`conformal_average_effect`) short-circuits and returns an EMPTY table.
        Survives pickling. Raises if no conformal inversion has been run.

        Returns
        -------
        pandas.DataFrame
        """
        if self._conformal_grid_df is None:
            raise ValueError(
                "No conformal inversion grid yet; call conformal_average_effect() or "
                "conformal_confidence_intervals() first."
            )
        return self._conformal_grid_df.copy()

    def conformal_confidence_intervals(
        self,
        *,
        alpha: float = 0.1,
        alternative: str = "two-sided",
        covariates: Optional[List[str]] = None,
        scheme: str = "moving_block",
        n_iid: int = 10000,
        bounds: Optional[Tuple[float, float]] = None,
        n_grid: int = 100,
        seed: Optional[int] = None,
    ) -> pd.DataFrame:
        """Pointwise per-period conformal confidence intervals (Chernozhukov-Wüthrich-Zhu 2021, Algorithm 1).

        For each post period ``t``, inverts a conformal test of ``H0: θ_t = c`` over a
        grid of ``c``. Per the paper (§2.2), each per-period test uses the data
        ``Z = (Z_1, …, Z_{T0}, Z_t)`` — the ``T0`` pre-periods PLUS only period ``t``,
        with the **other post-periods dropped** — so it is a clean single-post-period
        (``T*=1``) conformal test on the ``(T0+1)``-length sub-series: impute
        ``Y_{1t} − c``, refit the CWZ proxy on the sub-series, permute the residuals,
        and keep ``c`` iff ``p^c > alpha``. (Because ``T*=1`` here, the ``S_q`` order
        ``q`` is inert — ``S_q = |û_t|`` for every ``q`` — so it is not a parameter.)
        The analytical ``conf_int`` stays ``(NaN, NaN)`` — this is a separate
        permutation object.

        With a single tested period the p-value cannot fall below the share of
        permutations that leave that period in place: ``1/(T0+1)`` for the
        moving-block set and for an exact i.i.d. enumeration alike (a larger i.i.d.
        permutation set does NOT lower this floor). When ``alpha`` is below it every
        per-period interval is the whole line (``status="unbounded"``).

        Parameters
        ----------
        alpha : float, default 0.1
            The confidence level is ``1 − alpha``; membership is ``p^c > alpha``.
        alternative : {"two-sided", "greater", "less"}, default "two-sided"
            One-sided alternatives use the signed statistic (CWZ Remark 1)
            and invert to a HALF-LINE: ``[lower, +inf)`` for ``"greater"``,
            ``(-inf, upper]`` for ``"less"`` (the infinite side is genuinely
            accepted, not grid-limited). See :meth:`conformal_test`.
        covariates : list of str, optional
            Covariate-matching rows stacked into the CWZ proxy objective
            (raw — pre-scale as needed). See :meth:`conformal_test`.
        scheme : {"moving_block", "iid"}, default "moving_block"
            Permutation set over the ``(T0+1)``-length sub-series.
        n_iid : int, default 10000
            Random permutation draws for ``scheme="iid"``.
        bounds : (float, float), optional
            A single fixed ``(lo, hi)`` range applied to EVERY period, scanned at
            ``n_grid`` points (membership outside it is not certified — an accepted
            edge is flagged ``status="grid_limited"``). Default None scans, per
            period, a range derived from the data that contains the finite boundary
            of the set (the proxy weights lie on the simplex, which bounds every
            residual), then refines it.
        n_grid : int, default 100
            Points per scan, per period (>= 2). The endpoints do not sit on this
            grid: each is located by bisection between the outermost accepted
            candidate and the rejected candidate beyond it, to ``1e-6`` of the
            interval width. ``n_grid`` sets the resolution at which a rejected
            pocket inside an interval (``contiguous=False``) can be detected.
        seed : int, optional
            RNG seed for ``scheme="iid"``. Default uses the fit's seed.

        Returns
        -------
        pandas.DataFrame
            One row per post period: ``period``, ``lower``, ``upper``,
            ``point_estimate``, ``status`` (``"ran"``/``"grid_limited"``/``"empty"``/``"unbounded"``),
            ``contiguous``, ``n_grid_in_set``, ``n_grid_nonconverged`` (the numbers of
            candidates evaluated for that period that are in the set / whose proxy
            fit did not converge — scan rows, the point estimate and
            endpoint-refinement candidates all count). Every candidate evaluated is
            on :meth:`get_conformal_grid_df`.

        Raises
        ------
        ValueError
            If ``alpha`` / ``scheme`` / ``n_iid`` / ``n_grid`` / ``bounds`` are invalid
            or the fit snapshot is unavailable.
        """
        from diff_diff.conformal import (
            _apply_one_sided_endpoints,
            _invert_single_post,
            _make_perms,
            _single_slot_p_floor,
        )

        if scheme not in ("moving_block", "iid"):
            raise ValueError(f"scheme must be 'moving_block' or 'iid', got {scheme!r}")
        if not isinstance(n_iid, (int, np.integer)) or n_iid < 1:
            raise ValueError(f"n_iid must be a positive integer, got {n_iid!r}")
        if not (0.0 < float(alpha) < 1.0):
            raise ValueError(f"alpha must be in (0, 1), got {alpha!r}")
        if not isinstance(n_grid, (int, np.integer)) or n_grid < 2:
            raise ValueError(f"n_grid must be an integer >= 2, got {n_grid!r}")
        alternative = self._coerce_alternative(alternative)
        grid_template = _validate_conformal_bounds(bounds, int(n_grid))
        y1, Y0, n_pre, n_post, _ = self._conformal_panel()
        if n_pre <= 1:
            warnings.warn(
                "CWZ conformal validity is driven by a large pre-period (T0); each pointwise "
                f"CI fits its proxy on a (T0+1)-length sub-series and here T0={n_pre} <= 1, so "
                "the finite-sample size guarantee is weak. Interpret with caution.",
                UserWarning,
                stacklevel=2,
            )
        snap = self._fit_snapshot
        assert snap is not None
        post_periods = list(snap.post_periods)
        m = n_pre + 1  # sub-series length (T0 pre + the single tested period)
        rng = np.random.default_rng(snap.seed if seed is None else seed)
        perms = _make_perms(m, scheme, int(n_iid), rng)
        n_perms = int(perms.shape[0])
        p_floor = _single_slot_p_floor(perms, m - 1)
        if float(alpha) < p_floor:
            warnings.warn(
                f"alpha={alpha:.3g} is below the permutation granularity of this test: each "
                f"per-period test has one tested period among {m}, so its p-value cannot "
                f"fall below {p_floor:.3g} (the share of permutations that leave the tested "
                "period in place; scheme='iid' does not lower it). No value is ever rejected "
                "and every per-period interval is the whole line (unbounded). Use a larger "
                "alpha, or a longer pre-period.",
                UserWarning,
                stacklevel=2,
            )
        ci_rows: List[Dict[str, Any]] = []
        grid_rows: List[Dict[str, Any]] = []
        statuses: List[str] = []
        any_noncontig = False
        snap_cov = self._fit_snapshot
        assert snap_cov is not None
        pre_list = list(snap_cov.pre_periods)
        post_list = list(snap_cov.post_periods)
        for k, period in enumerate(post_periods):
            sub_idx = list(range(n_pre)) + [n_pre + k]
            # Covariate rows subset to the SAME sub-series periods (Z for the
            # pointwise test is (Z_1..Z_T0, Z_t) — covariates ride along).
            x1_rows, X0_rows = self._conformal_covariate_rows(covariates, pre_list + [post_list[k]])
            res = _invert_single_post(
                y1[sub_idx],
                Y0[sub_idx],
                m - 1,
                float(alpha),
                perms,
                grid=grid_template,
                n_grid=int(n_grid),
                alternative=alternative,
                x1_rows=x1_rows,
                X0_rows=X0_rows,
            )
            res = _apply_one_sided_endpoints(res, alternative)
            ci_rows.append(
                {
                    "period": period,
                    "lower": float(res["lower"]),
                    "upper": float(res["upper"]),
                    "point_estimate": float(res["point_estimate"]),
                    "status": res["status"],
                    "contiguous": bool(res["contiguous"]),
                    "n_grid_in_set": int(res["n_in_set"]),
                    "n_grid_nonconverged": int(res["n_nonconverged"]),
                }
            )
            statuses.append(res["status"])
            any_noncontig = any_noncontig or not res["contiguous"]
            for theta, p, in_set, conv in res["grid"]:
                grid_rows.append(
                    {
                        "period": period,
                        "param": theta,
                        "p_value": p,
                        "in_set": in_set,
                        "converged": conv,
                    }
                )
        n_empty = statuses.count("empty")
        n_gl = statuses.count("grid_limited")
        n_unbounded = statuses.count("unbounded")
        if n_empty or n_gl or n_unbounded or any_noncontig:
            warnings.warn(
                "conformal_confidence_intervals: "
                f"{n_empty} period(s) empty, {n_gl} grid-limited (CI may extend beyond the "
                f"scanned range — with bounds=, pass a wider (lo, hi)), {n_unbounded} unbounded"
                + (", some non-contiguous (hull reported)" if any_noncontig else "")
                + ". Inspect get_conformal_grid_df().",
                UserWarning,
                stacklevel=2,
            )
        self._conformal_ci_df = pd.DataFrame(
            ci_rows,
            columns=[
                "period",
                "lower",
                "upper",
                "point_estimate",
                "status",
                "contiguous",
                "n_grid_in_set",
                "n_grid_nonconverged",
            ],
        )
        self._conformal_grid_df = pd.DataFrame(
            grid_rows, columns=["period", "param", "p_value", "in_set", "converged"]
        )
        self.conformal_inference = {
            "kind": "pointwise",
            "scheme": scheme,
            "alternative": alternative,
            "covariates": list(covariates) if covariates else None,
            "alpha": float(alpha),
            "n_perms": n_perms,
            "n_post": int(n_post),
            "n_grid_limited": int(n_gl),
            "n_empty": int(n_empty),
            "n_unbounded": int(n_unbounded),
            "status": "ran",
        }
        return self._conformal_ci_df.copy()

    def get_conformal_ci_df(self) -> pd.DataFrame:
        """Get the pointwise per-period conformal CI table (see :meth:`conformal_confidence_intervals`).

        One row per post period: ``period``, ``lower``, ``upper``, ``point_estimate``,
        ``status``, ``contiguous``, ``n_grid_in_set``, ``n_grid_nonconverged``. Survives
        pickling. Raises if :meth:`conformal_confidence_intervals` has not been run.

        Returns
        -------
        pandas.DataFrame
        """
        if self._conformal_ci_df is None:
            raise ValueError(
                "No pointwise conformal CIs yet; call conformal_confidence_intervals() first."
            )
        return self._conformal_ci_df.copy()
