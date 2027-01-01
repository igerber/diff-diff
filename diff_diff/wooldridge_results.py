"""Results class for WooldridgeDiD (ETWFE) estimator."""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from diff_diff._cohort_shares import _combined_bm_df, _through_root
from diff_diff._deprecation import (
    LEGACY_OVERALL_QUINTET,
    migrate_renamed_state_keys,
)
from diff_diff._lone_clusters import LoneSide, warn_lone_sides
from diff_diff.conley import _NEGATIVE_EIGENVALUE_RTOL
from diff_diff.results_base import (
    _SUMMARY_ALPHA_MESSAGE,
    BaseResults,
    _coverage_pct,
    _require_fit_alpha,
    build_event_study_surface,
)
from diff_diff.utils import RoundingScreen, safe_inference


def standard_error(variance: float) -> float:
    """Root of ``variance``; NaN if it is NaN or negative, which a Conley kernel can give."""
    return float("nan") if variance < 0 else float(np.sqrt(variance))


def contrast_variance(w_vec: np.ndarray, vcov: np.ndarray) -> float:
    """Variance of ``w'b``. A NaN in ``vcov`` counts only if ``w`` puts weight on it.

    A value within the rounding of its own terms is 0: their sum cannot tell it from 0. The
    other estimates do not matter for that: next to one that is much noisier, a negative
    variance is still negative.
    """
    used = w_vec != 0
    terms = w_vec[used, None] * vcov[np.ix_(used, used)] * w_vec[used]
    variance = float(w_vec @ vcov @ w_vec)
    if np.isnan(variance):
        variance = float(terms.sum())
    if abs(variance) <= _NEGATIVE_EIGENVALUE_RTOL * np.abs(terms).sum():
        return 0.0
    return variance


def contrast_se(w_vec: np.ndarray, vcov: np.ndarray) -> float:
    """Standard error of ``w'b``; NaN also if the variance is 0 only because its terms cancel."""
    variance = contrast_variance(w_vec, vcov)
    if variance == 0 and np.diag(vcov)[w_vec != 0].any():
        return float("nan")
    return standard_error(variance)


NEGATIVE_VARIANCE = "its estimated variance is negative"


@dataclass
class WooldridgeDiDResults(BaseResults):
    """Results from WooldridgeDiD.fit().

    Core output is ``group_time_effects``: a dict keyed by (cohort_g, time_t)
    with per-cell ATT estimates and inference. Call
    ``.aggregate(type, weights=...)`` to compute any of the four
    ``jwdid_estat`` aggregation types under either the default
    cell-count weighting (``weights="cell"``, matches Stata
    ``jwdid_estat`` on unweighted fits; survey fits use the survey-weight
    total of each cell) or the paper W2025 opt-in cohort-share weighting
    (``weights="cohort_share"``, Eqs. 7.4 / 7.6; restricted to
    ``type ∈ {"simple", "event_study"}``). ``cohort_trend_coefs`` carries
    Section 8 / Eq. 8.1 estimated ``δ_g`` slopes when the fit was
    produced under ``WooldridgeDiD(cohort_trends=True)``.
    ``aggregation_weights`` is keyed by aggregation type and records
    the active weighting scheme that wrote to each cached surface
    (surfaced in ``summary()`` / ``to_dataframe()`` / ``__repr__``).
    ``unsupported_period_action`` records the fit's policy for periods
    lacking comparison support (``"drop"`` or ``"error"``).
    """

    # ------------------------------------------------------------------ #
    # Core cohort×time estimates                                          #
    # ------------------------------------------------------------------ #
    group_time_effects: Dict[Tuple[Any, Any], Dict[str, Any]]
    """key=(g,t), value={att, se, t_stat, p_value, conf_int}"""

    # ------------------------------------------------------------------ #
    # Simple (overall) aggregation — always populated at fit time         #
    # ------------------------------------------------------------------ #
    att: float
    se: float
    t_stat: float
    p_value: float
    conf_int: Tuple[float, float]

    # ------------------------------------------------------------------ #
    # Other aggregations — populated by .aggregate()                      #
    # ------------------------------------------------------------------ #
    group_effects: Optional[Dict[Any, Dict]] = field(default=None, repr=False)
    calendar_effects: Optional[Dict[Any, Dict]] = field(default=None, repr=False)
    event_study_effects: Optional[Dict[int, Dict]] = field(default=None, repr=False)

    # ------------------------------------------------------------------ #
    # Metadata                                                            #
    # ------------------------------------------------------------------ #
    method: str = "ols"
    control_group: str = "not_yet_treated"
    groups: List[Any] = field(default_factory=list)
    time_periods: List[Any] = field(default_factory=list)
    n_obs: int = 0
    n_treated_units: int = 0
    n_control_units: int = 0
    alpha: float = 0.05
    anticipation: int = 0
    survey_metadata: Optional[Any] = field(default=None, repr=False)

    # Variance-family metadata. ``vcov_type`` records the configured analytical
    # family ("classical", "hc1", "hc2", "hc2_bm", or "conley" — the conley
    # spatial-HAC path also populates ``conley_lag_cutoff``); when ``survey_design=``
    # is supplied the survey TSL (or replicate-weight refit) variance overrides
    # this — the field still records the configured value and
    # ``survey_metadata`` indicates the survey path was active. On bootstrap
    # fits (``n_bootstrap > 0``) the SE comes from the multiplier bootstrap,
    # not the analytical family. ``cluster_name`` / ``n_clusters`` are
    # populated when the fit was clustered (default unit cluster, or
    # user-set ``cluster=X``); both are ``None`` on explicit one-way
    # (``vcov_type in {"classical","hc2"}`` + no user cluster) fits where
    # the auto-cluster was dropped.
    vcov_type: str = "hc1"
    cluster_name: Optional[str] = None
    n_clusters: Optional[int] = None
    # Conley spatial-HAC within-unit Bartlett max lag (populated only when
    # ``vcov_type == "conley"``; ``None`` otherwise). Carries the configured
    # ``conley_lag_cutoff`` for the summary variance label.
    conley_lag_cutoff: Optional[int] = None

    # Heterogeneous cohort-specific linear trends (paper W2025 Section 8 /
    # Eq. 8.1). Keyed by treated cohort ``g`` → estimated slope ``δ_g``.
    # Empty dict when ``WooldridgeDiD`` was fit with ``cohort_trends=False``
    # (the default). Populated only via the OLS path; logit / poisson
    # reject ``cohort_trends=True`` at the constructor per paper Section 8
    # OLS-only scope.
    #
    # Identification + baseline normalization (paper W2025 Section 5.4):
    # the reported ``δ_g`` slopes are RELATIVE TO THE BASELINE TREND
    # absorbed by the design — the never-treated cohort's trend (when a
    # never-treated cohort exists) OR the last cohort's trend (when no
    # never-treated cohort exists, per the all-eventually-treated drop
    # rule). On all-treated panels the last cohort is intentionally
    # absent from the dict; its slope is the baseline (zero in deviation
    # form). The all-treated branch is reachable: the same Section 5.4
    # rule is applied to the cohort × time CELLS by comparison-support
    # filtering in fit(), so such panels estimate and this dict carries
    # G-1 entries. Note it is keyed on PRESENT cohorts while
    # ``results.groups`` is derived from the emitted cells, so a cohort
    # retained only as the trend baseline appears in neither -- but a
    # cohort with a trend slope and no cells appears here and not there.
    # A slope that the data cannot determine (a covariate with a trend of its
    # own, such as age) is NaN, and ``fit()`` warns.
    # See REGISTRY ``## WooldridgeDiD (ETWFE)`` → "Heterogeneous cohort
    # trends" Notes for the exact normalization contract.
    cohort_trend_coefs: Dict[Any, float] = field(default_factory=dict, repr=False)

    # Flag set by ``_fit_ols`` when ``n_bootstrap > 0`` AND the multiplier
    # bootstrap actually ran (i.e., produced at least one valid bootstrap
    # statistic). When True, ``aggregate(type="simple", weights="cell")``
    # is a no-op (preserves the bootstrap inference populated at fit time)
    # and ``aggregate(type="simple", weights="cohort_share")`` raises
    # because the cohort-share aggregation is not bootstrapped — re-fit
    # with ``n_bootstrap=0`` to use cohort-share + analytical inference,
    # or wait for the deferred bootstrap-cohort-share follow-up.
    _bootstrap_used: bool = field(default=False, repr=False)

    # Model-surface metadata for self-describing reporting.
    # ``cohort_trends`` records whether the fit was produced under the
    # Section 8 / Eq. 8.1 heterogeneous-cohort-trends design (paper
    # W2025 ``dg_i · t`` interactions on the OLS path). False on the
    # default ``cohort_trends=False`` fit and on logit/Poisson paths
    # (which reject ``cohort_trends=True`` at the constructor).
    #
    # ``aggregation_weights`` records the weighting scheme PER cached
    # aggregation surface so ``summary()`` / ``to_dataframe()`` /
    # ``__repr__()`` can label each surface correctly under mixed-order
    # ``aggregate(weights=...)`` calls. Keys: ``"simple"`` (matches the
    # ``att``/``se``/... fields), ``"group"``, ``"calendar"``, ``"event_study"``.
    # The fit-time ``att`` is cell-weighted, so ``"simple"`` is
    # initialized to ``"cell"`` and only flips after a successful
    # ``aggregate(type="simple", weights="cohort_share")`` call. The
    # other keys are populated lazily by ``aggregate()``. Mutation is
    # atomic — only set after the aggregation passes all validation
    # AND completes successfully, so failed cohort_share calls on
    # survey-weighted or bootstrap fits leave metadata unchanged
    # (codex CI R7 P1 fix).
    cohort_trends: bool = field(default=False, repr=False)
    aggregation_weights: Dict[str, str] = field(
        default_factory=lambda: {"simple": "cell"}, repr=False
    )

    # ------------------------------------------------------------------ #
    # Internal — used by aggregate() for delta-method SEs                 #
    # ------------------------------------------------------------------ #
    _gt_weights: Dict[Tuple[Any, Any], float] = field(default_factory=dict, repr=False)
    """Aggregation weight per cell: its rows, or their survey-weight total on survey fits."""
    _n_g_per_cohort: Dict[Any, int] = field(default_factory=dict, repr=False)
    """Unit count per treated cohort ``g`` (``N_g`` in paper Eqs. 7.4, 7.6).
    Populated at fit time from the analysis sample; used by
    ``aggregate(weights="cohort_share")`` (paper Section 7) to compute
    the simple-overall cohort-share weights ``ω̂_g`` and event-time
    weights ``ω̂_{ge}``. Empty dict on results pickled before the
    cohort-share surface existed (no information loss - ``weights="cell"``
    is unaffected)."""
    _cohort_units_dropped: Dict[Any, int] = field(default_factory=dict, repr=False)
    """Units an ESTIMATED cohort lost to comparison-support filtering, by
    cohort. Non-empty only on UNBALANCED panels where some unit is observed
    exclusively at periods that carry no eligible comparison group: whole
    periods go, and a unit living only in them goes with them. ``N_g`` above
    is then read off a strictly smaller unit set than the cohort the user
    supplied, which reweights ``aggregate(weights="cohort_share")``
    materially (measured: 1.8078 vs 3.8157 with 90 of a cohort's 100 units
    lost). W2025 Section 7 defines ``N_g`` on a balanced panel and does not
    say which reading applies here, so ``aggregate`` refuses rather than
    picking one — mirroring the survey + ``cohort_share`` refusal below.
    Empty whenever nothing was filtered, which includes every balanced
    all-eventually-treated fit."""
    _gt_vcov: Optional[np.ndarray] = field(default=None, repr=False)
    """Full vcov of all β_{g,t} coefficients (ordered same as sorted group_time_effects keys)."""
    _gt_keys: List[Tuple[Any, Any]] = field(default_factory=list, repr=False)
    """Ordered list of (g,t) keys corresponding to _gt_vcov columns."""
    _df_survey: Optional[int] = field(default=None, repr=False)
    """Survey degrees of freedom for t-distribution inference."""
    _bm_per_cell_dof: Dict[Tuple[Any, Any], float] = field(default_factory=dict, repr=False)
    """Per-cell Bell-McCaffrey Satterthwaite DOF (only populated for vcov_type='hc2_bm').
    Used by group_time_effects[(g, t)] inference fields at fit time."""
    _bm_artifacts: Optional[
        Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[Tuple[Any, Any], int]]
    ] = field(default=None, repr=False)
    """(X_red, cluster_ids, bread_red, coef_idx_map) for hc2_bm; enables
    lazy BM contrast-DOF computation in aggregate().

    ``X_red`` / ``bread_red`` are the REDUCED (kept-column) design and bread
    matrix produced by ``_fit_ols`` after rank-deficient column drops — the
    same subspace ``solve_ols`` returned non-NaN coefficients in.
    ``coef_idx_map`` maps each ``(g, t)`` cell present in
    ``group_time_effects`` to its column index in ``X_red``. Storing reduced
    artifacts avoids the singular full-design bread that
    ``_compute_cr2_bm_contrast_dof`` would otherwise reject."""
    # Renamed from ``_df_one_way`` in 3.9 (pickle migration in ``__setstate__``);
    # the old field covered classical/hc2 only.
    _df_analytic_fallback: Optional[float] = field(default=None, repr=False)
    """The RESOLVED analytical fallback df the fit's non-BM ``safe_inference``
    calls actually used (survey design df on surveyed fits; otherwise the
    ``df_convention``-resolved value — ``G − 1`` under the default
    "cluster", the residual df under "residual", None under "normal";
    ``df_inf`` on GLM fits, whose
    inference is knob-independent). ``aggregate()`` reads it so post-fit
    re-aggregation reproduces fit-time inference on every OLS arm — it
    stays LIVE on bootstrap fits, whose per-cell inference remains
    analytical (only the overall p-value and interval follow from the
    bootstrap SE, with normal quantiles)."""
    df_convention: Optional[str] = None
    """The estimator's ``df_convention`` configuration echoed onto the
    results ("residual" | "cluster" | "normal"). Governs the OLS
    analytical arms only; GLM inference is knob-independent."""
    unsupported_period_action: str = "drop"
    """Fit-time comparison-support period policy (``"drop"`` or ``"error"``).
    Appended last to preserve generated constructor positional indexes.
    ``"error"`` fits only when no period needs comparison-support filtering;
    other identification guards, including cohort exclusion, still apply."""
    _survey_cell_weights: bool = field(default=False, repr=False)
    """Whether ``_gt_weights`` holds survey-weight totals. False on survey results
    pickled by 4.2.1 or earlier, which keep the observation counts they were fit with."""
    _outcome_scale: Optional[float] = field(default=None, repr=False)
    """Largest ``|y|`` over the rows with positive weight, for the rounding-level screen.
    None on results pickled by 4.2.1 or earlier, which are not screened."""

    _lone_sides: Dict[Tuple[str, Any], LoneSide] = field(default_factory=dict, repr=False)
    """Estimates with one cluster or unit on a side, by (kind, key), including those that
    ``aggregate()`` can form. Empty on results pickled by 4.3.0 or earlier."""

    _no_slopes: List[Tuple[Any, Any]] = field(default_factory=list, repr=False)
    """Cells whose ATT is identified while its variation with the covariates is not. Their
    rows and columns of ``_gt_vcov`` are NaN. Empty on results pickled by 4.5.0 or earlier."""

    cohort_shares: Optional[str] = None
    """Whether the standard errors of averages over cells include the sampling error of the sizes
    that weigh them (``"estimated"``) or take these as known (``"fixed"``). None on results
    pickled by 4.5.0 or earlier, which take them as known."""
    _size_vcov: Optional[np.ndarray] = field(default=None, repr=False)
    """Joint covariance of the cell ATTs (order of ``_gt_keys``) and of ``z``, where the sizes are
    ``_size_root.T @ z``. None unless ``cohort_shares`` is ``"estimated"``."""
    _size_root: Optional[np.ndarray] = field(default=None, repr=False)
    """Its columns are the cell sizes (order of ``_gt_keys``), then the cohort sizes (order of
    ``groups``; none on survey fits)."""
    _size_draws: Optional[int] = field(default=None, repr=False)
    """Independent draws behind the sizes: clusters that hold whole units, else units."""
    _size_split_clusters: Optional[int] = field(default=None, repr=False)
    """Number of clusters where they split units, else None."""

    # Whether the headline SE was replaced by NaN (read by the power module).
    _headline_se_withheld = False

    # ------------------------------------------------------------------ #
    # Public methods                                                      #
    # ------------------------------------------------------------------ #

    def __setstate__(self, state: Dict[str, Any]) -> None:
        """Restore pickled state, migrating renamed/added stored fields.

        Unpickling bypasses ``__init__``/``__post_init__`` (the
        ``BaseResults`` pickle-migration contract). A pickle written before
        3.9 stores ``_df_one_way`` (classical/hc2-only residual df) instead of
        ``_df_analytic_fallback`` — carry the old value over so post-fit
        ``aggregate()`` on a legacy result reproduces its fit-time
        classical/hc2 inference (legacy hc1 pickles carried None there,
        which restores the pre-3.9 normal-theory aggregation for them).
        A missing ``df_convention`` (added 3.9) is backfilled as ``"residual"``
        - the convention every pre-3.9 fit ran under (NOT the current default).
        Missing ``unsupported_period_action`` defaults to ``"drop"``.
        Missing ``_survey_cell_weights`` means the cells carry observation counts.
        Pickles written by 3.x carry the simple aggregate under the legacy
        storage keys; the keys are rewritten to the canonical quintet BEFORE the
        update (key renames first, default backfills after).
        """
        state = migrate_renamed_state_keys(state, LEGACY_OVERALL_QUINTET)
        self.__dict__.update(state)
        # NOTE: check __dict__ membership, not hasattr - dataclass field
        # defaults live as CLASS attributes, so hasattr is always True.
        if "_df_analytic_fallback" not in self.__dict__:
            self.__dict__["_df_analytic_fallback"] = state.get("_df_one_way", None)
        self.__dict__.pop("_df_one_way", None)
        if "df_convention" not in self.__dict__:
            self.__dict__["df_convention"] = "residual"
        self.__dict__.setdefault("unsupported_period_action", "drop")
        self.__dict__.setdefault("_survey_cell_weights", False)
        self.__dict__.setdefault("_lone_sides", {})
        self.__dict__.setdefault("_no_slopes", [])
        for name in (
            "cohort_shares",
            "_size_vcov",
            "_size_root",
            "_size_draws",
            "_size_split_clusters",
        ):
            self.__dict__.setdefault(name, None)
        # 3.x pickles written before the "event" -> "event_study" value
        # unification carry the legacy aggregation_weights key - 3.9-3.13
        # pickles carry BOTH (the old mirror). Drop the legacy key
        # unconditionally and seed the canonical one from it only when the
        # canonical key is absent (an existing canonical value wins).
        aw = self.__dict__.get("aggregation_weights")
        if isinstance(aw, dict):
            legacy = aw.pop("event", None)
            if legacy is not None:
                aw.setdefault("event_study", legacy)

    def _screen_overall(self, screen: RoundingScreen) -> None:
        self.se, self.t_stat, self.p_value, self.conf_int = screen.scalar(
            "overall", self.se, self.t_stat, self.p_value, self.conf_int
        )

    def _withhold_rounding_inference(self) -> None:
        """Withhold the fit's analytical inference where the SE is rounding residue.

        A bootstrap headline is left as it is. ``_gt_vcov`` keeps the computed matrix;
        ``aggregate()`` screens what it derives from it.
        """
        screen = RoundingScreen(self._outcome_scale)
        if not self._bootstrap_used:
            self._screen_overall(screen)
            if np.isnan(self.se) and self._overall_variance() == 0:
                screen.withheld.append(("overall", None))
        self._headline_se_withheld = bool(screen.withheld)
        screen.rows(self.group_time_effects, "cell")
        screen.warn("WooldridgeDiD", ("overall", "cell"))

    def _warn_cells_without_slopes(self) -> None:
        """Tell which cells have no inference because their slopes are not identified."""
        if not self._no_slopes:
            return
        shown = ", ".join(f"ATT(g={g}, t={t})" for g, t in self._no_slopes[:5])
        if len(self._no_slopes) > 5:
            shown += f" and {len(self._no_slopes) - 5} more"
        reason = "the data do not show how the effect varies with the covariates"
        warnings.warn(
            f"WooldridgeDiD: {reason} in {shown} (the cell x covariate terms are collinear "
            "with other terms), so the sampling error of the covariate means there is not "
            "known. Standard errors, t-statistics, p-values and confidence intervals are NaN "
            "for these cells and for every average that includes one; the estimates are "
            "unaffected. Fewer covariates, or coarser categories, can avoid this.",
            UserWarning,
            stacklevel=3,
        )
        if any(t >= g for g, t in self._no_slopes):  # part of the overall ATT
            self._headline_se_withheld = True
            self._inference_withheld_reason = reason
            self._withheld_for = "slopes"

    def _size(self, cell: Tuple[Any, Any], weights: str) -> float:
        """Weight of a cell in averages, before they are scaled to sum to one."""
        if weights == "cell":
            return float(self._gt_weights.get(cell, 0))
        return float(self._n_g_per_cohort.get(cell[0], 0))  # N_g, W2025 Eqs. 7.4 and 7.6

    def _size_gradient(self, cells: List[Tuple[Any, Any]], weights: str) -> np.ndarray:
        """Derivative of the average over ``cells`` with respect to each cell's weight.

        ``(ATT of the cell - average) / total weight``, 0 for the other cells. From differences
        between the ATTs, so that a large level common to them does not cost digits.
        """
        size = np.array([self._size(c, weights) for c in cells])
        effect = np.array([self.group_time_effects[c]["att"] for c in cells])
        gap = effect - effect[0]
        gap -= size @ gap / size.sum()
        at = {c: k for k, c in enumerate(self._gt_keys)}
        gradient = np.zeros(len(self._gt_keys))
        gradient[[at[c] for c in cells]] = gap / size.sum()
        return gradient

    def _size_influence(self, cells: List[Tuple[Any, Any]], cell_of_row: np.ndarray) -> np.ndarray:
        """Influence of each row on the average over ``cells`` through the cell sizes."""
        return np.append(self._size_gradient(cells, "cell"), 0.0)[cell_of_row]

    def _contrast(
        self, cells: List[Tuple[Any, Any]], weights: str = "cell"
    ) -> Tuple[np.ndarray, Optional[np.ndarray], float]:
        """The average over ``cells`` as a contrast: its weights, the covariance to use with
        them, and the variance that the sizes add on their own.

        With ``cohort_shares="estimated"`` the weights extend to the sizes, and the covariance is
        the joint one. Where the sizes have no variance, as in the average over one cell, the
        contrast is that of the ATTs alone.
        """
        size = {c: self._size(c, weights) for c in cells}
        total = sum(size.values())
        w_vec = np.array([size.get(c, 0.0) / total for c in self._gt_keys])
        joint, root = self._size_vcov, self._size_root
        if joint is None or root is None:
            return w_vec, self._gt_vcov, 0.0
        n_cells = len(w_vec)
        sizes = np.zeros(root.shape[1])
        gradient = self._size_gradient(cells, weights)
        if weights == "cell":
            sizes[:n_cells] = gradient
        elif len({g for g, _ in cells}) > 1:  # with one cohort its size cancels
            for k, g in enumerate(self.groups):
                own = [j for j, c in enumerate(self._gt_keys) if c[0] == g]
                sizes[n_cells + k] = gradient[own].sum()
        sizes = _through_root(root, sizes)
        share = contrast_variance(sizes, joint[n_cells:, n_cells:])
        if share == 0:
            return w_vec, self._gt_vcov, 0.0
        return np.concatenate([w_vec, sizes]), joint, share

    def _combined_df(self, cells: List[Tuple[Any, Any]], weights: str, bm_df: float) -> float:
        """Bell-McCaffrey df of the average with the share of the sizes' variance counted."""
        share = self._contrast(cells, weights)[2]
        if not share > 0 or self._gt_vcov is None or self._size_draws is None:
            return bm_df
        total = sum(self._size(c, weights) for c in cells)
        w_vec = np.array([self._size(c, weights) / total * (c in cells) for c in self._gt_keys])
        regression = contrast_variance(w_vec, self._gt_vcov)
        return _combined_bm_df(
            regression, share, bm_df, self._size_draws, self._size_split_clusters
        )

    def _post_cells(self) -> List[Tuple[Any, Any]]:
        """The cells of the overall ATT; none if they have no weight."""
        cells = [(g, t) for (g, t) in self._gt_keys if t >= g]
        return cells if any(self._gt_weights.get(c, 0) for c in cells) else []

    def _count_overall_shares(self, bm_df: Optional[float]) -> None:
        """Replace the fit's overall inference by the one with the sampling error of the sizes."""
        cells = self._post_cells()
        if not cells:
            return
        contrast, vcov, share = self._contrast(cells)
        if share == 0 or vcov is None:
            return
        self.se = contrast_se(contrast, vcov)
        df = self._df_analytic_fallback
        if self.vcov_type == "hc2_bm":
            df = float("nan") if bm_df is None else self._combined_df(cells, "cell", bm_df)
            if not np.isfinite(df):
                return  # the inference is NaN already
        self.t_stat, self.p_value, self.conf_int = safe_inference(
            self.att, self.se, alpha=self.alpha, df=df
        )

    def _overall_variance(self) -> float:
        """The analytical variance of the overall ATT; NaN if there is none."""
        cells = self._post_cells()
        if self._gt_vcov is None or not cells:
            return float("nan")
        contrast, vcov, _ = self._contrast(cells)
        assert vcov is not None
        return contrast_variance(contrast, vcov)

    def _warn_negative_variances(self) -> None:
        """Tell which of the fit's estimates have no SE because their variance is negative."""
        if self._gt_vcov is None:
            return
        names = [
            f"ATT(g={key[0]}, t={key[1]})"
            for key, variance in zip(self._gt_keys, np.diag(self._gt_vcov))
            if variance < 0 and np.isnan(self.group_time_effects[key]["se"])
        ]
        if np.isnan(self.se) and self._overall_variance() < 0:
            names.insert(0, "the overall ATT")
            self._headline_se_withheld = True
            self._inference_withheld_reason = NEGATIVE_VARIANCE
            self._withheld_for = "variance"
        self._tell_negative_variances(names, stacklevel=4)

    def _update_withheld(self, rounding: bool, negative: bool) -> None:
        """Make the reason for a missing headline SE that of the average just computed.

        Cells without slopes and lone sides stay: they hold for both kinds of weights.
        """
        if self._inference_withheld_reason is not None and self._withheld_for != "variance":
            return
        self._headline_se_withheld = rounding or negative
        self._inference_withheld_reason = NEGATIVE_VARIANCE if negative else None
        self._withheld_for = "variance" if negative else "lone side"  # the default

    def _tell_negative_variances(self, names: List[str], stacklevel: int) -> None:
        if not names:
            return
        shown = ", ".join(names[:5]) + (f" and {len(names) - 5} more" if len(names) > 5 else "")
        cause, hint = "nearly collinear covariate terms can cause by rounding", "fewer covariates"
        if self.vcov_type == "conley":
            cause, hint = "a Conley kernel can give", "another conley_cutoff_km or conley_kernel"
        warnings.warn(
            f"WooldridgeDiD: the estimated variance of {shown} is negative, which {cause}. "
            "There is no valid standard error, so the standard error, t-statistic, p-value "
            f"and confidence interval are NaN; the estimates are unaffected. Consider {hint}.",
            UserWarning,
            stacklevel=stacklevel,
        )

    def _withhold_lone_sides(self, lone_sides: Dict[Tuple[str, Any], LoneSide]) -> None:
        """Withhold the fit's inference where one side is a single cluster or unit."""
        self._lone_sides = lone_sides
        self._apply_lone_sides({"overall": None, "cell": self.group_time_effects})
        overall = lone_sides.get(("overall", None))
        if overall is not None:
            self._headline_se_withheld = True
            self._inference_withheld_reason = overall.reason
            self._withheld_for = "lone side"

    def _apply_lone_sides(
        self, surfaces: Dict[str, Optional[Dict[Any, Dict[str, Any]]]], warn: bool = True
    ) -> None:
        """Withhold the rows of these kinds; ``"overall"`` stands for the headline."""
        nan = float("nan")
        told: Dict[Tuple[str, Any], LoneSide] = {}
        for (kind, key), side in self._lone_sides.items():
            if kind not in surfaces:
                continue
            rows = surfaces[kind]
            if kind == "overall":
                had_se = np.isfinite(self.se)
                self.se = self.t_stat = self.p_value = nan
                self.conf_int = (nan, nan)
            elif rows and key in rows:
                had_se = np.isfinite(rows[key]["se"])
                rows[key].update(se=nan, t_stat=nan, p_value=nan, conf_int=(nan, nan))
            else:
                continue
            if had_se:  # otherwise another warning has named it
                told[(kind, key)] = side
        if warn:
            names: Dict[Tuple[str, Any], str] = {}
            for kind, key in told:
                name = {"overall": "the overall ATT", "event": "event time"}.get(kind, kind)
                if kind == "cell":
                    name = f"ATT(g={key[0]}, t={key[1]})"
                elif kind != "overall":
                    name += f" {key}"
                names[(kind, key)] = name
            warn_lone_sides("WooldridgeDiD", told, names)

    def aggregate(self, type: str, weights: str = "cell") -> "WooldridgeDiDResults":  # noqa: A002
        """Compute and store one of the four jwdid_estat aggregation types.

        Parameters
        ----------
        type : "simple" | "group" | "calendar" | "event_study"
        weights : "cell" | "cohort_share", default "cell"
            Aggregation weighting scheme. ``"cell"`` (default) uses cell-
            count ``n_{g,t}`` observation counts and matches Stata
            ``jwdid_estat`` on unweighted fits; survey fits use the
            survey-weight total of the cell instead of its count.
            ``"cohort_share"`` uses paper W2025 Eq. 7.4
            ``ω̂_g = N_g / Σ_{g'} N_{g'} M_{g'}`` for ``type="simple"`` and
            Eq. 7.6 ``ω̂_{ge} = N_g / Σ_{g': g'+e ≤ T} N_{g'}`` for
            ``type="event_study"``. Both formulas reduce to ``N_g``-proportional
            per-cell weights with the appropriate normalization. The two
            schemes coincide on balanced panels with uniform within-cohort
            cell counts (paper Section 7). The cohort-share scheme is
            supported only for ``type="simple"`` and ``type="event_study"``; the
            paper provides no explicit cohort-share formula for ``"group"``
            or ``"calendar"`` aggregations and the library raises
            ``ValueError`` to preserve a fail-closed contract.

        Returns self for chaining.

        Notes
        -----
        When ``vcov_type == "hc2_bm"``, aggregated inference (t_stat / p_value /
        conf_int) uses Bell-McCaffrey Satterthwaite contrast-specific DOFs
        rather than the survey/None default. The BM DOFs are computed lazily
        from ``_bm_artifacts`` via ``_compute_cr2_bm_contrast_dof`` and
        fail-closed (NaN inference) when the helper raises or returns NaN.
        The contrast column
        is rebuilt under the active ``weights`` scheme so the BM DOF
        reflects the actual weighting used by ATT + SE. Where the cohort
        shares add to the variance, their degrees of freedom are combined
        with the BM value.

        The weights are estimates. With ``cohort_shares="estimated"`` (the default of
        ``WooldridgeDiD``) the standard errors include their sampling error; with ``"fixed"``
        they take the weights as known.
        """
        # "event_study" is the canonical spelling library-wide; the 3.x
        # "event" spelling was retired at 4.0 and is rejected below.
        valid = ("simple", "group", "calendar", "event_study")
        if type not in valid:
            raise ValueError(f"type must be one of {valid}, got {type!r}")

        valid_weights = ("cell", "cohort_share")
        if weights not in valid_weights:
            raise ValueError(f"weights must be one of {valid_weights}, got {weights!r}")
        if weights == "cohort_share" and type in ("group", "calendar"):
            raise ValueError(
                f"weights='cohort_share' is only supported for type='simple' "
                f"(paper W2025 Eq. 7.4) and type='event_study' (paper W2025 Eq. 7.6). "
                f"type={type!r} has no explicit paper closed-form cohort-share "
                f"weighting; use weights='cell' (default)."
            )

        gt = self.group_time_effects
        keys_ordered = self._gt_keys if self._gt_keys else sorted(gt.keys())

        negative: List[str] = []
        cancelled: List[Tuple[str, Any]] = []  # labels of ``RoundingScreen``

        def _agg_se(cells: List[Tuple[Any, Any]], name: str, label: Tuple[str, Any]) -> float:
            """Delta-method SE of the average over ``cells``."""
            contrast, vcov, _ = self._contrast(cells, weights)
            if vcov is None or len(contrast) != vcov.shape[0]:
                return float("nan")
            se = contrast_se(contrast, vcov)
            if np.isnan(se):
                variance = contrast_variance(contrast, vcov)
                if variance < 0:
                    negative.append(name)
                elif variance == 0:
                    cancelled.append(label)
            return se

        # Compute BM contrast DOFs lazily for hc2_bm. ``cells_by_key`` is an
        # ordered mapping of aggregation_key -> list of (g, t) cells; the
        # contrast for each key sums the per-cell one-hot vectors weighted
        # by the active scheme's normalized per-cell weight. Returns a dict
        # mapping aggregation_key -> df (or NaN on fail-closed). For
        # non-hc2_bm, returns an empty dict (caller falls back to
        # ``self._df_survey``). Rebuilds the contrast column under the
        # active ``weights`` scheme so the BM DOF matches the actual SE
        # computation.
        def _bm_contrast_dofs_for(
            cells_by_key: Dict[Any, List[Tuple[Any, Any]]],
        ) -> Dict[Any, float]:
            if self.vcov_type != "hc2_bm" or self._bm_artifacts is None:
                return {}
            # ``X_red`` / ``bread_red`` are the REDUCED kept-column artifacts
            # from ``_fit_ols`` (post rank-deficient drops). ``coef_idx_map``
            # maps (g, t) → column index in ``X_red``. See
            # ``_bm_artifacts`` docstring above for the rationale.
            X_red, cluster_ids_full, bread_red, coef_idx_map = self._bm_artifacts
            n_red = X_red.shape[1]
            contrast_cols: List[np.ndarray] = []
            agg_keys: List[Any] = []
            for agg_key, cells in cells_by_key.items():
                if not cells:
                    continue
                w_total = sum(self._size(c, weights) for c in cells)
                if w_total == 0:
                    continue
                col = np.zeros(n_red)
                contributed = False
                for c in cells:
                    if c not in coef_idx_map:
                        continue
                    col[coef_idx_map[c]] = self._size(c, weights) / w_total
                    contributed = True
                if not contributed:
                    continue
                contrast_cols.append(col)
                agg_keys.append(agg_key)
            if not contrast_cols:
                return {k: float("nan") for k in cells_by_key}
            from diff_diff.linalg import _compute_cr2_bm_contrast_dof

            contrasts_matrix = np.column_stack(contrast_cols)
            dof_map: Dict[Any, float] = {}
            try:
                dof_vec = _compute_cr2_bm_contrast_dof(
                    X_red, cluster_ids_full, bread_red, contrasts_matrix
                )
                for i, k in enumerate(agg_keys):
                    candidate = float(dof_vec[i])
                    combined = self._combined_df(cells_by_key[k], weights, candidate)
                    dof_map[k] = combined if np.isfinite(combined) else float("nan")
            except (ValueError, np.linalg.LinAlgError) as exc:
                warnings.warn(
                    f"WooldridgeDiDResults.aggregate({type!r}) could not "
                    f"compute Bell-McCaffrey contrast DOF "
                    f"({exc.__class__.__name__}: {exc}). "
                    "Affected aggregated inference (t_stat / p_value / "
                    "conf_int) will be NaN to preserve the hc2_bm contract.",
                    UserWarning,
                    stacklevel=3,
                )
                for k in agg_keys:
                    dof_map[k] = float("nan")
            # Fill non-computed keys with NaN to fail-closed.
            for k in cells_by_key:
                dof_map.setdefault(k, float("nan"))
            return dof_map

        def _build_effect(
            att: float, se: float, df_for_inference: Optional[float]
        ) -> Dict[str, Any]:
            """Build an effect dict using ``df_for_inference`` for the t-distribution.

            When ``self.vcov_type == "hc2_bm"``, ``df_for_inference`` should be
            the BM contrast DOF (NaN → fail-closed). Every other arm uses
            ``self._df_analytic_fallback`` — the resolved fallback the fit's
            own ``safe_inference`` calls used (survey df on surveyed fits;
            the ``df_convention``-resolved analytical df otherwise) — so
            post-fit aggregation reproduces fit-time inference.

            Results of 4.5.0 or earlier have no covariance of the cohort
            sizes, so ``weights="cohort_share"`` has NaN inference on them.
            """
            if old_cohort_share:
                return {
                    "att": att,
                    "se": se,
                    "t_stat": float("nan"),
                    "p_value": float("nan"),
                    "conf_int": (float("nan"), float("nan")),
                }
            if self.vcov_type == "hc2_bm":
                if df_for_inference is None or not np.isfinite(df_for_inference):
                    return {
                        "att": att,
                        "se": se,
                        "t_stat": float("nan"),
                        "p_value": float("nan"),
                        "conf_int": (float("nan"), float("nan")),
                    }
                t_stat, p_value, conf_int = safe_inference(
                    att, se, alpha=self.alpha, df=df_for_inference
                )
            else:
                t_stat, p_value, conf_int = safe_inference(
                    att, se, alpha=self.alpha, df=self._df_analytic_fallback
                )
            return {
                "att": att,
                "se": se,
                "t_stat": t_stat,
                "p_value": p_value,
                "conf_int": conf_int,
            }

        # Cohort-share scheme requires populated _n_g_per_cohort; raise an
        # informative error rather than silently returning zero-weighted
        # NaN aggregates.
        if weights == "cohort_share" and not self._n_g_per_cohort:
            raise ValueError(
                "weights='cohort_share' requires per-cohort unit counts "
                "(_n_g_per_cohort) populated at fit time; this Results "
                "object has none. Re-fit with the current WooldridgeDiD "
                "version, or use weights='cell' (default) on legacy fits."
            )

        # Comparison-support filtering + cohort_share is refused for the same
        # reason: ``_n_g_per_cohort`` counts units in the FINAL sample, so when
        # filtering removed every observation of some units in an estimated
        # cohort, those weights describe a cohort strictly smaller than the one
        # supplied. Both readings of N_g are defensible and they disagree
        # materially, so fail closed rather than return a confident number from
        # an estimand the paper does not define (W2025 Section 7 assumes a
        # balanced panel). ``weights="cell"`` never reads N_g and is unaffected.
        if weights == "cohort_share" and self._cohort_units_dropped:
            _detail = ", ".join(
                f"cohort {g}: {n} unit(s)" for g, n in sorted(self._cohort_units_dropped.items())
            )
            raise ValueError(
                "aggregate(weights='cohort_share') is not supported on this fit: "
                "comparison-support filtering removed every observation of some "
                f"units belonging to estimated cohort(s) ({_detail}), so the "
                "per-cohort unit counts N_g (paper W2025 Eqs. 7.4/7.6) no longer "
                "describe the cohorts you supplied. Whether N_g should count the "
                "supplied cohort or only the units that survived filtering is "
                "undefined for unbalanced panels -- the two disagree materially "
                "-- so this library refuses rather than choosing silently. Use "
                "weights='cell' (default), or restrict the panel to periods with "
                "an eligible comparison group so that no unit is dropped."
            )

        # Survey + cohort_share composition is not yet supported. Codex R3
        # P0 fix: ``_n_g_per_cohort`` is populated as raw ``unit.nunique()``
        # counts, so composing design-weighted ATT estimates (survey TSL)
        # with unweighted cohort shares targets a mixed estimand that is
        # not paper W2025 Section 7's design-population cohort-share form.
        # Design-consistent cohort totals (survey-weighted unit totals per
        # cohort) require additional plumbing — fail-closed for now,
        # tracked in issue #1480.
        if weights == "cohort_share" and self.survey_metadata is not None:
            raise ValueError(
                "aggregate(weights='cohort_share') is not yet supported on "
                "survey-weighted fits (survey_design is not None): the "
                "cohort-share weights would compose design-weighted ATTs "
                "with unweighted cohort shares, targeting a mixed estimand "
                "that is not paper W2025 Section 7's design-population "
                "cohort-share form. Design-consistent cohort totals are "
                "not implemented; use weights='cell' (default) "
                "on survey-weighted fits."
            )

        # The standard error of an older result takes the shares as known, which is too small
        # when effects differ between cohorts (W2025 Section 7), and nobody asked for that.
        old_cohort_share = weights == "cohort_share" and self.cohort_shares is None
        if old_cohort_share:
            warnings.warn(
                "weights='cohort_share': this result was made by diff-diff 4.5.0 or earlier, "
                "without the sampling error of the cohort shares (W2025 Section 7). The "
                "t-statistic, p-value and confidence interval are NaN, and the standard error "
                "takes the shares as known. Fit again to get them.",
                UserWarning,
                stacklevel=2,
            )

        if type == "simple":
            # Bootstrap interaction guard: when ``_bootstrap_used`` was set
            # by ``_fit_ols`` (the multiplier bootstrap overrode the
            # analytical ``overall_*`` fields), the default
            # ``weights="cell"`` path is a no-op (preserves bootstrap
            # inference). The opt-in ``weights="cohort_share"`` path is not
            # bootstrapped — re-fit with ``n_bootstrap=0`` to use the
            # analytical cohort-share inference.
            if self._bootstrap_used:
                if weights == "cell":
                    return self
                raise ValueError(
                    "aggregate(type='simple', weights='cohort_share') is "
                    "not supported on bootstrapped fits "
                    "(n_bootstrap > 0): the multiplier bootstrap is only for "
                    "the inference of the cell-count-weighted overall ATT, "
                    "and the cohort-share aggregation has no matching "
                    "bootstrap variant yet. Re-fit with n_bootstrap=0 to "
                    "use cohort-share + analytical inference."
                )
            # Recompute overall ATT + SE under the active weighting scheme.
            # Under weights="cell" the result matches what fit() populated
            # at machine precision (re-derived from the same cell weights);
            # under weights="cohort_share" the overall ATT, SE, and BM
            # contrast DOF (under hc2_bm) are recomputed with cohort-share
            # per-cell weights per paper Eq. 7.4.
            cells_simple = [(g, t) for (g, t) in keys_ordered if g > 0 and t >= g]
            cells_by_simple: Dict[Any, List[Tuple[Any, Any]]] = {"simple": cells_simple}
            dofs = _bm_contrast_dofs_for(cells_by_simple)
            if cells_simple:
                w_total = sum(self._size(c, weights) for c in cells_simple)
                if w_total > 0:
                    att = sum(self._size(c, weights) * gt[c]["att"] for c in cells_simple) / w_total
                    se = _agg_se(cells_simple, "the overall ATT", ("overall", None))
                    eff = _build_effect(att, se, dofs.get("simple"))
                    self.att = eff["att"]
                    self.se = eff["se"]
                    self.t_stat = eff["t_stat"]
                    self.p_value = eff["p_value"]
                    self.conf_int = eff["conf_int"]
                    # Atomic metadata mutation — only after successful write.
                    self.aggregation_weights["simple"] = weights

        elif type == "group":
            cells_by_g: Dict[Any, List[Tuple[Any, Any]]] = {}
            for g in self.groups:
                cells_by_g[g] = [(g2, t) for (g2, t) in keys_ordered if g2 == g and t >= g]
            dofs = _bm_contrast_dofs_for(cells_by_g)
            result: Dict[Any, Dict] = {}
            for g, cells in cells_by_g.items():
                if not cells:
                    continue
                w_total = sum(self._size(c, weights) for c in cells)
                if w_total == 0:
                    continue
                att = sum(self._size(c, weights) * gt[c]["att"] for c in cells) / w_total
                se = _agg_se(cells, f"group {g}", ("group", g))
                result[g] = _build_effect(att, se, dofs.get(g))
            self.group_effects = result
            self.aggregation_weights["group"] = weights

        elif type == "calendar":
            cells_by_t: Dict[Any, List[Tuple[Any, Any]]] = {}
            for t in self.time_periods:
                cells_by_t[t] = [(g, t2) for (g, t2) in keys_ordered if t2 == t and t >= g]
            dofs = _bm_contrast_dofs_for(cells_by_t)
            result = {}
            for t, cells in cells_by_t.items():
                if not cells:
                    continue
                w_total = sum(self._size(c, weights) for c in cells)
                if w_total == 0:
                    continue
                att = sum(self._size(c, weights) * gt[c]["att"] for c in cells) / w_total
                se = _agg_se(cells, f"period {t}", ("period", t))
                result[t] = _build_effect(att, se, dofs.get(t))
            self.calendar_effects = result
            self.aggregation_weights["calendar"] = weights

        elif type == "event_study":
            # Paper W2025 Eq. 7.6 cohort-share-by-exposure weighting is
            # defined for post-treatment exposure times (k >= 0) only;
            # pre-treatment lead effects use a separate Eq. 7.7
            # construction with ``nw_it`` weights that the library does
            # not yet expose. Under ``weights="cohort_share"`` we
            # restrict event aggregation to ``k >= 0`` to avoid
            # silently applying Eq. 7.6 weights to negative-lead cells
            # (codex R4 P1 fix). Under ``weights="cell"`` the full event
            # range is preserved for backward compatibility (pre-period
            # leads serve as placebos under OLS + never_treated).
            if weights == "cohort_share":
                eligible_pairs = [(g, t) for (g, t) in keys_ordered if t - g >= 0]
            else:
                eligible_pairs = list(keys_ordered)
            all_k = sorted({t - g for (g, t) in eligible_pairs})
            cells_by_k: Dict[int, List[Tuple[Any, Any]]] = {}
            for k in all_k:
                cells_by_k[k] = [(g, t) for (g, t) in eligible_pairs if t - g == k]
            dofs = _bm_contrast_dofs_for(cells_by_k)
            result = {}
            for k, cells in cells_by_k.items():
                if not cells:
                    continue
                w_total = sum(self._size(c, weights) for c in cells)
                if w_total == 0:
                    continue
                att = sum(self._size(c, weights) * gt[c]["att"] for c in cells) / w_total
                se = _agg_se(cells, f"event time {k}", ("event", k))
                result[k] = _build_effect(att, se, dofs.get(k))
            self.event_study_effects = result
            self.aggregation_weights["event_study"] = weights

        screen = RoundingScreen(self._outcome_scale)
        screen.withheld.extend(cancelled)
        if type == "simple":
            self._screen_overall(screen)
            # Before the warnings, which a filter can turn into errors
            self._update_withheld(bool(screen.withheld), bool(negative))
        elif type == "group":
            screen.rows(self.group_effects or {}, "group")
        elif type == "calendar":
            screen.rows(self.calendar_effects or {}, "period")
        else:
            screen.rows(self.event_study_effects or {}, "event")
        screen.warn("WooldridgeDiD", ("overall", "group", "period", "event"))
        kind = {"simple": "overall", "group": "group", "calendar": "period"}.get(type, "event")
        rows = {
            "group": self.group_effects,
            "period": self.calendar_effects,
            "event": self.event_study_effects,
        }.get(kind)
        self._tell_negative_variances(negative, stacklevel=3)
        # fit() has already told about the overall effect.
        self._apply_lone_sides({kind: rows}, warn=type != "simple")
        return self

    def summary(self, alpha: Optional[float] = None) -> str:
        """Print the formatted headline summary (the simple aggregation row).

        Other aggregations are not rendered here; select them via
        ``aggregate(...)`` / ``to_dataframe(level=)``.

        Parameters
        ----------
        alpha : float, optional
            Accepted for signature uniformity. The stored intervals were
            computed at fit time; a value different from the stored
            ``alpha`` raises ValueError rather than silently recomputing
            or relabeling. Re-fit at the desired alpha instead.
        """
        _alpha = _require_fit_alpha(alpha, self.alpha, message=_SUMMARY_ALPHA_MESSAGE)
        aggregation = "simple"
        lines = [
            "=" * 70,
            "    Wooldridge Extended Two-Way Fixed Effects (ETWFE) Results",
            "=" * 70,
            f"Method:          {self.method}",
            f"Control group:   {self.control_group}",
            f"Unsupported period action: {self.unsupported_period_action}",
            f"Observations:    {self.n_obs}",
            f"Treated units:   {self.n_treated_units}",
            f"Control units:   {self.n_control_units}",
            f"Cohort trends:   {self.cohort_trends}",
            f"Aggregation w:   {self.aggregation_weights.get(aggregation, 'cell')}",
        ]
        if self.cohort_shares == "fixed":
            lines.append("Cohort shares:   held fixed in the standard errors")
        lines.append("-" * 70)

        if self.survey_metadata is not None:
            from diff_diff.results import _format_survey_block

            lines.extend(_format_survey_block(self.survey_metadata, 70))
            lines.append("-" * 70)

        # Conley spatial-HAC variance label (rendered only on the conley path;
        # a full vcov-family label for all families is a separate follow-up).
        if self.vcov_type == "conley":
            from diff_diff.results import _format_vcov_label

            _vlabel = _format_vcov_label(
                self.vcov_type,
                cluster_name=self.cluster_name,
                n_clusters=self.n_clusters,
                n_obs=self.n_obs,
                conley_lag_cutoff=self.conley_lag_cutoff,
            )
            if _vlabel:
                lines.append(f"Std. errors:     {_vlabel}")
                lines.append("-" * 70)

        def _fmt_row(label: str, att: float, se: float, t: float, p: float, ci: Tuple) -> str:
            from diff_diff.results import _get_significance_stars

            stars = _get_significance_stars(p) if not np.isnan(p) else ""
            ci_lo = f"{ci[0]:.4f}" if not np.isnan(ci[0]) else "NaN"
            ci_hi = f"{ci[1]:.4f}" if not np.isnan(ci[1]) else "NaN"
            return (
                f"{label:<22} {att:>10.4f}  {se:>10.4f}  {t:>8.3f}  "
                f"{p:>8.4f}{stars}   [{ci_lo}, {ci_hi}]"
            )

        ci_pct = f"{_coverage_pct(_alpha)}%"
        header = (
            f"{'Parameter':<22} {'Estimate':>10}  {'Std. Err.':>10}  "
            f"{'t-stat':>8}  {'P>|t|':>8}   [{ci_pct} CI]"
        )
        lines.append(header)
        lines.append("-" * 70)

        lines.append(
            _fmt_row(
                "ATT (simple)",
                self.att,
                self.se,
                self.t_stat,
                self.p_value,
                self.conf_int,
            )
        )

        lines.append("=" * 70)
        return "\n".join(lines)

    def to_dict(self) -> Dict[str, Any]:
        """
        Convert headline results to a dictionary.

        Returns
        -------
        Dict[str, Any]
            Canonical inference row plus scalar metadata. Detailed
            group-time / aggregated tables are available via
            ``to_dataframe(level=...)``.
        """
        result = {
            "att": self.att,
            "se": self.se,
            "t_stat": self.t_stat,
            "p_value": self.p_value,
            "conf_int_lower": self.conf_int[0],
            "conf_int_upper": self.conf_int[1],
            "method": self.method,
            "control_group": self.control_group,
            "unsupported_period_action": self.unsupported_period_action,
            "n_obs": self.n_obs,
            "n_treated_units": self.n_treated_units,
            "n_control_units": self.n_control_units,
            "anticipation": self.anticipation,
            "alpha": self.alpha,
            "vcov_type": self.vcov_type,
        }
        if self.cluster_name is not None:
            result["cluster_name"] = self.cluster_name
        if self.n_clusters is not None:
            result["n_clusters"] = self.n_clusters
        if self.conley_lag_cutoff is not None:
            result["conley_lag_cutoff"] = self.conley_lag_cutoff
        if self.df_convention is not None:
            result["df_convention"] = self.df_convention
        if self.cohort_shares is not None:
            result["cohort_shares"] = self.cohort_shares
        return result

    def to_dataframe(self, level: str = "event_study") -> pd.DataFrame:
        """Export aggregated effects to a DataFrame.

        Parameters
        ----------
        level : "simple" | "group" | "calendar" | "event_study" | "gt"
            Use "gt" to export raw group-time effects. Any other value
            raises ``ValueError``.
            ``level="event_study"`` returns the unified event-study table -
            ``build_event_study_surface(self).to_dataframe()`` - with the pinned
            ``EVENT_STUDY_SCHEMA`` columns (``event_time, att, se, t_stat, p_value,
            conf_int_lower, conf_int_upper, cband_lower, cband_upper, n, df,
            is_reference, estimand``), identical across estimators.
            Two fit-configuration columns follow the schema: ``cohort_trends``
            and ``aggregation_weights`` (the weighting scheme of the stored
            event-study aggregation). The event-study aggregation is computed
            post-fit, so ``to_dataframe(level="event_study")`` before
            ``aggregate("event_study", weights=...)`` raises ``ValueError``
            (through 3.x it returned an empty frame) - the weighting scheme
            changes the numbers and is never chosen silently.
        """
        valid_levels = ("simple", "group", "calendar", "event_study", "gt")
        if level not in valid_levels:
            raise ValueError(f"level must be one of {valid_levels}, got {level!r}")
        # Body-local name; the public parameter is level.
        aggregation = level
        if aggregation == "gt":
            rows = []
            for (g, t), eff in sorted(self.group_time_effects.items()):
                row = {"cohort": g, "time": t, "relative_period": t - g}
                row.update(eff)
                rows.append(row)
            return pd.DataFrame(rows)
        if aggregation == "event_study":
            # Unified EVENT_STUDY_SCHEMA prefix (4.0, M-093 item 8b); a fit
            # whose event-study aggregation was never requested raises the
            # builder's "call results.aggregate('event_study') first" hint.
            frame = build_event_study_surface(self).to_dataframe()
            frame["cohort_trends"] = self.cohort_trends
            frame["aggregation_weights"] = self.aggregation_weights.get("event_study", "cell")
            return frame

        # Active weighting scheme for the requested aggregation surface
        # (default "cell"; flips to "cohort_share" after an opt-in
        # cohort-share aggregation on that surface). Stamped on every
        # exported row so downstream consumers can tell which estimand
        # the row represents without having to inspect the originating
        # Results object.
        active_weights = self.aggregation_weights.get(aggregation, "cell")
        mapping = {
            "simple": [
                {
                    "label": "ATT",
                    "att": self.att,
                    "se": self.se,
                    "t_stat": self.t_stat,
                    "p_value": self.p_value,
                    "conf_int_lo": self.conf_int[0],
                    "conf_int_hi": self.conf_int[1],
                    "cohort_trends": self.cohort_trends,
                    "aggregation_weights": active_weights,
                }
            ],
            "group": [
                {
                    "cohort": g,
                    **{k: v for k, v in eff.items() if k != "conf_int"},
                    "conf_int_lo": eff["conf_int"][0],
                    "conf_int_hi": eff["conf_int"][1],
                    "cohort_trends": self.cohort_trends,
                    "aggregation_weights": active_weights,
                }
                for g, eff in sorted((self.group_effects or {}).items())
            ],
            "calendar": [
                {
                    "time": t,
                    **{k: v for k, v in eff.items() if k != "conf_int"},
                    "conf_int_lo": eff["conf_int"][0],
                    "conf_int_hi": eff["conf_int"][1],
                    "cohort_trends": self.cohort_trends,
                    "aggregation_weights": active_weights,
                }
                for t, eff in sorted((self.calendar_effects or {}).items())
            ],
        }
        rows = mapping.get(aggregation, [])
        return pd.DataFrame(rows)

    def plot_event_study(self, weights: str = "cell", **kwargs) -> None:
        """Event study plot. Always calls ``aggregate('event_study', weights=weights)``.

        Parameters
        ----------
        weights : "cell" | "cohort_share", default "cell"
            Aggregation weighting scheme threaded into the underlying
            ``aggregate("event_study", ...)`` call. ``"cohort_share"`` produces
            paper W2025 Eq. 7.6 cohort-share-by-exposure weights
            (post-treatment ``k >= 0`` only). On results made by 4.5.0 or
            earlier these have no intervals, and the plot draws none.
        **kwargs
            Forwarded to ``diff_diff.visualization.plot_event_study``.

        Notes
        -----
        The wrapper unconditionally re-aggregates the event study under
        the requested ``weights`` scheme. This avoids the stale-cache
        hazard where a prior ``plot_event_study(weights="cohort_share")``
        call would leave the cached ``event_study_effects`` restricted
        to ``k >= 0`` (per the Eq. 7.6 scope), and a subsequent
        ``plot_event_study()`` (default ``weights="cell"``) call would
        silently reuse the cohort-share-keyed cache instead of restoring
        the full event range including pre-period placebo leads.
        """
        # Always re-aggregate under the requested weighting scheme. The
        # aggregate() method replaces ``event_study_effects`` in place
        # per the existing contract, so this is cheap and avoids
        # cohort_share→cell (or any cross-scheme) stale-cache bugs.
        self.aggregate("event_study", weights=weights)

        from diff_diff.visualization import plot_event_study

        # Draws the stored intervals. This method shades no pre-periods unless asked to.
        kwargs.setdefault("pre_periods", [])
        kwargs.setdefault("alpha", self.alpha)
        plot_event_study(self, **kwargs)

    def __repr__(self) -> str:
        n_gt = len(self.group_time_effects)
        att_str = f"{self.att:.4f}" if not np.isnan(self.att) else "NaN"
        se_str = f"{self.se:.4f}" if not np.isnan(self.se) else "NaN"
        p_str = f"{self.p_value:.4f}" if not np.isnan(self.p_value) else "NaN"
        # Surface the active simple aggregation scheme (the one that
        # produced the printed ``overall_*`` values) + cohort_trends
        # flag so repr is self-describing for downstream consumers.
        simple_weights = self.aggregation_weights.get("simple", "cell")
        return (
            f"WooldridgeDiDResults("
            f"ATT={att_str}, SE={se_str}, p={p_str}, "
            f"n_gt={n_gt}, method={self.method!r}, "
            f"cohort_trends={self.cohort_trends}, "
            f"aggregation_weights={simple_weights!r})"
        )
