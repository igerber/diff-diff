"""
Sun-Abraham Interaction-Weighted Estimator for staggered DiD.

Implements the estimator from Sun & Abraham (2021), "Estimating dynamic
treatment effects in event studies with heterogeneous treatment effects",
Journal of Econometrics.

This provides an alternative to Callaway-Sant'Anna using a saturated
regression with cohort × relative-time interactions.
"""

import warnings
from dataclasses import dataclass, field, replace
from typing import (
    TYPE_CHECKING,
    AbstractSet,
    Any,
    Callable,
    Dict,
    List,
    Literal,
    NamedTuple,
    Optional,
    Set,
    Tuple,
    Union,
    overload,
)

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from diff_diff import _input_boundary
from diff_diff._base import BaseEstimator
from diff_diff._cohort_shares import (
    _Conley,
    _nested,
    _share_adjusted_covariance,
    _ShareFit,
)
from diff_diff._deprecation import (
    LEGACY_OVERALL_QUINTET,
    migrate_renamed_state_keys,
)
from diff_diff._lone_clusters import (
    LEVEL_IN_VARIANCE,
    NOT_COUNTED,
    WHY_NOT_COUNTED,
    LoneSides,
    moving_outcomes,
)
from diff_diff._treated_support import SUPPORT_ATTR, support_from_rows
from diff_diff._working_names import _unused_name
from diff_diff.bootstrap_utils import compute_effect_bootstrap_stats

if TYPE_CHECKING:
    from diff_diff.survey import ResolvedSurveyDesign, SurveyDesign
from diff_diff.conley import _NEGATIVE_VARIANCE_REASON, _warn_negative_variance
from diff_diff.linalg import (
    LinearRegression,
    _confounded_columns,
    _left_out_combinations,
    solve_ols,
)
from diff_diff.results import (
    _format_survey_block,
    _get_significance_stars,
    _p_value_heading,
)
from diff_diff.results_base import (
    BaseResults,
    _coverage_pct,
    _require_fit_alpha,
    build_event_study_surface,
)
from diff_diff.staggered_results import drop_withheld_horizons
from diff_diff.utils import (
    ClusterArg,
    RoundingScreen,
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
)
from diff_diff.utils import (
    within_transform as _within_transform_util,
)


class _SaturatedFitStats(NamedTuple):
    """Fit-level df ingredients read off the saturated LinearRegression.

    Carried out of ``_fit_saturated_regression`` so the aggregate inference
    layer can resolve the ``df_convention`` fallback df from the SAME fit the
    cells used (the D4 fix: one df source per fit). ``df_residual`` is the
    regression's ``df_`` (n_eff − k_effective − absorbed rank);
    ``n_clusters`` its effective positive-weight cluster count (None on
    unclustered fits). ``covariates`` are the ones with a coefficient: a
    collinear covariate is left out of the fit. ``share_fit`` is the regression
    itself, for the variance of the cohort shares (None where only the
    coefficients are computed).
    """

    df_residual: Optional[float]
    n_clusters: Optional[int]
    covariates: Tuple[str, ...] = ()
    share_fit: Optional[_ShareFit] = None
    #: the rows whose outcomes move each cell, in a fit with covariates
    moves: Optional[Callable[[], Dict[Tuple[Any, int], np.ndarray]]] = None
    #: cells that the rows cannot separate from a covariate, and those covariates
    tied_cells: Tuple[Tuple[Any, int], ...] = ()
    tied_covariates: Tuple[str, ...] = ()


def _observed_relative_times(
    df: pd.DataFrame,
    first_treat: str,
    time: str,
    weights: Optional[np.ndarray] = None,
) -> Dict[Any, Dict[Any, Any]]:
    """Relative periods at which each treated cohort is OBSERVED.

    Returns ``{cohort: {relative period: calendar period}}``, relative periods
    in increasing order. A cohort is observed at a period when it has at least
    one row there with positive weight (every row counts when the fit is
    unweighted). A cohort with no positive-weight row at all is absent from
    the mapping: it is outside the weighted sample.
    """
    keep = np.asarray(df[first_treat].values, dtype=float) > 0
    if weights is not None:
        keep = keep & (np.asarray(weights) > 0)
    pairs = df.loc[keep, [first_treat, time]].drop_duplicates()
    out: Dict[Any, Dict[Any, Any]] = {}
    for g, g_times in pairs.groupby(first_treat)[time]:
        out[g] = {t - g: t for t in sorted(g_times.unique())}
    return out


def _cohort_reference_periods(
    rel_times_by_cohort: Dict[Any, Dict[Any, Any]],
    anticipation: int,
    comparison_periods: Optional[set] = None,
) -> Dict[Any, Any]:
    """Per-cohort omitted (reference) relative period, or ``None``.

    Candidates are the cohort's observed PRE-TREATMENT relative periods
    (``e < -anticipation``, i.e. ``t < g - anticipation``), tried in this
    order: ``e = -1 - anticipation`` (the Sun-Abraham normalization), then the
    others from the latest back. The reference is the first candidate whose
    calendar period holds a never-treated observation (``comparison_periods``):
    a reference at a period with no comparison rows does not tie the cohort to
    the controls, and would leave its whole cell block unidentified. If no
    candidate has one, the first candidate is used and the identification
    guard reports what that leaves unidentified. ``None`` marks a cohort with
    no pre-treatment observation: none of its effects are identified.

    On a panel in which every cohort is observed at ``-1 - anticipation`` and
    never-treated units are observed at those calendar periods, every
    reference is ``-1 - anticipation``.
    """
    e_ref = -1 - anticipation
    references: Dict[Any, Any] = {}
    for g, rel_times in rel_times_by_cohort.items():
        pre = sorted((e for e in rel_times if e < -anticipation), reverse=True)
        candidates = ([e_ref] if e_ref in rel_times else []) + [e for e in pre if e != e_ref]
        if not candidates:
            references[g] = None
            continue
        supported = [
            e
            for e in candidates
            if comparison_periods is None or rel_times[e] in comparison_periods
        ]
        references[g] = supported[0] if supported else candidates[0]
    return references


def _structural_identification(
    unit_vals: np.ndarray,
    time_vals: np.ndarray,
    cohort_vals: np.ndarray,
    rel_periods: List[Any],
    references: Dict[Any, Any],
    default_reference: Any,
    weights: Optional[np.ndarray] = None,
) -> Tuple[List[Tuple[Any, Any]], List[Tuple[Any, Any]]]:
    """Which cohort-by-period coefficients the saturated regression identifies.

    Identification of a cell coefficient depends only on which (unit, period)
    rows are observed, so it is decided exactly here, before the solve, with
    no numerical tolerance:

    1. every row that carries no cell dummy (a never-treated row, a treated row
       at its cohort's reference) ties its unit to its period: on those rows
       the outcome is ``unit effect + period effect``;
    2. the units that share a cell are tied to one another (their rows differ
       only by unit effects);
    3. a cell ``(g, e)`` is identified iff its units end up in the same
       connected set as its calendar period ``g + e``. Otherwise its
       coefficient is a free offset between two sets.

    This is the null space of ``[cell dummies, unit dummies, period dummies]``
    read off a graph: a null vector assigns one constant to each connected set
    and gives every cell the difference between its period's and its units'
    constants.

    Returns
    -------
    omit : list of (cohort, relative period)
        A minimal set of cells whose columns must be left out for the cell
        block to be full rank given the fixed effects (a spanning forest of
        the graph whose edges are the unidentified cells, taken in sorted
        order). Empty on an identified design.
    unidentified : list of (cohort, relative period)
        Every cell whose coefficient is not identified (``omit`` included).
        The caller reports them as NaN.
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    unit_vals = np.asarray(unit_vals)
    time_vals = np.asarray(time_vals)
    cohort_vals = np.asarray(cohort_vals, dtype=float)
    observed = np.ones(len(unit_vals), dtype=bool)
    if weights is not None:
        observed &= np.asarray(weights) > 0
    if not observed.any():
        return [], []
    unit_vals = unit_vals[observed]
    time_vals = time_vals[observed]
    cohort_vals = cohort_vals[observed]

    treated = np.isfinite(cohort_vals) & (cohort_vals > 0)
    rel_vals = np.where(treated, time_vals.astype(float) - cohort_vals, np.nan)
    # A row carries a cell dummy iff its cohort is treated, its relative period
    # is one the builder loops over, and that period is not the cohort's own
    # reference -- the same rule the dummy builder applies.
    rel_set = np.array(sorted(float(e) for e in rel_periods), dtype=float)
    dummied = treated & np.isin(rel_vals, rel_set)
    if dummied.any():
        ref_vals = np.full(len(cohort_vals), float(default_reference))
        for g, ref in references.items():
            if ref is not None:
                ref_vals[cohort_vals == float(g)] = float(ref)
        dummied &= rel_vals != ref_vals
    if not dummied.any():
        return [], []

    _, unit_idx = np.unique(unit_vals, return_inverse=True)
    uniq_times, time_idx = np.unique(time_vals.astype(float), return_inverse=True)
    n_units, n_times = int(unit_idx.max()) + 1, len(uniq_times)

    cell_pairs = np.column_stack([cohort_vals[dummied], rel_vals[dummied]])
    uniq_cells, cell_idx = np.unique(cell_pairs, axis=0, return_inverse=True)
    cell_idx = np.asarray(cell_idx).ravel()
    n_cells = len(uniq_cells)
    # Period node of each cell: every row of a cell shares one calendar period
    # (g + e), read off the rows rather than recomputed in floating point.
    cell_period = np.zeros(n_cells, dtype=int)
    cell_period[cell_idx] = time_idx[dummied]

    # Nodes: units, then periods, then one node per cell. Undummied rows join
    # unit and period; dummied rows join the unit to its cell's node.
    rows = np.concatenate([unit_idx[~dummied], unit_idx[dummied]])
    cols = np.concatenate(
        [n_units + time_idx[~dummied], n_units + n_times + cell_idx],
    )
    n_nodes = n_units + n_times + n_cells
    graph = coo_matrix((np.ones(len(rows), dtype=np.int8), (rows, cols)), shape=(n_nodes, n_nodes))
    _, labels = connected_components(graph, directed=False)
    cell_side = labels[n_units + n_times + np.arange(n_cells)]
    period_side = labels[n_units + cell_period]
    bad = np.flatnonzero(cell_side != period_side)
    if len(bad) == 0:
        return [], []

    # Spanning forest over the connected sets: one omitted cell per independent
    # free offset. ``np.unique(axis=0)`` already sorted the cells by (g, e).
    parent: Dict[int, int] = {}

    def _find(x: int) -> int:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    omit: List[Tuple[Any, Any]] = []
    unidentified: List[Tuple[Any, Any]] = []
    for k in bad:
        key = (float(uniq_cells[k, 0]), float(uniq_cells[k, 1]))
        unidentified.append(key)
        ra, rb = _find(int(cell_side[k])), _find(int(period_side[k]))
        if ra != rb:
            parent[rb] = ra
            omit.append(key)
    return omit, unidentified


def _replicate_variance_over_finite(
    refit_fn: Any, full_estimate: np.ndarray, resolved_survey: Any
) -> Tuple[np.ndarray, int]:
    """Replicate-refit variance over the entries the full sample identifies.

    ``compute_replicate_refit_variance`` rejects a replicate when ANY entry of
    its estimate vector is non-finite. An entry that is non-finite in the
    full-sample estimate (an unidentified cell, or a pooled row that contains
    one) is non-finite in every replicate too, so leaving it in the vector
    would reject them all and erase the variance of every identified entry.
    The vectors are therefore restricted to the finite full-sample entries;
    the excluded ones get NaN variance. A replicate that loses an entry the
    full sample identifies is still rejected (and counted) by the callee.
    """
    from diff_diff.survey import compute_replicate_refit_variance

    finite = np.isfinite(full_estimate)
    k = len(full_estimate)
    if finite.all():
        return compute_replicate_refit_variance(refit_fn, full_estimate, resolved_survey)
    vcov = np.full((k, k), np.nan)
    if not finite.any():
        # Nothing to price; no replicate was dropped.
        return vcov, int(resolved_survey.n_replicates)
    sub_vcov, n_valid = compute_replicate_refit_variance(
        lambda w_r: np.asarray(refit_fn(w_r))[finite], full_estimate[finite], resolved_survey
    )
    vcov[np.ix_(finite, finite)] = sub_vcov
    return vcov, n_valid


def _format_cells(cells: List[Tuple[Any, Any]], limit: int = 12) -> str:
    """``(cohort, relative period)`` pairs as text, truncated past ``limit``."""

    def _num(x: Any) -> str:
        return str(int(x)) if float(x).is_integer() else str(x)

    shown = ", ".join(f"({_num(g)}, {_num(e)})" for g, e in cells[:limit])
    return shown if len(cells) <= limit else f"{shown}, ... and {len(cells) - limit} more"


@dataclass
class SunAbrahamResults(BaseResults):
    """
    Results from Sun-Abraham (2021) interaction-weighted estimation.

    Attributes
    ----------
    event_study_effects : dict
        Dictionary mapping relative time to effect dictionaries with keys:
        'effect', 'se', 't_stat', 'p_value', 'conf_int', 'n_groups'.
    event_study_df : dict, optional
        Per-relative-time inference degrees-of-freedom PROVENANCE: the df
        each stored event-study row's ``safe_inference`` actually received.
        Under ``vcov_type="hc2_bm"`` this is that event time's own
        Bell-McCaffrey contrast DOF; under a survey design it is the design
        df (post-drop when replicates were dropped by the refit); it is NaN
        where inference was normal-theory or where a non-finite BM DOF made
        the row's inference undefined. ``None`` under bootstrap, whose
        percentile p-values/CIs never used a df - a narrower clearing rule
        than ``event_study_vcov``, which also clears under replicate refits
        (whose rows DID use a genuine df).
    att : float
        Overall average treatment effect (weighted average of post-treatment effects).
    se : float
        Standard error of overall ATT.
    t_stat : float
        T-statistic for overall ATT.
    p_value : float
        P-value for overall ATT.
    conf_int : tuple
        Confidence interval for overall ATT.
    cohort_weights : dict
        Dictionary mapping relative time to cohort weight dictionaries.
    groups : list
        List of treatment cohorts (first treatment periods).
    time_periods : list
        List of all time periods.
    n_obs : int
        Total number of observations.
    n_treated_units : int
        Number of treated units in the sample of the fit, without the last-treated
        cohort when it is the control group.
    n_control_units : int
        Number of control units: the never-treated units and, with
        ``control_group="last_cohort"``, those of the last-treated cohort.
    alpha : float
        Significance level used for confidence intervals.
    control_group : str
        Type of control group used.
    control_cohort : int or float, optional
        With ``control_group="last_cohort"``, the treatment date of the cohort
        that serves as control. Only periods before it (less ``anticipation``)
        are in the fit. ``None`` otherwise.
    vcov_type : str
        Variance-covariance family from the fit-time configuration
        (``classical``, ``hc1``, ``hc2``, ``hc2_bm``, or ``conley``). On the
        ``"conley"`` (spatial-HAC) path, ``conley_lag_cutoff`` and
        ``cluster_name`` are populated. Note: when a
        ``survey_design=`` is supplied, the survey-design Taylor Series
        Linearization (or replicate-weight refit) variance overrides
        this analytical family — the field still records the
        configured value but ``survey_metadata`` indicates the survey
        path was active. Likewise, on bootstrap fits (``n_bootstrap >
        0``) the SE comes from the pairs bootstrap (or Rao-Wu rescaled
        bootstrap under stratified / PSU survey designs), not the
        analytical family.
    """

    event_study_effects: Dict[int, Dict[str, Any]]
    att: float
    se: float
    t_stat: float
    p_value: float
    conf_int: Tuple[float, float]
    cohort_weights: Dict[int, Dict[Any, float]]
    groups: List[Any]
    time_periods: List[Any]
    n_obs: int
    n_treated_units: int
    n_control_units: int
    alpha: float = 0.05
    control_group: str = "never_treated"
    vcov_type: str = "hc1"
    # Anticipation periods (``k``) used at fit time. Persisted so
    # downstream diagnostics (``BusinessReport`` / ``DiagnosticReport``
    # / ``compute_pretrends_power``) can classify pre-period vs
    # anticipation-window coefficients without re-plumbing the kwarg
    # through every caller.
    anticipation: int = 0
    bootstrap_results: Optional["SABootstrapResults"] = field(default=None, repr=False)
    cohort_effects: Optional[Dict[Tuple[Any, int], Dict[str, Any]]] = field(
        default=None, repr=False
    )
    # Survey design metadata (SurveyMetadata instance from diff_diff.survey)
    survey_metadata: Optional[Any] = field(default=None)
    # Full event-study VCV matrix (PR-B 2026-05-17 for PreTrendsPower
    # canonical Σ_22 fidelity). Includes the variance of the estimated cohort
    # shares; under cohort_shares="fixed" it is W @ vcov_cohort @ W.T, where W
    # is the |event_times| × n_interactions cohort-aggregation matrix.
    # Set to None for bootstrap fits (analytical VCV is invalidated by
    # bootstrap SE overrides) and for replicate-weight survey fits
    # (analytical vcov_cohort is overridden by replicate refit variance).
    # Consumed by ``compute_pretrends_power`` to route SA through the full
    # pre-period sub-Σ_22 block. Index keys mirror the relative-time labels
    # in ``event_study_vcov_index``.
    event_study_vcov: Optional["np.ndarray"] = field(default=None, repr=False)
    event_study_vcov_index: Optional[list] = field(default=None, repr=False)
    # ``conley_lag_cutoff`` carries the within-unit Bartlett max lag (None off the
    # Conley path). ``cluster_name`` names the cluster ids the analytical regression
    # received (4.0, M-080): the unit auto-cluster or an explicit cluster= column
    # (on Conley: the explicit product-kernel column), or the explicit column whose
    # clusters a bootstrap resampled; None on unclustered, survey and default
    # bootstrap fits. ``n_clusters`` (appended below) is its count.
    conley_lag_cutoff: Optional[int] = None
    cluster_name: Optional[str] = None
    # The normalization reference relative time and whether some cohort is
    # ACTUALLY normalized there. It is e = -1 - anticipation (the omitted
    # category of the saturated regression) unless no cohort is observed at
    # that period and every cohort shares one fallback reference, in which
    # case it is that shared period (e.g. -2 on a biennial grid); the full set
    # of bases is `reference_event_times`. The reference is absent from
    # event_study_effects either because it is the omitted baseline OR because
    # no cohort is normalized there - indistinguishable from the estimated
    # keys alone, so the unified event-study surface synthesizes the anchor
    # row only when reference_observed is True. Defaults are conservative (no
    # synthesis) for externally / legacy-constructed results.
    reference_period: Optional[float] = None
    reference_observed: bool = False

    # event_study_df (spec section 5, row M-092): per-event-time df
    # PROVENANCE - maps each estimated relative time to the df its stored
    # p-value/CI's safe_inference actually received (the per-event
    # Bell-McCaffrey contrast df under hc2_bm; the survey design df -
    # post-drop under replicate refits - on survey fits; the
    # df_convention-resolved fallback on plain analytic fits - G-1 under
    # the 4.0 default "cluster", the FINITE residual df under "residual",
    # NaN under
    # "normal" and on rows whose BM DOF was non-finite, where
    # safe_inference's non-finite-df guard yields all-NaN inference). None
    # under bootstrap: the stored percentile p/CIs never used a df (note
    # this clears the WHOLE channel even when a partial bootstrap override
    # leaves some rows analytic - a conservative under-claim, consistent
    # with the other producers). Deliberately narrower clearing than
    # event_study_vcov above: replicate refits KEEP the df (it genuinely
    # governed the recomputed rows) while the vcov clears.
    # This block is appended-only so every pre-existing field keeps its
    # positional index in the generated __init__ (the constructor signature
    # is public API); new fields go BELOW.
    event_study_df: Optional[Dict[int, float]] = field(default=None, repr=False)

    df_convention: Optional[str] = None
    """The estimator's ``df_convention`` configuration echoed onto the
    results ("residual" | "cluster" | "normal"; added 3.9)."""

    inference_df: Optional[float] = None
    """The df the stored overall-ATT p-value/CI's ``safe_inference``
    actually received: the BM contrast df under hc2_bm, the survey design
    df on survey fits, else the ``df_convention``-resolved analytical
    fallback (None under "normal" = normal theory). None on bootstrap fits,
    whose overall p/CI are percentile-based and never used a df."""

    n_clusters: Optional[int] = None
    """Effective cluster count of the ids the analytical regression
    clustered on: G under the unit auto-cluster or an explicit
    ``cluster=`` (incl. the Conley product-kernel column). On a bootstrap
    fit with an explicit ``cluster=``, the number of clusters resampled.
    None on unclustered (``cluster=False`` / one-way) fits, under a survey
    design (the survey block owns PSU reporting) and on default bootstrap
    fits."""

    reference_event_times: Optional[Tuple[Any, ...]] = None
    """The distinct relative periods the estimated cohorts are normalized
    against, sorted. One entry (``(-1 - anticipation,)`` on ordinary panels)
    means a common reference. More than one means some cohort could not be
    normalized at ``e = -1 - anticipation`` (not observed there, or no
    never-treated observation at that calendar period) and is normalized at
    its latest usable pre-treatment period instead, so the pooled event-study
    rows mix bases -
    analyses that need one common reference (pre-trends power) refuse such a
    fit. None on results built before this field existed."""

    cohort_shares: Optional[str] = None
    """How the standard errors treat the cohort shares: ``"estimated"`` (their
    sampling variance is included; always so under a bootstrap and replicate
    weights, which recompute the shares) or ``"fixed"``. None on results built
    before this field existed."""

    control_cohort: Optional[Any] = None
    """Treatment date of the last-treated cohort if it is the control group
    (``control_group="last_cohort"``), otherwise None."""

    def __setstate__(self, state: Dict[str, Any]) -> None:
        """Migrate 3.x pickles written under the ``overall_*`` storage names.

        The canonical quintet is stored in the native fields: legacy keys are
        rewritten on load so the fields populate under their canonical names
        and ``overall_*`` never reappear in ``__dict__``.
        """
        self.__dict__.update(migrate_renamed_state_keys(state, LEGACY_OVERALL_QUINTET))

    def __repr__(self) -> str:
        """Concise string representation."""
        sig = _get_significance_stars(self.p_value)
        n_rel_periods = len(self.event_study_effects)
        return (
            f"SunAbrahamResults(ATT={self.att:.4f}{sig}, "
            f"SE={self.se:.4f}, "
            f"n_groups={len(self.groups)}, "
            f"n_rel_periods={n_rel_periods})"
        )

    @property
    def coef_var(self) -> float:
        """Coefficient of variation: SE / abs(overall ATT). NaN when ATT is 0 or SE non-finite."""
        if not (np.isfinite(self.se) and self.se >= 0):
            return np.nan
        if not np.isfinite(self.att) or self.att == 0:
            return np.nan
        return self.se / abs(self.att)

    def summary(self, alpha: Optional[float] = None) -> str:
        """
        Generate formatted summary of estimation results.

        Parameters
        ----------
        alpha : float, optional
            Accepted for signature uniformity. The stored intervals were
            computed at fit time; a value different from the stored
            ``alpha`` raises ValueError rather than silently recomputing
            or relabeling (bootstrap percentile intervals cannot be
            reconstructed from the reported SE). Re-fit at the desired
            alpha instead.

        Returns
        -------
        str
            Formatted summary.
        """
        alpha = _require_fit_alpha(alpha, self.alpha)
        conf_level = _coverage_pct(alpha)
        p_heading = _p_value_heading(percentile_bootstrap=self.bootstrap_results is not None)

        lines = [
            "=" * 85,
            "Sun-Abraham Interaction-Weighted Estimator Results".center(85),
            "=" * 85,
            "",
            f"{'Total observations:':<30} {self.n_obs:>10}",
            f"{'Treated units:':<30} {self.n_treated_units:>10}",
            f"{'Control units:':<30} {self.n_control_units:>10}",
            f"{'Treatment cohorts:':<30} {len(self.groups):>10}",
            f"{'Time periods:':<30} {len(self.time_periods):>10}",
            f"{'Control group:':<30} {self.control_group:>10}",
        ]
        if self.control_cohort is not None:
            cutoff = self.control_cohort - self.anticipation
            lines.append(
                f"{'Control cohort:':<30} {self.control_cohort:>10}"
                f"  (only periods before {cutoff} are used)"
            )
        lines.append("")

        # Add survey design info
        if self.survey_metadata is not None:
            sm = self.survey_metadata
            lines.extend(_format_survey_block(sm, 85))

        # Variance-family label (4.0, M-080): rendered on the Conley path and on
        # every analytical non-survey fit (CR1 at unit with G, the plain HC
        # families, CR2-BM). Survey fits keep the survey block alone and
        # bootstrap fits their bootstrap line alone - `vcov_type` still names
        # the configured analytical family there, which would mislabel the SE.
        if self.vcov_type == "conley" or (
            self.bootstrap_results is None and self.survey_metadata is None
        ):
            from diff_diff.results import _format_vcov_label

            _vlabel = _format_vcov_label(
                self.vcov_type,
                cluster_name=self.cluster_name,
                n_clusters=self.n_clusters,
                n_obs=self.n_obs,
                conley_lag_cutoff=self.conley_lag_cutoff,
            )
            if _vlabel:
                lines.extend([f"Std. errors: {_vlabel}", ""])
        if self.cohort_shares == "fixed":
            lines.extend(["Cohort shares: held fixed in the standard errors", ""])

        # Overall ATT
        lines.extend(
            [
                "-" * 85,
                "Overall Average Treatment Effect on the Treated".center(85),
                "-" * 85,
                f"{'Parameter':<15} {'Estimate':>12} {'Std. Err.':>12} "
                f"{'t-stat':>10} {p_heading:>10} {'Sig.':>6}",
                "-" * 85,
                f"{'ATT':<15} {self.att:>12.4f} {self.se:>12.4f} "
                f"{self.t_stat:>10.3f} {self.p_value:>10.4f} "
                f"{_get_significance_stars(self.p_value):>6}",
                "-" * 85,
                "",
                f"{conf_level}% Confidence Interval: "
                f"[{self.conf_int[0]:.4f}, {self.conf_int[1]:.4f}]",
            ]
        )

        cv = self.coef_var
        if np.isfinite(cv):
            lines.append(f"{'CV (SE/abs(ATT)):':<25} {cv:>10.4f}")

        lines.append("")

        # Event study effects
        lines.extend(
            [
                "-" * 85,
                "Event Study (Dynamic) Effects".center(85),
                "-" * 85,
                f"{'Rel. Period':<15} {'Estimate':>12} {'Std. Err.':>12} "
                f"{'t-stat':>10} {p_heading:>10} {'Sig.':>6}",
                "-" * 85,
            ]
        )

        for rel_t in sorted(self.event_study_effects.keys()):
            eff = self.event_study_effects[rel_t]
            sig = _get_significance_stars(eff["p_value"])
            lines.append(
                f"{rel_t:<15} {eff['effect']:>12.4f} {eff['se']:>12.4f} "
                f"{eff['t_stat']:>10.3f} {eff['p_value']:>10.4f} {sig:>6}"
            )

        lines.extend(["-" * 85, ""])

        lines.extend(
            [
                "Signif. codes: '***' 0.001, '**' 0.01, '*' 0.05, '.' 0.1",
                "=" * 85,
            ]
        )

        return "\n".join(lines)

    def print_summary(self, alpha: Optional[float] = None) -> None:
        """Print summary to stdout."""
        print(self.summary(alpha))

    def to_dict(self) -> Dict[str, Any]:
        """
        Convert headline results to a dictionary.

        Returns
        -------
        Dict[str, Any]
            Canonical inference row plus scalar metadata. Detailed
            event-study / cohort tables are available via
            ``to_dataframe(level=...)``.
        """
        result = {
            "att": self.att,
            "se": self.se,
            "t_stat": self.t_stat,
            "p_value": self.p_value,
            "conf_int_lower": self.conf_int[0],
            "conf_int_upper": self.conf_int[1],
            "n_obs": self.n_obs,
            "n_treated_units": self.n_treated_units,
            "n_control_units": self.n_control_units,
            "control_group": self.control_group,
            "anticipation": self.anticipation,
            "alpha": self.alpha,
            "vcov_type": self.vcov_type,
        }
        if self.control_cohort is not None:
            result["control_cohort"] = self.control_cohort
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
        if self.inference_df is not None:
            result["inference_df"] = self.inference_df
        return result

    def to_dataframe(self, level: str = "event_study") -> pd.DataFrame:
        """
        Convert results to DataFrame.

        Parameters
        ----------
        level : str, default="event_study"
            Level of aggregation: "event_study" or "cohort".
            ``level="event_study"`` returns the unified event-study table -
            ``build_event_study_surface(self).to_dataframe()`` - with the pinned
            ``EVENT_STUDY_SCHEMA`` columns (``event_time, att, se, t_stat, p_value,
            conf_int_lower, conf_int_upper, cband_lower, cband_upper, n, df,
            is_reference, estimand``), identical across estimators.
            The omitted reference period (``reference_period``) appears as a
            synthesized ``is_reference`` row; ``n`` is the number of
            contributing cohorts per event time.

        Returns
        -------
        pd.DataFrame
            Results as DataFrame.
        """
        if level == "event_study":
            return build_event_study_surface(self).to_dataframe()

        elif level == "cohort":
            if self.cohort_effects is None:
                raise ValueError(
                    "Cohort-level effects not available. "
                    "They are computed internally but not stored by default."
                )
            rows = []
            for (cohort, rel_t), data in sorted(self.cohort_effects.items()):
                rows.append(
                    {
                        "cohort": cohort,
                        "relative_period": rel_t,
                        "effect": data["effect"],
                        "se": data["se"],
                        "weight": data.get("weight", np.nan),
                    }
                )
            return pd.DataFrame(rows)

        else:
            raise ValueError(f"Unknown level: {level}. Use 'event_study' or 'cohort'.")

    @property
    def is_significant(self) -> bool:
        """Check if overall ATT is significant."""
        return bool(self.p_value < self.alpha)

    @property
    def significance_stars(self) -> str:
        """Significance stars for overall ATT."""
        return _get_significance_stars(self.p_value)


@dataclass
class SABootstrapResults:
    """
    Results from Sun-Abraham bootstrap inference.

    Attributes
    ----------
    n_bootstrap : int
        Number of bootstrap iterations.
    weight_type : str
        Type of bootstrap used (always "pairs" for pairs bootstrap).
    alpha : float
        Significance level used for confidence intervals.
    overall_att_se : float
        Bootstrap standard error for overall ATT.
    overall_att_ci : Tuple[float, float]
        Bootstrap confidence interval for overall ATT.
    overall_att_p_value : float
        Bootstrap p-value for overall ATT.
    event_study_ses : Dict[int, float]
        Bootstrap SEs for event study effects.
    event_study_cis : Dict[int, Tuple[float, float]]
        Bootstrap CIs for event study effects.
    event_study_p_values : Dict[int, float]
        Bootstrap p-values for event study effects.
    bootstrap_distribution : Optional[np.ndarray]
        Full bootstrap distribution of overall ATT.
    """

    n_bootstrap: int
    weight_type: str
    alpha: float
    overall_att_se: float
    overall_att_ci: Tuple[float, float]
    overall_att_p_value: float
    event_study_ses: Dict[int, float]
    event_study_cis: Dict[int, Tuple[float, float]]
    event_study_p_values: Dict[int, float]
    bootstrap_distribution: Optional[np.ndarray] = field(default=None, repr=False)


class _NothingToEstimate(ValueError):
    """The rows identify no cohort-by-event-time effect."""


def _require_both_arms(
    frame: pd.DataFrame, first_treat: str, weights: Optional[np.ndarray]
) -> None:
    """Raise unless a bootstrap draw has treated and never-treated observations.

    Observations with zero weight do not count. ``np.inf`` cohorts are 0 here.
    """
    treated = frame[first_treat].to_numpy() > 0
    never = frame[first_treat].to_numpy() == 0
    if weights is not None:
        treated, never = treated & (weights > 0), never & (weights > 0)
    if not treated.any() or not never.any():
        raise _NothingToEstimate("the draw has no treated or no control observation")


def _warn_failed_draw(b: int, exc: Exception) -> None:
    """A failed draw is missing, not a copy of the original estimate.

    A copy would shrink the dispersion; compute_effect_bootstrap_stats drops NaN.
    """
    warnings.warn(f"Bootstrap iteration {b} failed: {exc}. Storing NaN.", UserWarning, stacklevel=3)


def _refuse_units_in_two_clusters(frame: pd.DataFrame, cluster: str, unit: str) -> None:
    """A bootstrap that resamples clusters needs every unit in one cluster."""
    per_unit = frame.groupby(unit)[cluster].nunique()
    moving = per_unit.index[per_unit > 1]
    if len(moving):
        raise ValueError(
            f"SunAbraham(n_bootstrap>0) resamples whole clusters of {cluster!r}, but "
            f"{len(moving)} unit(s) have rows in more than one cluster (for example "
            f"{moving[0]!r}). Use n_bootstrap=0 for the analytical clustered standard "
            "errors, or a cluster column that is constant within units."
        )


def _clusters_an_estimate_may_need(
    unit: np.ndarray,
    time: np.ndarray,
    cell: np.ndarray,
    cluster: np.ndarray,
    covariates: Optional[np.ndarray],
) -> List[int]:
    """Clusters without which the saturated regression loses a coefficient.

    All arguments are codes 0, 1, ... with one entry per used row; ``cell`` is -1 on
    a row without a cohort-by-event-time indicator. A coefficient is lost without
    cluster ``k`` when some combination of the regressors is zero on every row outside
    ``k`` but not on all rows. With ``Q`` an orthonormal basis of the regressors net of
    unit effects, that is an eigenvalue of 1 of the share of ``Q'Q`` that leaves with
    ``k``. The caller refits without each cluster returned here to see which estimates
    are lost, so the 1e-3 below only has to be generous.
    """
    n_units = int(unit.max()) + 1
    if covariates is None and (pd.Series(cluster).groupby(unit).nunique() == 1).all():
        # Units with the same periods and cells are interchangeable, so two of them in
        # different clusters stand for all of them.
        n_times = int(time.max()) + 1
        pattern = np.full((n_units, n_times), -2, dtype=np.int64)
        pattern[unit, time] = cell
        kinds = np.unique(pattern, axis=0, return_inverse=True)[1].ravel()
        units = pd.DataFrame({"kind": kinds, "cluster": 0})
        units.loc[unit, "cluster"] = cluster
        units = units.drop_duplicates()
        kept = np.zeros(n_units, dtype=bool)
        kept[units.index[units.groupby("kind").cumcount() < 2]] = True
        rows = kept[unit]
        unit, time, cell, cluster = unit[rows], time[rows], cell[rows], cluster[rows]
        unit = np.unique(unit, return_inverse=True)[1]

    # Regressors net of unit effects are D = S - means[unit]. S has at most two ones per
    # row, so D itself (rows x regressors, dense) is never stored.
    n, n_times = len(unit), int(time.max()) + 1
    in_cell = np.flatnonzero(cell >= 0)
    rows = np.concatenate([np.arange(n), in_cell])
    columns = np.concatenate([time, n_times + cell[in_cell]])
    S = csr_matrix((np.ones(len(rows)), (rows, columns)))
    n_rows = np.bincount(unit)
    by_unit = csr_matrix((np.ones(n), (unit, np.arange(n))))
    means = (by_unit @ S).toarray() / n_rows[:, None]
    values, vectors = np.linalg.eigh((S.T @ S).toarray() - means.T @ (means * n_rows[:, None]))
    keep = values > 1e-12 * max(values.max(), 1.0)
    B = vectors[:, keep] / np.sqrt(values[keep])  # D @ B is an orthonormal basis
    means_B = means @ B
    U = np.zeros((n, 0))
    if covariates is not None:
        Z = covariates - covariates.mean(axis=0)
        Z = Z - (by_unit @ Z / n_rows[:, None])[unit]
        for _ in range(2):  # twice, for a covariate close to the indicators
            norms = np.linalg.norm(Z, axis=0)
            Z = Z / np.where(norms > 0, norms, 1.0)
            shares = B.T @ (S.T @ Z - means.T @ (by_unit @ Z))
            Z = Z - (S @ (B @ shares) - (means_B @ shares)[unit])
        norms = np.linalg.norm(Z, axis=0)
        U, sv, _ = np.linalg.svd(Z / np.where(norms > 0, norms, 1.0), full_matrices=False)
        U = U[:, sv > 1e-13 * max(sv.max(), 1.0)]

    def basis(i: np.ndarray) -> np.ndarray:
        return np.hstack([S[i] @ B - means_B[unit[i]], U[i]])

    # What leaves with a cluster: its rows, and the change in the mean of a unit that
    # also has rows elsewhere.
    pairs, pair = np.unique(np.column_stack([unit, cluster]), axis=0, return_inverse=True)
    inside = np.bincount(pair.ravel())
    outside = n_rows[pairs[:, 0]] - inside
    of_pair = csr_matrix((np.ones(n), (pair.ravel(), np.arange(n))))[np.flatnonzero(outside)]
    pairs, inside, outside = (a[outside > 0] for a in (pairs, inside, outside))

    def changes(p: np.ndarray) -> np.ndarray:
        change = of_pair[p] @ S @ B - inside[p, None] * means_B[pairs[p, 0]]
        return np.hstack([change, of_pair[p] @ U]) / np.sqrt(outside[p, None])

    # The largest eigenvalue is at most the trace, and the traces add up to about the
    # number of regressors, so few clusters get past this.
    trace = np.zeros(int(cluster.max()) + 1)
    for part, owner in ((basis, cluster), (changes, pairs[:, 1])):
        for start in range(0, len(owner), 10_000):
            i = np.arange(start, min(start + 10_000, len(owner)))
            np.add.at(trace, owner[i], (part(i) ** 2).sum(axis=1))
    needed = []
    for k in np.flatnonzero(trace > 1 - 1e-3):
        rows, split = np.flatnonzero(cluster == k), np.flatnonzero(pairs[:, 1] == k)
        leaving = np.vstack([basis(rows), changes(split)])
        if np.linalg.norm(leaving, 2) ** 2 > 1 - 1e-3:
            needed.append(int(k))
    return needed


def _validate_control_group(control_group: Any) -> None:
    """Raise unless ``control_group`` is a value that ``SunAbraham`` supports."""
    if isinstance(control_group, str):
        if control_group in ("never_treated", "last_cohort"):
            return
        if control_group == "not_yet_treated":
            raise ValueError(
                "SunAbraham does not support control_group='not_yet_treated'. Earlier versions "
                "accepted it but fitted the same regression as with 'never_treated'. Use "
                "CallawaySantAnna(control_group='not_yet_treated') or WooldridgeDiD() to compare "
                "with not-yet-treated units, control_group='last_cohort' to compare with the "
                "last-treated cohort, or leave control_group out to keep the same numbers."
            )
    raise ValueError(
        f"control_group must be 'never_treated' or 'last_cohort', got {control_group!r}"
    )


def _last_cohort_panel(
    data: pd.DataFrame,
    *,
    unit: str,
    time: str,
    first_treat: str,
    anticipation: int,
    weights: Optional[np.ndarray],
    survey_design: Optional["SurveyDesign"],
    row_psus: bool,
    cluster: Optional[str],
) -> Tuple[pd.DataFrame, str, Any]:
    """The panel on which the last-treated cohort is untreated (Sun & Abraham 2021, Eq. 27).

    Keeps the periods before ``g_max - anticipation``, with ``g_max`` the last treatment
    date of a row with positive weight. Returns the panel, the name of a new column in
    which that cohort is coded as never treated (0), and ``g_max``. ``first_treat`` itself
    stays as it is, since it can also name the clusters or the strata.

    ``row_psus`` says that the survey design takes every row as a sampling unit, and
    ``cluster`` names the clusters that serve as its sampling units.
    """
    setting = "SunAbraham(control_group='last_cohort')"
    cohort = data[first_treat].to_numpy(dtype=float)
    used = np.ones(len(data), dtype=bool) if weights is None else np.asarray(weights) > 0
    treated = used & (cohort > 0) & np.isfinite(cohort)
    n_cohorts = len(np.unique(cohort[treated]))
    if n_cohorts < 2:
        raise ValueError(
            f"{setting} needs at least two treated cohorts, one of them as the control group; "
            f"the data have {n_cohorts}. With never-treated units, leave control_group out."
        )
    last = np.flatnonzero(treated)[np.argmax(cohort[treated])]
    g_max = data[first_treat].iloc[last]
    g_max = g_max.item() if hasattr(g_max, "item") else g_max
    cutoff = g_max - anticipation
    keep = (data[time] < cutoff).to_numpy(dtype=bool)
    before = f"before period {cutoff}" + (
        f" (the treatment date {g_max} less {anticipation} anticipation period(s))"
        if anticipation
        else ""
    )
    if data.loc[keep & used, time].nunique() < 2:
        raise ValueError(
            f"{setting} uses only the periods {before}, when the last-treated cohort is still "
            "untreated. Fewer than two periods are left."
        )
    if not (keep & used & (cohort == g_max)).any():
        raise ValueError(
            f"{setting}: the last-treated cohort ({g_max}) is not observed {before}, so it "
            "cannot serve as the control group."
        )

    lost_units = data[unit].nunique() - data.loc[keep, unit].nunique()
    if survey_design is not None:
        sampling = [c for c in (survey_design.strata, cluster) if c is not None]
        lost_psus = row_psus and not keep.all()
        if cluster is not None and not lost_psus:
            all_psus, kept_psus = (
                frame.groupby(sampling, observed=True).ngroups for frame in (data, data[keep])
            )
            lost_psus = all_psus != kept_psus
        if lost_units or lost_psus:
            what = f"{lost_units} unit(s)" if lost_units else "some sampling units (PSUs)"
            raise NotImplementedError(
                f"{setting} uses only the periods {before}, and {what} have no row there. "
                "Under survey_design= leaving them out would be naive subsetting rather than "
                "domain estimation (the design's PSU counts and degrees of freedom would "
                "change), which is not implemented."
                + (
                    ""
                    if lost_units
                    else " Use sampling units that hold whole units, for example the default "
                    "(cluster=None without a PSU)."
                )
            )
    elif lost_units:
        warnings.warn(
            f"{setting} uses only the periods {before}. {lost_units} unit(s) have no row "
            "there and are left out.",
            UserWarning,
            stacklevel=3,
        )

    panel = _input_boundary.take_rows(data, keep, unit).copy()
    name = _unused_name("_cohort", panel)
    # A later cohort holds rows with zero weight only
    panel[name] = panel[first_treat].mask(panel[first_treat] >= g_max, 0)
    return panel, name, g_max


class _Draw(NamedTuple):
    """The estimates of one refit: a bootstrap draw, or the sample without one cluster."""

    event_study: Dict[int, float] = {}
    overall_att: float = np.nan
    cells: Dict[Tuple[Any, int], float] = {}

    def value(self, e: Optional[int]) -> float:
        """The effect at event time ``e``, or the overall ATT for ``None``."""
        return self.overall_att if e is None else self.event_study.get(e, np.nan)


def _unit_level_design(
    units: pd.Series, resolved_survey: "ResolvedSurveyDesign"
) -> Tuple["ResolvedSurveyDesign", np.ndarray, np.ndarray]:
    """The design of the Rao-Wu draws by unit, which units are in it, and ``fixed``.

    Units are in order of first appearance. A unit gets one weight for all its periods:
    without a PSU each row would be drawn on its own, and the periods of a unit would get
    different weights.

    With ``cluster=False`` the rows are the PSUs, so the FPC counts rows. The units drawn
    here take the sampling fraction of their stratum's rows. Where all rows are sampled,
    or none counts, the units are left out of the draws and keep their weights.

    ``fixed`` is the part of each drawn unit's weight that the draws leave alone. The
    generator pools units that are alone in their stratum (``lonely_psu="adjust"``) without
    an FPC. Where such a unit stands for several sampled rows, ``fixed`` applies theirs.
    """
    first_row = np.flatnonzero(~units.duplicated().to_numpy())
    drawn = np.ones(len(first_row), dtype=bool)
    fixed = np.zeros(len(first_row))
    fpc = resolved_survey.fpc
    if fpc is not None and resolved_survey.psu is None:
        stratum = np.zeros(len(units), dtype=int)
        if resolved_survey.strata is not None:
            stratum = np.unique(resolved_survey.strata, return_inverse=True)[1]
        copies = resolved_survey.psu_copies
        copies = np.ones(len(units)) if copies is None else copies
        n_rows = np.bincount(stratum, weights=copies)[stratum]
        n_units = np.bincount(stratum[first_row], weights=copies[first_row])[stratum]
        census = (n_rows >= 2) & (fpc <= n_rows)
        drawn = ~(census | (n_rows == 0))[first_row]
        alone = (n_units == 1) & (n_rows >= 2) & ~census
        if resolved_survey.strata is not None and resolved_survey.lonely_psu == "adjust":
            fraction = np.where(alone, n_rows / np.where(alone, fpc, 1.0), 0.0)[first_row]
            fixed = fraction / (1.0 + np.sqrt(1.0 - fraction))
        fpc = fpc * n_units / np.maximum(n_rows, 1.0)
    rows = first_row[drawn]

    def by_unit(values: Optional[np.ndarray]) -> Optional[np.ndarray]:
        return None if values is None else np.asarray(values)[rows]

    design = replace(
        resolved_survey,
        weights=resolved_survey.weights[rows].astype(np.float64),
        strata=by_unit(resolved_survey.strata),
        psu=by_unit(resolved_survey.psu),
        fpc=by_unit(fpc),
        psu_copies=by_unit(resolved_survey.psu_copies),
    )
    return design, drawn, fixed[drawn]


def _status_in_unit_draws(units: pd.Series, resolved_survey: "ResolvedSurveyDesign") -> np.ndarray:
    """``survey.variance_status`` by row, for the draws of :func:`_unit_level_design`."""
    from diff_diff.survey import FIXED, rao_wu_design, variance_status

    design, drawn, _ = _unit_level_design(units, resolved_survey)
    by_unit = np.full(len(drawn), FIXED, dtype=np.int8)
    if drawn.any():
        by_unit[drawn] = variance_status(rao_wu_design(design))
    return by_unit[pd.factorize(units)[0]]


class SunAbraham(BaseEstimator):
    """
    Sun-Abraham (2021) interaction-weighted estimator for staggered DiD.

    This estimator provides event-study coefficients using a saturated
    TWFE regression with cohort × relative-time interactions, following
    the methodology in Sun & Abraham (2021).

    The estimation procedure follows three steps:
    1. Run a saturated TWFE regression with cohort × relative-time dummies
    2. Compute cohort shares (weights) at each relative time
    3. Aggregate cohort-specific effects using interaction weights

    This avoids the negative weighting problem of standard TWFE and provides
    consistent event-study estimates under treatment effect heterogeneity.

    Parameters
    ----------
    control_group : str, default="never_treated"
        Which units to use as controls:

        - "never_treated": the never-treated units
        - "last_cohort": the last-treated cohort, for panels in which every unit
          is eventually treated (Sun & Abraham 2021, Equation 27). Only periods
          before that cohort's treatment date, less ``anticipation``, are used, so
          there are no effects from then on. Never-treated units, if any, are
          controls as well.

        "not_yet_treated" raises ``ValueError``.
        ``CallawaySantAnna(control_group="not_yet_treated")`` and
        ``WooldridgeDiD`` use not-yet-treated units as controls.
    anticipation : int, default=0
        Number of periods before treatment where effects may occur.
        Must be a non-negative integer; ``bool`` is rejected.
    alpha : float, default=0.05
        Significance level for confidence intervals.
    cluster : str, None or False, optional
        Column name for cluster-robust standard errors. ``False``
        switches clustering off explicitly: the plain
        heteroskedasticity-robust sandwich on the saturated regression
        (residual-df t inference; rejected with ``vcov_type="hc2_bm"``,
        whose Bell-McCaffrey DOF lane is cluster-only; an accepted no-op
        for the pairs bootstrap, which then resamples units; under a
        survey design it means no unit PSU is injected). Column labels must
        be ``str``. With ``n_bootstrap > 0`` whole clusters of a named
        column are resampled, unless ``survey_design`` has its own ``psu``.
        Every unit must then stay in one cluster (``ValueError`` otherwise).
        Naming the unit column is the same as the default, except under
        frequency weights (``weight_type="fweight"``): by default each copy
        of a unit is a cluster, while a named column holds all copies of
        its units. Whatever the
        setting, an event time or overall ATT that cannot be computed without
        one cluster or unit keeps its estimate and has NaN inference, with a
        warning (for example when all treated observations, or all that reach
        an event time, are in one cluster). Fits with replicate weights are not
        checked for that.
        If None, clusters at the unit level by default — UNLESS
        ``vcov_type`` is explicitly set to ``"hc2"`` or ``"classical"``,
        in which case the unit auto-cluster is dropped (both are
        one-way families and the linalg validator rejects them with
        ``cluster_ids``). Use ``vcov_type="hc1"`` (default) or
        ``vcov_type="hc2_bm"`` for cluster-robust inference; the latter
        routes to CR2 Bell-McCaffrey at the cluster level.
    n_bootstrap : int, default=0
        Number of bootstrap iterations for inference.
        If 0, uses analytical cluster-robust standard errors. The bootstrap
        resamples units, or the clusters that ``cluster`` names. With few
        clusters it finds effects that are not there more often than the
        analytical fit does (REGISTRY.md, SunAbraham).
    seed : int, optional
        Random seed for reproducibility.
    rank_deficient_action : str, default="warn"
        Action when design matrix is rank-deficient (linearly dependent columns):
        - "warn": Issue warning and drop linearly dependent columns (default)
        - "error": Raise ValueError
        - "silent": Drop columns silently without warning

        The same setting governs cohort-by-period coefficients that the
        observed rows do not identify (see Notes): they are reported as NaN
        with one warning naming them ("warn"), silently ("silent"), or
        ``fit`` raises ("error").
    vcov_type : {"classical", "hc1", "hc2", "hc2_bm", "conley"}, default "hc1"
        Variance-covariance family for analytical inference. Defaults to
        ``"hc1"`` (preserves prior behavior bit-equally; SA historically
        hard-coded HC1). ``"conley"`` (Conley 1999 spatial-HAC) threads the
        ``conley_*`` params through the within-transform saturated regression
        (``conley_lag_cutoff=0`` = within-period spatial only; ``conley_lag_cutoff>0``
        adds the within-unit Bartlett serial term — note ``conley_time`` / ``conley_unit``
        are always supplied, so this is the panel-aware path, not pooled cross-sectional);
        the unit auto-cluster is dropped (an explicit
        ``cluster=`` enables the spatial+cluster product kernel) and
        ``survey_design=`` / ``weights`` / ``n_bootstrap>0`` are rejected.

        - ``"classical"``: homoskedastic OLS standard errors. One-way
          only (linalg validator rejects ``classical + cluster_ids``);
          the unit auto-cluster is dropped when ``classical`` is
          explicitly opted into.
        - ``"hc1"``: Eicker-Huber-White HC1 finite-sample correction
          (default; cluster-robust when ``cluster=`` is set or the unit
          auto-cluster fires).
        - ``"hc2"``: Eicker-Huber-White HC2 leverage correction. One-way
          only; the linalg validator rejects combining ``hc2`` with
          clusters. The unit auto-cluster is dropped when ``hc2`` is
          explicitly opted into.
        - ``"hc2_bm"``: HC2 + Bell-McCaffrey CR2 Satterthwaite DOF for
          cluster-robust inference. Routes to CR2-BM at the cluster
          level; preserves the auto-cluster default.

        When ``vcov_type ∈ {"classical","hc2","hc2_bm"}``, the
        saturated regression switches from the within-transform path
        to a full-dummy ``[intercept + interactions + covariates +
        unit_dummies + time_dummies]`` build. For ``hc2`` and
        ``hc2_bm``, the Frisch-Waugh-Lovell theorem preserves
        coefficients but NOT the hat matrix, so HC2 leverage and BM
        Satterthwaite DOF must be computed on the full FE projection.
        ``classical`` also routes through full-dummy so the ``(n-k)``
        finite-sample correction in ``s² × (X'X)^{-1}`` matches R's
        ``lm()`` interpretation. Empirically matches
        ``lm(...) + sandwich::vcovHC(type="HC2")`` and
        ``clubSandwich::vcovCR(..., type="CR2")`` at atol=1e-10.

        ``"hc1"`` keeps the within-transform path (cluster-robust HC1
        does not depend on the hat matrix); empirically close to
        ``fixest::sunab(cluster=~unit)``. See REGISTRY.md for the
        documented HC1 finite-sample-correction deviation.

        Survey designs (``survey_design=``) are rejected for
        ``vcov_type ∈ {"classical","hc2","hc2_bm"}`` because the
        survey-design Taylor Series Linearization (or replicate-weight
        refit) variance overrides the analytical sandwich family, and
        the auto-cluster guard for one-way families would silently
        downgrade unit-level PSUs to per-observation PSUs. Use
        ``vcov_type="hc1"`` (default) for survey designs.

        ``conley`` (Conley-1999 spatial-HAC) is threaded through the
        within-transform saturated regression (pass ``conley_coords`` /
        ``conley_cutoff_km`` / ``conley_lag_cutoff``); ``survey_design=`` /
        ``weights`` / ``n_bootstrap>0`` are rejected. See the ``vcov_type``
        parameter docs above.
    df_convention : {"residual", "cluster", "normal"}, default "cluster"
        Degrees-of-freedom convention for analytical t/p/CI, applied to BOTH
        the per-cohort-cell inference and the aggregated event-study /
        overall-ATT inference (one df source per fit). ``"cluster"``
        (default) uses the Stata/fixest cluster df ``G − 1``
        (inert under ``vcov_type="conley"``); ``"residual"`` uses the
        saturated regression's residual df; ``"normal"`` deliberately uses
        normal-theory z at the fallback level everywhere (cells included).
        Survey/replicate df and hc2_bm Bell-McCaffrey contrast DOF always
        take precedence; bootstrap p/CI (``n_bootstrap>0``) are percentile-
        based and unaffected.

        .. versionchanged:: 4.0
           The default is ``"cluster"`` (was ``"residual"``); pass
           ``df_convention="residual"`` to reproduce 3.x inference.
    cohort_shares : {"estimated", "fixed"}, default "estimated"
        Whether the standard errors of the event-study rows and the overall
        ATT include the sampling variance of the cohort shares, the weights
        of these averages. ``"estimated"`` includes it (Sun & Abraham 2021,
        Proposition 6). ``"fixed"`` treats the shares as known, as
        ``fixest::sunab`` does. When effects differ between cohorts, the two
        give different standard errors, and those with ``"fixed"`` do not
        describe the uncertainty about the population effect. Bootstrap and
        replicate-weight fits always estimate the shares again and refuse
        ``"fixed"``. The estimates, and the standard errors of the cohort
        effects, do not depend on it.

    Attributes
    ----------
    results_ : SunAbrahamResults
        Estimation results after calling fit().
    is_fitted_ : bool
        Whether the model has been fitted.

    Examples
    --------
    Basic usage:

    >>> import pandas as pd
    >>> from diff_diff import SunAbraham
    >>>
    >>> # Panel data with staggered treatment
    >>> data = pd.DataFrame({
    ...     'unit': [...],
    ...     'time': [...],
    ...     'outcome': [...],
    ...     'first_treat': [...]  # 0 for never-treated
    ... })
    >>>
    >>> sa = SunAbraham()
    >>> results = sa.fit(data, outcome='outcome', unit='unit',
    ...                  time='time', first_treat='first_treat')
    >>> results.print_summary()

    With covariates:

    >>> sa = SunAbraham()
    >>> results = sa.fit(data, outcome='outcome', unit='unit',
    ...                  time='time', first_treat='first_treat',
    ...                  covariates=['age', 'income'])

    Notes
    -----
    The Sun-Abraham estimator uses a saturated regression approach:

    Y_it = α_i + λ_t + Σ_g Σ_e [δ_{g,e} × 1(G_i=g) × D_{it}^e] + X'γ + ε_it

    where:
    - α_i = unit fixed effects
    - λ_t = time fixed effects
    - G_i = unit i's treatment cohort (first treatment period)
    - D_{it}^e = indicator for being e periods from treatment
    - δ_{g,e} = cohort-specific effect (CATT) at relative time e

    The event-study coefficients are then computed as:

    β_e = Σ_g w_{g,e} × δ_{g,e}

    where w_{g,e} is the share of cohort g in the treated population at
    relative time e (interaction weights).

    Reference period and unbalanced panels. The omitted category is
    ``e = -1 - anticipation`` for every cohort that is observed there with a
    never-treated unit observed at that calendar period. A cohort for which
    that fails (a gap, a grid on which that period does not occur, or no
    comparison observation at that period) is normalized at its latest usable
    pre-treatment period instead; ``fit`` warns and
    ``results.reference_event_times`` lists the distinct bases. A cohort with no pre-treatment observation has no identified
    effect: its observations are excluded with a warning
    (``NotImplementedError`` under ``survey_design=``, where dropping rows
    would not be domain estimation). Beyond that, a coefficient
    ``δ_{g,e}`` is reported only if the observed rows identify it; one that
    they do not (no control observation at that calendar period, or a
    cohort whose units are observed at disjoint sets of periods) is NaN, as
    is every pooled row that contains it.

    Compared to Callaway-Sant'Anna:
    - SA uses saturated regression; CS uses 2x2 DiD comparisons
    - SA can be more efficient when model is correctly specified
    - Both are consistent under heterogeneous treatment effects
    - Running both provides a useful robustness check

    References
    ----------
    Sun, L., & Abraham, S. (2021). Estimating dynamic treatment effects in
    event studies with heterogeneous treatment effects. Journal of
    Econometrics, 225(2), 175-199.
    """

    def __init__(
        self,
        control_group: str = "never_treated",
        anticipation: int = 0,
        alpha: float = 0.05,
        cluster: ClusterArg = None,
        n_bootstrap: int = 0,
        seed: Optional[int] = None,
        rank_deficient_action: str = "warn",
        vcov_type: str = "hc1",
        conley_coords: Optional[Tuple[str, str]] = None,
        conley_cutoff_km: Optional[float] = None,
        conley_metric: str = "haversine",
        conley_kernel: str = "bartlett",
        conley_lag_cutoff: Optional[int] = None,
        df_convention: str = "cluster",
        cohort_shares: str = "estimated",
    ):
        _validate_control_group(control_group)

        validate_df_convention(df_convention)

        if cohort_shares not in ("estimated", "fixed"):
            raise ValueError(f"cohort_shares must be 'estimated' or 'fixed', got {cohort_shares!r}")

        if rank_deficient_action not in ["warn", "error", "silent"]:
            raise ValueError(
                f"rank_deficient_action must be 'warn', 'error', or 'silent', "
                f"got '{rank_deficient_action}'"
            )

        if vcov_type not in ("classical", "hc1", "hc2", "hc2_bm", "conley"):
            raise ValueError(
                f"vcov_type must be one of "
                f"{{'classical','hc1','hc2','hc2_bm','conley'}}; got '{vcov_type}'"
            )

        self.control_group = control_group
        self.anticipation = validate_anticipation(anticipation)
        self.alpha = alpha
        self.cluster = validate_cluster(cluster)
        validate_n_bootstrap(n_bootstrap)
        if cohort_shares == "fixed" and n_bootstrap > 0:
            raise ValueError(
                "cohort_shares='fixed' cannot be combined with n_bootstrap > 0: every bootstrap "
                "draw estimates the cohort shares again. Use n_bootstrap=0, or "
                "cohort_shares='estimated'."
            )
        self.n_bootstrap = n_bootstrap
        self.seed = seed
        self.rank_deficient_action = rank_deficient_action
        self.vcov_type = vcov_type
        self.conley_coords = conley_coords
        self.conley_cutoff_km = conley_cutoff_km
        self.conley_metric = conley_metric
        self.conley_kernel = conley_kernel
        self.conley_lag_cutoff = conley_lag_cutoff
        self.df_convention = df_convention
        self.cohort_shares = cohort_shares
        # Track whether the user explicitly opted out of the "hc1" default.
        # The auto-cluster-at-unit default in `fit` is suppressed only when
        # the user explicitly opts into a one-way family — currently
        # ``vcov_type in {"hc2","classical"}``. Both are rejected by the
        # linalg validator when combined with ``cluster_ids``. Leaving the
        # auto-cluster on the default "hc1" path preserves backward compat;
        # ``hc2_bm`` also keeps the auto-cluster (routes to CR2-BM at unit).
        self._vcov_type_explicit = vcov_type != "hc1"

        self.is_fitted_ = False
        self.results_: Optional[SunAbrahamResults] = None
        self._reference_period = -1  # Will be set during fit
        # Per-cohort omitted relative period (set during fit); a cohort absent
        # from the mapping uses `_reference_period`.
        self._cohort_references: Dict[Any, Any] = {}

    def fit(
        self,
        data: pd.DataFrame,
        outcome: str,
        unit: str,
        time: str,
        first_treat: str,
        covariates: Optional[List[str]] = None,
        survey_design: Optional["SurveyDesign"] = None,
    ) -> SunAbrahamResults:
        """
        Fit the Sun-Abraham estimator using saturated regression.

        Parameters
        ----------
        data : pd.DataFrame
            Panel data with unit and time identifiers.
        outcome : str
            Name of outcome variable column.
        unit : str
            Name of unit identifier column.
        time : str
            Name of time period column.
        first_treat : str
            Name of column indicating when unit was first treated.
            Use 0 (or np.inf) for never-treated units.
        covariates : list, optional
            List of covariate column names to include in regression. When the rows used cannot
            separate a covariate from the treatment of a cohort, a warning names both: those
            effects can then include the effect of the covariate.
        survey_design : SurveyDesign, optional
            Survey design specification for design-based inference.
            Supports weighted estimation and Taylor series linearization
            variance with strata, PSU, and FPC.

        Returns
        -------
        SunAbrahamResults
            Object containing all estimation results.

        Raises
        ------
        ValueError
            If required columns are missing or data validation fails.
        """
        # Fit-time re-check: __init__ and set_params validate eagerly, so
        # this only catches DIRECT attribute mutation (est.anticipation = ...)
        # — an out-of-domain value silently changes the ESTIMAND. The
        # assignment also re-normalizes a mutated numpy scalar to int.
        self.anticipation = validate_anticipation(self.anticipation)
        _validate_control_group(self.control_group)
        # Fit-time re-check of the shared cluster contract (str | None | False,
        # [M-155]): __init__ and set_params validate eagerly, so this only
        # catches DIRECT attribute mutation. `False` is normalized to None
        # locally so it never reaches a column lookup ([M-080]).
        validate_cluster(self.cluster)
        user_cluster = None if self.cluster is False else self.cluster

        # Validate inputs
        # Input contract (docs/input-contract.md): one shared entry check.
        data = _input_boundary.check_inputs(
            data,
            owner=type(self).__name__,
            outcome=outcome,
            labels=(time, first_treat),
            key_columns=(unit, time),
            unit=unit,
            covariates=covariates,
            survey_design=survey_design,
        )

        required_cols = [outcome, unit, time, first_treat]
        if covariates:
            required_cols.extend(covariates)

        missing = [c for c in required_cols if c not in data.columns]
        if missing:
            raise ValueError(f"Missing columns: {missing}")

        # Validate explicit cluster column upfront. Without this guard, a
        # missing `cluster=` column would cascade through cluster_var=None
        # and silently downgrade clustered inference to one-way (HC1 →
        # heteroskedasticity-only; HC2-BM → singleton CR2-BM). Explicit
        # user input must error, not silently weaken the SE convention.
        if user_cluster is not None:
            if user_cluster not in data.columns:
                raise ValueError(
                    f"cluster column {user_cluster!r} not found in data; "
                    f"available columns: {list(data.columns)}"
                )
            # NA cluster labels are silently dropped by the meat-side
            # `groupby(cluster_ids)` but counted by `np.unique(cluster_ids)`
            # in `n_clusters`, producing malformed cluster-robust SEs. Reject
            # explicitly so the user fixes the cluster column rather than
            # consuming silently-wrong inference.
            if data[user_cluster].isna().any():
                n_na = int(data[user_cluster].isna().sum())
                raise ValueError(
                    f"cluster column {user_cluster!r} contains {n_na} "
                    "NA/NaN values. Cluster labels must be non-missing for "
                    "all observations to produce well-formed cluster-robust "
                    "standard errors. Drop or impute the NA rows before fit."
                )

        # Conley spatial-HAC front-door validation + bootstrap incompatibility.
        # The shared validator gates coords/cutoff/unit/lag/cluster columns and
        # rejects conley + survey_design (deferred). SA has no `inference=` param,
        # so pass the literal "analytical"; the n_bootstrap override is gated
        # separately below (the validator only knows about wild_bootstrap).
        if self.vcov_type == "conley":
            from diff_diff.conley import _validate_conley_estimator_inputs

            _validate_conley_estimator_inputs(
                estimator_name="SunAbraham",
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
                    "SunAbraham(vcov_type='conley') is incompatible with "
                    "n_bootstrap > 0: the pairs bootstrap overrides the "
                    "analytical Conley sandwich. Use n_bootstrap=0 for the "
                    "analytical Conley SE, or vcov_type='hc1' with the bootstrap."
                )

        # 4.0 (M-080): the Bell-McCaffrey DOF lane is cluster-only (its contrast
        # helper takes a cluster array), so the unclustered off-switch cannot pair
        # with hc2_bm here; TODO.md tracks the one-way BM DOF port. The pairs
        # bootstrap accepts False as a no-op: without a named cluster it
        # resamples units (the explicit-hc2 precedent).
        if self.cluster is False and self.vcov_type == "hc2_bm":
            raise ValueError(
                "SunAbraham(cluster=False, vcov_type='hc2_bm') is not supported: the "
                "Bell-McCaffrey DOF lane is cluster-only. Use vcov_type='hc2' or 'hc1' "
                "with cluster=False, or keep clustering (cluster=None auto-clusters at unit)."
            )

        # Resolve survey design if provided
        from diff_diff.survey import (
            _resolve_effective_cluster,
            _resolve_survey_for_fit,
            _validate_unit_constant_survey,
            _warn_lonely_implicit_psu,
            _warn_zero_survey_df,
            rao_wu_design,
            variance_status,
        )

        resolved_survey, survey_weights, survey_weight_type, survey_metadata = (
            _resolve_survey_for_fit(survey_design, data, "analytical")
        )

        # Validate survey columns are constant within units (required for
        # unit-level collapse in Rao-Wu bootstrap)
        if resolved_survey is not None:
            _validate_unit_constant_survey(data, unit, survey_design)

        control_cohort: Any = None
        treatment_dates = first_treat  # the user's column, also when the next block recodes it
        if self.control_group == "last_cohort":
            # Everything below is the fit on the panel that this returns. The checks
            # above saw all rows; those below see the rows that are used.
            _own_psus = resolved_survey is not None and (
                resolved_survey.psu is not None or resolved_survey.uses_replicate_variance
            )
            data, first_treat, control_cohort = _last_cohort_panel(
                data,
                unit=unit,
                time=time,
                first_treat=first_treat,
                anticipation=self.anticipation,
                weights=survey_weights,
                survey_design=survey_design,
                row_psus=self.cluster is False and not _own_psus,
                cluster=None if _own_psus else user_cluster,
            )
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")  # the first resolution gave its warnings
                resolved_survey, survey_weights, survey_weight_type, survey_metadata = (
                    _resolve_survey_for_fit(survey_design, data, "analytical")
                )
        _control_kind = "control" if self.control_group == "last_cohort" else "never-treated"

        _uses_replicate_sa = resolved_survey is not None and resolved_survey.uses_replicate_variance
        if _uses_replicate_sa and self.n_bootstrap > 0:
            raise ValueError(
                "Cannot use n_bootstrap > 0 with replicate-weight survey designs. "
                "Replicate weights provide their own variance estimation."
            )
        if _uses_replicate_sa and self.cohort_shares == "fixed":
            raise ValueError(
                "cohort_shares='fixed' cannot be combined with replicate weights: every "
                "replicate estimates the cohort shares again. Use cohort_shares='estimated'."
            )

        # Survey-design + non-HC1 analytical family reject: survey-design
        # Taylor Series Linearization (or replicate-weight refit) variance
        # overrides the analytical sandwich family, so the requested
        # vcov_type ∈ {classical, hc2, hc2_bm} would either silently downgrade
        # unit-as-PSU injection to per-observation PSUs (auto-cluster guard
        # drops cluster_var=None before the survey path injects unit as PSU)
        # or hit the linalg validator's hc2/classical + cluster_ids reject.
        # Explicit reject preserves the "survey TSL overrides analytical"
        # contract documented in REGISTRY. Use vcov_type='hc1' (default) for
        # survey designs.
        if resolved_survey is not None and self.vcov_type in ("classical", "hc2", "hc2_bm"):
            raise NotImplementedError(
                f"SunAbraham(vcov_type={self.vcov_type!r}) with survey_design "
                "is not yet supported: the survey-design TSL (or replicate-"
                "weight refit) variance overrides the analytical sandwich, "
                "so the requested HC2/HC2-BM/classical family would be "
                "silently discarded. Additionally, the auto-cluster guard "
                "for explicit one-way families (classical/hc2) would drop "
                "the unit auto-cluster before survey-PSU injection, "
                "downgrading the panel structure from unit-level to "
                "per-observation PSUs. Use vcov_type='hc1' (default) for "
                "survey designs; the survey TSL machinery computes the "
                "design-aware SE on the within-transform path."
            )

        # Note: the broader survey reject above (line ~625) already covers
        # the replicate-weight + hc2/hc2_bm combo (replicate is a subset of
        # survey). The replicate-only reject that previously lived here is
        # redundant and was removed; see commit history for the rationale.

        # Bootstrap + survey supported via Rao-Wu rescaled bootstrap.
        # Determine Rao-Wu eligibility from the *original* survey_design
        # (before cluster-as-PSU injection which adds PSU to weights-only designs).
        _use_rao_wu = False
        if survey_design is not None and resolved_survey is not None:
            _has_explicit_strata = getattr(survey_design, "strata", None) is not None
            _has_explicit_psu = getattr(survey_design, "psu", None) is not None
            _has_explicit_fpc = getattr(survey_design, "fpc", None) is not None
            if _has_explicit_strata or _has_explicit_psu or _has_explicit_fpc:
                _use_rao_wu = True

        # Create working copy
        df = data.copy()
        # Names of the fit's own columns, changed if the data uses them
        nt_col = _unused_name("_never_treated", df)
        rel_col = _unused_name("_rel_time", df)

        # Ensure numeric types
        df[time] = pd.to_numeric(df[time])
        df[first_treat] = pd.to_numeric(df[first_treat])

        # Never-treated indicator (must precede treatment_groups to exclude np.inf)
        df[nt_col] = (df[first_treat] == 0) | (df[first_treat] == np.inf)
        # Normalize np.inf → 0 so all downstream `> 0` checks exclude never-treated
        df.loc[df[first_treat] == np.inf, first_treat] = 0

        # Checked here, ahead of the reference selection below, so that a panel
        # with no comparison group reports THAT rather than a cohort diagnosis.
        if not bool(df[nt_col].any()):
            raise ValueError(
                "No never-treated units found. Check 'first_treat' column. If every unit is "
                "eventually treated, use control_group='last_cohort' to compare with the "
                "last-treated cohort before its treatment."
            )

        # Per-cohort reference period. A cohort that can be normalized at
        # e = -1 - anticipation (observed there, with a never-treated unit
        # observed at that calendar period) keeps it; one that cannot falls
        # back to its latest usable pre-treatment period; one with no
        # pre-treatment observation has no identified effect and is excluded
        # (REGISTRY SunAbraham, per-cohort reference / unidentified cohorts
        # Notes). "Observed" means a row with positive weight.
        _e_ref = -1 - self.anticipation
        rel_times_by_cohort = _observed_relative_times(df, first_treat, time, survey_weights)
        # Calendar periods with a never-treated observation: a cohort's
        # reference is preferred at a period that has one.
        _nt_rows = df[nt_col].values.astype(bool)
        if survey_weights is not None:
            _nt_rows = _nt_rows & (np.asarray(survey_weights) > 0)
        _comparison_periods = set(df.loc[_nt_rows, time].unique())
        cohort_references = _cohort_reference_periods(
            rel_times_by_cohort, self.anticipation, _comparison_periods
        )
        _no_pre = sorted(g for g, ref in cohort_references.items() if ref is None)
        if _no_pre:
            _labels = ", ".join(str(g) for g in _no_pre)
            if survey_design is not None:
                raise NotImplementedError(
                    f"Cohort(s) {_labels} have no observation (with positive "
                    "weight) before treatment begins, accounting for "
                    "anticipation, so none of their effects are identified. "
                    "Without a survey design SunAbraham excludes such cohorts; "
                    "under survey_design= that would be naive subsetting rather "
                    "than domain estimation (the design's strata, PSU counts and "
                    "degrees of freedom would change), which is not implemented. "
                    "Remove the cohort(s) in a way that is valid for your "
                    "design, or fit without survey_design=."
                )
            df = df[~df[first_treat].isin(_no_pre)].copy()
            for g in _no_pre:
                del cohort_references[g]
                del rel_times_by_cohort[g]
            if not cohort_references:
                raise ValueError(
                    f"Cohort(s) {_labels} have no observation before treatment "
                    "begins (accounting for anticipation), and they are the only "
                    "treated cohorts, so no effect is identified. Provide a panel "
                    "with pre-treatment observations, or reduce `anticipation`."
                )
            warnings.warn(
                f"Cohort(s) {_labels} have no observation before treatment begins "
                "(accounting for anticipation), so none of their effects are "
                "identified: there is no untreated period to measure them "
                "against. Their observations are EXCLUDED from the estimation "
                "sample, and every reported quantity is that of a fit on the "
                "data without them.",
                UserWarning,
                stacklevel=2,
            )
        if control_cohort is not None and not any(
            e >= 0 for g in cohort_references for e in rel_times_by_cohort[g]
        ):
            raise ValueError(
                "SunAbraham(control_group='last_cohort') uses only the periods before "
                f"{control_cohort - self.anticipation}, and no other cohort with a "
                "pre-treatment period is observed there at or after its treatment, so no "
                "effect can be estimated."
            )
        _fallback = {g: ref for g, ref in cohort_references.items() if ref != _e_ref}
        if _fallback:
            _desc = "; ".join(f"cohort {g}: {ref}" for g, ref in sorted(_fallback.items()))
            warnings.warn(
                f"Not every cohort can be normalized at the reference relative "
                f"period {_e_ref}: the cohort is not observed there, or no "
                f"{_control_kind} unit is observed at that calendar period. The "
                "cohorts below are normalized at their latest usable "
                f"pre-treatment period instead ({_desc}), so their effects are "
                "measured relative to that period"
                + (
                    ", and the pooled event-study rows mix normalization bases."
                    if len(set(cohort_references.values())) > 1
                    else "."
                ),
                UserWarning,
                stacklevel=2,
            )
        self._cohort_references = cohort_references

        # Identify groups and time periods
        time_periods = sorted(df[time].unique())
        treatment_groups = sorted([g for g in df[first_treat].unique() if g > 0])

        # Get unique units
        unit_info = df.groupby(unit).agg({first_treat: "first", nt_col: "first"}).reset_index()

        n_treated_units = int((unit_info[first_treat] > 0).sum())
        n_control_units = int((unit_info[nt_col]).sum())
        if control_cohort is not None:
            # Cohorts after it have zero weight; they are coded as controls but are none
            dates = df.groupby(unit)[treatment_dates].first()
            n_control_units -= int(((dates > control_cohort) & (dates < np.inf)).sum())

        if n_control_units == 0:
            raise ValueError("No never-treated units found. Check 'first_treat' column.")

        if len(treatment_groups) == 0:
            raise ValueError("No treated units found. Check 'first_treat' column.")

        # Compute relative time for each observation (vectorized)
        df[rel_col] = np.where(df[first_treat] > 0, df[time] - df[first_treat], np.nan)

        # Reference period: last pre-treatment period (typically -1). This is
        # the builder's default and is never an estimated relative period (a
        # cohort observed there has it as its own reference).
        self._reference_period = _e_ref

        # Relative periods to estimate: every period at which some cohort is
        # observed other than at its own reference. Full range, no artificial
        # truncation (matches R's fixest::sunab()). A period that holds only
        # reference cells is not in the list.
        rel_periods_to_estimate = sorted(
            {
                e
                for g, rel_times in rel_times_by_cohort.items()
                for e in rel_times
                if e != _e_ref and e != cohort_references[g]
            }
        )

        # What the results report as THE reference. With one normalization
        # base it is that base (e_ref, or the shared fallback, so the
        # event-study surface anchors at the true base); with several it stays
        # e_ref. `reference_observed` says whether some cohort is actually
        # normalized there - the surface synthesizes the anchor row only then.
        _distinct_refs = sorted(set(cohort_references.values()))
        _results_reference: Any = _e_ref
        if len(_distinct_refs) == 1:
            _results_reference = _distinct_refs[0]
        if hasattr(_results_reference, "item"):
            _results_reference = _results_reference.item()
        _reference_event_times = tuple(
            r.item() if hasattr(r, "item") else r for r in _distinct_refs
        )
        self._reference_observed = _results_reference in _reference_event_times

        # Determine cluster variable
        # One-way HC2 and classical are single-way only — the linalg
        # validator rejects `vcov_type ∈ {"hc2","classical"} + cluster_ids`.
        # Drop the unit auto-cluster when the user opts into either
        # explicitly. `hc1` and `hc2_bm` preserve the auto-cluster
        # (route to CR1 / CR2-Bell-McCaffrey at unit respectively).
        # SA has no `inference=` parameter — its bootstrap path uses the
        # pairs bootstrap (or Rao-Wu rescaled bootstrap on stratified /
        # PSU survey designs) via `n_bootstrap > 0`, which overrides the
        # analytical SE downstream. So the SA guard simplifies to
        # "explicit-vcov-only", without TWFE's `inference == "analytical"`
        # subguard.
        if self.cluster is False:
            # 4.0 (M-080): the uniform explicit off-switch - the plain HC
            # sandwich (absorbed-FE full-K rescale inside LinearRegression),
            # no auto-cluster, no survey PSU injection.
            cluster_var: Optional[str] = None
        elif user_cluster is not None:
            cluster_var = user_cluster
        elif self.vcov_type == "conley":
            # Conley: never auto-cluster at unit. A unit-cluster product kernel
            # would zero every between-unit spatial pair, collapsing the spatial
            # pooling. Only an explicit cluster= enables the combined
            # spatial+cluster product kernel (handled by the branch above).
            cluster_var = None
        elif self.vcov_type in ("hc2", "classical") and self._vcov_type_explicit:
            cluster_var = None
        else:
            cluster_var = unit

        df_reg = df[df[nt_col] | (df[first_treat] > 0)].copy()

        # Resolve effective cluster and inject cluster-as-PSU.
        # When `cluster_var is None` (one-way HC2 explicit path), the survey
        # path skips PSU injection and the saturated regression receives
        # `cluster_ids=None` downstream.
        if cluster_var is not None and cluster_var in df_reg.columns:
            cluster_ids_raw = df_reg[cluster_var].values
        else:
            cluster_ids_raw = None
        # A bootstrap resamples the caller's clusters, unless the survey design
        # brings its own PSU.
        draws_named_clusters = (
            self.n_bootstrap > 0
            and user_cluster is not None
            and user_cluster != unit
            and getattr(survey_design, "psu", None) is None
        )
        if draws_named_clusters:
            assert user_cluster is not None
            _refuse_units_in_two_clusters(df_reg, user_cluster, unit)
        effective_cluster_ids = _resolve_effective_cluster(
            resolved_survey, cluster_ids_raw, cluster_var if user_cluster is not None else None
        )
        if resolved_survey is not None and effective_cluster_ids is not None:
            from diff_diff.survey import _inject_cluster_as_psu, compute_survey_metadata

            # Nobody named the units as clusters: each copy of a frequency-weighted
            # unit is then a cluster of its own, as in the data written out.
            resolved_survey = _inject_cluster_as_psu(
                resolved_survey, effective_cluster_ids, keep_copies=user_cluster is None
            )
            if resolved_survey.psu is not None and survey_metadata is not None:
                # resolved_survey non-None implies survey_design was passed.
                assert survey_design is not None
                raw_w = (
                    data[survey_design.weights].values.astype(np.float64)
                    if survey_design.weights is not None
                    else np.ones(len(data), dtype=np.float64)
                )
                survey_metadata = compute_survey_metadata(resolved_survey, raw_w)
        if resolved_survey is not None and resolved_survey.psu_copies is not None:
            # The pairs bootstrap would draw the stored units, not their copies.
            _use_rao_wu = True
        if self.n_bootstrap == 0:
            # cluster=False: the rows are the PSUs. The bootstrap draws units instead.
            _warn_lonely_implicit_psu(resolved_survey)

        # Fit saturated regression
        (
            cohort_effects,
            cohort_ses,
            vcov_cohort,
            coef_index_map,
            bm_artifacts,
            _sa_fit_stats,
            _unidentified_cells,
        ) = self._fit_saturated_regression(
            df_reg,
            outcome,
            unit,
            time,
            first_treat,
            treatment_groups,
            rel_periods_to_estimate,
            covariates,
            cluster_var,
            survey_weights=survey_weights,
            survey_weight_type=survey_weight_type,
            # For replicate designs: pass None to prevent LinearRegression from
            # computing bogus replicate vcov on already-demeaned data.  We
            # override vcov_cohort below with the correct estimator-level refit.
            resolved_survey=None if _uses_replicate_sa else resolved_survey,
            vcov_type=self.vcov_type,
            enforce_rank_action=True,
            rel_col=rel_col,
            keep_share_fit=(
                self.cohort_shares == "estimated"
                and self.n_bootstrap == 0
                and not _uses_replicate_sa
            ),
        )

        if _unidentified_cells and self.rank_deficient_action != "silent":
            warnings.warn(
                "The cohort-by-period coefficient(s) "
                f"{_format_cells(_unidentified_cells)} (cohort, relative period) "
                "are not identified by the observed rows and are reported as "
                "NaN, as is every pooled event-study row that contains one (and "
                "the overall ATT when a post-treatment row does). The usual "
                f"causes: no {_control_kind} observation at that calendar period, "
                "or the cohort's units are observed at disjoint sets of periods.",
                UserWarning,
                stacklevel=2,
            )
        if _sa_fit_stats.tied_cells and self.rank_deficient_action != "silent":
            _tied_names = ", ".join(f"'{name}'" for name in _sa_fit_stats.tied_covariates)
            warnings.warn(
                "SunAbraham cannot tell the cohort-by-period effect(s) "
                f"{_format_cells(_sa_fit_stats.tied_cells)} (cohort, relative period) apart from "
                f"the covariate(s) {_tied_names}, which do not vary separately from the treatment "
                "in the observations used. These effects, every event-study row that contains one "
                "and the overall ATT when a post-treatment row does, can include the effect of the "
                "covariate(s) or be NaN. Do not read them as effects of the treatment alone.",
                UserWarning,
                stacklevel=2,
            )

        # Replicate variance override: fully refit the IW estimator per
        # replicate, including recomputing cohort-share aggregation weights
        # from w_r, so replicate SEs reflect the complete estimator.
        _n_valid_rep_sa = None
        if _uses_replicate_sa:
            # The refit returns [overall_att, es_e0, es_e1, ...] after
            # full re-aggregation with replicate-weighted cohort shares.
            _sa_rel_periods = list(rel_periods_to_estimate)
            # Named once, before the refits: a column of the data (a cohort
            # column called "_rep_wt", say) is never overwritten.
            _wt_col = _unused_name("_rep_wt", df)

            def _refit_sa(w_r):
                # Drop zero-weight obs for within-transform safety
                nz = w_r > 0
                df_reg_nz = df_reg[nz] if not np.all(nz) else df_reg
                w_nz = w_r[nz] if not np.all(nz) else w_r
                ce_r, _, vcov_r, cim_r, _, _, _ = self._fit_saturated_regression(
                    df_reg_nz,
                    outcome,
                    unit,
                    time,
                    first_treat,
                    treatment_groups,
                    _sa_rel_periods,
                    # A covariate that the fit left out stays out of the refits
                    list(_sa_fit_stats.covariates),
                    # Only the coefficients are used: a replicate may hold one named cluster
                    None if cluster_var is None else unit,
                    survey_weights=w_nz,
                    # Rescaled weights are not frequency counts; the coefficients are the same
                    survey_weight_type="pweight",
                    resolved_survey=None,
                    vcov_type=self.vcov_type,
                    rel_col=rel_col,
                    nan_if_confounded=True,
                )
                # Create temp weight column for IW aggregation with w_r
                # Use full w_r (including zeros) for correct mass computation
                df[_wt_col] = w_r
                es_r, _ = self._compute_iw_effects(
                    df,
                    unit,
                    first_treat,
                    treatment_groups,
                    _sa_rel_periods,
                    ce_r,
                    {},
                    vcov_r,
                    cim_r,
                    survey_weight_col=_wt_col,
                    rel_col=rel_col,
                )
                att_r, _ = self._compute_overall_att(
                    df,
                    first_treat,
                    es_r,
                    ce_r,
                    _,
                    vcov_r,
                    cim_r,
                    survey_weight_col=_wt_col,
                    rel_col=rel_col,
                )
                results = [att_r]
                for e in _sa_rel_periods:
                    results.append(es_r[e]["effect"] if e in es_r else np.nan)
                return np.array(results)

        # Resolve survey weight column name for cohort aggregation.
        # `is not None`, not truthiness: resolve() treats any non-None
        # string — an empty-string column name included — as a column.
        survey_weight_col = (
            survey_design.weights
            if survey_design is not None and getattr(survey_design, "weights", None) is not None
            else None
        )

        # Only analytical aggregates use the design df. Keep zero so
        # safe_inference withholds t, p and CI even when the SE is finite.
        _sa_survey_df = survey_metadata.df_survey if survey_metadata is not None else None
        if _sa_survey_df == 0 and self.n_bootstrap == 0:
            _warn_zero_survey_df("SunAbraham")
        # Replicate df: rank-deficient → NaN inference (the dropped-replicate
        # cap min(df, n_valid - 1) is applied after the replicate refit below)
        if _uses_replicate_sa and _sa_survey_df is None:
            _sa_survey_df = 0  # rank-deficient replicate → NaN inference

        # Knob-resolved fallback df for aggregated inference (the D4 fix:
        # aggregates share the cells' df source instead of dropping to
        # normal theory). Survey/replicate df keeps precedence (including
        # the fail-closed 0 sentinel above); otherwise resolve from the
        # SAME saturated fit the cells used. Conley fits pass
        # n_clusters=None — the combined Conley+cluster product kernel has
        # no documented G-1 df reference (mirrors get_inference's conley
        # exclusion), so "cluster" stays inert there.
        _sa_fallback_df = (
            float(_sa_survey_df)
            if _sa_survey_df is not None
            else resolve_tail_df(
                self.df_convention,
                residual_df=_sa_fit_stats.df_residual,
                n_clusters=(None if self.vcov_type == "conley" else _sa_fit_stats.n_clusters),
            )
        )

        # Compute interaction-weighted event study effects
        event_study_effects, cohort_weights = self._compute_iw_effects(
            df,
            unit,
            first_treat,
            treatment_groups,
            rel_periods_to_estimate,
            cohort_effects,
            cohort_ses,
            vcov_cohort,
            coef_index_map,
            survey_weight_col=survey_weight_col,
            fallback_df=_sa_fallback_df,
            rel_col=rel_col,
        )

        # Per-row df PROVENANCE (spec section 5, row M-092): the df each
        # stored ES row's safe_inference actually received, recorded iff
        # finite and > 0 else NaN. Baseline = the knob-resolved fallback
        # every _compute_iw_effects row used (G-1 under the default "cluster";
        # the residual df under "residual"; NaN under
        # "normal"; the TSL design df on survey fits). Overwritten below at
        # the hc2_bm and replicate-refit override sites, and cleared under
        # bootstrap, whose stored percentile p/CIs never used a df.
        es_df_used: Dict[int, float] = {
            e: (
                float(_sa_fallback_df)
                if _sa_fallback_df is not None
                and np.isfinite(_sa_fallback_df)
                and _sa_fallback_df > 0
                else float("nan")
            )
            for e in event_study_effects
        }

        # Build full event-study VCV via W-matrix aggregation (PR-B 2026-05-17).
        # event_study_effects[e] = Σ_g w_{g,e} * cohort_effects[(g, e)] with
        # w_{g,e} = cohort_weights[e][g]. The full event-study VCV is
        #   event_study_vcov = W @ vcov_cohort @ W.T
        # where W is the |event_times| × n_interactions sparse aggregation matrix
        # whose row i has nonzero entries only at columns j = coef_index_map[(g, e_i)]
        # for cohorts g appearing in cohort_weights[e_i]. The diagonal entry
        # [i, i] of this product reproduces the existing per-event-time SE
        # computation in _compute_iw_effects (weight_vec @ vcov_subset @ weight_vec);
        # the off-diagonals give Cov(β̂_{e_i}, β̂_{e_k}) which is what
        # ``compute_pretrends_power`` needs to consume full Σ_22 instead of
        # falling back to diag(ses^2). It holds the shares W fixed; their variance
        # is added below.
        es_vcov_index: Optional[List[int]] = None
        es_vcov: Optional[np.ndarray] = None
        if cohort_weights:
            es_vcov_index = sorted(cohort_weights.keys())
            n_event_times = len(es_vcov_index)
            n_interactions = vcov_cohort.shape[0]
            W_mat = np.zeros((n_event_times, n_interactions))
            for i, e in enumerate(es_vcov_index):
                for g, w in cohort_weights[e].items():
                    # Defensive: only populate when the (g, e) coefficient
                    # actually exists (cohorts with zero observations at e
                    # are filtered upstream by _compute_iw_effects but we
                    # guard explicitly here for clarity).
                    if (g, e) in coef_index_map:
                        j = coef_index_map[(g, e)]
                        W_mat[i, j] = w
            # Aggregate over the cells with a finite effect only: a dropped or
            # unidentified cell has NaN covariance, and `0 * NaN` would turn
            # the WHOLE matrix NaN. The rows of the pooled periods that contain
            # such a cell are NaN; the other rows keep their covariance block.
            # Nothing is zeroed, so a vcov that is NaN for another reason
            # (undefined variance) still propagates.
            _finite_cols = np.zeros(n_interactions, dtype=bool)
            for _key, _j in coef_index_map.items():
                _finite_cols[_j] = bool(np.isfinite(cohort_effects.get(_key, np.nan)))
            _W_fin = W_mat[:, _finite_cols]
            es_vcov = _W_fin @ vcov_cohort[np.ix_(_finite_cols, _finite_cols)] @ _W_fin.T
            for i, e in enumerate(es_vcov_index):
                if e not in event_study_effects or not np.isfinite(
                    event_study_effects[e]["effect"]
                ):
                    es_vcov[i, :] = np.nan
                    es_vcov[:, i] = np.nan

        # Compute overall ATT (average of post-treatment effects).
        # Capture overall_weights_by_coef for the hc2_bm contrast-DOF path.
        overall_att, overall_se, _overall_weights_by_coef = self._compute_overall_att(
            df,
            first_treat,
            event_study_effects,
            cohort_effects,
            cohort_weights,
            vcov_cohort,
            coef_index_map,
            survey_weight_col=survey_weight_col,
            return_overall_weights=True,
            rel_col=rel_col,
        )

        # The averages' weights are estimated cohort shares: add their variance.
        _share_variance = None
        _share_columns: Dict[Optional[int], int] = {}
        _negative_variance: List[Optional[int]] = []
        if _sa_fit_stats.share_fit is not None:
            _averages: Dict[Optional[int], Dict[Tuple[Any, int], float]] = {
                e: {(g, e): w for g, w in cohort_weights[e].items() if (g, e) in coef_index_map}
                for e in sorted(cohort_weights)
                if np.isfinite(event_study_effects[e]["effect"])
            }
            if _overall_weights_by_coef:
                _averages[None] = _overall_weights_by_coef
            if _averages:
                _share_columns = {name: k for k, name in enumerate(_averages)}
                _contrasts = np.zeros((len(coef_index_map), len(_averages)))
                for name, k in _share_columns.items():
                    for cell, w in _averages[name].items():
                        _contrasts[coef_index_map[cell], k] = w
                _share_variance = _share_adjusted_covariance(
                    _contrasts,
                    np.array([cohort_effects[cell] for cell in coef_index_map]),
                    vcov_cohort,
                    _sa_fit_stats.share_fit,
                )
        if _share_variance is not None:
            _cov = _share_variance.vcov
            _conley = self.vcov_type == "conley"
            for name, k in _share_columns.items():
                _negative = _conley and _cov[k, k] < 0
                if not (_share_variance.shares_matter[k] or _negative):
                    continue
                if _negative:
                    _negative_variance.append(name)
                    _cov[k, :] = _cov[:, k] = np.nan
                # Below zero otherwise is rounding
                _cov[k, k] = np.maximum(_cov[k, k], 0.0)
                _se = float(np.sqrt(_cov[k, k]))
                if name is None:
                    overall_se = _se
                    continue
                _row = event_study_effects[name]
                _t, _p, _ci = safe_inference(
                    _row["effect"], _se, alpha=self.alpha, df=_sa_fallback_df
                )
                _row.update(se=_se, t_stat=_t, p_value=_p, conf_int=_ci)
                if name in _negative_variance:
                    es_df_used[name] = np.nan
            if es_vcov is not None and es_vcov_index is not None:
                _rows = [k for name, k in _share_columns.items() if name is not None]
                _at = [es_vcov_index.index(name) for name in _share_columns if name is not None]
                es_vcov[np.ix_(_at, _at)] = _cov[np.ix_(_rows, _rows)]
            self._warn_negative_variance(_negative_variance)

        # Bell-McCaffrey contrast-DOF for analytical hc2_bm aggregated
        # inference. Cohort-level coefficients already use BM DOF via
        # `LinearRegression.get_inference()` inside `_fit_saturated_regression`,
        # but `event_study_effects` (IW-aggregated) and `overall_att` are
        # linear contrasts of the cohort × event-time coefficients. Per
        # the registry contract for `vcov_type="hc2_bm"`, the user-facing
        # aggregated inference must use CR2 Bell-McCaffrey Satterthwaite
        # DOF for each contrast — not the normal distribution that
        # `safe_inference(..., df=None)` would otherwise default to.
        # Mirrors the event-study core's per-contrast BM DOF pattern
        # added in PR #465 (`_compute_cr2_bm_contrast_dof`).
        _es_contrast_dofs: Dict[int, float] = {}
        _overall_att_contrast_dof: Optional[float] = None
        if bm_artifacts is not None and not _uses_replicate_sa:
            from diff_diff.linalg import _compute_cr2_bm_contrast_dof

            X_kept, cluster_ids_full, bread_matrix, kept_columns, bm_confounded = bm_artifacts
            n_full_coef = len(kept_columns)
            # `coef_index_map` is 0-indexed within the cohort-effects
            # block; under full-dummy the interactions occupy columns
            # `coef_offset .. coef_offset + n_interactions - 1` in
            # the full design (where coef_offset == 1 for the intercept). Shift
            # by the same offset when building the contrast vector in
            # full-coef space — otherwise the contrast lands on the
            # wrong columns (off-by-one with the intercept).
            _coef_offset_bm = 1  # full-dummy → interactions at cols 1..n
            # Per-event-time contrasts (IW aggregation across cohorts at
            # each event-time): c_e[full_idx(g, e)] = w_{g,e} for each g.
            es_contrast_keys: List[int] = []
            es_contrast_columns: List[np.ndarray] = []
            for e in sorted(event_study_effects.keys()):
                w_dict = cohort_weights.get(e, {})
                if not w_dict:
                    continue
                col = np.zeros(n_full_coef)
                for g, w_ge in w_dict.items():
                    key = (g, e)
                    if key in coef_index_map:
                        col[coef_index_map[key] + _coef_offset_bm] = w_ge
                if np.any(col != 0):
                    es_contrast_keys.append(e)
                    es_contrast_columns.append(col)
            # Overall ATT contrast: c_overall[full_idx(g,e)] = period_w × cohort_w
            overall_col: Optional[np.ndarray] = None
            if _overall_weights_by_coef:
                overall_col = np.zeros(n_full_coef)
                for (g, e), w in _overall_weights_by_coef.items():
                    if (g, e) in coef_index_map:
                        overall_col[coef_index_map[(g, e)] + _coef_offset_bm] = w
            if es_contrast_columns or overall_col is not None:
                contrast_cols: List[np.ndarray] = list(es_contrast_columns)
                if overall_col is not None:
                    contrast_cols.append(overall_col)
                contrasts_matrix = np.column_stack(contrast_cols)
                try:
                    dof_vec = _compute_cr2_bm_contrast_dof(
                        X_kept, cluster_ids_full, bread_matrix, contrasts_matrix[kept_columns]
                    )
                    unidentified = (contrasts_matrix[bm_confounded] != 0).any(axis=0)
                    if unidentified.any():
                        dof_vec = np.where(unidentified, np.nan, dof_vec)
                        warnings.warn(
                            f"SunAbraham(vcov_type='hc2_bm'): {int(unidentified.sum())} of "
                            f"{len(unidentified)} aggregated effect(s) cannot be told apart from "
                            "a column that the fit left out, for example a covariate that is 1 "
                            "exactly where a cohort is treated. Their analytical p-values and "
                            "confidence intervals are NaN, and their estimates depend on which column was "
                            "left out.",
                            UserWarning,
                            stacklevel=2,
                        )
                    for idx, e in enumerate(es_contrast_keys):
                        _es_contrast_dofs[e] = float(dof_vec[idx])
                    if overall_col is not None:
                        _overall_att_contrast_dof = float(dof_vec[-1])
                    if _share_variance is not None:
                        for name, k in _share_columns.items():
                            if name is None and _overall_att_contrast_dof is not None:
                                _overall_att_contrast_dof = _share_variance.bm_df(
                                    k, _overall_att_contrast_dof
                                )
                            elif name in _es_contrast_dofs:
                                _es_contrast_dofs[name] = _share_variance.bm_df(
                                    k, _es_contrast_dofs[name]
                                )
                except (ValueError, np.linalg.LinAlgError) as exc:
                    # Rank-deficient or other linalg issue: fall back to
                    # the knob-resolved analytical df (t(G-1) under the
                    # default "cluster"; residual t under "residual"). Emit
                    # a UserWarning so the deviation is visible.
                    warnings.warn(
                        f"SunAbraham(vcov_type='hc2_bm') aggregated inference "
                        f"could not compute Bell-McCaffrey contrast DOF "
                        f"({type(exc).__name__}: {exc}). Falling back to the "
                        "df_convention-resolved analytical df; aggregated "
                        "p-values/CIs use the df_convention-resolved t df "
                        "(t(G-1) under the default) instead of t(BM DOF).",
                        UserWarning,
                        stacklevel=2,
                    )

        # Apply contrast DOFs to the user-facing aggregated inference.
        # Override the per-event-time inference fields with BM-DOF-aware
        # values when available; otherwise leave the `safe_inference`
        # output from `_compute_iw_effects` in place (which used
        # `df=_sa_fallback_df`).
        if _es_contrast_dofs:
            for e, df_e in _es_contrast_dofs.items():
                eff_e = event_study_effects[e]["effect"]
                se_e = event_study_effects[e]["se"]
                # A non-finite BM DOF fails closed INSIDE safe_inference
                # (its non-finite/<=0 df guard, PR #620): all-NaN t/p/CI.
                # The provenance record mirrors that - NaN df for a row
                # whose stored inference is the guard's all-NaN output.
                t_e, p_e, ci_e = safe_inference(eff_e, se_e, alpha=self.alpha, df=df_e)
                event_study_effects[e]["t_stat"] = t_e
                event_study_effects[e]["p_value"] = p_e
                event_study_effects[e]["conf_int"] = ci_e
                es_df_used[e] = (
                    float(df_e)
                    if df_e is not None and np.isfinite(df_e) and df_e > 0
                    else float("nan")
                )

        _overall_df_used: Optional[float] = (
            _overall_att_contrast_dof if _overall_att_contrast_dof is not None else _sa_fallback_df
        )
        if None in _negative_variance:
            _overall_df_used = None
        overall_t, overall_p, overall_ci = safe_inference(
            overall_att,
            overall_se,
            alpha=self.alpha,
            df=_overall_df_used,
        )

        # Replicate variance override: refit fully re-aggregated estimates
        if _uses_replicate_sa:
            # Build full-sample estimate vector from actual outputs
            _full_est_sa = [overall_att]
            for e in _sa_rel_periods:
                _full_est_sa.append(
                    event_study_effects[e]["effect"] if e in event_study_effects else np.nan
                )

            _vcov_sa, _n_valid_rep_sa = _replicate_variance_over_finite(
                _refit_sa, np.array(_full_est_sa), resolved_survey
            )

            # Override df if replicates dropped
            # Replicate-refit path is only reached with a resolved design.
            assert resolved_survey is not None
            if _n_valid_rep_sa < resolved_survey.n_replicates:
                # Dropped replicates CAP the df at min(df, n_valid - 1); they never
                # replace it (a rank-deficient replicate matrix has df < n_valid - 1).
                from diff_diff.survey import cap_replicate_df

                _sa_survey_df = cap_replicate_df(_sa_survey_df, _n_valid_rep_sa)
            if survey_metadata is not None:
                survey_metadata.df_survey = (
                    _sa_survey_df if _sa_survey_df and _sa_survey_df > 0 else None
                )

            # Override overall ATT SE
            overall_se = float(np.sqrt(max(_vcov_sa[0, 0], 0.0)))
            _overall_df_used = _sa_survey_df
            overall_t, overall_p, overall_ci = safe_inference(
                overall_att, overall_se, alpha=self.alpha, df=_sa_survey_df
            )

            # Override event-study SEs
            for i, e in enumerate(_sa_rel_periods):
                if e in event_study_effects and np.isfinite(event_study_effects[e]["effect"]):
                    se_e = float(np.sqrt(max(_vcov_sa[1 + i, 1 + i], 0.0)))
                    eff_e = event_study_effects[e]["effect"]
                    t_e, p_e, ci_e = safe_inference(eff_e, se_e, alpha=self.alpha, df=_sa_survey_df)
                    event_study_effects[e]["se"] = se_e
                    event_study_effects[e]["t_stat"] = t_e
                    event_study_effects[e]["p_value"] = p_e
                    event_study_effects[e]["conf_int"] = ci_e
                    # Rows recomputed here used the POST-DROP replicate df
                    # (possibly tightened above when replicates were
                    # dropped) - genuine provenance, kept (unlike the vcov,
                    # which clears under replicate refits).
                    es_df_used[e] = (
                        float(_sa_survey_df)
                        if _sa_survey_df is not None
                        and np.isfinite(_sa_survey_df)
                        and _sa_survey_df > 0
                        else float("nan")
                    )

            # Cohort-level replicate SEs: second refit for raw (g,e) coefficients
            _keys_ordered = sorted(coef_index_map.keys(), key=lambda k: coef_index_map[k])
            _full_cohort_vec = np.array([cohort_effects.get(k, np.nan) for k in _keys_ordered])

            def _refit_sa_cohort(w_r):
                nz = w_r > 0
                df_reg_nz = df_reg[nz] if not np.all(nz) else df_reg
                w_nz = w_r[nz] if not np.all(nz) else w_r
                ce_r, _, _, _, _, _, _ = self._fit_saturated_regression(
                    df_reg_nz,
                    outcome,
                    unit,
                    time,
                    first_treat,
                    treatment_groups,
                    _sa_rel_periods,
                    # A covariate that the fit left out stays out of the refits
                    list(_sa_fit_stats.covariates),
                    # Only the coefficients are used: a replicate may hold one named cluster
                    None if cluster_var is None else unit,
                    survey_weights=w_nz,
                    # Rescaled weights are not frequency counts; the coefficients are the same
                    survey_weight_type="pweight",
                    resolved_survey=None,
                    vcov_type=self.vcov_type,
                    rel_col=rel_col,
                    nan_if_confounded=True,
                )
                return np.array([ce_r.get(k, np.nan) for k in _keys_ordered])

            # n_valid is not consumed here: cohort effects store effect / se /
            # weight only (no t-stat, p-value or CI), so no df prices them.
            _vcov_cohort_rep, _ = _replicate_variance_over_finite(
                _refit_sa_cohort, _full_cohort_vec, resolved_survey
            )
            for key in _keys_ordered:
                idx = coef_index_map[key]
                cohort_ses[key] = float(np.sqrt(max(_vcov_cohort_rep[idx, idx], 0.0)))

        # An estimate that rests on one cluster or unit has no usable standard error
        # (REGISTRY.md, Note "estimates that rest on one cluster"). The clusters are the
        # ones the variance is built on, and the units, whatever the variance. Under a
        # survey design its PSUs count alone. Replicate weights are not checked.
        _withheld: Set[Optional[int]] = set()
        _not_one: Set[Optional[int]] = set()  # of these: no PSU in the variance, or not known
        _psu_status: Optional[np.ndarray] = None  # behind the event-study standard errors
        _lone_cells: Set[Tuple[Any, int]] = set()
        _cells_by_count: Dict[str, Set[Tuple[Any, int]]] = {
            LEVEL_IN_VARIANCE: set(),
            NOT_COUNTED: set(),
        }
        _withheld_reason: Optional[str] = None
        _psu = getattr(resolved_survey, "psu", None)
        if coef_index_map and not _uses_replicate_sa:
            _unit_codes = pd.factorize(df_reg[unit])[0]
            _named: Dict[Any, np.ndarray] = {}
            if _psu is not None:
                _own_psu = getattr(survey_design, "psu", None)
                _named[_own_psu if _own_psu is not None else cluster_var] = pd.factorize(
                    np.asarray(_psu)
                )[0]
            elif resolved_survey is None and cluster_var is not None:
                _cluster_codes = pd.factorize(df_reg[cluster_var])[0]
                # Conley only limits its pairs to a cluster: one for all rows is no limit.
                if self.vcov_type != "conley" or _cluster_codes.any():
                    _named[cluster_var] = _cluster_codes
            # What rests on one unit rests on its cluster, unless clusters split units.
            if not any(_nested(_unit_codes, codes) for codes in _named.values()) and _psu is None:
                _named[unit] = _unit_codes
            _by_level: Dict[Any, Set[Optional[int]]] = {}
            _estimates: Dict[Optional[int], float] = {
                **{e: row["effect"] for e, row in event_study_effects.items()},
                None: overall_att,
            }
            _cell_effects = {cell: cohort_effects[cell] for cell in coef_index_map}
            _names = dict(unit=unit, time=time, first_treat=first_treat, rel_col=rel_col)
            for _level, _blocks in _named.items():
                # The cells keep analytical standard errors in a bootstrap fit too
                _statuses = [None if resolved_survey is None else variance_status(resolved_survey)]
                if resolved_survey is not None and self.n_bootstrap > 0:
                    if _psu is None:  # the draws resample units
                        _statuses.append(_status_in_unit_draws(df_reg[unit], resolved_survey))
                    else:
                        _draws = rao_wu_design(resolved_survey)
                        if _draws is not resolved_survey:
                            _statuses.append(variance_status(_draws))
                _psu_status = _statuses[-1]
                for _status in _statuses:
                    _lost, _cells_lost, _few, _few_cells, _none = self._rest_on_one_cluster(
                        df_reg,
                        _blocks,
                        _status,
                        survey_weights,
                        _cell_effects,
                        _estimates,
                        outcome=outcome,
                        treatment_groups=treatment_groups,
                        rel_periods_to_estimate=rel_periods_to_estimate,
                        covariates=list(_sa_fit_stats.covariates),
                        **_names,
                    )
                    _not_one |= _none
                    _by_count: Dict[str, Set[Optional[int]]] = {LEVEL_IN_VARIANCE: _few}
                    _more_cells = {LEVEL_IN_VARIANCE: _few_cells}
                    if _status is not None:
                        for _why, _few, _few_cells, _none in self._too_few_psus(
                            df_reg,
                            _blocks,
                            _status,
                            survey_weights,
                            _cell_effects,
                            _estimates,
                            _sa_fit_stats.moves,
                            **_names,
                        ):
                            _not_one |= _none
                            _by_count[_why] = _by_count.get(_why, set()) | _few
                            _more_cells[_why] = _more_cells.get(_why, set()) | _few_cells
                    if _status is _statuses[0]:
                        _lone_cells |= _cells_lost
                        for _why, _few_cells in _more_cells.items():
                            _cells_by_count[_why] |= _few_cells
                _by_level[_level] = _lost
                _withheld |= _lost
                for _why, _few in _by_count.items():
                    if _few - _lost:
                        _by_level[_why] = _few - _lost
                    _withheld |= _few
            _n_by_count = {}
            _n_lone = len(_lone_cells)
            for _why, _few_cells in _cells_by_count.items():
                _n_by_count[_why] = len(_few_cells - _lone_cells)
                _lone_cells |= _few_cells
            self._warn_one_cluster(_by_level, _n_lone, _n_by_count)
            _headline_level = next((k for k, lost in _by_level.items() if None in lost), None)
            if _headline_level == LEVEL_IN_VARIANCE:
                _withheld_reason = f"one side of it rests on a single {LEVEL_IN_VARIANCE}"
            elif _headline_level == NOT_COUNTED:
                _withheld_reason = f"its PSUs could not be counted: {WHY_NOT_COUNTED}"
            elif _headline_level is not None:
                _withheld_reason = f"it cannot be estimated without one {_headline_level!r} cluster"
        if _withheld_reason is None and None in _negative_variance:
            _withheld_reason = _NEGATIVE_VARIANCE_REASON
        if self.vcov_type == "conley":
            _negative = [
                f"cohort effect (g={g}, e={e})"
                for (g, e), j in coef_index_map.items()
                if vcov_cohort[j, j] < 0
                and np.isnan(cohort_ses[(g, e)])
                and (g, e) not in _lone_cells
            ]
            if _negative:
                _warn_negative_variance("SunAbraham", _negative)

        # Run bootstrap if requested
        bootstrap_results = None
        if self.n_bootstrap > 0:
            bootstrap_results = self._run_bootstrap(
                df=df_reg,
                outcome=outcome,
                unit=unit,
                time=time,
                first_treat=first_treat,
                treatment_groups=treatment_groups,
                rel_periods_to_estimate=rel_periods_to_estimate,
                # A covariate that the fit left out stays out of the draws
                covariates=list(_sa_fit_stats.covariates),
                cluster_var=cluster_var,
                original_event_study=event_study_effects,
                original_overall_att=overall_att,
                resolved_survey=resolved_survey,
                survey_weights=survey_weights,
                survey_weight_type=survey_weight_type,
                survey_weight_col=survey_weight_col,
                use_rao_wu=_use_rao_wu,
                withheld=_withheld,
                rel_col=rel_col,
            )

            # Update results with bootstrap inference
            overall_se = bootstrap_results.overall_att_se
            overall_t = safe_inference(overall_att, overall_se, alpha=self.alpha)[0]
            overall_p = bootstrap_results.overall_att_p_value
            overall_ci = bootstrap_results.overall_att_ci

            # Update event study effects
            for e in event_study_effects:
                if e in bootstrap_results.event_study_ses:
                    event_study_effects[e]["se"] = bootstrap_results.event_study_ses[e]
                    event_study_effects[e]["conf_int"] = bootstrap_results.event_study_cis[e]
                    event_study_effects[e]["p_value"] = bootstrap_results.event_study_p_values[e]
                    eff_val = event_study_effects[e]["effect"]
                    se_val = event_study_effects[e]["se"]
                    event_study_effects[e]["t_stat"] = safe_inference(
                        eff_val, se_val, alpha=self.alpha
                    )[0]

        # The bootstrap has left these out already; its own fields agree
        for e in _withheld:
            if e is None:
                overall_se, _overall_df_used = np.nan, None
                overall_t, overall_p, overall_ci = safe_inference(
                    overall_att, overall_se, alpha=self.alpha
                )
                continue
            row = event_study_effects[e]
            t_e, p_e, ci_e = safe_inference(row["effect"], np.nan, alpha=self.alpha)
            row.update(se=np.nan, t_stat=t_e, p_value=p_e, conf_int=ci_e)
            es_df_used[e] = np.nan
            if es_vcov is not None and es_vcov_index is not None:
                i = es_vcov_index.index(e)
                es_vcov[i, :] = np.nan
                es_vcov[:, i] = np.nan

        # Withhold standard errors at the rounding level of the outcome (REGISTRY.md,
        # "Numerical conventions (all estimators)")
        _y = df_reg[outcome].to_numpy(dtype=float)
        _scale = outcome_scale([_y if survey_weights is None else _y[survey_weights > 0]])
        _headline = RoundingScreen(_scale)
        overall_se, overall_t, overall_p, overall_ci = _headline.scalar(
            "overall", overall_se, overall_t, overall_p, overall_ci
        )
        # diagnose_design judges only the headline SE itself, so these rows are screened there too
        _screen = RoundingScreen(_scale, always=True)
        _rounding = _screen.rows(event_study_effects, "event")
        _cells_with_se = [cell for cell in cohort_ses if cell not in _lone_cells]
        cohort_ses.update(
            zip(
                _cells_with_se,
                _screen.se(
                    [cohort_ses[cell] for cell in _cells_with_se],
                    [("cell", (g, g + e)) for g, e in _cells_with_se],
                ).tolist(),
            )
        )
        es_df_used.update({e: np.nan for e in _rounding})
        es_vcov, es_vcov_index = drop_withheld_horizons(es_vcov, es_vcov_index, _rounding)
        if _headline.withheld:
            _overall_df_used = None
        if bootstrap_results is not None:
            if _headline.withheld:
                bootstrap_results.overall_att_se = bootstrap_results.overall_att_p_value = np.nan
                bootstrap_results.overall_att_ci = (np.nan, np.nan)
            for e in _rounding:
                bootstrap_results.event_study_ses[e] = np.nan
                bootstrap_results.event_study_cis[e] = (np.nan, np.nan)
                bootstrap_results.event_study_p_values[e] = np.nan
        _screen.withheld = _headline.withheld + _screen.withheld
        _screen.warn(type(self).__name__, ("overall", "event", "cell"))

        # Convert cohort effects to storage format
        cohort_effects_storage: Dict[Tuple[Any, int], Dict[str, Any]] = {}
        for (g, e), effect in cohort_effects.items():
            weight = cohort_weights.get(e, {}).get(g, 0.0)
            se = np.nan if (g, e) in _lone_cells else cohort_ses.get((g, e), 0.0)
            cohort_effects_storage[(g, e)] = {
                "effect": effect,
                "se": se,
                "weight": weight,
            }

        # Clear analytical event_study_vcov when bootstrap or replicate-weight
        # survey overrides the analytical SEs — prevents mixing analytical
        # VCV with bootstrap/replicate SEs downstream in PreTrendsPower
        # (which would silently produce mis-scaled MDV/power output).
        if bootstrap_results is not None or _uses_replicate_sa:
            es_vcov = None
            es_vcov_index = None
        # df provenance clears on BOOTSTRAP ONLY - a deliberately narrower
        # predicate than the vcov clear above: under a replicate refit the
        # recomputed rows genuinely used the (post-drop) replicate df, so
        # keeping it is faithful provenance; under bootstrap the stored
        # percentile p/CIs never used any df.
        es_df_final: Optional[Dict[int, float]] = es_df_used
        if bootstrap_results is not None:
            es_df_final = None
        # Scalar overall-ATT df provenance mirrors the channel-clearing
        # convention: None under bootstrap (percentile p/CI never used a
        # df); otherwise the df the overall safe_inference actually
        # received (BM contrast df / survey df / knob-resolved fallback).
        _overall_df_final: Optional[float] = None
        if bootstrap_results is None and _overall_df_used is not None:
            _overall_df_final = float(_overall_df_used) if np.isfinite(_overall_df_used) else None

        # Store results
        # 4.0 (M-080): cluster metadata describes the cluster ids actually
        # passed to the analytical regression - None under a survey design
        # (the survey block owns PSU reporting), on default bootstrap fits and
        # on unclustered fits; Conley keeps the explicit product-kernel column
        # (and its count). A bootstrap that resamples the caller's clusters
        # reports them.
        if resolved_survey is not None or (bootstrap_results is not None and user_cluster is None):
            _sa_cluster_name: Optional[str] = None
            _sa_n_clusters: Optional[int] = None
        elif bootstrap_results is not None:
            assert user_cluster is not None
            _sa_cluster_name = user_cluster
            _sa_n_clusters = int(df_reg[user_cluster].nunique())
        elif self.vcov_type == "conley":
            _sa_cluster_name = user_cluster
            _sa_n_clusters = _sa_fit_stats.n_clusters if user_cluster is not None else None
        elif cluster_var is not None:
            _sa_cluster_name = cluster_var
            _sa_n_clusters = _sa_fit_stats.n_clusters
        else:
            _sa_cluster_name = None
            _sa_n_clusters = None

        self.results_ = SunAbrahamResults(
            event_study_effects=event_study_effects,
            att=overall_att,
            se=overall_se,
            t_stat=overall_t,
            p_value=overall_p,
            conf_int=overall_ci,
            cohort_weights=cohort_weights,
            groups=treatment_groups,
            time_periods=time_periods,
            n_obs=len(df),
            n_treated_units=n_treated_units,
            n_control_units=n_control_units,
            alpha=self.alpha,
            control_group=self.control_group,
            anticipation=self.anticipation,
            vcov_type=self.vcov_type,
            bootstrap_results=bootstrap_results,
            cohort_effects=cohort_effects_storage,
            survey_metadata=survey_metadata,
            event_study_vcov=es_vcov,
            event_study_vcov_index=es_vcov_index,
            event_study_df=es_df_final,
            conley_lag_cutoff=(self.conley_lag_cutoff if self.vcov_type == "conley" else None),
            cluster_name=_sa_cluster_name,
            reference_period=_results_reference,
            reference_observed=self._reference_observed,
            reference_event_times=_reference_event_times or None,
            df_convention=self.df_convention,
            inference_df=_overall_df_final,
            n_clusters=_sa_n_clusters,
            cohort_shares=self.cohort_shares,
            control_cohort=control_cohort,
        )

        self.results_._headline_se_withheld = _withheld_reason is not None or bool(
            _headline.withheld
        )
        self.results_._inference_withheld_reason = _withheld_reason
        if _withheld_reason == _NEGATIVE_VARIANCE_REASON:
            self.results_._withheld_for = "variance"

        _cells = [cell for cell in coef_index_map if np.isfinite(cohort_effects[cell])]
        _used = np.ones(len(df_reg), dtype=bool) if survey_weights is None else survey_weights > 0
        _cluster_col = cluster_var if cluster_var is not None else unit
        _codes = np.asarray(_psu) if _psu is not None else df_reg[_cluster_col].to_numpy()
        setattr(
            self.results_,
            SUPPORT_ATTR,
            support_from_rows(
                df_reg[rel_col].to_numpy(),
                df_reg[time].to_numpy(),
                df_reg[first_treat].to_numpy(),
                _used,
                pd.MultiIndex.from_arrays([df_reg[first_treat], df_reg[rel_col]]).isin(_cells),
                df_reg[first_treat].isin([0, np.inf]).to_numpy(),
                np.ones(len(df_reg), dtype=bool),
                _codes,
                df_reg[unit].to_numpy(),
                _psu_status,
                conley=self.vcov_type == "conley",
                copies=None if resolved_survey is None else resolved_survey.psu_copies,
            ).with_lone(("event", e) for e in _withheld - _not_one),
        )

        self.is_fitted_ = True
        return self.results_

    @staticmethod
    def _warn_negative_variance(names: List[Optional[int]]) -> None:
        """Tell which averages have no standard error because their variance is negative."""
        if not names:
            return
        shown = ", ".join(["the overall ATT"] if None in names else [])
        periods = [e for e in names if e is not None]
        if periods:
            shown += (" and " if shown else "") + "event time(s) " + ", ".join(map(str, periods))
        warnings.warn(
            f"SunAbraham: the estimated variance of {shown} is negative, which a Conley kernel can "
            "give. There is no valid standard error, so the standard error, t-statistic, p-value "
            "and confidence interval are NaN; the estimates are unaffected. Consider another "
            "conley_cutoff_km or conley_kernel.",
            UserWarning,
            stacklevel=3,
        )

    def _fit_saturated_regression(
        self,
        df: pd.DataFrame,
        outcome: str,
        unit: str,
        time: str,
        first_treat: str,
        treatment_groups: List[Any],
        rel_periods: List[int],
        covariates: Optional[List[str]],
        cluster_var: Optional[str],
        survey_weights: Optional[np.ndarray] = None,
        survey_weight_type: str = "pweight",
        resolved_survey: Optional["ResolvedSurveyDesign"] = None,
        vcov_type: str = "hc1",
        enforce_rank_action: bool = False,
        nan_if_confounded: bool = False,
        *,
        rel_col: str = "_rel_time",
        keep_share_fit: bool = False,
    ) -> Tuple[
        Dict[Tuple[Any, int], float],
        Dict[Tuple[Any, int], float],
        np.ndarray,
        Dict[Tuple[Any, int], int],
        Optional[Tuple[np.ndarray, Optional[np.ndarray], np.ndarray, np.ndarray, np.ndarray]],
        _SaturatedFitStats,
        List[Tuple[Any, Any]],
    ]:
        """
        Fit saturated TWFE regression with cohort × relative-time interactions.

        Y_it = α_i + λ_t + Σ_g Σ_e [δ_{g,e} × D_{g,e,it}] + X'γ + ε

        Uses within-transformation for unit + time fixed effects when
        ``vcov_type in {"hc1", "conley"}`` (neither the cluster-robust HC1
        sandwich nor the Conley spatial-HAC sandwich depends on the hat
        matrix; matches ``fixest::sunab()`` convention). Routes
        to a full-dummy saturated design when
        ``vcov_type ∈ {"classical","hc2","hc2_bm"}``. For ``hc2`` /
        ``hc2_bm``, FWL preserves coefficients/residuals but NOT the
        hat matrix —
        HC2 leverage and Bell-McCaffrey DOF must be computed on the full
        FE projection. Mirrors the TwoWayFixedEffects Gate 1 pattern
        from PR #469.

        Returns
        -------
        cohort_effects : dict
            Mapping (cohort, rel_period) -> effect estimate δ_{g,e}
        cohort_ses : dict
            Mapping (cohort, rel_period) -> standard error
        vcov : np.ndarray
            Variance-covariance matrix for cohort effects (size
            n_interactions × n_interactions; extracted from the full
            vcov regardless of which path was taken).
        coef_index_map : dict
            Mapping (cohort, rel_period) -> index in the cohort_effects
            block (0-based, NOT the index in the full coefficient vector
            of the underlying regression).
        unidentified : list
            The (cohort, rel_period) cells whose coefficient is not identified
            in THIS frame (``_structural_identification``). They are present
            in ``cohort_effects`` / ``cohort_ses`` as NaN; the ones that had a
            design column also have NaN rows and columns in ``vcov``.

        ``enforce_rank_action`` is True for the full-sample fit only: there
        ``rank_deficient_action="error"`` raises on an unidentified cell. A
        refit (bootstrap draw, replicate) never raises for that reason - a
        draw that cannot identify a cell must come back NaN and be dropped by
        the caller's non-finite handling, not be replaced by the caller's
        exception fallback.

        ``nan_if_confounded`` is True for bootstrap and replicate refits: a cell is NaN when
        the rows cannot separate it from a covariate. ``rank_deficient_action`` does
        not apply there: every other redundant covariate is left out.

        ``rel_col`` names the relative-time column of ``df`` (``fit`` changes it
        when the data has a column called ``_rel_time``).
        """
        rank_action = "silent" if nan_if_confounded else self.rank_deficient_action
        df = df.copy()

        # Create cohort × relative-time interaction dummies
        # Exclude reference period
        # Build all columns at once to avoid fragmentation.
        # `coef_index_map` is 0-based within the interactions block; the
        # index in the full coefficient vector depends on the branch:
        #  - Within-transform branch: matches coef_index_map directly
        #    (X has no intercept; interactions occupy positions 0..n-1)
        #  - Full-dummy branch: shift by 1 (intercept at position 0;
        #    interactions occupy positions 1..n)
        interaction_data = {}
        coef_index_map: Dict[Tuple[Any, int], int] = {}
        idx = 0

        # Which cells this frame identifies, decided from the observation
        # pattern before the solve (REGISTRY SunAbraham identification-guard
        # Note). `omit` cells get no column, which leaves the cell block full
        # rank given the fixed effects; every `unidentified` cell is reported
        # as NaN below.
        cohort_references = getattr(self, "_cohort_references", {})
        omit_cells, unidentified = _structural_identification(
            df[unit].values,
            df[time].values,
            df[first_treat].values,
            rel_periods,
            cohort_references,
            self._reference_period,
            weights=survey_weights,
        )
        if unidentified:
            # The helper works in floats; hand the cells back under the same
            # key objects the builder uses, so the results never mix key types.
            _canonical = {
                (float(g), float(e)): (g, e) for g in treatment_groups for e in rel_periods
            }
            omit_cells = [_canonical.get(k, k) for k in omit_cells]
            unidentified = [_canonical.get(k, k) for k in unidentified]
        if unidentified and enforce_rank_action and self.rank_deficient_action == "error":
            raise ValueError(
                "SunAbraham design is rank-deficient: the cohort-by-period "
                f"coefficient(s) {_format_cells(unidentified)} are not identified "
                "by the observed rows (no "
                f"{'control' if self.control_group == 'last_cohort' else 'never-treated'} "
                "observation at that "
                "calendar period, or the cohort's units are observed at "
                "disjoint sets of periods)."
            )
        omit_set = set(omit_cells)
        obs_weights = None if survey_weights is None else np.asarray(survey_weights, dtype=float)

        for g in treatment_groups:
            ref_g = cohort_references.get(g, self._reference_period)
            for e in rel_periods:
                # The cohort's own reference is its omitted category.
                if e == ref_g or (g, e) in omit_set:
                    continue
                col_name = _unused_name(f"_D_{g}_{e}", df)
                # Indicator: unit is in cohort g AND at relative time e
                indicator = ((df[first_treat] == g) & (df[rel_col] == e)).astype(float)

                # Only include a cell that is OBSERVED in this frame: at least
                # one row, with positive weight when the fit is weighted. A
                # zero-weight cell would be an all-zero weighted column whose
                # NaN coefficient would then be pooled at weight zero.
                mass = (
                    indicator.sum()
                    if obs_weights is None
                    else float(indicator.values @ (obs_weights > 0))
                )
                if mass > 0:
                    interaction_data[col_name] = indicator.values
                    coef_index_map[(g, e)] = idx
                    idx += 1

        # Add all interaction columns at once
        interaction_cols = list(interaction_data.keys())
        if interaction_data:
            interaction_df = pd.DataFrame(interaction_data, index=df.index)
            df = pd.concat([df, interaction_df], axis=1)

        if len(interaction_cols) == 0:
            if unidentified:
                # Every candidate cell is unidentified: there is nothing to
                # solve, and each cell is reported as NaN (the caller pools
                # them into NaN rows and a NaN overall ATT).
                return (
                    {key: np.nan for key in unidentified},
                    {key: np.nan for key in unidentified},
                    np.empty((0, 0)),
                    {},
                    None,
                    _SaturatedFitStats(df_residual=None, n_clusters=None),
                    unidentified,
                )
            raise _NothingToEstimate(
                "No valid cohort × relative-time interactions found. Check your data structure."
            )

        n_interactions = len(interaction_cols)
        n_units_fe = df[unit].nunique()
        n_times_fe = df[time].nunique()
        # Route through the full-dummy saturated design when the variance
        # family depends on the hat matrix (hc2 / hc2_bm) — FWL preserves
        # coefficients but not the hat matrix, so HC2 leverage and BM DOF
        # must be computed on the full FE projection. Also route classical
        # through full-dummy so the (n-k) finite-sample correction in
        # ``s² × (X'X)^{-1}`` matches R's ``lm(y ~ ... + factor(unit) +
        # factor(time))`` interpretation at atol=1e-12.
        #
        # hc1 stays on the within-transform path: cluster-robust HC1
        # uses the cluster-mean residual outer product (no hat matrix), and
        # matches ``fixest::sunab(cluster=~unit)`` (which also uses
        # within-transform) at atol=1e-8 — fixest is the natural R parity
        # anchor for SA's HC1 default.
        use_full_dummy = vcov_type in ("hc2", "hc2_bm", "classical")
        # Nonzero only on the clustered-hc1 within-transform branch below.
        _cr1_k_adj_sa = 0

        if use_full_dummy:
            # Full-dummy auto-route: build [intercept, interactions,
            # covariates, unit_dummies, time_dummies] explicitly. FWL
            # preserves cohort coefficients but NOT the hat matrix, so HC2
            # leverage and Bell-McCaffrey Satterthwaite DOF must be
            # computed on the full FE projection (matches lm() +
            # sandwich::vcovHC / clubSandwich::vcovCR). Memory guard
            # mirrors PR #469's TWFE Gate 1 threshold.
            n_obs = len(df)
            n_cov = len(covariates or [])
            dense_cells = n_obs * (1 + n_interactions + n_cov + (n_units_fe - 1) + (n_times_fe - 1))
            if dense_cells > 50_000_000:
                import warnings

                warnings.warn(
                    f"SunAbraham(vcov_type={vcov_type!r}) builds a dense "
                    f"full-dummy saturated design (~{dense_cells:,} float64 "
                    "cells, >50M). FWL preserves coefficients but not the hat "
                    "matrix, so HC2/HC2-BM requires the full-dummy projection "
                    "(within-transform would produce a methodologically "
                    "different statistic). For very high-cardinality panels, "
                    "consider vcov_type='hc1' (within-transform; no full-"
                    "dummy needed) or reducing the panel size.",
                    UserWarning,
                    stacklevel=2,
                )

            interaction_arrs = [df[c].values.astype(np.float64) for c in interaction_cols]
            cov_arrs = [df[c].values.astype(np.float64) for c in (covariates or [])]
            units = df[unit]
            if isinstance(units.dtype, pd.CategoricalDtype):
                units = units.cat.remove_unused_categories()  # each would be a column of zeros
            unit_dummies = pd.get_dummies(
                units, prefix=f"_fe_{unit}", drop_first=True
            ).values.astype(np.float64)
            time_dummies = pd.get_dummies(
                df[time], prefix=f"_fe_{time}", drop_first=True
            ).values.astype(np.float64)
            intercept = np.ones(len(df))
            X = np.column_stack(
                [intercept] + interaction_arrs + cov_arrs + [unit_dummies, time_dummies]
            )
            y = df[outcome].values.astype(np.float64)
            if cluster_var is not None and cluster_var in df.columns:
                cluster_ids = df[cluster_var].values
            else:
                cluster_ids = None
            # Full-dummy already counts unit + time dummies in n_params, so
            # no extra adjustment (matches TWFE PR #469 Gate 1).
            df_adj = 0
            # Interactions occupy columns 1..n_interactions (intercept at 0)
            coef_offset = 1
        else:
            # Within-transform path (existing) — used for hc1 and conley
            # (both robust sandwiches that don't need the full FE hat matrix).
            # classical now routes through the full-dummy branch above so its
            # (n-k) finite-sample correction matches R's lm() interpretation.
            variables_to_demean = [outcome] + interaction_cols
            if covariates:
                variables_to_demean.extend(covariates)
            _sa_regressors = variables_to_demean[1:]  # everything except outcome
            # In a draw a covariate is judged after removing its mean, so a large
            # level does not hide its variation; what is within 16 machine epsilons
            # of its raw size is rounding (REGISTRY SunAbraham).
            _floored = (covariates or ()) if nan_if_confounded else ()
            _pre_norms = pre_demean_norms(
                df, _sa_regressors, weights=survey_weights, centered=_floored
            )

            suffix = "_dm"
            while any(f"{v}{suffix}" in df.columns for v in variables_to_demean):
                suffix += "_"  # never overwrite a column of the data, such as the unit
            # With covariates, on unbalanced panels the error left by an absolute
            # tolerance can hide that a covariate is tied to the treatment, or move
            # the effect when it nearly is: the projections are repeated on columns
            # of size 1, whatever their units (REGISTRY "Absorbed Fixed Effects"). Without
            # covariates, that error can pass for a standard error on data without noise.
            df_demeaned = _within_transform_util(
                df,
                variables_to_demean,
                unit,
                time,
                suffix=suffix,
                weights=survey_weights,
                rescaled_pass=True,
            )
            # Snap FE-spanned regressors (e.g. a unit-constant covariate) to
            # exact zero so rank handling drops them deterministically.
            snap_absorbed_regressors(
                df_demeaned,
                _sa_regressors,
                _pre_norms,
                absorbed_desc=f"unit '{unit}' and time '{time}' fixed effects",
                group_vars=[unit, time],
                rank_deficient_action=rank_action,
                suffix=suffix,
                weights=survey_weights,
                # Lower in a draw, which should not lose a covariate that the full
                # sample keeps. Rounding alone leaves about 1e-16 of the covariate.
                rel_tol=1e-13 if nan_if_confounded else 1e-10,
                centered_floor=_floored,
            )

            X_cols = [f"{col}{suffix}" for col in interaction_cols]
            if covariates:
                X_cols.extend([f"{cov}{suffix}" for cov in covariates])

            X = df_demeaned[X_cols].values
            y = df_demeaned[f"{outcome}{suffix}"].values
            if cluster_var is not None and cluster_var in df_demeaned.columns:
                cluster_ids = df_demeaned[cluster_var].values
            else:
                cluster_ids = None
            # Absorbed df from the PRE-transform frame. This design carries NO
            # intercept column (coef_offset = 0), so it takes the raw FE rank —
            # equal to the historical `n_units_fe + n_times_fe - 1` on a
            # connected panel, smaller when the incidence graph splits.
            df_adj = absorbed_fe_rank(
                df,
                [unit, time],
                has_intercept_col=False,
                weights=survey_weights,
            )
            # Clustered-CR1 K_reference increment (variance-conventions.md
            # D2): the saturated design has NO intercept column, so the
            # absorbed constant contributes the +1 term. Computed against the
            # SAME cluster array the LinearRegression below uses (SA
            # auto-clusters at unit by default; explicit cluster= otherwise);
            # survey designs replace the CR1 sandwich, so they pass 0.
            if vcov_type == "hc1" and cluster_ids is not None and resolved_survey is None:
                _cr1_k_adj_sa = absorbed_fe_cr1_k_increment(
                    df,
                    [unit, time],
                    cluster_ids,
                    has_intercept_col=False,
                    weights=survey_weights,
                )
            # Interactions occupy columns 0..n_interactions-1 (no intercept)
            coef_offset = 0

        # Conley spatial-HAC arrays, row-aligned to the design X. SA routes
        # conley through the within-transform path (use_full_dummy excludes it),
        # and within_transform preserves row order/count, so coordinates read
        # from `df` (== df_reg, the post-filter frame) align to X's rows.
        if vcov_type == "conley":
            assert self.conley_coords is not None  # guaranteed by _validate_conley_estimator_inputs
            _cl_coords = np.column_stack(
                [
                    df[self.conley_coords[0]].values.astype(np.float64),
                    df[self.conley_coords[1]].values.astype(np.float64),
                ]
            )
            _cl_time = np.asarray(df[time].values)
            _cl_unit = df[unit].values
        else:
            _cl_coords = _cl_time = _cl_unit = None

        cohort_ses: Dict[Tuple[Any, int], float] = {}
        share_fit: Optional[_ShareFit] = None
        if nan_if_confounded:
            # Point estimates only: a variance can be undefined where they are not. The
            # solver refuses more columns than rows, which explicit dummies can have, but
            # leaves redundant columns out; a row of zeros changes no estimate.
            short = max(X.shape[1] - len(X), 0)
            coefficients = solve_ols(
                np.pad(X, ((0, short), (0, 0))),
                np.pad(y, (0, short)),
                return_vcov=False,
                rank_deficient_action=rank_action,
                weights=(
                    None
                    if survey_weights is None
                    else np.pad(survey_weights, (0, short), constant_values=1.0)
                ),
                weight_type=survey_weight_type,
            )[0]
            vcov = np.full((X.shape[1], X.shape[1]), np.nan)
            df_residual = n_clusters = None
        else:
            reg = LinearRegression(
                include_intercept=False,  # Full design already built (with or without intercept)
                cluster_ids=cluster_ids,
                rank_deficient_action=rank_action,
                weights=survey_weights,
                weight_type=survey_weight_type,
                survey_design=resolved_survey,
                vcov_type=vcov_type,
                conley_coords=_cl_coords,
                conley_cutoff_km=self.conley_cutoff_km,
                conley_metric=self.conley_metric,
                conley_kernel=self.conley_kernel,
                conley_time=_cl_time,
                conley_unit=_cl_unit,
                conley_lag_cutoff=self.conley_lag_cutoff,
                # Cells follow the knob: per-cohort-cell t/p/CI resolve through
                # get_inference's ladder under the SAME convention the aggregate
                # layer uses (the D4 fix — one df source per fit).
                df_convention=self.df_convention,
            ).fit(X, y, df_adjustment=df_adj, cluster_k_adjustment=_cr1_k_adj_sa)
            vcov = reg.vcov_
            coefficients = reg.coefficients_
            assert vcov is not None and coefficients is not None
            assert reg.residuals_ is not None
            if keep_share_fit:
                kept = np.isfinite(coefficients)
                column = np.where(kept, np.cumsum(kept) - 1, -1)
                cell = np.full(len(X), -1)
                for j, indicator in enumerate(interaction_data.values()):
                    cell[indicator == 1] = j
                share_fit = _ShareFit(
                    design=X if kept.all() else X[:, kept],
                    residuals=reg.residuals_,
                    cell_column=column[coef_offset : coef_offset + n_interactions],
                    cell=cell,
                    unit=pd.factorize(df[unit])[0],
                    vcov_type=vcov_type,
                    cluster_ids=cluster_ids,
                    cluster_k_adjustment=_cr1_k_adj_sa,
                    survey=resolved_survey,
                    conley=(
                        None
                        if _cl_coords is None or _cl_time is None
                        else _Conley(
                            _cl_coords,
                            _cl_time,
                            float(self.conley_cutoff_km),
                            self.conley_metric,
                            self.conley_kernel,
                        )
                    ),
                )
            df_residual, n_clusters = reg.df_, reg.n_clusters_
            # coef_index_map is 0-based within the interactions block; under
            # full-dummy we shift by +1 to skip the intercept. Cells report
            # only SEs, so warn about zero survey df once at aggregation.
            for key, idx in coef_index_map.items():
                cohort_ses[key] = reg._computed_inference(
                    idx + coef_offset, warn_survey_df=False
                ).se

        cohort_effects: Dict[Tuple[Any, int], float] = {
            key: float(coefficients[idx + coef_offset]) for key, idx in coef_index_map.items()
        }

        # Extract the vcov sub-block for cohort effects only (covariates
        # and FE dummies excluded). Under full-dummy the interactions
        # start at column 1; under within-transform they start at 0.
        vcov_cohort = vcov[
            coef_offset : coef_offset + n_interactions,
            coef_offset : coef_offset + n_interactions,
        ]

        # Unidentified cells are reported as NaN. One that kept a design column
        # has a finite estimate that depends on which columns were omitted, so
        # it is overwritten (with its covariance row and column); one that was
        # omitted has no column and is added here so that pooling sees it.
        if unidentified:
            vcov_cohort = vcov_cohort.copy()
            for key in unidentified:
                cohort_effects[key] = np.nan
                cohort_ses[key] = np.nan
                j = coef_index_map.get(key)
                if j is not None:
                    vcov_cohort[j, :] = np.nan
                    vcov_cohort[:, j] = np.nan

        # In a bootstrap draw a covariate can be collinear with the treatment
        # although it is not in the sample. Leaving it out would estimate the
        # effect without that covariate, which is a different effect.
        if nan_if_confounded and covariates and np.isnan(coefficients).any():
            # The solver sees weighted rows: one without weight separates nothing
            rows = X if obs_weights is None else X * np.sqrt(obs_weights)[:, None]
            confounded = _confounded_columns(rows, coefficients)
            for key, j in coef_index_map.items():
                if confounded[coef_offset + j]:
                    cohort_effects[key] = np.nan

        # In the full sample such an effect is reported, with a warning: its value depends
        # on which of the columns the fit left out.
        confounded = np.zeros(X.shape[1], dtype=bool)
        tied_cells: Tuple[Tuple[Any, int], ...] = ()
        tied_covariates: Tuple[str, ...] = ()
        if not nan_if_confounded and np.isnan(coefficients).any():
            if covariates or vcov_type == "hc2_bm":
                rows = X if obs_weights is None else X * np.sqrt(obs_weights)[:, None]
                combinations = _left_out_combinations(rows, coefficients)
                confounded = combinations.any(axis=1)
                first_cov = coef_offset + n_interactions
                of_cells = combinations[coef_offset:first_cov]
                of_covariates = combinations[first_cov : first_cov + len(covariates or ())]
                both = np.flatnonzero(of_cells.any(axis=0) & of_covariates.any(axis=0))
                tied = set(np.flatnonzero(of_cells[:, both].any(axis=1)))
                tied_cells = tuple(
                    key
                    for key, j in coef_index_map.items()
                    if j in tied and key not in unidentified
                )
                if tied_cells:
                    named = of_covariates[:, both].any(axis=1)
                    tied_covariates = tuple(c for c, t in zip(covariates or (), named) if t)

        # Stash BM contrast-DOF artifacts when hc2_bm — needed by the
        # aggregated inference layer to compute per-event-time and
        # overall-ATT Satterthwaite DOF on user-facing outputs. Under
        # other vcov_type values aggregated inference falls back to the
        # knob-resolved analytical df (G−1 under the default "cluster";
        # residual t under "residual"; z under "normal").
        if vcov_type == "hc2_bm" and not nan_if_confounded:
            # On the columns the fit kept: with one it left out (a covariate that the
            # fixed effects contain, say) X'X is singular and the DOF undefined.
            kept_columns = ~np.isnan(coefficients)
            X_kept = X if kept_columns.all() else X[:, kept_columns]
            bm_artifacts: Optional[
                Tuple[np.ndarray, Optional[np.ndarray], np.ndarray, np.ndarray, np.ndarray]
            ] = (X_kept, cluster_ids, X_kept.T @ X_kept, kept_columns, confounded)
        else:
            bm_artifacts = None

        def moves() -> Dict[Tuple[Any, int], np.ndarray]:
            keys = [key for key in coef_index_map if np.isfinite(cohort_effects[key])]
            at = [coef_offset + coef_index_map[key] for key in keys]
            return dict(zip(keys, moving_outcomes(X, at, coefficients, survey_weights).T))

        fit_stats = _SaturatedFitStats(
            moves=moves if covariates and not nan_if_confounded else None,
            df_residual=df_residual,
            n_clusters=n_clusters,
            covariates=tuple(
                cov
                for j, cov in enumerate(covariates or [])
                if np.isfinite(coefficients[coef_offset + n_interactions + j])
            ),
            share_fit=share_fit,
            tied_cells=tied_cells,
            tied_covariates=tied_covariates,
        )

        return (
            cohort_effects,
            cohort_ses,
            vcov_cohort,
            coef_index_map,
            bm_artifacts,
            fit_stats,
            unidentified,
        )

    def _compute_iw_effects(
        self,
        df: pd.DataFrame,
        unit: str,
        first_treat: str,
        treatment_groups: List[Any],
        rel_periods: List[int],
        cohort_effects: Dict[Tuple[Any, int], float],
        cohort_ses: Dict[Tuple[Any, int], float],
        vcov_cohort: np.ndarray,
        coef_index_map: Dict[Tuple[Any, int], int],
        survey_weight_col: Optional[str] = None,
        fallback_df: Optional[float] = None,
        *,
        rel_col: str = "_rel_time",
    ) -> Tuple[Dict[int, Dict[str, Any]], Dict[int, Dict[Any, float]]]:
        """
        Compute interaction-weighted event study effects.

        β_e = Σ_g w_{g,e} × δ_{g,e}

        where w_{g,e} = n_{g,e} / Σ_g n_{g,e} is the share of observations from cohort g
        at event-time e among all treated observations at that event-time.

        When survey weights are provided, n_{g,e} is the survey-weighted mass
        (sum of weights) rather than raw observation counts, so the estimand
        reflects the survey-weighted cohort composition.

        ``fallback_df`` is the ALREADY-RESOLVED df for the per-row
        ``safe_inference`` calls (the caller resolves survey df first, then
        the ``df_convention`` knob via ``resolve_tail_df``; None → normal
        theory). The bootstrap/replicate refit call sites omit it — their
        p/CI are overridden downstream.

        Returns
        -------
        event_study_effects : dict
            Dictionary mapping relative period to aggregated effect info.
        cohort_weights : dict
            Dictionary mapping relative period to cohort weight dictionary.
        """
        event_study_effects: Dict[int, Dict[str, Any]] = {}
        cohort_weights: Dict[int, Dict[Any, float]] = {}

        # Pre-compute per-event-time observation mass: n_{g,e}
        # With survey weights, use weighted sum; otherwise raw counts.
        treated_mask = df[first_treat] > 0
        if survey_weight_col is not None and survey_weight_col in df.columns:
            event_time_counts = (
                df[treated_mask].groupby([first_treat, rel_col])[survey_weight_col].sum()
            )
        else:
            event_time_counts = df[treated_mask].groupby([first_treat, rel_col]).size()

        for e in rel_periods:
            # Get cohorts that have observations at this relative time
            cohorts_at_e = [g for g in treatment_groups if (g, e) in cohort_effects]

            if not cohorts_at_e:
                continue

            # Compute IW weights: n_{g,e} / Σ_g n_{g,e}
            weights = {}
            total_size = 0
            for g in cohorts_at_e:
                n_g_e = event_time_counts.get((g, e), 0)
                weights[g] = n_g_e
                total_size += n_g_e

            if total_size == 0:
                continue

            # Normalize weights
            for g in weights:
                weights[g] = weights[g] / total_size

            cohort_weights[e] = weights

            # A row that contains an unidentified (NaN) cohort coefficient is
            # not identified either: report it as NaN rather than pooling the
            # remaining cohorts under a silently different estimand.
            if any(not np.isfinite(cohort_effects[(g, e)]) for g in cohorts_at_e):
                nan_t, nan_p, nan_ci = safe_inference(np.nan, np.nan, alpha=self.alpha)
                event_study_effects[e] = {
                    "effect": np.nan,
                    "se": np.nan,
                    "t_stat": nan_t,
                    "p_value": nan_p,
                    "conf_int": nan_ci,
                    "n_groups": len(cohorts_at_e),
                }
                continue

            # Compute weighted average effect
            agg_effect = 0.0
            for g in cohorts_at_e:
                w = weights[g]
                agg_effect += w * cohort_effects[(g, e)]

            # Compute SE using delta method with vcov
            # Var(β_e) = w' Σ w where w is weight vector and Σ is vcov submatrix
            indices = [coef_index_map[(g, e)] for g in cohorts_at_e]
            weight_vec = np.array([weights[g] for g in cohorts_at_e])
            vcov_subset = vcov_cohort[np.ix_(indices, indices)]
            agg_var = float(weight_vec @ vcov_subset @ weight_vec)
            agg_se = np.sqrt(max(agg_var, 0))

            t_stat, p_val, ci = safe_inference(agg_effect, agg_se, alpha=self.alpha, df=fallback_df)

            event_study_effects[e] = {
                "effect": agg_effect,
                "se": agg_se,
                "t_stat": t_stat,
                "p_value": p_val,
                "conf_int": ci,
                "n_groups": len(cohorts_at_e),
            }

        return event_study_effects, cohort_weights

    @overload
    def _compute_overall_att(
        self,
        df: pd.DataFrame,
        first_treat: str,
        event_study_effects: Dict[int, Dict[str, Any]],
        cohort_effects: Dict[Tuple[Any, int], float],
        cohort_weights: Dict[int, Dict[Any, float]],
        vcov_cohort: np.ndarray,
        coef_index_map: Dict[Tuple[Any, int], int],
        survey_weight_col: Optional[str] = None,
        return_overall_weights: Literal[False] = False,
        *,
        rel_col: str = "_rel_time",
    ) -> Tuple[float, float]: ...

    @overload
    def _compute_overall_att(
        self,
        df: pd.DataFrame,
        first_treat: str,
        event_study_effects: Dict[int, Dict[str, Any]],
        cohort_effects: Dict[Tuple[Any, int], float],
        cohort_weights: Dict[int, Dict[Any, float]],
        vcov_cohort: np.ndarray,
        coef_index_map: Dict[Tuple[Any, int], int],
        survey_weight_col: Optional[str] = None,
        *,
        return_overall_weights: Literal[True],
        rel_col: str = "_rel_time",
    ) -> Tuple[float, float, Optional[Dict[Tuple[Any, int], float]]]: ...

    def _compute_overall_att(
        self,
        df: pd.DataFrame,
        first_treat: str,
        event_study_effects: Dict[int, Dict[str, Any]],
        cohort_effects: Dict[Tuple[Any, int], float],
        cohort_weights: Dict[int, Dict[Any, float]],
        vcov_cohort: np.ndarray,
        coef_index_map: Dict[Tuple[Any, int], int],
        survey_weight_col: Optional[str] = None,
        return_overall_weights: bool = False,
        *,
        rel_col: str = "_rel_time",
    ) -> Union[
        Tuple[float, float],
        Tuple[float, float, Optional[Dict[Tuple[Any, int], float]]],
    ]:
        """
        Compute overall ATT as weighted average of post-treatment effects.

        When survey weights are provided, the per-period weights use
        survey-weighted mass rather than raw observation counts.

        Returns (att, se) tuple. When ``return_overall_weights=True``,
        the returned tuple is extended to (att, se, overall_weights_by_coef)
        where the dict maps (g, e) → weight in the overall ATT
        contrast (i.e. ``c[full_idx(g,e)] = period_weight × cohort_weight``).
        Used by the analytical hc2_bm path to build Bell-McCaffrey
        contrast DOFs for the user-facing aggregated inference. The dict
        is ``None`` when the simplified-variance fallback path was taken.
        """
        post_effects = [(e, eff) for e, eff in event_study_effects.items() if e >= 0]

        if not post_effects:
            if return_overall_weights:
                return np.nan, np.nan, None
            return np.nan, np.nan

        # Weight by (survey-weighted) mass of treated observations at each relative time
        post_weights = []
        post_estimates = []

        for e, eff in post_effects:
            mask = (df[rel_col] == e) & (df[first_treat] > 0)
            if survey_weight_col is not None and survey_weight_col in df.columns:
                # No floor for survey weights — valid masses can be < 1
                n_at_e = df.loc[mask, survey_weight_col].sum()
                post_weights.append(n_at_e if n_at_e > 0 else 0.0)
            else:
                n_at_e = len(df[mask])
                post_weights.append(max(n_at_e, 1))
            post_estimates.append(eff["effect"])

        post_weights_arr = np.array(post_weights, dtype=float)
        post_weights_arr = post_weights_arr / post_weights_arr.sum()

        overall_att = float(np.sum(post_weights_arr * np.array(post_estimates)))
        if not np.isfinite(overall_att):
            # A post-treatment row is unidentified (NaN): the overall ATT and
            # its SE are undefined together.
            if return_overall_weights:
                return np.nan, np.nan, None
            return np.nan, np.nan

        # Compute SE using delta method
        # Need to trace back through the full weighting scheme
        # ATT = Σ_e w_e × β_e = Σ_e w_e × Σ_g w_{g,e} × δ_{g,e}
        # Collect all (g, e) pairs and their overall weights
        overall_weights_by_coef: Dict[Tuple[Any, int], float] = {}

        for i, (e, _) in enumerate(post_effects):
            period_weight = post_weights_arr[i]
            if e in cohort_weights:
                for g, cw in cohort_weights[e].items():
                    key = (g, e)
                    if key in coef_index_map:
                        if key not in overall_weights_by_coef:
                            overall_weights_by_coef[key] = 0.0
                        overall_weights_by_coef[key] += period_weight * cw

        if not overall_weights_by_coef:
            # Fallback to simplified variance that ignores covariances between periods
            warnings.warn(
                "Could not construct full weight vector for overall ATT SE. "
                "Using simplified variance that ignores covariances between periods.",
                UserWarning,
                stacklevel=2,
            )
            overall_var = float(
                np.sum(
                    (post_weights_arr**2) * np.array([eff["se"] ** 2 for _, eff in post_effects])
                )
            )
            if return_overall_weights:
                return overall_att, np.sqrt(overall_var), None
            return overall_att, np.sqrt(overall_var)

        # Build full weight vector and compute variance
        indices = [coef_index_map[key] for key in overall_weights_by_coef.keys()]
        weight_vec = np.array(list(overall_weights_by_coef.values()))
        vcov_subset = vcov_cohort[np.ix_(indices, indices)]
        overall_var = float(weight_vec @ vcov_subset @ weight_vec)
        overall_se = np.sqrt(max(overall_var, 0))

        if return_overall_weights:
            return overall_att, overall_se, overall_weights_by_coef
        return overall_att, overall_se

    def _refit_draw(
        self,
        df_b: pd.DataFrame,
        weight_col: Optional[str],
        *,
        outcome: str,
        unit: str,
        time: str,
        first_treat: str,
        treatment_groups: List[Any],
        rel_periods_to_estimate: List[int],
        covariates: Optional[List[str]],
        survey_weight_type: str,
        rel_col: str = "_rel_time",
        keep_cells: bool = False,
    ) -> _Draw:
        """Re-estimate on one bootstrap draw, or on the sample without one cluster.

        An event time absent from the draw is absent from the result; the overall
        ATT weights event times by their treated observations, so it is unaffected.
        """
        weights = None if weight_col is None else df_b[weight_col].to_numpy()
        _require_both_arms(df_b, first_treat, weights)
        cohort_effects, cohort_ses, vcov, coef_map, _, _, _ = self._fit_saturated_regression(
            df_b,
            outcome,
            unit,
            time,
            first_treat,
            treatment_groups,
            rel_periods_to_estimate,
            covariates,
            # Only the point estimates are used: no clusters and no variance.
            None,
            survey_weights=weights,
            survey_weight_type=survey_weight_type,
            resolved_survey=None,  # the draw carries its own weights
            # Conley needs coordinates and changes the variance only
            vcov_type="hc1" if self.vcov_type == "conley" else self.vcov_type,
            nan_if_confounded=True,
            rel_col=rel_col,
        )
        event_study, cohort_weights = self._compute_iw_effects(
            df_b,
            unit,
            first_treat,
            treatment_groups,
            rel_periods_to_estimate,
            cohort_effects,
            cohort_ses,
            vcov,
            coef_map,
            survey_weight_col=weight_col,
            rel_col=rel_col,
        )
        overall, _ = self._compute_overall_att(
            df_b,
            first_treat,
            event_study,
            cohort_effects,
            cohort_weights,
            vcov,
            coef_map,
            survey_weight_col=weight_col,
            rel_col=rel_col,
        )
        return _Draw(
            {e: row["effect"] for e, row in event_study.items()},
            overall,
            cohort_effects if keep_cells else {},  # a bootstrap keeps every draw
        )

    @staticmethod
    def _warn_one_cluster(
        by_level: Dict[Any, Set[Optional[int]]], n_cells: int, n_by_count: Dict[str, int]
    ) -> None:
        """One warning for the event times and overall ATT (by cluster column) and the cells.

        ``n_cells`` cannot be estimated without some cluster, and ``n_by_count`` others have a
        side with fewer than two PSUs that the variance uses, or that could not be counted.
        """
        parts = []
        told: Set[Optional[int]] = set()
        for level, lost in by_level.items():
            withheld = lost - told
            told |= lost
            periods = ", ".join(str(e) for e in sorted(e for e in withheld if e is not None))
            named = [f"event time(s) {periods}"] if periods else []
            if None in withheld:
                named.append("the overall ATT")
            if named and level == LEVEL_IN_VARIANCE:
                parts.append(
                    f"One side of {' and '.join(named)} rests on a single {level}, so the data do "
                    "not show how that side varies. The standard errors, p-values and "
                    "confidence intervals are NaN; the estimates are unaffected."
                )
            elif named and level == NOT_COUNTED:
                parts.append(
                    f"The PSUs on the sides of {' and '.join(named)} could not be counted, because "
                    f"{WHY_NOT_COUNTED}. The standard errors, p-values and confidence intervals "
                    "are NaN; the estimates are unaffected."
                )
            elif named:
                parts.append(
                    f"Without one of the {level!r} clusters, {' and '.join(named)} cannot be "
                    "estimated, so the data do not show how that part of the comparison varies "
                    "between clusters. Their standard errors, p-values and confidence "
                    "intervals are NaN; the estimates are unaffected."
                )
        if n_cells:
            parts.append(
                f"The standard errors of {n_cells} cohort_effects cell(s) are NaN because the "
                "cell cannot be estimated without one cluster or unit."
            )
        reasons = {
            LEVEL_IN_VARIANCE: f"one side of the cell rests on a single {LEVEL_IN_VARIANCE}",
            NOT_COUNTED: f"its PSUs could not be counted ({WHY_NOT_COUNTED})",
        }
        for level, n in n_by_count.items():
            if n:
                parts.append(
                    f"The standard errors of {n} cohort_effects cell(s) are NaN because "
                    f"{reasons[level]}."
                )
        if parts:
            warnings.warn(
                " ".join(parts),
                UserWarning,
                stacklevel=stacklevel_outside_package(),
            )

    def _rest_on_one_cluster(
        self,
        df: pd.DataFrame,
        clusters: np.ndarray,
        status: Optional[np.ndarray],
        weights: Optional[np.ndarray],
        cells: Dict[Tuple[Any, int], float],
        original: Dict[Optional[int], float],
        *,
        unit: str,
        time: str,
        first_treat: str,
        covariates: List[str],
        rel_col: str,
        drop_left_out: bool = False,
        **refit: Any,
    ) -> Tuple[
        Set[Optional[int]],
        Set[Tuple[Any, int]],
        Set[Optional[int]],
        Set[Tuple[Any, int]],
        Set[Optional[int]],
    ]:
        """Event times (``None``: the overall ATT) and cells that need some cluster.

        The data then do not show how that side of the comparison varies between
        clusters, whatever the variance estimator: the regression fits what the cluster
        alone identifies exactly. In a survey fit a cluster without sampling variance does
        not count. The search runs twice if the variance leaves out others
        (``status``, ``survey.variance_status``): with them, and (``drop_left_out``) without them.
        What only the second search finds comes next: the variance uses a single cluster for
        it, or none, but the data would identify it without that one. Last come the event
        times that need clusters which the variance leaves out.
        ``clusters`` are codes 0, 1, ... by row, ``cells`` holds the coefficient of each
        (cohort, event time) pair, and ``original`` the pooled estimates. Only
        rows with a positive weight count. A cohort may leave with a cluster: the pooled
        estimate then rests on the other cohorts.
        """
        used = np.ones(len(df), dtype=bool) if weights is None else np.asarray(weights) > 0
        lost: Set[Optional[int]] = set()
        lost_cells: Set[Tuple[Any, int]] = set()
        gone: Set[Optional[int]] = set()
        from diff_diff.survey import LEFT_OUT, SAMPLED

        status = np.full(len(df), SAMPLED) if status is None else status
        left_out = used & (status == LEFT_OUT)
        if drop_left_out:
            used = used & ~left_out
        rows = df[used]
        # Without never-treated (or treated) units there is no estimate, even where
        # untreated rows of later cohorts would keep every coefficient.
        treated = rows[first_treat].to_numpy() > 0
        needed: List[int] = []
        if treated.any() and not treated.all():
            keys = pd.MultiIndex.from_arrays([rows[first_treat], rows[rel_col]])
            needed = _clusters_an_estimate_may_need(
                pd.factorize(rows[unit])[0],
                pd.factorize(rows[time], sort=True)[0],
                pd.MultiIndex.from_tuples(list(cells)).get_indexer(keys),
                clusters[used],
                rows[covariates].to_numpy(dtype=float) if covariates else None,
            )
        for arm in (treated, ~treated):
            alone = np.unique(clusters[used][arm])
            if len(alone) == 1:
                needed = sorted({*needed, int(alone[0])})
        wt_name = None
        if weights is not None:
            wt_name = _unused_name("_weight", df)
            rows = rows.assign(**{wt_name: np.asarray(weights, dtype=float)[used]})
        sampled = np.bincount(clusters[used], weights=status[used] == SAMPLED) > 0
        needed = [k for k in needed if sampled[k]]
        if drop_left_out:
            needed.append(-1)  # without only those that the variance leaves out
        for k in needed:
            try:
                without = self._refit_draw(
                    rows[clusters[used] != k].reset_index(drop=True),
                    wt_name,
                    unit=unit,
                    time=time,
                    first_treat=first_treat,
                    covariates=covariates,
                    survey_weight_type="pweight",
                    rel_col=rel_col,
                    keep_cells=True,
                    **refit,
                )
            except _NothingToEstimate:
                without = _Draw()
            gone = {
                e
                for e, effect in original.items()
                if np.isfinite(effect) and not np.isfinite(without.value(e))
            }
            lost |= gone
            lost_cells |= {
                cell
                for cell, effect in cells.items()
                if np.isfinite(effect) and not np.isfinite(without.cells.get(cell, np.nan))
            }
        if left_out.any() and not drop_left_out:
            more, more_cells, _, _, none = self._rest_on_one_cluster(
                df,
                clusters,
                status,
                weights,
                cells,
                original,
                unit=unit,
                time=time,
                first_treat=first_treat,
                covariates=covariates,
                rel_col=rel_col,
                drop_left_out=True,
                **refit,
            )
            return lost, lost_cells, more - lost, more_cells - lost_cells, none
        return lost, lost_cells, set(), set(), gone if drop_left_out else set()

    @staticmethod
    def _too_few_psus(
        df: pd.DataFrame,
        clusters: np.ndarray,
        status: np.ndarray,
        weights: Optional[np.ndarray],
        cells: Dict[Tuple[Any, int], float],
        original: Dict[Optional[int], float],
        moves: Optional[Callable[[], Dict[Tuple[Any, int], np.ndarray]]] = None,
        *,
        unit: str,
        time: str,
        first_treat: str,
        rel_col: str,
    ) -> List[Tuple[str, Set[Optional[int]], Set[Tuple[Any, int]], Set[Optional[int]]]]:
        """The estimates, and the cells, with fewer than two PSUs on a side that the variance
        uses (``LEVEL_IN_VARIANCE``), and those of which the PSUs are ``NOT_COUNTED``. Last
        come the estimates among them that do not have exactly one such PSU there.

        The other PSUs of the side identify the estimate, so no refit shows it.
        """
        sides = LoneSides(
            df[first_treat].to_numpy() > 0,
            {"sampled cluster (PSU)": clusters},
            weights=weights,
            unit_effects=df[unit].to_numpy(),
            status=status,
        )
        if sides.counts_all:
            return []
        cohort, when = df[first_treat].to_numpy(), df[time].to_numpy()
        names = list(cells)
        of_cell = pd.MultiIndex.from_tuples(names).get_indexer(
            pd.MultiIndex.from_arrays([cohort, df[rel_col].to_numpy()])
        )
        # Within a cohort the event time says the period
        used = sides.used & (of_cell >= 0)
        cell_of_row, period_of_row = of_cell[used], when[used]
        period = {
            names[cell]: period_of_row[row]
            for cell, row in zip(*np.unique(cell_of_row, return_index=True))
            if np.isfinite(cells[names[cell]])
        }
        by_cell = None if moves is None else moves()
        counts = sides.saturated(
            cohort,
            when,
            of_cell >= 0,
            None if by_cell is None else {(g, period[g, e]): by_cell[g, e] for g, e in period},
        )

        def side_of(members: List[Tuple[Any, int]]) -> Tuple[Optional[str], bool]:
            side = counts.side_of([(g, period[g, e]) for g, e in members]) if members else None
            return (None, True) if side is None else (side.level, side.one)

        of_estimates = {
            of: side_of([(g, e) for g, e in period if (e >= 0 if of is None else e == of)])
            for of, effect in original.items()
            if np.isfinite(effect)
        }
        of_cells = {cell: side_of([cell]) for cell in period}
        return [
            (
                level,
                {of for of, (found, _) in of_estimates.items() if found == level},
                {cell for cell, (found, _) in of_cells.items() if found == level},
                {of for of, (found, one) in of_estimates.items() if found == level and not one},
            )
            for level in (LEVEL_IN_VARIANCE, NOT_COUNTED)
        ]

    def _summarize_draws(
        self,
        estimates: List[_Draw],
        original_event_study: Dict[int, Dict[str, Any]],
        original_overall_att: float,
        weight_type: str,
        withheld: AbstractSet[Optional[int]],
        outcomes: np.ndarray,
    ) -> SABootstrapResults:
        """Bootstrap inference from the draws, NaN for the estimates in ``withheld``.

        ``outcomes``, those of the rows with a positive weight, give the size of rounding
        in the draws. ``fit()`` withholds the standard errors at that level.
        """
        scale = RoundingScreen(outcome_scale([outcomes])).scale
        stats: Dict[Optional[int], Tuple[float, Tuple[float, float], float]] = {}
        distributions: Dict[Optional[int], np.ndarray] = {}
        rel_periods = sorted(original_event_study)
        for e in [*rel_periods, None]:  # None is the overall ATT
            original = original_overall_att if e is None else original_event_study[e]["effect"]
            values = np.array([draw.value(e) for draw in estimates], dtype=float)
            distributions[e] = values
            if e in withheld:
                stats[e] = (np.nan, (np.nan, np.nan), np.nan)
            else:
                stats[e] = compute_effect_bootstrap_stats(
                    original,
                    values,
                    alpha=self.alpha,
                    context="overall ATT" if e is None else f"event study e={e}",
                    scale=scale,
                )
        return SABootstrapResults(
            n_bootstrap=self.n_bootstrap,
            weight_type=weight_type,
            alpha=self.alpha,
            overall_att_se=stats[None][0],
            overall_att_ci=stats[None][1],
            overall_att_p_value=stats[None][2],
            event_study_ses={e: stats[e][0] for e in rel_periods},
            event_study_cis={e: stats[e][1] for e in rel_periods},
            event_study_p_values={e: stats[e][2] for e in rel_periods},
            bootstrap_distribution=distributions[None],
        )

    def _run_bootstrap(
        self,
        df: pd.DataFrame,
        outcome: str,
        unit: str,
        time: str,
        first_treat: str,
        treatment_groups: List[Any],
        rel_periods_to_estimate: List[int],
        covariates: Optional[List[str]],
        cluster_var: Optional[str],
        original_event_study: Dict[int, Dict[str, Any]],
        original_overall_att: float,
        resolved_survey: Optional["ResolvedSurveyDesign"] = None,
        survey_weights: Optional[np.ndarray] = None,
        survey_weight_type: str = "pweight",
        survey_weight_col: Optional[str] = None,
        use_rao_wu: bool = False,
        withheld: AbstractSet[Optional[int]] = frozenset(),
        *,
        rel_col: str = "_rel_time",
    ) -> SABootstrapResults:
        """
        Run bootstrap for inference.

        When use_rao_wu is True (survey design with explicit strata/PSU/FPC, or
        frequency weights whose copies are sampled one by one),
        uses Rao-Wu rescaled bootstrap (weight perturbation). Otherwise, uses
        pairs bootstrap (resampling units, or the clusters the caller named,
        with replacement). The estimates in ``withheld`` (event times, ``None`` for the
        overall ATT) get NaN inference.
        """
        if self.n_bootstrap < 50:
            warnings.warn(
                f"n_bootstrap={self.n_bootstrap} is low. Consider n_bootstrap >= 199 "
                "for reliable inference.",
                UserWarning,
                stacklevel=3,
            )

        rng = np.random.default_rng(self.seed)

        if use_rao_wu:
            return self._run_rao_wu_bootstrap(
                df=df,
                outcome=outcome,
                unit=unit,
                time=time,
                first_treat=first_treat,
                treatment_groups=treatment_groups,
                rel_periods_to_estimate=rel_periods_to_estimate,
                covariates=covariates,
                original_event_study=original_event_study,
                original_overall_att=original_overall_att,
                resolved_survey=resolved_survey,
                survey_weight_type=survey_weight_type,
                rng=rng,
                withheld=withheld,
                rel_col=rel_col,
            )

        # --- Pairs bootstrap (non-survey or weights-only survey) ---

        # What is drawn: the clusters the caller named, in label order (so that
        # row order does not matter), else the units, in order of appearance.
        # Row POSITIONS, not index labels: `df` may carry any index (a filtered
        # user frame, or one with an excluded cohort), and `.iloc` below is
        # positional.
        block = unit if cluster_var is None else cluster_var
        block_codes, blocks = pd.factorize(df[block], sort=block != unit)
        n_blocks = len(blocks)
        block_rows = [np.flatnonzero(block_codes == k) for k in range(n_blocks)]
        unit_codes, unit_labels = pd.factorize(df[unit])
        copy_id = _unused_name("_unit_copy", df)

        def estimate(drawn_blocks: np.ndarray) -> _Draw:
            rows = [block_rows[k] for k in drawn_blocks]
            boot_indices = np.concatenate(rows)
            df_b = df.iloc[boot_indices].copy()
            # Every copy of a unit is a unit of its own. The caller's column stays:
            # it may also hold the weights.
            copy = np.repeat(np.arange(len(rows)), [len(r) for r in rows])
            df_b[copy_id] = copy * len(unit_labels) + unit_codes[boot_indices]
            return self._refit_draw(
                df_b,
                survey_weight_col if survey_weight_col in df_b.columns else None,
                outcome=outcome,
                unit=copy_id,
                time=time,
                first_treat=first_treat,
                treatment_groups=treatment_groups,
                rel_periods_to_estimate=rel_periods_to_estimate,
                covariates=covariates,
                survey_weight_type=survey_weight_type,
                rel_col=rel_col,
            )

        estimates: List[_Draw] = []
        for b in range(self.n_bootstrap):
            # Resample units or clusters with replacement (pairs bootstrap)
            drawn_blocks = rng.choice(n_blocks, size=n_blocks, replace=True)
            try:
                estimates.append(estimate(drawn_blocks))
            except (ValueError, np.linalg.LinAlgError) as exc:
                estimates.append(_Draw())
                _warn_failed_draw(b, exc)

        return self._summarize_draws(
            estimates,
            original_event_study,
            original_overall_att,
            "pairs",
            withheld,
            df[outcome].to_numpy()[... if survey_weights is None else survey_weights > 0],
        )

    def _run_rao_wu_bootstrap(
        self,
        df: pd.DataFrame,
        outcome: str,
        unit: str,
        time: str,
        first_treat: str,
        treatment_groups: List[Any],
        rel_periods_to_estimate: List[int],
        covariates: Optional[List[str]],
        original_event_study: Dict[int, Dict[str, Any]],
        original_overall_att: float,
        resolved_survey: "ResolvedSurveyDesign",
        survey_weight_type: str,
        rng: np.random.Generator,
        withheld: AbstractSet[Optional[int]] = frozenset(),
        *,
        rel_col: str = "_rel_time",
    ) -> SABootstrapResults:
        """
        Run Rao-Wu rescaled bootstrap for survey-aware inference.

        Instead of physically resampling units, each iteration generates
        rescaled observation weights (Rao, Wu & Yue 1992, Eq. 3.4; with an FPC
        also the factor of Rao & Wu 1984, Eq. 4.1).
        The rescaled weights feed into the existing WLS regression path.
        """
        from diff_diff.bootstrap_utils import generate_rao_wu_weights
        from diff_diff.survey import _warn_lonely_implicit_psu

        # Column name for rescaled weights in the bootstrap DataFrame
        _rw_col = _unused_name("__rw_boot_weight", df)

        all_units = df[unit].unique()
        unit_resolved, drawn, fixed = _unit_level_design(df[unit], resolved_survey)
        unit_weights = resolved_survey.weights[~df[unit].duplicated().to_numpy()].astype(np.float64)
        # user -> fit -> _run_bootstrap -> this method
        if drawn.any():
            _warn_lonely_implicit_psu(unit_resolved, stacklevel=6)

        # Build unit -> row indices mapping for expanding unit-level weights
        # Row POSITIONS (see the pairs path): `boot_weights[idx]` is positional.
        _unit_arr = df[unit].values
        unit_to_rows = {u: np.flatnonzero(_unit_arr == u) for u in all_units}
        unit_order = {u: i for i, u in enumerate(all_units)}

        def estimate(unit_boot_weights: np.ndarray) -> _Draw:
            # Expand unit-level weights to observation level
            boot_weights = np.empty(len(df), dtype=np.float64)
            for u, idx in unit_to_rows.items():
                boot_weights[idx] = unit_boot_weights[unit_order[u]]

            # Drop observations with zero weight (without an FPC, PSUs not
            # drawn in this iteration) to avoid NaN/Inf in within-transformation.
            positive_mask = boot_weights > 0
            if positive_mask.sum() < 2:
                # Too few observations with positive weight
                raise ValueError("Rao-Wu iteration produced < 2 positive weights")
            df_b = df[positive_mask].reset_index(drop=True)
            df_b[_rw_col] = boot_weights[positive_mask]
            return self._refit_draw(
                df_b,
                _rw_col,
                outcome=outcome,
                unit=unit,
                time=time,
                first_treat=first_treat,
                treatment_groups=treatment_groups,
                rel_periods_to_estimate=rel_periods_to_estimate,
                covariates=covariates,
                # Rescaled frequency weights are not counts, which "fweight" requires.
                # The refit is read for its coefficients, and those are the same.
                survey_weight_type=(
                    "pweight" if survey_weight_type == "fweight" else survey_weight_type
                ),
                rel_col=rel_col,
            )

        estimates: List[_Draw] = []
        for b in range(self.n_bootstrap):
            try:
                # Generate Rao-Wu rescaled weights at unit level
                unit_boot_weights = unit_weights.copy()
                if drawn.any():
                    resampled = generate_rao_wu_weights(unit_resolved, rng)
                    unit_boot_weights[drawn] *= fixed
                    unit_boot_weights[drawn] += (1.0 - fixed) * resampled
                estimates.append(estimate(unit_boot_weights))
            except (ValueError, np.linalg.LinAlgError) as exc:
                estimates.append(_Draw())
                _warn_failed_draw(b, exc)

        return self._summarize_draws(
            estimates,
            original_event_study,
            original_overall_att,
            "rao_wu",
            withheld,
            df[outcome].to_numpy()[resolved_survey.weights > 0],
        )

    # get_params/set_params come from BaseEstimator.
    _DERIVED_CONFIG_ATTRS = ("_vcov_type_explicit",)

    def summary(self) -> str:
        """Get summary of estimation results."""
        if not self.is_fitted_:
            raise RuntimeError("Model must be fitted before calling summary()")
        assert self.results_ is not None
        return self.results_.summary()

    def print_summary(self) -> None:
        """Print summary to stdout."""
        print(self.summary())
