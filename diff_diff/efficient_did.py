"""
Efficient Difference-in-Differences estimator.

Implements the ATT estimator from Chen, Sant'Anna & Xie (2025).
Without covariates, achieves the semiparametric efficiency bound via
closed-form within-group covariances.  With covariates, uses a doubly
robust path with sieve outcome regressions, sieve propensity ratios, and
kernel-smoothed conditional Omega*(X) (see class docstring for details).

Under PT-All the model is overidentified and EDiD exploits this for
tighter inference; under PT-Post it reduces to the standard
single-baseline estimator (Callaway-Sant'Anna).

The variance machinery is purely influence-function-based: per-unit EIF
values aggregate via ``sqrt(mean(EIF**2)/n)`` (unclustered, HC1-style),
Liang-Zeger CR1 on cluster-aggregated EIF (under ``cluster=``), or
Taylor Series Linearization on the combined IF (under ``survey_design=``).
Because the per-unit EIF aggregation has no equivalent single design
matrix, analytical-sandwich families ``{classical, hc2, hc2_bm}`` cannot
be defined and the ``vcov_type`` input contract is permanently narrow to
``{"hc1"}`` — see ``docs/methodology/REGISTRY.md`` "IF-based variance
estimators vs analytical-sandwich estimators" for the structural rationale.
"""

import warnings
from functools import partial
from typing import TYPE_CHECKING, Any, Dict, Iterable, List, Optional, Set, Tuple

import numpy as np
import pandas as pd

from diff_diff import _input_boundary
from diff_diff._base import BaseEstimator
from diff_diff._working_names import _unused_name
from diff_diff.aggregation import (
    AggregationKit,
    BootstrapReplaySpec,
    replay_multiplier_scheme,
)
from diff_diff.efficient_did_aggregation import (
    EstimatedWeights,
    _cluster_aggregate,
    _compute_se_from_eif,
    _EfficientAggregationMixin,
    _label,
    sampling_blocks,
)
from diff_diff.efficient_did_bootstrap import (
    EDiDBootstrapResults,
    EfficientDiDBootstrapMixin,
    bootstrap_design,
)
from diff_diff.fit_ledger import _user_helper

if TYPE_CHECKING:
    from diff_diff.survey import ResolvedSurveyDesign
from diff_diff.efficient_did_covariates import (
    OMEGA_RIDGE_DEFAULT,
    _silverman_bandwidth,
    compute_conditional_cells_tiled,
    compute_eif_cov,
    compute_generated_outcomes_cov,
    compute_omega_star_conditional,
    compute_per_unit_weights,
    estimate_inverse_propensity_sieve,
    estimate_outcome_regression,
    estimate_propensity_ratio_sieve,
    leave_out_ridge,
    treated_scale_vector,
)
from diff_diff.efficient_did_results import EfficientDiDResults, HausmanPretestResult
from diff_diff.efficient_did_weights import (
    LeaveOutScores,
    OutcomeChanges,
    _omega_star_nocov_gram,
    compute_efficient_weights,
    compute_eif_nocov,
    compute_generated_outcomes_nocov,
    compute_omega_star_nocov,
    covariance_weights,
    enumerate_valid_triples,
    omega_zero_floor,
)
from diff_diff.utils import (
    ROUNDING_SE_RTOL,
    ClusterArg,
    outcome_scale,
    rounding_screen_off,
    safe_inference,
    stacklevel_outside_package,
    validate_anticipation,
    validate_cluster,
    validate_n_bootstrap,
)

# Re-export for convenience
__all__ = ["EfficientDiD", "EfficientDiDResults", "EDiDBootstrapResults"]


#: Fewest independent units in a group of a PT-All fit for which ``fit()`` does not warn.
#: From the coverage simulations in REGISTRY.md.
_FEW_UNITS = 10


#: Treated units (or clusters) per cohort and event time below which the Hausman pretest
#: warns: a library rule from simulations (REGISTRY.md, EfficientDiD, "Hausman pretest").
_HAUSMAN_UNITS_PER_CONTRAST = 5


def _warn_few_units(
    groups: Iterable[float],
    cohort_masks: Dict[float, np.ndarray],
    blocks: np.ndarray,
    unit_weights: Optional[np.ndarray],
    lone_units_checked: bool,
    copies: Optional[np.ndarray] = None,
) -> None:
    """Name the group with the fewest units behind the estimated weights, if it is small.

    The size is the effective number ``(sum_b W_b)**2 / sum_b W_b**2`` over the units or,
    where the design has them, clusters or PSUs, with total weights ``W_b``. Frequency
    weights without a PSU count each of a unit's ``copies``.
    """
    weights = np.ones(len(blocks)) if unit_weights is None else unit_weights
    sizes: Dict[float, Tuple[float, int]] = {}
    for g in groups:
        mask = cohort_masks[g]
        totals = np.bincount(blocks[mask], weights=weights[mask])
        number = np.ones(len(totals))
        if copies is not None:  # each unit is a block of its own
            number[blocks[mask]] = copies[mask]
        totals, number = totals[totals > 0], number[totals > 0]
        # A group of one has a warning of its own. With replicate weights, that one
        # only looks at treated cohorts and ignores weights.
        named = lone_units_checked or (np.isfinite(g) and np.count_nonzero(mask) == 1)
        if len(totals) > 1 or (len(totals) == 1 and not named):
            effective = float(totals.sum() ** 2 / np.sum(totals**2 / number))
            sizes[g] = effective, int(number.sum())
    if not sizes:
        return
    g = min(sizes, key=lambda group: sizes[group][0])
    effective, count = sizes[g]
    if effective < _FEW_UNITS - 1e-9:
        kind = "unit" if len(np.unique(blocks)) == len(blocks) else "cluster"
        size = f"only {count} {kind}" + ("s" if count != 1 else "")
        if effective < count - 0.05:
            size += f", so unequal in size or weight that they count as {effective:.1f},"
        group_name = "the control group" if np.isinf(g) else f"cohort {_label(g)}"
        advice = 'pt_assumption="post" estimates no weights.'
        if count == 1 and np.isinf(g):
            advice = "With one they are too small whatever the assumption."
        warnings.warn(
            f"EfficientDiD PT-All estimates the weights of its moments with {size} in "
            f"{group_name}. Standard errors can be too small with fewer than {_FEW_UNITS}, "
            f"also with the bootstrap. {advice}",
            UserWarning,
            stacklevel=stacklevel_outside_package(),
        )


def _validate_and_build_cluster_mapping(
    df: pd.DataFrame,
    unit: str,
    cluster: str,
    all_units: list,
) -> Tuple[np.ndarray, int]:
    """Validate cluster column and build unit-to-cluster-index mapping.

    Checks: column exists, no NaN, per-unit constancy, >= 2 clusters.
    Returns (cluster_indices, n_clusters).
    """
    if cluster not in df.columns:
        raise ValueError(f"Cluster column '{cluster}' not found in data.")
    if df[cluster].isna().any():
        raise ValueError(f"Cluster column '{cluster}' contains missing values.")
    cluster_by_unit = df.groupby(unit)[cluster]
    if (cluster_by_unit.nunique() > 1).any():
        raise ValueError(
            f"Cluster column '{cluster}' varies within unit. "
            "Cluster assignment must be constant per unit."
        )
    cluster_col = cluster_by_unit.first().reindex(all_units).values
    unique_clusters = np.unique(cluster_col)
    n_clusters = len(unique_clusters)
    if n_clusters < 2:
        raise ValueError(f"Need at least 2 clusters for cluster-robust SEs, got {n_clusters}.")
    cluster_to_idx = {c: i for i, c in enumerate(unique_clusters)}
    indices = np.array([cluster_to_idx[c] for c in cluster_col])
    return indices, n_clusters


def _build_edid_aggregation_kit(
    eif_by_gt: Dict[Tuple[Any, Any], np.ndarray],
    group_time_effects: Dict[Tuple[Any, Any], Dict[str, Any]],
    treatment_groups: List[Any],
    time_periods: List[Any],
    pt_assumption: str,
    n_units_total: int,
    n_units: int,
    cohort_fractions: Dict[float, float],
    unit_cohorts: np.ndarray,
    cluster_indices: Optional[np.ndarray],
    n_clusters: Optional[int],
    unit_level_weights: Optional[np.ndarray],
    resolved_survey_unit: Optional["ResolvedSurveyDesign"],
    df_survey: Optional[float],
    df_overall: Optional[float],
    estimated_weights: Optional[EstimatedWeights],
    alpha: float,
    anticipation: int,
    bootstrap_results: Optional[EDiDBootstrapResults] = None,
) -> Optional[AggregationKit]:
    """Bundle the retained EIF payload + bookkeeping for post-fit aggregate().

    Reference bundling only — zero array copies, zero extra computation, so
    plain-fit timing is unchanged; the dominant memory payload is the
    per-(g,t) EIF dict, O(n_units x n_gt) (full enumeration in the
    ``docs/methodology/REGISTRY.md`` EfficientDiD M-023 Note).

    ``df_survey`` is the post-overall snapshot captured in ``fit()``
    immediately after the overall inference - the kit's named seed for
    every post-fit recompute (``results.aggregate('event_study' |
    'group')``).  Since 4.0 no fit-time aggregation runs after it, so the
    snapshot equals a fit-end read of ``estimator._survey_df``; it is
    still captured by name so the post-fit route seeds from an explicit
    value rather than from estimator state.
    """
    if not eif_by_gt:
        # Unreachable after fit()'s empty-effects raise; kept for the CS
        # guard shape (a kit with nothing to re-aggregate is not attached).
        return None
    # STATE-ONLY replay carrier (the CS contract): the spec retains the RNG
    # snapshot + generation-branch identity the run recorded, BY VALUE, so
    # post-fit aggregate() can replay the fit-time multiplier bootstrap
    # through the same engine. Its rebuild() factory is unused here — the
    # engine re-derives the generation branch from the kit bookkeeping.
    # None on analytical fits, where the recompute levels stay analytical.
    replay_spec = None
    if bootstrap_results is not None and bootstrap_results._replay_bitgen_state is not None:
        replay_spec = BootstrapReplaySpec(
            bitgen_state=bootstrap_results._replay_bitgen_state,
            n_bootstrap=bootstrap_results.n_bootstrap,
            n_units=int(n_units),
            weight_type=bootstrap_results.weight_type,
            backend=bootstrap_results._replay_backend,
            multiplier_scheme=replay_multiplier_scheme(
                bootstrap_design(resolved_survey_unit, cluster_indices)
            ),
        )
    return AggregationKit(
        bookkeeping={
            # PRIVATE SNAPSHOTS of the aggregation inputs (CI review P0):
            # aggregate() must never read the MUTABLE public result fields -
            # a user edit of results.group_time_effects/groups would
            # otherwise mix altered point estimates with the retained
            # fit-time EIF variance, yielding plausible-but-invalid
            # inference. Row values are scalars/tuples, so per-row dict
            # copies suffice. alpha/anticipation are already kit fields.
            "group_time_effects": {gt: dict(row) for gt, row in group_time_effects.items()},
            "treatment_groups": list(treatment_groups),
            "time_periods": list(time_periods),
            "pt_assumption": pt_assumption,
            "n_units_total": n_units_total,
            "n_units": n_units,
            "cohort_fractions": cohort_fractions,
            "unit_cohorts": unit_cohorts,
            "cluster_indices": cluster_indices,
            "n_clusters": n_clusters,
            "unit_level_weights": unit_level_weights,
            "resolved_survey_unit": resolved_survey_unit,
            "df_survey": df_survey,
            # The df behind the overall ATT, and what the other levels need for theirs.
            # Absent from results saved before the weights counted as estimated.
            "df_overall": df_overall,
            "estimated_weights": estimated_weights,
            # The bootstrap's aggregate draws include the cohort-share term. Absent from
            # results saved by earlier releases, whose stored overall inference left it out.
            "bootstrap_share_term": True,
        },
        influence=eif_by_gt,
        alpha=alpha,
        anticipation=anticipation,
        cband=False,
        bootstrap=replay_spec,
    )


class _NoEstimableCells(ValueError):
    """No group-time cell could be estimated (every cohort was dropped)."""


#: Relative size, against the variance of the two estimators themselves, below
#: which an eigenvalue of the contrast's variance is floating-point residue of
#: coinciding fits rather than sampling variation: ``(1e4 * eps)**2``.
_HAUSMAN_RESIDUE_REL = (1e4 * np.finfo(float).eps) ** 2


def _hausman_rank_tol(max_eigval: float, scale: Optional[float]) -> float:
    """Eigenvalue cutoff for the Hausman variance (see ``_hausman_quadratic_form``)."""
    floor = 1e-15 if scale is None else _HAUSMAN_RESIDUE_REL * max(float(scale), 0.0)
    return max(1e-10 * max_eigval, floor)


def _hausman_untestable_contrast(
    delta: np.ndarray,
    V: np.ndarray,
    scale: Optional[float],
    contrast_scale: float,
) -> bool:
    """True when ``delta`` has a material component in a direction ``V`` discards.

    The pseudoinverse in ``_hausman_quadratic_form`` tests ``delta`` only in the
    directions ``V`` retains. A direction whose variance falls below the rank
    cutoff carries no usable sampling variation, so a contrast there cannot be
    tested; ignoring it would let the statistic speak for a comparison it never
    examined. The component counts as material when it exceeds both
    ``10 * sqrt(eigenvalue)`` (ten of its own standard deviations) and
    floating-point residue of the contrast, ``1e4 * eps * contrast_scale`` with
    ``contrast_scale`` on the outcome's scale (the event-study estimates and the
    estimators' standard deviations), so the rule does not depend on units.
    """
    if not (np.all(np.isfinite(V)) and np.all(np.isfinite(delta))) or len(delta) == 0:
        return False
    eigvals, eigvecs = np.linalg.eigh(V)
    max_eigval = float(np.max(np.abs(eigvals)))
    tol = _hausman_rank_tol(max_eigval, scale)
    discarded = eigvals <= tol
    if not np.any(discarded):
        return False
    proj = np.abs(eigvecs[:, discarded].T @ delta)
    sd = np.sqrt(np.clip(eigvals[discarded], 0.0, None))
    residue = 1e4 * np.finfo(float).eps * max(float(contrast_scale), 0.0)
    return bool(np.any((proj > 10.0 * sd) & (proj > residue)))


def _hausman_quadratic_form(
    delta: np.ndarray,
    V: np.ndarray,
    scale: Optional[float] = None,
) -> Tuple[float, int, float, int, bool]:
    """Hausman statistic ``H = delta' V^+ delta`` for a given variance of ``delta``.

    ``delta = ES_post - ES_all`` is the event-study contrast of Theorem A.1 of
    Chen, Sant'Anna & Xie (2025, arXiv:2506.17729v1) and ``V`` the estimated
    variance of that contrast.  The estimator passes the covariance of the
    paired influence-function differences (see ``EfficientDiD.hausman_pretest``
    for why, and the REGISTRY Hausman Note); the theorem's
    ``aCov(ES_post) - aCov(ES_all)`` is the same matrix asymptotically when the
    PT-All estimator is efficient.  ``V`` is inverted by Moore-Penrose
    pseudoinverse and the number of strictly positive eigenvalues is the
    chi-square degrees of freedom, so a horizon at which the two estimators
    coincide (a zero row and column) drops out instead of dividing by zero.

    Parameters
    ----------
    delta : ndarray, shape (|E|,)
        Event-study difference ``ES_post - ES_all`` (restricted minus efficient).
    V : ndarray, shape (|E|, |E|)
        Estimator-scale variance of ``delta``.
    scale : float, optional
        Largest variance of the two estimators being contrasted (same units as
        ``V``). Eigenvalues of ``V`` at or below ``_HAUSMAN_RESIDUE_REL * scale``
        are floating-point residue of coinciding fits and do not count, so the
        rank rule moves with the outcome's units (REGISTRY, "Numerical
        conventions"). Without it an absolute ``1e-15`` floor applies, kept only
        for direct calls on a bare matrix.

    Returns
    -------
    H : float
        The Hausman statistic (``max(delta' V^+ delta, 0)``); NaN if ``V`` is
        non-finite or has no positive eigenvalues.
    effective_rank : int
        Number of positive eigenvalues of ``V`` (the chi-square degrees of freedom).
    p_value : float
        Upper-tail ``chi2(effective_rank)`` p-value; NaN when ``H`` is NaN.
    n_negative : int
        Number of substantially negative eigenvalues of ``V``.  Zero for the
        positive semidefinite matrix the estimator passes; reported for callers
        that pass an indefinite one.
    finite_ok : bool
        False when ``V`` contains non-finite entries.
    """
    from scipy.stats import chi2

    if not np.all(np.isfinite(V)):
        return np.nan, 0, np.nan, 0, False

    eigvals = np.linalg.eigvalsh(V)
    max_eigval = float(np.max(np.abs(eigvals))) if len(eigvals) > 0 else 0.0
    tol = _hausman_rank_tol(max_eigval, scale)

    n_negative = int(np.sum(eigvals < -tol))
    effective_rank = int(np.sum(eigvals > tol))
    if effective_rank == 0:
        return np.nan, 0, np.nan, n_negative, True

    V_pinv = np.linalg.pinv(V, rcond=tol / max_eigval if max_eigval > 0 else 1e-10)
    H = max(float(delta @ V_pinv @ delta), 0.0)
    p_value = float(chi2.sf(H, df=effective_rank))
    return H, effective_rank, p_value, n_negative, True


class EfficientDiD(EfficientDiDBootstrapMixin, _EfficientAggregationMixin, BaseEstimator):
    """Efficient DiD estimator (Chen, Sant'Anna & Xie 2025).

    Without covariates, achieves the semiparametric efficiency bound for
    ATT(g,t) using a closed-form estimator based on within-group sample
    means and covariances.

    With covariates, uses a doubly robust path: sieve-based propensity
    score ratios (Eq 4.1-4.2), sieve outcome regressions (polynomial
    basis, AIC/BIC order selection), sieve-estimated inverse propensities
    (algorithm step 4), and kernel-smoothed conditional Omega*(X) with
    per-unit efficient weights (Eq 3.12).  The DR property ensures
    consistency if either the outcome regression or the sieve propensity
    ratio is correctly specified; because all nuisances are sieves /
    kernel smoothers (the paper's flexible-nuisance specification), the
    covariate path attains the semiparametric efficiency bound under the
    paper's regularity conditions (see REGISTRY.md).

    Parameters
    ----------
    pt_assumption : str, default ``"all"``
        Parallel trends variant: ``"all"`` (overidentified, uses all
        pre-treatment periods and comparison groups) or ``"post"``
        (just-identified, single baseline, equivalent to CS).
    alpha : float, default 0.05
        Significance level.
    cluster : str, None or False
        ``False`` is an accepted explicit no-op: the variance is unit-level by
        construction, so there is nothing to switch off. Column labels must be
        ``str``.
        Column name for cluster-robust SEs.  When set, analytical SEs
        use the Liang-Zeger clustered sandwich estimator on EIF values.
        With ``n_bootstrap > 0``, bootstrap weights are generated at the
        cluster level (all units in a cluster share the same weight).
    vcov_type : str, default ``"hc1"``
        Variance-estimator family. Permanently narrow to ``{"hc1"}`` per
        the Chen-Sant'Anna-Xie (2025) IF-based variance — analytical-sandwich
        families ``{classical, hc2, hc2_bm}`` and ``conley`` are rejected
        at ``__init__`` / ``set_params``. See REGISTRY.md for the
        methodology rationale (no single design matrix on which hat-matrix
        leverage or Bell-McCaffrey Satterthwaite DOF can be defined).
        Use ``cluster=<col>`` for Liang-Zeger CR1 on cluster-aggregated EIF;
        use ``survey_design=`` for Taylor Series Linearization on the
        combined IF.
    control_group : str, default ``"never_treated"``
        Which units serve as the comparison group:
        ``"never_treated"`` requires a never-treated cohort (raises if
        none exist); ``"last_cohort"`` reclassifies the latest treatment
        cohort as pseudo-never-treated and drops periods at
        ``t >= last_g - anticipation`` so the pseudo-control's
        pre-treatment window excludes anticipation-contaminated periods.
        Distinct from CallawaySantAnna's ``"not_yet_treated"`` — see
        REGISTRY.md for details.
    n_bootstrap : int, default 0
        Number of multiplier bootstrap iterations (0 = analytical only).
        The overall and event-study draws include the sampling variability of
        the cohort shares, as the analytical standard errors do.
    bootstrap_weights : str, default ``"rademacher"``
        Bootstrap weight distribution.
    seed : int or None
        Random seed for reproducibility.
    anticipation : int, default 0
        Number of anticipation periods (shifts the effective treatment
        boundary forward by this amount). Must be a non-negative
        integer; ``bool`` is rejected. When combined with
        ``control_group="last_cohort"``, also trims the pseudo-control
        period set at ``t >= last_g - anticipation`` (see REGISTRY.md).
    sieve_k_max : int or None
        Maximum polynomial degree for the covariate-path sieves — the
        propensity-ratio, inverse-propensity, AND outcome-regression fits all
        use it. None = auto (``floor(n_pos^{1/5})`` over each group's
        positive-weight support ``n_pos`` — the raw group size when unweighted —
        a growing sieve with no fixed ceiling, bounded by ``n_basis < n_pos``;
        zero-weight survey rows do not affect order selection). Only
        used with covariates. ``sieve_k_max=1`` forces every covariate-path
        sieve (outcome regression and both propensity sieves) to degree 1: it
        recovers the pre-sieve linear-OLS *outcome regression* but also
        degree-1-constrains the propensity sieves, so it does not reproduce the
        exact pre-sieve estimator.
    sieve_criterion : str, default ``"bic"``
        Information criterion (``"aic"`` or ``"bic"``) for the order selection
        of all covariate-path sieves (propensity ratio, inverse propensity, and
        outcome regression).
    ratio_clip : float, default 20.0
        Clip sieve propensity ratios to ``[1/ratio_clip, ratio_clip]``.
    kernel_bandwidth : float or None
        Bandwidth for Gaussian kernel in conditional Omega* estimation.
        None = Silverman's rule-of-thumb (automatic).
    omega_ridge : float, default ``OMEGA_RIDGE_DEFAULT`` (1e-6)
        Relative ridge for the Omega* inversion behind the efficient
        weights: solves ``(Omega* + omega_ridge * max(trace/H, 0) * I) x = 1``
        instead of inverting Omega* directly. With covariates the
        kernel-smoothed Omega*(X) that PT-All's overidentified moments
        produce is badly conditioned, and pre-treatment cells hold one
        exactly degenerate pair. Stabilizes per-cell ATT(g,t) against
        floating-point-level input/BLAS changes (1-ulp stability ~1e-10 vs
        ~2e-8 without it) without changing overall-ATT bias/RMSE/coverage
        (see REGISTRY.md). ``omega_ridge=0`` selects the unregularised
        inv/pinv code path - including its per-cell condition-number
        warnings and the slow O(n^2 H^2) conditional-Omega* loops.

    Examples
    --------
    >>> from diff_diff import EfficientDiD
    >>> edid = EfficientDiD(pt_assumption="all")
    >>> results = edid.fit(data, outcome="y", unit="id", time="t",
    ...                    first_treat="first_treat")
    >>> results.print_summary()
    >>> results.aggregate("event_study").summary()  # post-fit aggregation
    """

    _warn_lone_sides = True  # hausman_pretest() turns it off for its two fits

    def __init__(
        self,
        pt_assumption: str = "all",
        alpha: float = 0.05,
        cluster: ClusterArg = None,
        vcov_type: str = "hc1",
        control_group: str = "never_treated",
        n_bootstrap: int = 0,
        bootstrap_weights: str = "rademacher",
        seed: Optional[int] = None,
        anticipation: int = 0,
        sieve_k_max: Optional[int] = None,
        sieve_criterion: str = "bic",
        ratio_clip: float = 20.0,
        kernel_bandwidth: Optional[float] = None,
        omega_ridge: float = OMEGA_RIDGE_DEFAULT,
    ):
        self.pt_assumption = pt_assumption
        self.alpha = alpha
        self.cluster = validate_cluster(cluster)
        self.vcov_type = vcov_type
        self.control_group = control_group
        validate_n_bootstrap(n_bootstrap)
        self.n_bootstrap = n_bootstrap
        self.bootstrap_weights = bootstrap_weights
        self.seed = seed
        self.anticipation = anticipation
        self.sieve_k_max = sieve_k_max
        self.sieve_criterion = sieve_criterion
        self.ratio_clip = ratio_clip
        self.kernel_bandwidth = kernel_bandwidth
        self.omega_ridge = omega_ridge
        self.is_fitted_ = False
        self.results_: Optional[EfficientDiDResults] = None
        self._unit_resolved_survey: Optional["ResolvedSurveyDesign"] = None
        self._validate_params()

    def _validate_params(self) -> None:
        """Validate constrained parameters.

        Also validates ``anticipation`` and re-assigns it as a normalized
        Python ``int`` — idempotent on an already-normalized value, so the
        fit-time re-run never changes fitted config.
        """
        if self.pt_assumption not in ("all", "post"):
            raise ValueError(f"pt_assumption must be 'all' or 'post', got '{self.pt_assumption}'")
        if self.control_group not in ("never_treated", "last_cohort"):
            raise ValueError(
                f"control_group must be 'never_treated' or 'last_cohort', "
                f"got '{self.control_group}'"
            )
        self.anticipation = validate_anticipation(self.anticipation)
        valid_weights = ("rademacher", "mammen", "webb")
        if self.bootstrap_weights not in valid_weights:
            raise ValueError(
                f"bootstrap_weights must be one of {valid_weights}, "
                f"got '{self.bootstrap_weights}'"
            )
        if self.sieve_criterion not in ("aic", "bic"):
            raise ValueError(
                f"sieve_criterion must be 'aic' or 'bic', got '{self.sieve_criterion}'"
            )
        if not (np.isfinite(self.ratio_clip) and self.ratio_clip > 1.0):
            raise ValueError(f"ratio_clip must be finite and > 1.0, got {self.ratio_clip}")
        if self.kernel_bandwidth is not None:
            if not (np.isfinite(self.kernel_bandwidth) and self.kernel_bandwidth > 0):
                raise ValueError(
                    f"kernel_bandwidth must be finite and > 0 (or None for auto), "
                    f"got {self.kernel_bandwidth}"
                )
        if self.sieve_k_max is not None:
            if not (isinstance(self.sieve_k_max, (int, np.integer)) and self.sieve_k_max > 0):
                raise ValueError(
                    f"sieve_k_max must be a positive integer (or None for auto), "
                    f"got {self.sieve_k_max}"
                )
        if not (np.isfinite(self.omega_ridge) and self.omega_ridge >= 0):
            raise ValueError(
                f"omega_ridge must be finite and >= 0 (0 = legacy inv/pinv path), "
                f"got {self.omega_ridge}"
            )
        self._validate_vcov_type(self.vcov_type)

    @staticmethod
    def _validate_vcov_type(vcov_type: str) -> None:
        """Validate ``vcov_type`` against EfficientDiD's narrow IF-based contract.

        Permanently accepts ``{"hc1"}`` only — EfficientDiD uses
        influence-function-based variance per Chen-Sant'Anna-Xie (2025) achieving
        the semiparametric efficiency bound. The per-unit EIF aggregation has no
        equivalent single design matrix, so analytical-sandwich families
        (``classical``, ``hc2``, ``hc2_bm``) cannot be defined; ``conley`` is
        deferred (see DEFERRED.md). Mirrors the narrow-contract pattern in
        :class:`ImputationDiD`, :class:`CallawaySantAnna`, and
        :class:`TripleDifference`.
        """
        _accepted_vcov = {"hc1"}
        _if_incompatible_vcov = {"classical", "hc2", "hc2_bm"}
        _deferred_vcov = {"conley"}

        if vcov_type in _if_incompatible_vcov:
            raise ValueError(
                f"EfficientDiD(vcov_type={vcov_type!r}) is rejected: "
                f"EfficientDiD uses influence-function-based variance per Chen, "
                f"Sant'Anna, and Xie (2025) achieving the semiparametric efficiency "
                f"bound for ATT(g,t). The per-unit EIF aggregation has no equivalent "
                f"single design matrix on which hat matrix leverage or Bell-McCaffrey "
                f"Satterthwaite DOF can be defined, so analytical-sandwich families "
                f"{{classical, hc2, hc2_bm}} are not paper-prescribed. Use "
                f"vcov_type='hc1' (the default) with cluster=<col> for the "
                f"Liang-Zeger clustered EIF sandwich estimator."
            )
        if vcov_type in _deferred_vcov:
            raise ValueError(
                f"EfficientDiD(vcov_type={vcov_type!r}) is not yet supported: "
                f"spatial-HAC composition with EIF aggregation has no reference "
                f"implementation. "
                f"Use vcov_type='hc1' (the default) with cluster=<col> for "
                f"cluster-robust inference."
            )
        if vcov_type not in _accepted_vcov:
            raise ValueError(
                f"EfficientDiD(vcov_type={vcov_type!r}) is invalid. "
                f"Accepted: {sorted(_accepted_vcov)}."
            )

    # -- sklearn compatibility ------------------------------------------------

    # get_params/set_params come from BaseEstimator.

    # -- Main estimation ------------------------------------------------------

    def fit(
        self,
        data: pd.DataFrame,
        outcome: str,
        unit: str,
        time: str,
        first_treat: str,
        covariates: Optional[List[str]] = None,
        survey_design: Optional[Any] = None,
        store_eif: bool = False,
    ) -> EfficientDiDResults:
        """Fit the Efficient DiD estimator.

        Parameters
        ----------
        data : DataFrame
            Balanced panel data.
        outcome : str
            Outcome variable column name.
        unit : str
            Unit identifier column name.
        time : str
            Time period column name.
        first_treat : str
            Column indicating first treatment period.
            Use 0 or ``np.inf`` for never-treated units.
        covariates : list of str, optional
            Column names for time-invariant unit-level covariates.
            When provided, uses the doubly robust path (outcome regression
            + propensity score ratios).
        survey_design : SurveyDesign, optional
            Survey design specification for design-based inference.
            Applies survey weights to all means, covariances, and cohort
            fractions, and uses Taylor Series Linearization for SE
            estimation.  Cannot be combined with ``cluster``.
        store_eif : bool, default False
            Expose per-(g,t) EIF vectors on the PUBLIC
            ``influence_functions`` results field.  Used internally by
            :meth:`hausman_pretest`.  The private aggregation kit ALWAYS
            retains the per-(g,t) EIF dict to power post-fit
            ``results.aggregate()`` - ``store_eif`` governs only the public
            field, not the retention itself.

        Returns
        -------
        EfficientDiDResults
            An estimate whose treated or comparison side is one cluster or unit has NaN
            inference, with a warning. Under ``pt_assumption="all"`` a comparison cohort
            of one cluster or unit does this to every estimate.

            Under PT-All the standard errors account for the estimated weights, and the
            analytical inference uses t distributions (``results.df_inference``). Groups
            that count as fewer than ten units, clusters or PSUs give a warning: standard
            errors can still be too small. ``pt_assumption="post"`` estimates no weights.

            Aggregations are a post-fit step: ``results.aggregate('event_study'
            | 'group' | 'simple' | 'total', balance_e=...)``.  On bootstrapped
            fits (``n_bootstrap > 0``) the recompute levels replay the fit-time
            multiplier bootstrap from the kit-retained RNG state.  EDiD's
            balance rule is the ANCHOR-HORIZON rule (keep cohorts with a
            finite effect at the anchor horizon), the same rule shape
            CallawaySantAnna uses - with one keying-granularity difference:
            EDiD anchors on the ``int(t - g)`` bucket while CS keys raw
            ``t - g`` (identical on integer-period panels; see the REGISTRY
            truncation Note).

        Raises
        ------
        ValueError
            Missing columns, unbalanced panel, non-absorbing treatment,
            or PT-Post without a never-treated group.
        """
        self._validate_params()
        # Fit-time re-check of the shared cluster contract (str | None | False,
        # [M-155]): __init__ and set_params validate eagerly, so this only
        # catches DIRECT attribute mutation. `False` is normalized to None
        # locally so it never reaches a column lookup ([M-080]).
        validate_cluster(self.cluster)
        user_cluster = None if self.cluster is False else self.cluster

        if user_cluster is not None and survey_design is not None:
            raise NotImplementedError(
                "cluster and survey_design cannot both be set. "
                "Use survey_design with PSU/strata for cluster-robust inference."
            )

        # Resolve survey design if provided
        # Input contract (docs/input-contract.md): one shared entry check.
        data = _input_boundary.check_inputs(
            data,
            owner=type(self).__name__,
            outcome=outcome,
            unit_time=(unit, time),
            labels=(time, first_treat),
            covariates=covariates,
            survey_design=survey_design,
        )

        from diff_diff.survey import (
            _resolve_survey_for_fit,
            _warn_lonely_implicit_psu,
            build_unit_first_row_index,
        )

        resolved_survey, survey_weights, survey_weight_type, survey_metadata = (
            _resolve_survey_for_fit(survey_design, data, "analytical")
        )

        # Validate within-unit constancy for panel survey designs
        if resolved_survey is not None:
            from diff_diff.survey import _validate_unit_constant_survey

            _validate_unit_constant_survey(data, unit, survey_design)

        # Store survey df for safe_inference calls (t-distribution with survey df)
        self._survey_df = survey_metadata.df_survey if survey_metadata is not None else None
        # Guard: replicate design with undefined df → NaN inference
        if (
            self._survey_df is None
            and resolved_survey is not None
            and hasattr(resolved_survey, "uses_replicate_variance")
            and resolved_survey.uses_replicate_variance
        ):
            self._survey_df = 0

        # Bootstrap + survey supported via PSU-level multiplier bootstrap.

        # Normalize empty covariates list to None (use nocov path)
        if covariates is not None and len(covariates) == 0:
            covariates = None
        use_covariates = covariates is not None

        # ----- Validate inputs -----
        required_cols = [outcome, unit, time, first_treat]
        missing = [c for c in required_cols if c not in data.columns]
        if missing:
            raise ValueError(f"Missing columns: {missing}")
        # Checked on the caller's data, before any working column is added: an absent
        # cluster column must not resolve to one.
        if user_cluster is not None and user_cluster not in data.columns:
            raise ValueError(f"Cluster column '{user_cluster}' not found in data.")

        df = data.copy()
        df[time] = pd.to_numeric(df[time])
        df[first_treat] = pd.to_numeric(df[first_treat])
        # Unsigned labels: every piece of cohort/period arithmetic below
        # (g - anticipation, t - g, g - 1 - anticipation) would wrap around
        # instead of going negative, silently bypassing the cohort guards and
        # admitting already-anticipating cohorts as comparisons. Signed labels
        # compare and hash equal to the unsigned ones, so result keys match.
        for _col in (time, first_treat):
            if pd.api.types.is_unsigned_integer_dtype(df[_col].dtype):
                if len(df) and df[_col].max() > np.iinfo(np.int64).max:
                    raise ValueError(
                        f"Column '{_col}' holds unsigned values above the int64 range; "
                        "period and cohort labels must fit in a signed 64-bit integer."
                    )
                df[_col] = df[_col].astype(np.int64)

        # Normalize never-treated: inf -> 0 internally, keep track
        nt_col = _unused_name("_never_treated", df)
        df[nt_col] = (df[first_treat] == 0) | (df[first_treat] == np.inf)
        df.loc[df[first_treat] == np.inf, first_treat] = 0

        time_periods = sorted(df[time].unique())
        treatment_groups = sorted([g for g in df[first_treat].unique() if g > 0])

        # Validate balanced panel
        unit_period_counts = df.groupby(unit)[time].nunique()
        n_periods = len(time_periods)
        if (unit_period_counts != n_periods).any():
            raise ValueError(
                "Unbalanced panel detected. EfficientDiD requires a balanced "
                "panel where every unit is observed in every time period."
            )

        # Reject non-finite outcomes (NaN/Inf corrupt Omega*/EIF calculations)
        non_finite_mask = ~np.isfinite(df[outcome])
        if non_finite_mask.any():
            n_bad = int(non_finite_mask.sum())
            raise ValueError(
                f"Found {n_bad} non-finite value(s) in outcome column '{outcome}'. "
                "EfficientDiD requires finite outcomes for all unit-period observations."
            )

        # Reject duplicate (unit, time) rows
        dup_mask = df.duplicated(subset=[unit, time], keep=False)
        if dup_mask.any():
            n_dups = int(dup_mask.sum())
            raise ValueError(
                f"Found {n_dups} duplicate ({unit}, {time}) rows. "
                "EfficientDiD requires exactly one observation per unit-period."
            )

        # Validate absorbing treatment (vectorized)
        ft_nunique = df.groupby(unit)[first_treat].nunique()
        bad_units = ft_nunique[ft_nunique > 1]
        if len(bad_units) > 0:
            uid = bad_units.index[0]
            raise ValueError(
                f"Non-absorbing treatment detected for unit {uid}: "
                "first_treat value changes over time."
            )

        # Unit info
        unit_info = (
            df.groupby(unit)
            .agg(
                {
                    first_treat: "first",
                    nt_col: "first",
                }
            )
            .reset_index()
        )
        n_treated_units = int((unit_info[first_treat] > 0).sum())
        n_control_units = int(unit_info[nt_col].sum())

        # Control group logic
        if self.control_group == "last_cohort":
            # Always reclassify last cohort as pseudo-control when requested
            if not treatment_groups:
                raise ValueError(
                    "No treated cohorts found. control_group='last_cohort' requires "
                    "at least 2 treatment cohorts."
                )
            last_g = max(treatment_groups)
            treatment_groups = [g for g in treatment_groups if g != last_g]
            if not treatment_groups:
                raise ValueError("Only one treatment cohort; cannot use last_cohort control.")
            effective_last = last_g - self.anticipation
            time_periods = [t for t in time_periods if t < effective_last]
            if len(time_periods) < 2:
                raise ValueError(
                    "Fewer than 2 time periods remain after trimming for last_cohort control."
                )
            unit_info.loc[unit_info[first_treat] == last_g, first_treat] = 0
            unit_info.loc[unit_info[first_treat] == 0, nt_col] = True
            n_treated_units = int((unit_info[first_treat] > 0).sum())
            n_control_units = int(unit_info[nt_col].sum())
        elif n_control_units == 0:
            raise ValueError(
                "No never-treated units found. Use control_group='last_cohort' "
                "to use the last treatment cohort as a pseudo-control."
            )

        # ----- Prepare data -----
        all_units = sorted(df[unit].unique())
        n_units = len(all_units)

        # Build unit-to-first-panel-row index aligned to all_units (sorted)
        # order.  The previous approach (groupby cumcount == 0) yielded
        # first-appearance order which can differ from sorted order when the
        # input DataFrame is not pre-sorted by unit.
        self._unit_first_panel_row = build_unit_first_row_index(df[unit].values, all_units)

        # Build unit-level ResolvedSurveyDesign once (avoids repeated
        # construction in _compute_survey_eif_se and ensures consistent
        # unit-level df for safe_inference t-distribution).
        if resolved_survey is not None:
            self._unit_resolved_survey = resolved_survey.subset_to_units_by_row_idx(
                self._unit_first_panel_row
            )
            _warn_lonely_implicit_psu(self._unit_resolved_survey)
            # Use unit-level df (not panel-level) for t-distribution
            self._survey_df = self._unit_resolved_survey.df_survey
            # Re-apply replicate guard: undefined df → NaN inference
            if self._survey_df is None and self._unit_resolved_survey.uses_replicate_variance:
                self._survey_df = 0
        else:
            self._unit_resolved_survey = None

        # Build cluster mapping if cluster-robust SEs requested
        if user_cluster is not None:
            unit_cluster_indices, n_clusters = _validate_and_build_cluster_mapping(
                df, unit, user_cluster, all_units
            )
            if n_clusters < 50:
                warnings.warn(
                    f"Only {n_clusters} clusters. Analytical clustered SEs may "
                    "be unreliable. Consider n_bootstrap > 0 for cluster "
                    "bootstrap inference.",
                    UserWarning,
                    stacklevel=2,
                )
        else:
            unit_cluster_indices = None
            n_clusters = None

        period_to_col = {p: i for i, p in enumerate(time_periods)}
        period_1 = time_periods[0]
        period_1_col = period_to_col[period_1]

        # Pivot outcome to wide matrix (n_units, n_periods)
        pivot = df.pivot(index=unit, columns=time, values=outcome)
        # Reindex to match all_units ordering and time_periods column order
        pivot = pivot.reindex(index=all_units, columns=time_periods)
        outcome_wide = pivot.values.astype(float)

        # Build cohort masks and fractions
        unit_info_indexed = unit_info.set_index(unit)
        unit_cohorts = unit_info_indexed.reindex(all_units)[first_treat].values.astype(
            float
        )  # 0 = never-treated

        cohort_masks: Dict[float, np.ndarray] = {}
        for g in treatment_groups:
            cohort_masks[g] = unit_cohorts == g
        never_treated_mask = unit_cohorts == 0
        cohort_masks[np.inf] = never_treated_mask  # also keyed by inf sentinel

        # ----- Unit-level survey weights -----
        # Survey weights in the panel are at obs level (unit x time).
        # EfficientDiD works at unit level.  Extract one weight per unit
        # by taking the first observation per unit (balanced panel, so
        # weights should be constant within unit).
        unit_level_weights: Optional[np.ndarray] = None
        if resolved_survey is not None:
            # Use the resolved survey's weights (already normalized per weight_type)
            # subset to unit level via _unit_first_panel_row (aligned to all_units)
            assert self._unit_resolved_survey is not None
            unit_level_weights = self._unit_resolved_survey.weights
        weight_type = (
            "pweight"
            if self._unit_resolved_survey is None
            else self._unit_resolved_survey.weight_type
        )
        self._unit_level_weights = unit_level_weights

        cohort_fractions: Dict[float, float] = {}
        if unit_level_weights is not None:
            # Survey-weighted cohort fractions: sum(w_i for i in cohort) / sum(w_i)
            total_w = float(np.sum(unit_level_weights))
            for g in treatment_groups:
                cohort_fractions[g] = float(np.sum(unit_level_weights[cohort_masks[g]])) / total_w
            cohort_fractions[np.inf] = (
                float(np.sum(unit_level_weights[never_treated_mask])) / total_w
            )
        else:
            for g in treatment_groups:
                cohort_fractions[g] = float(np.sum(cohort_masks[g])) / n_units
            cohort_fractions[np.inf] = float(np.sum(never_treated_mask)) / n_units

        # ----- Small cohort warnings -----
        # A cohort of one unit is named at the end of fit()
        for g in treatment_groups:
            frac_g = cohort_fractions[g]
            if np.sum(cohort_masks[g]) >= 2 and frac_g < 0.01:
                warnings.warn(
                    f"Cohort {g} represents {frac_g:.1%} of the sample (< 1%). "
                    "Efficient weights may be imprecise.",
                    UserWarning,
                    stacklevel=2,
                )

        # Guard: never-treated with zero survey weight → no valid comparisons
        # Applies to both covariates (DR nuisance) and nocov (weighted means) paths
        if cohort_fractions.get(np.inf, 0.0) <= 0 and unit_level_weights is not None:
            raise ValueError(
                "Never-treated group has zero survey weight. EfficientDiD "
                "requires a never-treated control group with positive "
                "survey weight for estimation."
            )

        # ----- Covariate preparation (if provided) -----
        covariate_matrix: Optional[np.ndarray] = None
        m_hat_cache: Dict[Tuple, np.ndarray] = {}
        r_hat_cache: Dict[Tuple[float, float], np.ndarray] = {}
        s_hat_cache: Dict[float, np.ndarray] = {}  # inverse propensities per group
        # Per-fit cache of the polynomial sieve basis, keyed (id(X), degree). The three
        # sieve nuisance helpers all build the basis from the same fit-level
        # `covariate_matrix`, so this shares each distinct degree's basis across them
        # instead of rebuilding it per helper. Lives only for this fit() call.
        sieve_basis_cache: Dict[Tuple[int, int], np.ndarray] = {}

        if use_covariates:
            assert covariates is not None  # for type narrowing

            # Validate covariate columns exist
            missing_cov = [c for c in covariates if c not in data.columns]
            if missing_cov:
                raise ValueError(f"Missing covariate columns: {missing_cov}")

            # Validate no NaN/Inf in covariates
            for col_name in covariates:
                non_finite_cov = ~np.isfinite(pd.to_numeric(df[col_name], errors="coerce"))
                if non_finite_cov.any():
                    n_bad = int(non_finite_cov.sum())
                    raise ValueError(
                        f"Found {n_bad} non-finite value(s) in covariate column "
                        f"'{col_name}'. Covariates must be finite."
                    )

            # Validate time-invariance: covariates must be constant within each unit
            for col_name in covariates:
                cov_nunique = df.groupby(unit)[col_name].nunique()
                varying = cov_nunique[cov_nunique > 1]
                if len(varying) > 0:
                    uid = varying.index[0]
                    raise ValueError(
                        f"Covariate '{col_name}' varies over time for unit {uid}. "
                        "EfficientDiD requires time-invariant covariates. "
                        "Extract base-period values before calling fit()."
                    )

            # Extract unit-level covariate matrix from period_1 observations
            base_df = df[df[time] == period_1].set_index(unit).reindex(all_units)
            covariate_matrix = base_df[list(covariates)].values.astype(float)

        # ----- Core estimation: ATT(g, t) for each target -----
        # Precompute per-group unit counts (avoid repeated np.sum in loop)
        n_treated_per_g = {g: int(np.sum(cohort_masks[g])) for g in treatment_groups}
        n_control_count = int(np.sum(never_treated_mask))

        group_time_effects: Dict[Tuple[Any, Any], Dict[str, Any]] = {}
        eif_by_gt: Dict[Tuple[Any, Any], np.ndarray] = {}
        stored_weights: Dict[Tuple[Any, Any], np.ndarray] = {}
        stored_cond: Dict[Tuple[Any, Any], float] = {}
        compared: Set[float] = {np.inf}
        # Ridge path: ill-conditioned cells consolidate into ONE fit-level
        # warning (legacy omega_ridge=0 keeps the per-cell pinv warnings).
        _ill_conditioned_cells: List[Tuple[Any, Any, float]] = []
        # Ridge-path covariate cells are deferred to a fused unit-tiled pass 2
        # (compute_conditional_cells_tiled) after the sieve caches are fully
        # populated; each deferred cell holds an order-preserving placeholder
        # in group_time_effects until finalization.
        _cond_cell_specs: List[Dict[str, Any]] = []

        # PT-All estimates the weights of its moments from the same units, so the influence
        # values use weights estimated without the unit (or its cluster or PSU). One moment
        # has weight 1: PT-Post, and PT-All cells with a single moment, need none of this.
        estimated_weights: Optional[EstimatedWeights] = None
        leave_out: Optional[LeaveOutScores] = None
        if self.pt_assumption == "all":
            blocks, moved = sampling_blocks(
                n_units, unit_cluster_indices, self._unit_resolved_survey
            )
            estimated_weights = EstimatedWeights(
                cells=set(),
                cohorts=unit_cohorts,
                blocks=blocks,
                design=self._unit_resolved_survey,
                moved=moved,
            )
            if not use_covariates:
                leave_out = LeaveOutScores(
                    outcome_wide,
                    cohort_masks,
                    cohort_fractions,
                    estimated_weights.blocks,
                    unit_level_weights,
                    estimated_weights.copies,
                    (
                        "pweight"
                        if self._unit_resolved_survey is None
                        else self._unit_resolved_survey.weight_type
                    ),
                )
        self._estimated_weights = estimated_weights

        def _finalize_cell(g: Any, t: Any, att_gt: float, eif_vals: np.ndarray) -> Dict[str, Any]:
            """Per-cell SE + inference record, shared by the inline and
            deferred (pass-2) paths.

            Analytical SE = sqrt(mean(EIF^2) / n)  [paper p.21]; with survey:
            the design-based variance (_compute_survey_eif_se).
            """
            if self._unit_resolved_survey is not None:
                se_gt = self._compute_survey_eif_se(eif_vals)
            else:
                se_gt = _compute_se_from_eif(eif_vals, n_units, unit_cluster_indices, n_clusters)
            psi = eif_vals if unit_level_weights is None else unit_level_weights * eif_vals
            df_used = self._reference_df(psi, [(g, t)])
            t_stat, p_val, ci = safe_inference(att_gt, se_gt, alpha=self.alpha, df=df_used)
            return {
                "effect": att_gt,
                "se": se_gt,
                "t_stat": t_stat,
                "p_value": p_val,
                "conf_int": ci,
                "n_treated": n_treated_per_g[g],
                "n_control": n_control_count,
                "df_used": df_used,
            }

        changes = OutcomeChanges(
            outcome_wide, {**cohort_masks, np.inf: never_treated_mask}, unit_level_weights
        )
        omega_unit_weights = (
            None
            if unit_level_weights is None or self._unit_resolved_survey is None
            else covariance_weights(
                unit_level_weights, cohort_masks.values(), self._unit_resolved_survey.weight_type
            )
        )
        missing_baselines: List[Tuple[Any, Any]] = []
        for g in treatment_groups:
            # Under PT-Post, use per-group baseline Y_{g-1-anticipation}
            # instead of the universal Y_1.  This implements the weaker
            # PT-Post assumption (parallel trends only from g-1 onward),
            # matching the Callaway-Sant'Anna estimator exactly.
            if self.pt_assumption == "post":
                effective_base = g - 1 - self.anticipation
                if effective_base not in period_to_col:
                    warnings.warn(
                        f"Cohort g={g} dropped: baseline period {effective_base} "
                        f"(g-1-anticipation) is not in the data.",
                        UserWarning,
                        stacklevel=2,
                    )
                    missing_baselines.append((g, effective_base))
                    continue
                effective_p1_col = period_to_col[effective_base]
            else:
                effective_p1_col = period_1_col
                # PT-All measures every moment from the universal baseline Y_1.
                # A cohort already treated (or anticipating) at period_1 has no
                # untreated baseline, so nothing identifies its effects. Same
                # outcome as PT-Post's missing-baseline drop above.
                if g - self.anticipation <= period_1:
                    warnings.warn(
                        f"Cohort g={g} dropped: no pre-treatment period (its "
                        f"treatment start, g - anticipation = {g - self.anticipation}, "
                        f"is not after the first period {period_1}).",
                        UserWarning,
                        stacklevel=2,
                    )
                    continue

            # Guard: skip cohorts with zero survey weight (all units zero-weighted)
            if cohort_fractions[g] <= 0:
                warnings.warn(
                    f"Cohort {g} has zero survey weight; skipping.",
                    UserWarning,
                    stacklevel=2,
                )
                continue

            # Estimate all (g, t) cells including pre-treatment. Under PT-Post,
            # pre-treatment cells serve as placebo/pre-trend diagnostics, matching
            # the CallawaySantAnna implementation. Users filter to t >= g for
            # post-treatment effects; pre-treatment cells are clearly labeled by
            # their (g, t) coordinates in the results object.
            for t in time_periods:
                # Skip period_1 — it's the universal reference baseline,
                # not a target period
                if t == period_1:
                    continue

                # Enumerate valid comparison pairs
                pairs = enumerate_valid_triples(
                    target_g=g,
                    treatment_groups=treatment_groups,
                    time_periods=time_periods,
                    period_1=period_1,
                    pt_assumption=self.pt_assumption,
                    anticipation=self.anticipation,
                )

                # Filter out comparison pairs with zero survey weight
                if unit_level_weights is not None and pairs:
                    pairs = [
                        (gp, tpre)
                        for gp, tpre in pairs
                        if np.sum(
                            unit_level_weights[
                                never_treated_mask if np.isinf(gp) else cohort_masks[gp]
                            ]
                        )
                        > 0
                    ]

                # Ridge path: drop the degenerate same-cohort self-pair
                # (g' = g, t_pre = t), which arises only for PRE-treatment
                # cells (t < g). Its generated outcome telescopes to 0 = 0
                # identically (zero-information moment; the exact-null
                # direction of Omega*). The legacy pseudoinverse truncates
                # that direction, spreading weight over noisy moments; a
                # ridge would instead load ~all weight on the zero-variance
                # moment, collapsing pre-treatment placebos to a
                # deterministic 0 and silently disabling the pre-trend
                # diagnostic. Dropping the pair restores data-driven
                # placebos. NOT applied at omega_ridge=0, whose
                # pre-treatment cells therefore go through the
                # pseudoinverse (TODO.md tracks dropping it there too).
                if self.omega_ridge > 0 and pairs:
                    pairs = [(gp, tpre) for gp, tpre in pairs if not (gp == g and tpre == t)]

                if not pairs:
                    warnings.warn(
                        f"No valid comparison pairs for (g={g}, t={t}). " "ATT will be NaN.",
                        UserWarning,
                        stacklevel=2,
                    )
                    t_stat, p_val, ci = np.nan, np.nan, (np.nan, np.nan)
                    group_time_effects[(g, t)] = {
                        "effect": np.nan,
                        "se": np.nan,
                        "t_stat": t_stat,
                        "p_value": p_val,
                        "conf_int": ci,
                        "n_treated": n_treated_per_g[g],
                        "n_control": n_control_count,
                        "df_used": None,
                    }
                    eif_by_gt[(g, t)] = np.zeros(n_units)
                    continue

                compared.update(gp for gp, _ in pairs)

                if use_covariates:
                    assert covariate_matrix is not None
                    t_col_val = period_to_col[t]

                    # Lazily populate nuisance caches for this (g, t)
                    for gp, tpre in pairs:
                        tpre_col_val = period_to_col[tpre]
                        # m_{inf, t, tpre}(X)
                        key_inf_t = (np.inf, t_col_val, tpre_col_val)
                        if key_inf_t not in m_hat_cache:
                            m_hat_cache[key_inf_t] = estimate_outcome_regression(
                                outcome_wide,
                                covariate_matrix,
                                never_treated_mask,
                                t_col_val,
                                tpre_col_val,
                                k_max=self.sieve_k_max,
                                criterion=self.sieve_criterion,
                                unit_weights=unit_level_weights,
                                basis_cache=sieve_basis_cache,
                                weight_type=weight_type,
                            )
                        # m_{g', tpre, 1}(X)
                        key_gp_tpre = (gp, tpre_col_val, effective_p1_col)
                        if key_gp_tpre not in m_hat_cache:
                            gp_mask_for_reg = (
                                never_treated_mask if np.isinf(gp) else cohort_masks[gp]
                            )
                            m_hat_cache[key_gp_tpre] = estimate_outcome_regression(
                                outcome_wide,
                                covariate_matrix,
                                gp_mask_for_reg,
                                tpre_col_val,
                                effective_p1_col,
                                k_max=self.sieve_k_max,
                                criterion=self.sieve_criterion,
                                unit_weights=unit_level_weights,
                                basis_cache=sieve_basis_cache,
                                weight_type=weight_type,
                            )
                        # r_{g, inf}(X) and r_{g, g'}(X) via sieve (Eq 4.1-4.2)
                        for comp in {np.inf, gp}:
                            rkey = (g, comp)
                            if rkey not in r_hat_cache:
                                comp_mask = (
                                    never_treated_mask if np.isinf(comp) else cohort_masks[comp]
                                )
                                r_hat_cache[rkey] = estimate_propensity_ratio_sieve(
                                    covariate_matrix,
                                    cohort_masks[g],
                                    comp_mask,
                                    k_max=self.sieve_k_max,
                                    criterion=self.sieve_criterion,
                                    ratio_clip=self.ratio_clip,
                                    unit_weights=unit_level_weights,
                                    basis_cache=sieve_basis_cache,
                                    weight_type=weight_type,
                                )

                    # Inverse propensity estimation (algorithm step 4)
                    # s_hat_{g'}(X) = 1/p_{g'}(X) for Eq 3.12 scaling.
                    # Populated BEFORE the ridge-path deferral so pass 2 sees
                    # complete caches (order swap vs the legacy sequence is
                    # inert: gen_out does not consume s_hat and vice versa).
                    for group_id in {g, np.inf} | {gp for gp, _ in pairs}:
                        if group_id not in s_hat_cache:
                            group_mask_s = (
                                never_treated_mask if np.isinf(group_id) else cohort_masks[group_id]
                            )
                            s_hat_cache[group_id] = estimate_inverse_propensity_sieve(
                                covariate_matrix,
                                group_mask_s,
                                k_max=self.sieve_k_max,
                                criterion=self.sieve_criterion,
                                unit_weights=unit_level_weights,
                                basis_cache=sieve_basis_cache,
                                weight_type=weight_type,
                            )

                    if self.omega_ridge > 0:
                        # Fused tiled GEMM path: defer omega/weights/EIF to
                        # pass 2; placeholder preserves results ordering.
                        _cond_cell_specs.append(
                            {
                                "g": g,
                                "t": t,
                                "pairs": pairs,
                                "t_col": t_col_val,
                                "y1_col": effective_p1_col,
                            }
                        )
                        group_time_effects[(g, t)] = None
                        continue

                    # ----- Legacy (omega_ridge=0) covariate path -----
                    # Per-unit DR generated outcomes: shape (n_units, H)
                    gen_out = compute_generated_outcomes_cov(
                        target_g=g,
                        target_t=t,
                        valid_pairs=pairs,
                        outcome_wide=outcome_wide,
                        cohort_masks=cohort_masks,
                        never_treated_mask=never_treated_mask,
                        period_to_col=period_to_col,
                        period_1_col=effective_p1_col,
                        cohort_fractions=cohort_fractions,
                        m_hat_cache=m_hat_cache,
                        r_hat_cache=r_hat_cache,
                    )

                    y_hat = np.mean(gen_out, axis=0)  # shape (H,)

                    # Conditional Omega*(X) with per-unit propensities (Eq 3.12)
                    _omega_cond = partial(
                        compute_omega_star_conditional,
                        target_g=g,
                        target_t=t,
                        valid_pairs=pairs,
                        outcome_wide=outcome_wide,
                        cohort_masks=cohort_masks,
                        never_treated_mask=never_treated_mask,
                        period_to_col=period_to_col,
                        period_1_col=effective_p1_col,
                        cohort_fractions=cohort_fractions,
                        covariate_matrix=covariate_matrix,
                        s_hat_cache=s_hat_cache,
                        bandwidth=self.kernel_bandwidth,
                        unit_weights=unit_level_weights,
                        weight_type=weight_type,
                    )

                    # Per-unit weights: (n_units, H)
                    _unit_weights = partial(
                        compute_per_unit_weights,
                        omega_ridge=self.omega_ridge,
                        zero_floor=(
                            omega_zero_floor(
                                changes, g, t, pairs, period_to_col, effective_p1_col, s_hat_cache
                            )
                            if len(pairs) > 1  # a single moment has weight 1
                            else 0.0
                        ),
                    )
                    omega_x = _omega_cond()
                    per_unit_w = _unit_weights(omega_x)

                    # ATT = (survey-)weighted mean of per-unit DR scores
                    if per_unit_w.shape[1] > 0:
                        per_unit_scores = np.sum(per_unit_w * gen_out, axis=1)
                        if unit_level_weights is not None:
                            att_gt = float(np.average(per_unit_scores, weights=unit_level_weights))
                        else:
                            att_gt = float(np.mean(per_unit_scores))
                    else:
                        att_gt = np.nan

                    center = att_gt
                    if estimated_weights is not None and len(pairs) > 1:
                        estimated_weights.cells.add((g, t))
                        ridge = leave_out_ridge(omega_x, self.omega_ridge)
                        del omega_x  # (units, H, H): not needed next to the second one
                        per_unit_w = _unit_weights(
                            _omega_cond(
                                blocks=estimated_weights.blocks, copies=estimated_weights.copies
                            ),
                            ridge=ridge,
                        )
                        center = float(
                            np.average(
                                np.sum(per_unit_w * gen_out, axis=1), weights=unit_level_weights
                            )
                        )

                    # EIF with per-unit weights (Remark 4.2: plug-in valid),
                    # centred on (G_g / pi_g) ATT as in Eq 3.10.
                    eif_vals = compute_eif_cov(
                        per_unit_w,
                        gen_out,
                        center,
                        n_units,
                        treated_scale_vector(cohort_masks[g], cohort_fractions[g]),
                    )
                    eif_by_gt[(g, t)] = eif_vals
                else:
                    # No-covariates path (closed-form). Ridge path uses the
                    # Gram/GEMM twin of the O(H^2) _sample_cov loop
                    # (reassociation-level agreement); omega_ridge=0 keeps
                    # the legacy loop verbatim.
                    _omega_fn = (
                        _omega_star_nocov_gram if self.omega_ridge > 0 else compute_omega_star_nocov
                    )
                    omega = _omega_fn(
                        target_g=g,
                        target_t=t,
                        valid_pairs=pairs,
                        outcome_wide=outcome_wide,
                        cohort_masks=cohort_masks,
                        never_treated_mask=never_treated_mask,
                        period_to_col=period_to_col,
                        period_1_col=effective_p1_col,
                        cohort_fractions=cohort_fractions,
                        unit_weights=omega_unit_weights,
                    )

                    zero_floor = 0.0
                    if len(pairs) > 1:
                        zero_floor = float(
                            omega_zero_floor(changes, g, t, pairs, period_to_col, effective_p1_col)
                        )
                    weights, _, cond_num = compute_efficient_weights(
                        omega, omega_ridge=self.omega_ridge, zero_floor=zero_floor
                    )
                    stored_weights[(g, t)] = weights
                    if omega.size > 0:
                        stored_cond[(g, t)] = cond_num
                        if self.omega_ridge > 0 and cond_num > 1e12:
                            _ill_conditioned_cells.append((g, t, cond_num))

                    y_hat = compute_generated_outcomes_nocov(
                        target_g=g,
                        target_t=t,
                        valid_pairs=pairs,
                        outcome_wide=outcome_wide,
                        cohort_masks=cohort_masks,
                        never_treated_mask=never_treated_mask,
                        period_to_col=period_to_col,
                        period_1_col=effective_p1_col,
                        unit_weights=unit_level_weights,
                    )

                    att_gt = float(weights @ y_hat) if len(weights) > 0 else np.nan

                    without_unit = None
                    if leave_out is not None and estimated_weights is not None and len(pairs) > 1:
                        without_unit = leave_out.eif(
                            g,
                            period_to_col[t],
                            effective_p1_col,
                            [(gp, period_to_col[tpre]) for gp, tpre in pairs],
                            omega,
                            self.omega_ridge,
                            zero_floor,
                        )
                    if without_unit is not None:
                        assert estimated_weights is not None
                        estimated_weights.cells.add((g, t))
                        eif_vals = without_unit
                    else:
                        eif_vals = compute_eif_nocov(
                            target_g=g,
                            target_t=t,
                            weights=weights,
                            valid_pairs=pairs,
                            outcome_wide=outcome_wide,
                            cohort_masks=cohort_masks,
                            never_treated_mask=never_treated_mask,
                            period_to_col=period_to_col,
                            period_1_col=effective_p1_col,
                            cohort_fractions=cohort_fractions,
                            n_units=n_units,
                            unit_weights=unit_level_weights,
                        )
                    eif_by_gt[(g, t)] = eif_vals

                group_time_effects[(g, t)] = _finalize_cell(g, t, att_gt, eif_vals)

        # ----- Pass 2: fused tiled conditional path (ridge, covariates) -----
        if _cond_cell_specs:
            assert covariate_matrix is not None
            bandwidth = (
                self.kernel_bandwidth
                if self.kernel_bandwidth is not None
                else _silverman_bandwidth(covariate_matrix, unit_level_weights, weight_type)
            )
            cell_estimates = compute_conditional_cells_tiled(
                _cond_cell_specs,
                outcome_wide=outcome_wide,
                covariate_matrix=covariate_matrix,
                cohort_masks=cohort_masks,
                never_treated_mask=never_treated_mask,
                period_to_col=period_to_col,
                cohort_fractions=cohort_fractions,
                m_hat_cache=m_hat_cache,
                r_hat_cache=r_hat_cache,
                s_hat_cache=s_hat_cache,
                bandwidth=bandwidth,
                omega_ridge=self.omega_ridge,
                unit_weights=unit_level_weights,
                blocks=None if estimated_weights is None else estimated_weights.blocks,
                copies=None if estimated_weights is None else estimated_weights.copies,
            )
            if estimated_weights is not None:
                estimated_weights.cells.update(
                    (spec["g"], spec["t"]) for spec in _cond_cell_specs if len(spec["pairs"]) > 1
                )
            for spec in _cond_cell_specs:
                g = spec["g"]
                t = spec["t"]
                att_gt, eif_vals = cell_estimates[(g, t)]
                eif_by_gt[(g, t)] = eif_vals
                group_time_effects[(g, t)] = _finalize_cell(g, t, att_gt, eif_vals)

        # Fit-level consolidation of ill-conditioned Omega* cells (ridge path).
        # Legacy (omega_ridge=0) warns per cell inside compute_efficient_weights.
        if _ill_conditioned_cells:
            _max_g, _max_t, _max_cond = max(_ill_conditioned_cells, key=lambda r: r[2])
            warnings.warn(
                f"Omega* was ill-conditioned (cond > 1e12) in "
                f"{len(_ill_conditioned_cells)} of {len(stored_cond)} (g, t) cells "
                f"(max cond {_max_cond:.2e} at (g={_max_g}, t={_max_t})); the "
                f"omega_ridge={self.omega_ridge:g} regularization handled these "
                f"cells (their moments are collinear, as with duplicated or "
                f"perfectly correlated periods). Set omega_ridge=0 for the "
                f"unregularised pseudoinverse path.",
                UserWarning,
                stacklevel=2,
            )

        if not group_time_effects:
            if missing_baselines:
                shown = ", ".join(f"{b} (cohort {g})" for g, b in missing_baselines[:5])
                more = len(missing_baselines) - 5
                raise _NoEstimableCells(
                    "Could not estimate any group-time effects. With pt_assumption='post' a "
                    "cohort is measured from period g - 1 - anticipation, in the units of the "
                    f"time labels, and the data have no period {shown}"
                    + (f" and {more} more" if more > 0 else "")
                    + ". If the periods are evenly spaced with a step other than 1 (2000, 2002, "
                    "...), number them 1, 2, 3, ... in both the time and first-treatment columns."
                )
            raise _NoEstimableCells(
                "Could not estimate any group-time effects. "
                "Check data has sufficient observations."
            )

        # ----- Aggregation -----
        overall_att, overall_se, overall_df = self._aggregate_overall(
            group_time_effects,
            eif_by_gt,
            n_units,
            cohort_fractions,
            unit_cohorts,
            cluster_indices=unit_cluster_indices,
            n_clusters=n_clusters,
        )
        overall_t, overall_p, overall_ci = safe_inference(
            overall_att, overall_se, alpha=self.alpha, df=overall_df
        )
        # M-023 kit snapshot: the post-overall ``_survey_df`` is the kit's
        # named seed for every post-fit aggregate() recompute. Since 4.0 no
        # fit-time ES/group aggregation runs after it (the legacy
        # ``event_study_effects`` / ``group_effects`` fields are None on
        # every fit; ``results.aggregate('event_study' | 'group')`` is the
        # surface), so the snapshot equals a fit-end read - it is kept by
        # name so the post-fit route seeds from an explicit value.
        _survey_df_post_overall = self._survey_df

        # ----- Bootstrap -----
        # Reject replicate-weight designs for bootstrap — replicate variance
        # is an analytical alternative, not compatible with bootstrap
        if (
            self.n_bootstrap > 0
            and self._unit_resolved_survey is not None
            and self._unit_resolved_survey.uses_replicate_variance
        ):
            raise NotImplementedError(
                "EfficientDiD bootstrap (n_bootstrap > 0) is not supported "
                "with replicate-weight survey designs. Replicate weights provide "
                "analytical variance; use n_bootstrap=0 instead."
            )
        bootstrap_results = None
        if self.n_bootstrap > 0 and eif_by_gt:
            bootstrap_results = self._run_multiplier_bootstrap(
                group_time_effects=group_time_effects,
                eif_by_gt=eif_by_gt,
                n_units=n_units,
                aggregate=None,
                balance_e=None,
                treatment_groups=treatment_groups,
                cohort_fractions=cohort_fractions,
                unit_cohorts=unit_cohorts,
                cluster_indices=unit_cluster_indices,
                resolved_survey=self._unit_resolved_survey,
                unit_level_weights=self._unit_level_weights,
                time_periods=time_periods,
            )
            # Update estimates with bootstrap inference
            overall_se = bootstrap_results.overall_att_se
            overall_t = safe_inference(overall_att, overall_se, alpha=self.alpha)[0]
            overall_p = bootstrap_results.overall_att_p_value
            overall_ci = bootstrap_results.overall_att_ci

            for gt in group_time_effects:
                if gt in bootstrap_results.group_time_ses:
                    group_time_effects[gt]["se"] = bootstrap_results.group_time_ses[gt]
                    group_time_effects[gt]["conf_int"] = bootstrap_results.group_time_cis[gt]
                    group_time_effects[gt]["p_value"] = bootstrap_results.group_time_p_values[gt]
                    eff = float(group_time_effects[gt]["effect"])
                    se = float(group_time_effects[gt]["se"])
                    group_time_effects[gt]["t_stat"] = safe_inference(eff, se, alpha=self.alpha)[0]
                    group_time_effects[gt]["df_used"] = None  # percentiles

        # ----- Build results -----
        # Raw (pre-normalization) unit weights for the metadata recompute:
        # compute_survey_metadata expects the ORIGINAL scale (resolve()
        # rescales pweights to mean 1, so the resolved unit weights would
        # misreport sum_weights/weight_range; scale-invariant fields are
        # unaffected either way).
        raw_unit_w_meta: Optional[np.ndarray] = None
        if self._unit_resolved_survey is not None:
            assert survey_design is not None
            # `is not None`, not truthiness: resolve() treats any non-None
            # string — an empty-string column name included — as a column.
            raw_obs_w_meta = (
                data[survey_design.weights].values.astype(np.float64)
                if survey_design.weights is not None
                else np.ones(len(data), dtype=np.float64)
            )
            raw_unit_w_meta = raw_obs_w_meta[self._unit_first_panel_row]
        self.results_ = EfficientDiDResults(
            group_time_effects=group_time_effects,
            att=overall_att,
            se=overall_se,
            t_stat=overall_t,
            p_value=overall_p,
            conf_int=overall_ci,
            groups=treatment_groups,
            time_periods=time_periods,
            n_obs=n_units * len(time_periods),
            n_treated_units=n_treated_units,
            n_control_units=n_control_units,
            alpha=self.alpha,
            pt_assumption=self.pt_assumption,
            anticipation=self.anticipation,
            n_bootstrap=self.n_bootstrap,
            bootstrap_weights=self.bootstrap_weights,
            seed=self.seed,
            # No fit-time ES/group surface since 4.0 (post-fit aggregate()
            # recomputes / replays them); the legacy fields are None on
            # every fit, as is the ES df provenance.
            event_study_effects=None,
            event_study_df=None,
            group_effects=None,
            df_inference=(
                overall_df
                if bootstrap_results is None
                and estimated_weights is not None
                and estimated_weights.cells
                and overall_df
                and np.isfinite(overall_p)
                else None
            ),
            efficient_weights=stored_weights if stored_weights else None,
            omega_condition_numbers=stored_cond if stored_cond else None,
            control_group=self.control_group,
            # 2-branch cluster_name/n_clusters resolution: suppress under any
            # survey design (analytical TSL or replicate); populate under bare
            # ``cluster=``; default to None under unclustered, non-survey fits.
            # The default per-unit EIF SE ``sqrt(mean(EIF^2)/n)`` is HC1-style
            # (not auto-cluster-at-unit), so no third unit-default branch.
            cluster_name=(
                None
                if resolved_survey is not None
                else (user_cluster if user_cluster is not None else None)
            ),
            n_clusters=(
                None
                if resolved_survey is not None
                else (n_clusters if user_cluster is not None else None)
            ),
            vcov_type=self.vcov_type,
            # Independent COPY, never the kit's arrays: the aggregation kit
            # below retains eif_by_gt by reference as the canonical payload
            # for post-fit aggregate(), so an aliased public diagnostic
            # would let a user mutation silently corrupt recomputed
            # SEs/p-values/CIs (M-023 review pin).
            influence_functions=(
                {gt: arr.copy() for gt, arr in eif_by_gt.items()} if store_eif else None
            ),
            bootstrap_results=bootstrap_results,
            estimation_path="dr" if use_covariates else "nocov",
            sieve_k_max=self.sieve_k_max,
            sieve_criterion=self.sieve_criterion,
            ratio_clip=self.ratio_clip,
            kernel_bandwidth=self.kernel_bandwidth,
            omega_ridge=self.omega_ridge,
            survey_metadata=(
                self._recompute_unit_survey_metadata(survey_metadata, raw_unit_w_meta)
                if survey_metadata is not None
                else None
            ),
        )
        # Attach the post-fit aggregation kit (M-023). Built HERE because
        # the EIF dict and the unit-level bookkeeping are fit() locals that
        # do not otherwise survive the call; ``results.aggregate()``
        # recomputes from this retained payload without an estimator ref.
        self.results_._aggregation_kit = _build_edid_aggregation_kit(
            eif_by_gt=eif_by_gt,
            group_time_effects=group_time_effects,
            treatment_groups=treatment_groups,
            time_periods=time_periods,
            pt_assumption=self.pt_assumption,
            n_units_total=n_treated_units + n_control_units,
            n_units=n_units,
            cohort_fractions=cohort_fractions,
            unit_cohorts=unit_cohorts,
            cluster_indices=unit_cluster_indices,
            n_clusters=n_clusters,
            unit_level_weights=self._unit_level_weights,
            resolved_survey_unit=self._unit_resolved_survey,
            df_survey=_survey_df_post_overall,
            df_overall=overall_df,
            estimated_weights=estimated_weights,
            alpha=self.alpha,
            anticipation=self.anticipation,
            bootstrap_results=bootstrap_results,
        )
        named = self.results_._withhold_lone_sides(warn=self._warn_lone_sides)
        # The outcomes behind the estimated cells. PT-Post compares two periods per cell;
        # the moments of PT-All use every period.
        in_fit = np.zeros(outcome_wide.shape, dtype=bool)
        estimated = [gt for gt, row in group_time_effects.items() if np.isfinite(row["effect"])]
        if self.pt_assumption == "post":
            for g, t in estimated:
                periods = [period_to_col[t], period_to_col[g - 1 - self.anticipation]]
                in_fit[np.ix_(never_treated_mask | cohort_masks[g], periods)] = True
        else:
            in_fit[never_treated_mask | np.isin(unit_cohorts, [g for g, _ in estimated])] = True
        if self._unit_level_weights is not None:
            in_fit[self._unit_level_weights <= 0] = False
        self.results_._withhold_rounding(outcome_scale([outcome_wide[in_fit]]))
        if estimated_weights is not None:
            from diff_diff.survey import SAMPLED, variance_status

            # A withheld overall SE can leave individual SEs intact.
            overall_kept = np.isfinite(self.results_.se)
            reported = {
                g
                for g, t in estimated_weights.cells.intersection(estimated)
                if overall_kept or np.isfinite(group_time_effects[g, t]["se"])
            }
            if reported:
                counted, design = unit_level_weights, self._unit_resolved_survey
                if design is not None:  # only the PSUs that the variance uses, as for lone units
                    moved = estimated_weights.moved
                    in_variance = variance_status(design) == SAMPLED if moved is None else moved
                    counted = np.where(in_variance, design.weights, 0.0)
                _warn_few_units(
                    sorted(reported | compared),
                    cohort_masks,
                    estimated_weights.blocks,
                    counted,
                    lone_units_checked=self.results_._lone_estimates() is not None,
                    copies=estimated_weights.copies,
                )
        for g in treatment_groups:
            if np.sum(cohort_masks[g]) < 2 and g not in named:
                warnings.warn(
                    f"Cohort {_label(g)} has only 1 unit. Omega* inversion and "
                    "EIF computation may be numerically unstable.",
                    UserWarning,
                    stacklevel=2,
                )
        self.is_fitted_ = True
        return self.results_

    def _recompute_unit_survey_metadata(self, panel_metadata, raw_unit_weights=None):
        """Recompute survey metadata from unit-level design if available.

        ``raw_unit_weights`` carries the ORIGINAL-scale (pre-normalization)
        unit weights and MUST be passed whenever ``_unit_resolved_survey``
        is set — never fall back to ``_unit_resolved_survey.weights``, which
        resolve() rescaled to mean 1 and would misreport sum_weights/
        weight_range (scale-invariant fields are unaffected either way).
        """
        if self._unit_resolved_survey is not None:
            from diff_diff.survey import compute_survey_metadata

            assert raw_unit_weights is not None
            meta = compute_survey_metadata(
                self._unit_resolved_survey,
                raw_unit_weights,
            )
            # Propagate effective replicate df if available
            # (but not the df=0 sentinel — keep metadata as None for undefined df)
            if (
                self._survey_df is not None
                and self._survey_df != 0
                and meta.df_survey != self._survey_df
            ):
                meta.df_survey = self._survey_df
            return meta
        return panel_metadata

    def summary(self) -> str:
        """Get summary of estimation results."""
        if not self.is_fitted_:
            raise RuntimeError("Model must be fitted before calling summary()")
        assert self.results_ is not None
        return self.results_.summary()

    def print_summary(self) -> None:
        """Print summary to stdout."""
        print(self.summary())

    # -- Hausman pretest -------------------------------------------------------

    @classmethod
    def hausman_pretest(
        cls,
        data: pd.DataFrame,
        outcome: str,
        unit: str,
        time: str,
        first_treat: str,
        covariates: Optional[List[str]] = None,
        cluster: ClusterArg = None,
        anticipation: int = 0,
        control_group: str = "never_treated",
        alpha: float = 0.05,
        **nuisance_kwargs: Any,
    ) -> HausmanPretestResult:
        """Hausman pretest for PT-All vs PT-Post (Theorem A.1).

        Fits the estimator under both parallel trends assumptions and
        compares the results.  Under H0 (PT-All holds), both are consistent
        but PT-All is more efficient.  Rejection suggests PT-All is too
        strong; use PT-Post instead.

        The statistic is ``H = delta' V^+ delta`` with ``delta`` the
        post-treatment event-study contrast (PT-Post minus PT-All) and ``V``
        the covariance of the paired influence-function differences, i.e. the
        variance of ``delta`` itself.  Theorem A.1 writes ``V`` as
        ``aCov(ES_post) - aCov(ES_all)``; the two agree asymptotically when
        PT-All is efficient, and the paired form stays valid when it is not
        exactly so in the sample (``omega_ridge``, estimated weights,
        ``cluster=``); it is the alternative the paper's footnote 21
        describes.  ``V`` is positive semidefinite by construction and the
        degrees of freedom are its effective rank (at most the number of
        post-treatment horizons); the result is ``"inconclusive"`` (NaN
        statistic) when the two fits coincide everywhere.

        Both sides aggregate only the group-time cells that both fits
        estimate.  On a panel with gaps in its periods PT-Post can drop a
        cohort PT-All keeps; the pretest then leaves that cohort out of both
        sides and warns.  When one side estimates no cell at all the result
        is ``"inconclusive"``, with a warning.  So it is when a compared cohort
        or the comparison side is one cluster or unit: its variance is missing
        from ``V``.

        Parameters
        ----------
        data, outcome, unit, time, first_treat, covariates
            Same as :meth:`fit`.
        cluster : str, None or False, optional
            Cluster column for cluster-robust covariance.
            ``False`` is an accepted explicit no-op: the variance is unit-level
            by construction, so there is nothing to switch off. Column labels
            must be ``str``.
        anticipation : int
            Anticipation periods. Must be a non-negative integer; ``bool``
            is rejected.
        control_group : str
            ``"never_treated"`` or ``"last_cohort"``.
        alpha : float
            Significance level for the test.
        **nuisance_kwargs
            Passed to both fits (e.g. ``sieve_k_max``, ``ratio_clip``,
            ``omega_ridge``).

        Returns
        -------
        HausmanPretestResult
        """
        with _user_helper(
            "EfficientDiD.hausman_pretest", locals(), varkw="nuisance_kwargs"
        ) as record:
            # The classmethod uses `anticipation` in its OWN event-time
            # arithmetic (`e < -ant` below), not just forwarding to the two
            # constructed estimators — validate and normalize it here so an
            # unsigned numpy scalar cannot wrap the comparison.
            anticipation = validate_anticipation(anticipation)
            # Same shared contract for the classmethod's own cluster argument
            # (str | None | False, [M-155]); the normalized column feeds the
            # covariance branch below, the raw value the two constructors.
            cluster = validate_cluster(cluster)
            cluster_col = None if cluster is False else cluster
            # Label conversion once, here: the cohort weights below read ``data``
            # directly, not the frames the two fits convert. The fits warn about
            # uneven periods (IC-14).
            data = _input_boundary.check_inputs(
                data,
                owner=cls.__name__,
                labels=(time, first_treat),
                label_exempt=("IC-14",),
                key_columns=(unit, time),
                unit=unit,
            )

            # Fit under both assumptions (analytical SEs only, no bootstrap)
            common_kwargs = dict(
                cluster=cluster,
                control_group=control_group,
                anticipation=anticipation,
                n_bootstrap=0,
                **nuisance_kwargs,
            )
            fit_kwargs = dict(
                data=data,
                outcome=outcome,
                unit=unit,
                time=time,
                first_treat=first_treat,
                covariates=covariates,
            )

            # A side with no estimable cell (PT-Post when no cohort has its
            # g - 1 - anticipation baseline among the periods, say) leaves nothing
            # to compare: that is an inconclusive pretest, not an error. Any other
            # failure of a fit propagates.
            fits: Dict[str, Any] = {}
            level_warned: List[Any] = []
            for assumption in ("all", "post"):
                try:
                    estimator = cls(pt_assumption=assumption, alpha=alpha, **common_kwargs)
                    estimator._warn_lone_sides = False  # said once, below
                    once = _input_boundary.covariate_level_once(level_warned)
                    with rounding_screen_off(), once:  # the contrast is judged below
                        fits[assumption] = estimator.fit(**fit_kwargs, store_eif=True)
                except _NoEstimableCells:
                    fits[assumption] = None
            if fits["all"] is None or fits["post"] is None:
                missing = " and ".join(
                    {"all": "PT-All", "post": "PT-Post"}[a]
                    for a in ("all", "post")
                    if fits[a] is None
                )
                warnings.warn(
                    f"Hausman pretest: no group-time effect can be estimated under {missing} "
                    "on this panel (see the cohort warnings above), so there is nothing to "
                    "compare. Returning an inconclusive result.",
                    UserWarning,
                    stacklevel=2,
                )
                return record.returned(
                    HausmanPretestResult(
                        statistic=np.nan,
                        p_value=np.nan,
                        df=0,
                        reject=False,
                        alpha=alpha,
                        att_all=np.nan if fits["all"] is None else fits["all"].att,
                        att_post=np.nan if fits["post"] is None else fits["post"].att,
                        recommendation="inconclusive",
                        gt_details=None,
                        cohorts_compared=(),
                    )
                )
            result_all, result_post = fits["all"], fits["post"]

            eif_all = result_all.influence_functions
            eif_post = result_post.influence_functions
            assert eif_all is not None and eif_post is not None

            def _usable(res: Any, eifs: Dict) -> set:
                return {
                    gt
                    for gt, d in res.group_time_effects.items()
                    if np.isfinite(d["effect"]) and gt in eifs and np.all(np.isfinite(eifs[gt]))
                }

            # The two sides must aggregate the SAME cells with the same cohort
            # weights, or the contrast compares two different estimands. On a
            # regular panel they estimate the same post-treatment cells; with gaps
            # in the periods (or a cohort adopting off the grid) PT-Post can drop a
            # cohort PT-All keeps, so the comparison is restricted to common cells.
            usable_all = _usable(result_all, eif_all)
            usable_post = _usable(result_post, eif_post)
            common_gts = sorted(usable_all & usable_post)
            common_set = set(common_gts)

            def _post_cohorts(cells: set) -> set:
                return {g for (g, t) in cells if t - g >= 0}

            only_all = sorted(_post_cohorts(usable_all) - _post_cohorts(common_set))
            only_post = sorted(_post_cohorts(usable_post) - _post_cohorts(common_set))
            # Every common post-treatment cell enters the statistic (_aggregate_es).
            cohorts_compared = tuple(float(g) for g in sorted(_post_cohorts(common_set)))
            if only_all or only_post:

                def _labels(values: List) -> str:
                    return ", ".join(_label(v) for v in values)

                parts = []
                if only_all:
                    parts.append(f"cohort(s) {_labels(only_all)} are estimated under PT-All only")
                if only_post:
                    parts.append(f"cohort(s) {_labels(only_post)} are estimated under PT-Post only")
                warnings.warn(
                    "Hausman pretest: PT-All and PT-Post do not estimate the same cohorts "
                    f"on this panel ({'; '.join(parts)}). The pretest compares only the "
                    "group-time cells both estimate, so it does not speak to the others.",
                    UserWarning,
                    stacklevel=2,
                )

            def _nan_result() -> HausmanPretestResult:
                return HausmanPretestResult(
                    statistic=np.nan,
                    p_value=np.nan,
                    df=0,
                    reject=False,
                    alpha=alpha,
                    att_all=result_all.att,
                    att_post=result_post.att,
                    recommendation="inconclusive",
                    gt_details=None,
                    cohorts_compared=cohorts_compared,
                )

            def _warn_untestable() -> None:
                warnings.warn(
                    "Hausman pretest: part of the PT-Post minus PT-All contrast lies in a "
                    "direction with no estimated sampling variation, so the test cannot "
                    "assess it. Returning an inconclusive result.",
                    UserWarning,
                    stacklevel=3,
                )

            if not common_gts:
                return record.returned(_nan_result())

            # A side of one cluster or unit: its variance is missing from V, and the
            # test would reject far too often.
            lone = result_all._lone_estimates()
            assert lone is not None  # no survey design here
            alone = {f"cohort {_label(g)}": lone.treated([g]) for g in cohorts_compared}
            reasons = [f"{name} is {side.on}" for name, side in alone.items() if side is not None]
            if lone.comparison is not None:
                reasons.append(lone.comparison.reason)
            if reasons:
                shown = "; ".join(reasons[:5])
                if len(reasons) > 5:
                    shown += f"; and {len(reasons) - 5} more"
                warnings.warn(
                    f"Hausman pretest: {shown}. The data do not show how that side varies, so "
                    "the test cannot tell PT-All from PT-Post. Returning an inconclusive "
                    "result, which does not support either assumption.",
                    UserWarning,
                    stacklevel=2,
                )
                return record.returned(_nan_result())

            n_units = len(next(iter(eif_all.values())))

            # --- Aggregate to post-treatment ES(e) per Theorem A.1 ---
            # Derive cohort fractions from data for proper weights
            all_units_list = sorted(data[unit].unique())
            unit_cohorts = (
                data.groupby(unit)[first_treat].first().reindex(all_units_list).values.astype(float)
            )
            cohort_fractions: Dict[float, float] = {}
            for g in set(result_all.groups) | set(result_post.groups):
                cohort_fractions[g] = float(np.sum(unit_cohorts == g)) / n_units

            def _aggregate_es(
                gt_effects: Dict, eif_dict: Dict, groups: List, ant: int
            ) -> Dict[int, Tuple[float, np.ndarray]]:
                """Aggregate (g,t) effects to post-treatment ES(e) with WIF-corrected EIF."""
                by_e: Dict[int, List[Tuple[Tuple, float, float, np.ndarray]]] = {}
                for (g, t), d in gt_effects.items():
                    e = int(t - g)
                    if e < -ant:
                        continue
                    if not np.isfinite(d["effect"]):
                        continue
                    if (g, t) not in eif_dict:
                        continue
                    eif_vec = eif_dict[(g, t)]
                    if not np.all(np.isfinite(eif_vec)):
                        continue
                    pg = cohort_fractions.get(g, 0.0)
                    if e not in by_e:
                        by_e[e] = []
                    by_e[e].append(((g, t), d["effect"], pg, eif_vec))

                result: Dict[int, Tuple[float, np.ndarray]] = {}
                for e, items in by_e.items():
                    if e < 0:
                        continue
                    effs = np.array([x[1] for x in items])
                    pgs = np.array([x[2] for x in items])
                    eifs = [x[3] for x in items]
                    gt_pairs_e = [x[0] for x in items]
                    total_pg = pgs.sum()
                    w = pgs / total_pg if total_pg > 0 else np.ones(len(pgs)) / len(pgs)
                    es_eff = float(np.sum(w * effs))
                    es_eif = np.zeros(n_units)
                    for k_idx in range(len(eifs)):
                        es_eif += w[k_idx] * eifs[k_idx]
                    # WIF correction for estimated cohort-size weights
                    es_eif += _EfficientAggregationMixin._compute_wif_contribution(
                        gt_pairs_e, effs, unit_cohorts, cohort_fractions, n_units
                    )
                    result[e] = (es_eff, es_eif)
                return result

            es_all = _aggregate_es(
                {gt: d for gt, d in result_all.group_time_effects.items() if gt in common_set},
                eif_all,
                result_all.groups,
                anticipation,
            )
            es_post = _aggregate_es(
                {gt: d for gt, d in result_post.group_time_effects.items() if gt in common_set},
                eif_post,
                result_post.groups,
                anticipation,
            )

            # Find common post-treatment horizons
            common_e = sorted(set(es_all.keys()) & set(es_post.keys()))
            if not common_e:
                return record.returned(_nan_result())

            delta = np.array([es_post[e][0] - es_all[e][0] for e in common_e])

            # Build ES(e)-level EIF matrices
            eif_all_mat = np.column_stack([es_all[e][1] for e in common_e])
            eif_post_mat = np.column_stack([es_post[e][1] for e in common_e])

            # Filter units with non-finite EIF values
            row_finite = np.all(np.isfinite(eif_all_mat), axis=1) & np.all(
                np.isfinite(eif_post_mat), axis=1
            )
            cl_idx: Optional[np.ndarray] = None
            n_cl: Optional[int] = None
            if cluster_col is not None:
                cl_idx, n_cl = _validate_and_build_cluster_mapping(
                    data, unit, cluster_col, all_units_list
                )
            if not np.all(row_finite):
                eif_all_mat = eif_all_mat[row_finite]
                eif_post_mat = eif_post_mat[row_finite]
                n_units = int(np.sum(row_finite))
                if cl_idx is not None:
                    cl_idx = cl_idx[row_finite]
                    # Recompute effective cluster count and remap to contiguous
                    # indices — entire clusters may have been dropped by filtering
                    unique_cl, cl_idx = np.unique(cl_idx, return_inverse=True)
                    n_cl = len(unique_cl)

            # Variance of delta = ES_post - ES_all, from the paired influence-function
            # differences. Both estimators are asymptotically linear in the same
            # units, so this is the variance of the contrast whatever the PT-All
            # weights are. Theorem A.1 writes it as aCov(ES_post) - aCov(ES_all),
            # which is the same matrix only when PT-All is exactly efficient; the
            # ridge, estimated weights and cluster aggregation all break that
            # identity in a finite sample (REGISTRY, Hausman Note).
            eif_diff_mat = eif_post_mat - eif_all_mat
            if cl_idx is not None and n_cl is not None:
                centered = _cluster_aggregate(eif_diff_mat, cl_idx, n_cl)
                correction = n_cl / (n_cl - 1) if n_cl > 1 else 1.0
                cov_delta = correction * (centered.T @ centered) / (n_units**2)
            else:
                with np.errstate(over="ignore", invalid="ignore"):
                    cov_delta = (eif_diff_mat.T @ eif_diff_mat) / (n_units**2)

            # Scale for the rank rule: the larger of the two estimators' own
            # variances, which change with the outcome's units exactly as cov_delta
            # does (an absolute floor would turn a rejection into "inconclusive" when
            # the outcome is rescaled).
            with np.errstate(over="ignore", invalid="ignore"):
                _var_all = np.sum(eif_all_mat**2, axis=0) / (n_units**2)
                _var_post = np.sum(eif_post_mat**2, axis=0) / (n_units**2)
            _scale = float(np.max(np.concatenate([_var_all, _var_post]))) if len(common_e) else 0.0
            _scale_arg = _scale if np.isfinite(_scale) else None
            if not np.all(np.isfinite(cov_delta)):
                warnings.warn(
                    "Hausman covariance matrix contains non-finite values. "
                    "The test is unreliable.",
                    UserWarning,
                    stacklevel=2,
                )
                return record.returned(_nan_result())
            _es_values = [es_all[e][0] for e in common_e] + [es_post[e][0] for e in common_e]
            _contrast_scale = max(
                float(np.max(np.abs(_es_values))),
                float(np.sqrt(_scale)) if _scale_arg is not None else 0.0,
            )
            # checked before the rank-zero return: with every direction discarded a
            # material contrast must still warn, while coinciding fits stay quiet
            if _hausman_untestable_contrast(delta, cov_delta, _scale_arg, _contrast_scale):
                _warn_untestable()
                return record.returned(_nan_result())
            # What is left of a difference that is zero but for rounding, with a standard
            # error at rounding level, is not evidence for or against either assumption.
            level = outcome_scale(
                r._aggregation_kit.bookkeeping["outcome_scale"] for r in (result_all, result_post)
            )
            cutoff = ROUNDING_SE_RTOL * (level or 0.0)
            sd = np.sqrt(np.diag(cov_delta))
            coincide = (sd <= cutoff) & (np.abs(delta) <= cutoff)
            residue = coincide & (sd > 0)  # an exact 0 needs no warning
            if coincide.any():
                # The result speaks only to the cohorts and event times still tested.
                tested = {e for e, c in zip(common_e, coincide) if not c}
                cohorts_compared = tuple(
                    float(g)
                    for g in sorted(
                        _post_cohorts({(g, t) for (g, t) in common_set if int(t - g) in tested})
                    )
                )
            if residue.any():
                shown = ", ".join(str(e) for e, r in zip(common_e, residue) if r)
                warnings.warn(
                    "Hausman pretest: PT-All and PT-Post give the same estimate up to rounding, "
                    "with a standard error of their difference at the rounding level of the "
                    f"outcome (at most {ROUNDING_SE_RTOL:g} of its largest magnitude), at event "
                    f"time(s) {shown}. "
                    + (
                        "Nothing is left to test, so the result is inconclusive."
                        if coincide.all()
                        else "The test uses the other event times."
                    ),
                    RuntimeWarning,
                    stacklevel=2,
                )
            if coincide.all():
                return record.returned(_nan_result())
            if coincide.any():
                # Without them the rank rule can discard a direction it kept above.
                delta_kept, cov_kept = delta[~coincide], cov_delta[np.ix_(~coincide, ~coincide)]
                if _hausman_untestable_contrast(delta_kept, cov_kept, _scale_arg, _contrast_scale):
                    _warn_untestable()
                    return record.returned(_nan_result())
            H, effective_rank, p_value, _, _ = _hausman_quadratic_form(
                delta[~coincide], cov_delta[np.ix_(~coincide, ~coincide)], scale=_scale_arg
            )
            if effective_rank == 0:
                return record.returned(_nan_result())
            # The chi-square reference takes cov_delta as known. With few treated units for
            # the number of contrasts it is not (REGISTRY, Hausman pretest).
            sampled = np.arange(n_units) if cl_idx is None else cl_idx
            cohort_of = unit_cohorts[row_finite]
            sizes = {g: np.unique(sampled[cohort_of == g]).size for g in cohorts_compared}
            smallest = min(sizes, key=lambda g: sizes[g])
            if sizes[smallest] < _HAUSMAN_UNITS_PER_CONTRAST * effective_rank:
                kind = "units" if cl_idx is None else "clusters"
                warnings.warn(
                    f"Hausman pretest: {sizes[smallest]} treated {kind} in cohort "
                    f"{_label(smallest)} are few for a test of {effective_rank} event times. "
                    "With fewer than "
                    f"{_HAUSMAN_UNITS_PER_CONTRAST} per event time the test can reject valid "
                    "parallel trends far more often than its level. Do not choose between "
                    "pt_assumption='all' and 'post' by this result.",
                    UserWarning,
                    stacklevel=2,
                )
            reject = p_value < alpha

            es_details = pd.DataFrame(
                {
                    "relative_period": common_e,
                    "es_all": [es_all[e][0] for e in common_e],
                    "es_post": [es_post[e][0] for e in common_e],
                    "delta": delta,
                }
            )[~coincide].reset_index(drop=True)

            return record.returned(
                HausmanPretestResult(
                    statistic=H,
                    p_value=p_value,
                    df=effective_rank,
                    reject=reject,
                    alpha=alpha,
                    att_all=result_all.att,
                    att_post=result_post.att,
                    recommendation="pt_post" if reject else "pt_all",
                    gt_details=es_details,
                    cohorts_compared=cohorts_compared,
                )
            )
