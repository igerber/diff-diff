"""Staggered-DDD engine (private).

Holds the estimation core behind `TripleDifference`'s staggered mode (ledger
row M-013). Through 3.x it was shared with the `StaggeredTripleDifference`
class, removed at the 4.0 cut; the body was relocated VERBATIM in phase 3(b)
- the only changes were the three parameterization knobs described below, so
the merge was an API merge and the numbers never moved.

Knobs, passed explicitly by the caller:

  estimator_name   interpolated into every message that names a class
                   ("TripleDifference")
  partition_label  "partition" - the third-dimension vocabulary (the removed
                   class said "eligibility")
  _frame_offset    added to every user-attributed `stacklevel`, so warnings
                   land on the caller through the call depth
                   user -> fit -> _fit_staggered -> core (= 2)

The offset is ALSO mirrored onto `self._warn_frame_offset` for the duration of a
fit, because four helper methods and the shared bootstrap mixin warn from depths
this function cannot reach by argument.

Private module: not exported, and mapped as a member of the
`staggered_triple_diff` group in docs/doc-deps.yaml so /docs-impact still
resolves this engine's methodology docs.
"""

import warnings
from typing import TYPE_CHECKING, Any, Dict, List, NamedTuple, Optional, Tuple, cast

import numpy as np
import pandas as pd

from diff_diff._covariate_support import (
    ComparisonSupport,
    covariate_names,
    uncovered_message,
)
from diff_diff._dr_scores import (
    _LOGIT_SOLVE_COND,
    _OUTCOME_SOLVE_COND,
    first_stage_score,
    logit_working_weights,
    odds_move,
)
from diff_diff._treated_support import record_no_influence
from diff_diff.linalg import (
    _RANK_GUARD_SE_NOTE,
    _check_propensity_diagnostics,
    solve_logit,
)
from diff_diff.staggered import (
    _build_aggregation_kit,
    _design_se_for_cell,
    add_reference_cells,
    select_base_period,
    valid_periods_for_group,
)
from diff_diff.triple_diff_results import TripleDifferenceResults
from diff_diff.utils import (
    RoundingScreen,
    outcome_scale,
    safe_inference,
    validate_anticipation,
)

if TYPE_CHECKING:
    from diff_diff.survey import SurveyDesign

# Type alias for pre-computed structures
PrecomputedData = Dict[str, Any]

# The engine reads both spellings: the underscored library vocabulary
# TripleDifference validates at construction (M-013), and R's compact spellings
# the removed StaggeredTripleDifference class accepted through 3.x (kept so the
# core stays byte-identical to the relocated body).
_NEVER_TREATED = frozenset({"nevertreated", "never_treated"})


def _is_never_treated(control_group: str) -> bool:
    """True for either spelling of the never-treated comparison group."""
    return control_group in _NEVER_TREATED


#: Units (PSUs, if the design names them) that a comparison cohort needs in each
#: eligibility group to enter the GMM weights, plus one per covariate. A library rule:
#: REGISTRY.md, StaggeredTripleDifference, "small comparison cohorts".
_MIN_COMPARISON_UNITS = 5


class _ComparisonSize(NamedTuple):
    """A comparison cohort, in units of positive weight."""

    smaller_group: int  #: units or PSUs in the smaller of its two eligibility groups
    share: float  #: ``n1 * n0 / (n1 + n0)``: inverse variance at equal noise


def _comparison_size(precomputed: "PrecomputedData", cohort: Any) -> _ComparisonSize:
    """Size of ``cohort``; zero if an eligibility group has no unit of positive weight."""
    in_cohort = precomputed["unit_cohorts"] == cohort
    weights = precomputed["survey_weights"]
    if weights is not None:
        in_cohort = in_cohort & (weights > 0)
    rows = [np.flatnonzero(in_cohort & (precomputed["eligibility_per_unit"] == q)) for q in (1, 0)]
    psu = getattr(precomputed["resolved_survey_unit"], "psu", None)
    groups = [len(r) if psu is None else len(np.unique(psu[r])) for r in rows]
    n1, n0 = (len(r) for r in rows)
    return _ComparisonSize(min(groups), n1 * n0 / max(n1 + n0, 1))


def _small_cell_message(g: Any, g_c: Any, t: Any) -> str:
    return f"Small cell size for (g={g}, g_c={g_c}, t={t}). Estimates may be unreliable."


def _small_comparison_message(
    estimator: str,
    left_out: Dict[Any, int],
    n_left_out: int,
    by_size: Dict[Any, int],
    n_by_size: int,
    kind: str,
    n_covariates: int,
) -> str:
    """One warning for a fit with small comparison cohorts.

    ``left_out`` and ``by_size`` map the cohorts to the size of their smaller
    eligibility group, for the ``n_left_out`` cells that leave cohorts out and the
    ``n_by_size`` cells that use size weights.
    """

    def names(cohorts: Dict[Any, int]) -> str:
        return ", ".join(
            f"{'never-treated' if g == 0 else int(g) if g == int(g) else g} ({n})"
            for g, n in sorted(cohorts.items())
        )

    minimum = f"{_MIN_COMPARISON_UNITS + n_covariates} {kind}"
    if n_covariates:
        minimum += f" ({_MIN_COMPARISON_UNITS} plus one per covariate)"
    text = (
        f"{estimator}: some comparison cohorts have fewer than {minimum} in an eligibility "
        f"group. The noise of so few {kind} cannot be estimated reliably, and the "
        f"variance-minimizing weights could rest on them."
    )
    if left_out:
        text += (
            f" Left out of the average over comparison cohorts in {n_left_out} ATT(g,t) cell(s), "
            f"which use the larger cohorts: {names(left_out)}."
        )
        if n_covariates:
            text += (
                " Check that the larger cohorts have covariate values like those of the "
                "treated cohort; otherwise these cells extrapolate."
            )
    if by_size:
        text += (
            f" In {n_by_size} ATT(g,t) cell(s) every comparison cohort is that small: "
            f"{names(by_size)}. These cells weight the cohorts by size, and their standard "
            f"errors can be too small."
        )
    return text + (
        f" In parentheses: {kind} in the smaller eligibility group. results.gmm_weights has the "
        f"weights (0 for a cohort left out). To compare with one cohort throughout, use "
        f"control_group='never_treated' if that cohort is large enough."
    )


class _StaggeredTripleDiffEngineMixin:
    """Estimation core for staggered DDD. Not usable standalone.

    Mixed into `TripleDifference` (and, through 3.x, the removed
    `StaggeredTripleDifference` class), which supplies the constructor
    attributes and the CS aggregation/bootstrap mixins
    this core calls. The annotations below exist because mypy type-checks this
    class independently of its hosts (`attr-defined` is not disabled) - they are
    declarations, never assignments — with ONE exception: `anticipation` is
    re-assigned by the core's fit-time re-validation (the mutation-defense
    re-check normalizes it to a Python int; see `_fit_staggered_core`).
    """

    # Constructor attributes read from the host class. (`anticipation` is
    # additionally RE-ASSIGNED at fit — the validate-and-normalize re-check.)
    estimation_method: str
    control_group: str
    alpha: float
    anticipation: int
    base_period: str
    n_bootstrap: int
    cband: bool
    pscore_trim: float
    cluster: Optional[str]
    rank_deficient_action: str
    epv_threshold: float
    pscore_fallback: str

    # Fit-time state this core assigns.
    is_fitted_: bool
    _first_stage_tracker: Any
    _ps_first_stage_tracker: Any
    _uncovered_cells: Any

    # Warning-attribution offset, mirrored from _fit_staggered_core's
    # _frame_offset for the duration of a fit. A PLAIN class attribute, not a
    # ClassVar: `self._warn_frame_offset = ...` on a ClassVar is a mypy [misc]
    # error ("cannot assign to class variable via instance").
    _warn_frame_offset = 0

    if TYPE_CHECKING:
        # Supplied by the CS aggregation/bootstrap mixins on every host class.
        # Same house pattern as CallawaySantAnnaBootstrapMixin's own stub block,
        # and the same caveat: these signatures must MATCH the implementations
        # they shadow, or the two base classes become incompatible wherever both
        # are mixed in.

        def _aggregate_simple(
            self,
            group_time_effects: Dict,
            influence_func_info: Dict,
            df: Optional[pd.DataFrame],
            unit: Optional[str],
            precomputed: Optional["PrecomputedData"] = None,
            *,
            first_treat: str = "first_treat",
        ) -> Tuple[float, float, Optional[int]]: ...

        def _aggregate_event_study(
            self,
            group_time_effects: Dict,
            influence_func_info: Dict,
            groups: List[Any],
            time_periods: List[Any],
            balance_e: Optional[int] = None,
            df: Optional[pd.DataFrame] = None,
            unit: Optional[str] = None,
            precomputed: Optional["PrecomputedData"] = None,
        ) -> Any: ...

        def _aggregate_by_group(
            self,
            group_time_effects: Dict,
            influence_func_info: Dict,
            groups: List[Any],
            precomputed: Optional["PrecomputedData"] = None,
            df: Optional[pd.DataFrame] = None,
            unit: Optional[str] = None,
        ) -> Dict[Any, Dict[str, Any]]: ...

        def _run_multiplier_bootstrap(
            self,
            group_time_effects: Dict[Tuple[Any, Any], Dict[str, Any]],
            influence_func_info: Dict[Tuple[Any, Any], Dict[str, Any]],
            aggregate: Optional[str],
            balance_e: Optional[int],
            treatment_groups: List[Any],
            time_periods: List[Any],
            df: Any = None,
            unit: Optional[str] = None,
            precomputed: Any = None,
            cband: bool = True,
            *,
            _replay_bitgen_state: Optional[Dict[str, Any]] = None,
            rounding_screen: Optional[RoundingScreen] = None,
        ) -> Any: ...

    def _fit_staggered_core(
        self,
        data: pd.DataFrame,
        outcome: str,
        unit: str,
        time: str,
        first_treat: str,
        partition: str,
        covariates: Optional[List[str]] = None,
        survey_design: Optional["SurveyDesign"] = None,
        *,
        estimator_name: str,
        partition_label: str,
        _frame_offset: int = 0,
    ) -> TripleDifferenceResults:
        """Fit the staggered triple-difference estimator.

        The estimation body is the 3.x `StaggeredTripleDifference.fit` verbatim
        (that class was removed at 4.0; the body lives on here);
        see the module docstring for the three knobs.
        """
        # Body-local alias so the relocated body stays byte-identical (the
        # `time = post` precedent in triple_diff.py). The PARAMETER is
        # `partition`; the third dimension is `eligibility` only internally.
        eligibility = partition
        self._warn_frame_offset = _frame_offset
        try:
            # Identification-assumption guard, enforced in the ENGINE so the
            # surface fails closed on the same input however it was reached.
            # The constructor validates this eagerly; this call additionally
            # covers direct attribute mutation, which bypasses __init__ and
            # set_params alike (and, through 3.x, covered the removed
            # construction-permissive StaggeredTripleDifference class). The
            # assignment form also normalizes a numpy scalar to a Python int
            # before any `g - 1 - anticipation` arithmetic can overflow.
            self.anticipation = validate_anticipation(self.anticipation)
            from diff_diff.survey import (
                _resolve_survey_for_fit,
                _validate_unit_constant_survey,
                compute_survey_metadata,
            )

            resolved_survey, survey_weights, survey_weight_type, survey_metadata = (
                _resolve_survey_for_fit(survey_design, data, "analytical")
            )

            if resolved_survey is not None:
                _validate_unit_constant_survey(data, unit, survey_design)
                if resolved_survey.weight_type != "pweight":
                    raise ValueError(
                        f"{estimator_name} survey support requires "
                        f"weight_type='pweight', got '{resolved_survey.weight_type}'. "
                        f"The survey variance math assumes probability weights."
                    )

            df = data.copy()
            self._validate_inputs(
                df,
                outcome,
                unit,
                time,
                first_treat,
                eligibility,
                covariates,
                partition_label=partition_label,
            )

            # Surface the inf → 0 recategorization the same way StaggeredDiD does
            # (see `staggered.py:1508-1519`). Silently recoding inf would shift
            # units between treated and never-treated pools with no signal
            # (axis-E silent coercion under the Phase 2 audit).
            _inf_mask = np.isposinf(df[first_treat].values)
            if _inf_mask.any():
                n_inf_rows = int(_inf_mask.sum())
                warnings.warn(
                    f"{n_inf_rows} row(s) have first_treat=inf; recoding to 0 (never-treated).",
                    UserWarning,
                    stacklevel=2 + _frame_offset,
                )
            df[first_treat] = df[first_treat].replace([np.inf, float("inf")], 0)

            # Negative cohorts belong to NEITHER population and must fail closed.
            # _precompute_structures builds the treated set from `g > 0` and the
            # never-enabled set from `g == 0`, so a unit encoded with the common
            # `-1` never-treated convention (or `-inf`) is silently dropped from
            # both - it still counts toward n_obs while contributing to no ATT
            # comparison, and the fit returns a plausible finite estimate for a
            # DIFFERENT population (measured: overall_att 3.29438582 -> 2.99470938
            # with n_never_enabled 24 -> 0, no error and no warning).
            # This is the same input axis the +inf branch above already defends,
            # so silence here was a hole in an established contract, not an
            # undocumented input. Raising rather than recoding: unlike +inf, a
            # negative value has no unambiguous intent (-1 as "never" is a
            # convention, not a limit), and guessing would be exactly the silent
            # sample change being fixed.
            _ft_vals = np.asarray(pd.to_numeric(df[first_treat], errors="coerce"), dtype=float)
            _neg_mask = _ft_vals < 0
            if _neg_mask.any():
                _bad = np.unique(_ft_vals[_neg_mask])
                raise ValueError(
                    f"first_treat contains {int(_neg_mask.sum())} row(s) with negative "
                    f"cohort value(s) {sorted(_bad.tolist())}. Never-treated units must "
                    f"be encoded as 0 (or +inf, which is recoded to 0 with a warning); "
                    f"treated cohorts must be positive period labels. Negative values "
                    f"would be excluded from BOTH the treated and the comparison "
                    f"cohorts, silently estimating on a different population."
                )

            precomputed = self._precompute_structures(
                df,
                outcome,
                unit,
                time,
                eligibility,
                covariates,
                resolved_survey=resolved_survey,
                first_treat=first_treat,
            )

            # Recompute survey metadata from unit-level resolved survey
            if resolved_survey is not None and survey_metadata is not None:
                resolved_survey_unit = precomputed.get("resolved_survey_unit")
                if resolved_survey_unit is not None:
                    from diff_diff.survey import (
                        _extract_unit_survey_weights,
                        _warn_lonely_implicit_psu,
                    )

                    _warn_lonely_implicit_psu(resolved_survey_unit, stacklevel=4 + _frame_offset)

                    # Raw (pre-normalization) unit weights for metadata
                    # provenance: compute_survey_metadata expects the ORIGINAL
                    # scale (resolve() rescales pweights to mean 1, so the
                    # resolved weights would misreport sum_weights/
                    # weight_range; scale-invariant fields are unaffected
                    # either way). Read from ``data``: ``df`` has the cohort
                    # column recoded by this point.
                    assert survey_design is not None
                    raw_unit_w = _extract_unit_survey_weights(
                        data, unit, survey_design, precomputed["all_units"]
                    )
                    survey_metadata = compute_survey_metadata(resolved_survey_unit, raw_unit_w)

            # Survey df for t-distribution critical values
            df_survey = precomputed.get("df_survey")
            if (
                df_survey is None
                and resolved_survey is not None
                and hasattr(resolved_survey, "uses_replicate_variance")
                and resolved_survey.uses_replicate_variance
            ):
                df_survey = 0  # Forces NaN inference for undefined replicate df

            treatment_groups = precomputed["treatment_groups"]
            time_periods = precomputed["time_periods"]
            all_units = precomputed["all_units"]
            time_to_col = precomputed["time_to_col"]
            unit_cohorts = precomputed["unit_cohorts"]
            eligibility_per_unit = precomputed["eligibility_per_unit"]
            n_units = len(all_units)

            pscore_cache: Dict = {}

            group_time_effects: Dict[Tuple, Dict[str, Any]] = {}
            influence_func_info: Dict[Tuple, Dict[str, Any]] = {}
            comparison_group_counts: Dict[Tuple, int] = {}
            gmm_weights_store: Dict[Tuple, Dict] = {}
            # Comparison cohorts too small for the GMM weights: size by cohort, and the
            # cells that leave them out or weight by size. One warning per fit.
            n_covariates = len(covariates) if covariates else 0
            min_comparison_size = _MIN_COMPARISON_UNITS + n_covariates
            comparison_sizes = {
                gc: _comparison_size(precomputed, gc) for gc in (0, *treatment_groups)
            }
            # By cell, the cohorts in the average. Not the same as a nonzero weight: the
            # GMM solve can give a weight of 0, or one that is 0 up to rounding.
            comparisons_used: Dict[Tuple, List[Any]] = {}
            small_left_out: Dict[Any, int] = {}
            small_by_size: Dict[Any, int] = {}
            n_cells_left_out = n_cells_by_size = 0
            epv_diagnostics: Optional[Dict[Tuple, Dict[str, Any]]] = (
                {} if (covariates and self.estimation_method in ("ipw", "dr")) else None
            )

            # One entry per nuisance fit that dropped a column or a direction,
            # across all (g, g_c, t) cells: outcome fits, and propensity fits.
            # Each surfaces as ONE aggregate warning below.
            self._first_stage_tracker: List[float] = []
            self._ps_first_stage_tracker: List[float] = []
            # Comparisons whose units do not cover the covariates of the
            # treated units, with the covariates' names. One warning per fit.
            # In order; a dict because the same entry can come up more than once.
            self._uncovered_cells: Dict[Tuple[str, Tuple[str, ...]], None] = {}

            # A positive cohort with NO eligible treated units (every unit
            # partition==0) cannot identify ATT(g,t): the DDD contrast needs the
            # eligible-treated cell. Such a cohort silently contributed nothing
            # while still being advertised in `groups`, so the aggregate narrowed
            # with no statement of which cohort dropped out (the only warnings
            # naming it describe its role as a COMPARISON cohort for other g).
            # Warn per deficient cohort; the estimate itself is unchanged and
            # remains valid for the cohorts that do identify.
            for _g in treatment_groups:
                _n_elig = int(np.sum((unit_cohorts == _g) & (eligibility_per_unit == 1)))
                if _n_elig == 0:
                    _n_units_g = int(np.sum(unit_cohorts == _g))
                    warnings.warn(
                        f"Enabling cohort g={_g} has no eligible treated units "
                        f"(partition==1) among its {_n_units_g} unit(s), so ATT(g,t) is "
                        f"unidentified there and the cohort contributes to no aggregate. "
                        f"It is excluded from `groups`; the reported estimate covers the "
                        f"remaining cohort(s) only.",
                        UserWarning,
                        stacklevel=2 + _frame_offset,
                    )

            for g in treatment_groups:
                if self._get_base_period(g, g, time_periods) is None:
                    before = f"{g} - {self.anticipation}" if self.anticipation else f"{g}"
                    warnings.warn(
                        f"Enabling cohort g={g} has no observed period before {before} "
                        f"(the panel starts at {time_periods[0]}), so it has no base period "
                        f"and none of its effects can be estimated. The cohort is left out "
                        f"of the ATT; the reported estimate covers the remaining cohort(s) "
                        f"only.",
                        UserWarning,
                        stacklevel=2 + _frame_offset,
                    )
                    continue

                # Every period but the universal base, or (varying base) every
                # period but the first observed one, which has no earlier base.
                for t in valid_periods_for_group(
                    self.base_period, self.anticipation, g, time_periods, time_periods
                ):
                    base_period_val: Any = self._get_base_period(g, t, time_periods)

                    has_never_enabled = bool(np.any(unit_cohorts == 0))

                    if _is_never_treated(self.control_group):
                        # Only use never-enabled cohort as comparison
                        valid_gc = [0] if has_never_enabled else []
                    else:
                        # Use all valid comparison cohorts (not-yet-treated + never)
                        # Threshold accounts for anticipation: cohorts that start
                        # treatment within the anticipation window are contaminated.
                        nyt_threshold = max(t, base_period_val) + self.anticipation
                        valid_gc = [gc for gc in treatment_groups if gc > nyt_threshold and gc != g]
                        if has_never_enabled:
                            valid_gc = [0] + valid_gc

                    if not valid_gc:
                        warnings.warn(
                            f"No valid comparison groups for (g={g}, t={t}), skipping.",
                            UserWarning,
                            stacklevel=2 + _frame_offset,
                        )
                        continue

                    treated_mask = (unit_cohorts == g) & (eligibility_per_unit == 1)
                    n_treated = int(np.sum(treated_mask))
                    if n_treated == 0:
                        continue

                    att_vec = []
                    inf_matrix = []
                    gc_labels = []

                    # The small cohorts are estimated only if no other comparison has an
                    # estimate: what is left out can neither stop the fit nor warn. A
                    # cohort without units in an eligibility group is not "small"; its
                    # comparison is skipped with a warning of its own.
                    small = [
                        gc
                        for gc in valid_gc
                        if 0 < comparison_sizes[gc].smaller_group < min_comparison_size
                    ]
                    left_out: List[Any] = []
                    size_weights: Optional[np.ndarray] = None
                    for candidates in ([gc for gc in valid_gc if gc not in small], small):
                        for gc in candidates:
                            result = self._compute_ddd_gt_gc(
                                precomputed,
                                g,
                                gc,
                                t,
                                base_period_val,
                                covariates,
                                pscore_cache,
                                epv_diagnostics=epv_diagnostics,
                            )
                            if result is None:
                                continue
                            att_gc, inf_gc = result
                            if not np.isfinite(att_gc):
                                continue

                            att_vec.append(att_gc)
                            inf_matrix.append(inf_gc)
                            gc_labels.append(gc)
                        if gc_labels:
                            if candidates is not small:
                                left_out = small
                            elif len(gc_labels) > 1:
                                shares = np.array([comparison_sizes[gc].share for gc in gc_labels])
                                size_weights = shares / shares.sum()
                            break

                    if len(gc_labels) == 1:
                        # A single comparison keeps its weight of 1, with the warning that
                        # _compute_ddd_gt_gc gives for a small cohort g.
                        own, other = (
                            min(
                                np.sum((unit_cohorts == c) & (eligibility_per_unit == q))
                                for q in (0, 1)
                            )
                            for c in (g, gc_labels[0])
                        )
                        if other < 5 <= own:
                            warnings.warn(
                                _small_cell_message(g, gc_labels[0], t),
                                UserWarning,
                                stacklevel=2 + _frame_offset,
                            )

                    if not att_vec:
                        continue

                    # The units that enter this cell: SURVIVING comparison cohorts only.
                    surviving_units = treated_mask.copy()
                    for gc in gc_labels:
                        surviving_units |= (unit_cohorts == gc) | (unit_cohorts == g)

                    att_gmm, inf_gmm, gmm_w, se_gt = self._combine_gmm(
                        np.array(att_vec),
                        np.array(inf_matrix),
                        n_units,
                        fixed_weights=size_weights,
                    )

                    if not np.isfinite(att_gmm):
                        continue

                    # INVARIANT: np.where over boolean masks -> duplicate-free
                    # index arrays (fancy-+= scatter contract, see
                    # staggered_aggregation._combined_if_fast).
                    treated_idx = np.where(treated_mask)[0]
                    treated_inf = inf_gmm[treated_idx]
                    nonzero_mask = (inf_gmm != 0) & ~treated_mask
                    control_idx = np.where(nonzero_mask)[0]
                    control_inf = inf_gmm[control_idx]
                    n_control = int(np.sum(nonzero_mask))
                    inf_info_gt = {
                        "treated_idx": treated_idx,
                        "control_idx": control_idx,
                        "treated_inf": treated_inf,
                        "control_inf": control_inf,
                    }
                    record_no_influence(inf_info_gt, surviving_units)

                    # Design-aware per-(g,t) SE - the CallawaySantAnna per-cell
                    # contract (staggered._design_se_for_cell). Under a
                    # replicate or PSU design the cell SE comes from the
                    # GMM-combined IF (the psi the aggregates consume) through
                    # the design variance: replicate IF variance with a
                    # cell-local df, or CR1 on the PSU totals (NaN = clustered
                    # variance unidentified, propagated). Every other fit
                    # keeps `se_gt` bit-identically - R's GMM formula for
                    # multi-comparison-group cells, sqrt(sum(IF^2))/n
                    # for single-comparison-group ones.
                    se_gt, cell_df = _design_se_for_cell(
                        inf_info_gt,
                        precomputed.get("resolved_survey_unit"),
                        se_gt,
                        df_survey,
                    )

                    if not np.isfinite(se_gt) or se_gt <= 0:
                        se_gt = np.nan

                    t_stat, p_value, conf_int = safe_inference(
                        att_gmm, se_gt, alpha=self.alpha, df=cell_df
                    )

                    group_time_effects[(g, t)] = {
                        "effect": att_gmm,
                        "se": se_gt,
                        "t_stat": t_stat,
                        "p_value": p_value,
                        "conf_int": conf_int,
                        "n_treated": n_treated,
                        "n_control": n_control,
                    }
                    influence_func_info[(g, t)] = inf_info_gt
                    comparisons_used[(g, t)] = gc_labels
                    comparison_group_counts[(g, t)] = len(gc_labels)
                    gmm_weights_store[(g, t)] = dict(zip(gc_labels, gmm_w.tolist()))
                    if left_out:
                        n_cells_left_out += 1
                        for gc in left_out:
                            gmm_weights_store[(g, t)][gc] = 0.0
                            small_left_out[gc] = comparison_sizes[gc].smaller_group
                    elif size_weights is not None:
                        n_cells_by_size += 1
                        for gc in gc_labels:
                            small_by_size[gc] = comparison_sizes[gc].smaller_group

            # Outcome fits that dropped a covariate direction (constant, collinear
            # or with a level far beyond its spread): one warning per fit.
            if self._first_stage_tracker and self.rank_deficient_action != "silent":
                n_cells = len(self._first_stage_tracker)
                finite_conds = [c for c in self._first_stage_tracker if np.isfinite(c)]
                max_cond = max(finite_conds) if finite_conds else float("inf")
                warnings.warn(
                    f"Rank-deficient X'WX detected in the outcome-regression "
                    f"influence-function step for {n_cells} (g, g_c, t) pair(s): "
                    f"rank-deficient first-stage fit, redundant direction(s) dropped. "
                    f"Max condition number of affected X'WX: {max_cond:.2e}. "
                    f"Standard errors use the directions the fit kept; consider "
                    f"dropping collinear covariates or using "
                    f"estimation_method='ipw' to avoid the OR projection. "
                    f"{_RANK_GUARD_SE_NOTE}",
                    UserWarning,
                    stacklevel=2 + _frame_offset,
                )

            # The same for the propensity fits.
            if self._ps_first_stage_tracker and self.rank_deficient_action != "silent":
                n_cells = len(self._ps_first_stage_tracker)
                finite_conds = [c for c in self._ps_first_stage_tracker if np.isfinite(c)]
                max_cond = max(finite_conds) if finite_conds else float("inf")
                warnings.warn(
                    f"Rank-deficient X'WX detected in the propensity-score "
                    f"Hessian for {n_cells} (g, g_c, t) pair(s): rank-deficient "
                    f"first-stage fit, redundant direction(s) dropped. Max condition number "
                    f"of affected X'WX: {max_cond:.2e}. IPW/DR influence-function "
                    f"corrections use the directions the fit kept; consider "
                    f"dropping collinear propensity-score covariates or using "
                    f"estimation_method='reg' to avoid the PS path. {_RANK_GUARD_SE_NOTE}",
                    UserWarning,
                    stacklevel=2 + _frame_offset,
                )

            # Consolidated EPV summary warning
            if epv_diagnostics:
                low_epv = {k: v for k, v in epv_diagnostics.items() if v.get("is_low")}
                if low_epv:
                    n_affected = len(low_epv)
                    n_total = len(epv_diagnostics)
                    min_entry = min(low_epv.values(), key=lambda v: v["epv"])
                    min_g = min(low_epv.keys(), key=lambda k: low_epv[k]["epv"])
                    warnings.warn(
                        f"Low Events Per Variable (EPV) detected in "
                        f"{n_affected} of {n_total} cohort-time cell(s). "
                        f"Minimum EPV: {min_entry['epv']:.1f} (cohort g={min_g[0]}). "
                        f"Consider estimation_method='reg' or fewer covariates. "
                        f"Call results.epv_summary() for per-cohort details.",
                        UserWarning,
                        stacklevel=2 + _frame_offset,
                    )

            if not group_time_effects:
                message = (
                    "No valid group-time effects could be computed. "
                    f"Check that the data has sufficient variation in treatment "
                    f"timing and {partition_label}."
                )
                if self._uncovered_cells:
                    message += " " + self._uncovered_message()
                raise ValueError(message)
            if small_left_out or small_by_size:
                has_psu = getattr(precomputed["resolved_survey_unit"], "psu", None) is not None
                warnings.warn(
                    _small_comparison_message(
                        estimator_name,
                        small_left_out,
                        n_cells_left_out,
                        small_by_size,
                        n_cells_by_size,
                        "PSUs" if has_psu else "units",
                        n_covariates,
                    ),
                    UserWarning,
                    stacklevel=2 + _frame_offset,
                )
            if self._uncovered_cells:
                warnings.warn(
                    self._uncovered_message(
                        "These comparisons are left out: a cell (g, t) uses its other "
                        "comparison cohorts, and is missing from the results if it has none. "
                        "The overall ATT and all other averages use the remaining cells only."
                    ),
                    UserWarning,
                    stacklevel=2 + _frame_offset,
                )

            # For aggregation: use eligible-treated-only cohort assignments so
            # WIF weights match the point estimate weights (n_treated per cohort,
            # i.e. P(S=g, Q=1)). This matches the paper's Eq 4.13 which defines
            # aggregation weights over the treated population (G_i defined only
            # for Q=1 units). Ineligible units get cohort=0 so they don't
            # contribute to pg for any treatment group.
            # Both precomputed["unit_cohorts"] AND df[first_treat] must be
            # zeroed for ineligible units because the WIF code reads both.
            precomputed_agg = dict(precomputed)
            cohorts_for_agg = precomputed["unit_cohorts"].copy()
            cohorts_for_agg[eligibility_per_unit == 0] = 0
            precomputed_agg["unit_cohorts"] = cohorts_for_agg

            df_agg = df.copy()
            df_agg.loc[df_agg[eligibility] == 0, first_treat] = 0

            # Universal base: each estimated cohort's base period enters as a zero
            # reference cell, as in CallawaySantAnna.fit, weighted (like the other
            # cells) by the cohort's eligible-treated mass.
            reference_event_times: Optional[Tuple[Any, ...]] = None
            if self.base_period == "universal":
                realized = {g for g, _ in group_time_effects}
                reference_event_times, _ = add_reference_cells(
                    [g for g in treatment_groups if g in realized],
                    self.anticipation,
                    group_time_effects,
                    influence_func_info,
                    precomputed_agg,
                    time_periods,
                )

            # Withhold inference at the rounding level of the outcome (one screen
            # per inference regime, as in CallawaySantAnna.fit).
            # The scale comes from the outcomes that enter an estimated cell: its
            # treated and comparison cohorts at its two periods.
            weights = precomputed["survey_weights"]
            in_domain = np.ones(n_units, dtype=bool) if weights is None else weights > 0
            scale = outcome_scale(
                precomputed["outcome_matrix"][
                    np.isin(unit_cohorts, [g, *comparison]) & in_domain, time_to_col[period]
                ]
                for (g, t), comparison in comparisons_used.items()
                for period in (self._get_base_period(g, t, time_periods), t)
            )
            screen = RoundingScreen(scale)
            screen.rows(group_time_effects, "cell")

            # Overall ATT via aggregation mixin
            overall_att, overall_se, overall_effective_df = self._aggregate_simple(
                group_time_effects,
                influence_func_info,
                df_agg,
                unit,
                precomputed_agg,
                first_treat=first_treat,
            )
            # Preserve the ORIGINAL survey df before the simple-overall statistic mutates
            # it below. The post-fit Eq. 4.14 overall (aggregate('simple',
            # weights='event_time')) must fall back to this original df, never to the
            # simple overall's per-statistic replicate df — the two statistics can drop
            # different replicate subsets, so reusing the simple overall's df would
            # silently give the Eq. 4.14 overall the wrong p-value/CI. Carried to the
            # aggregation kit below.
            df_survey_original = df_survey
            # Use per-statistic effective df from replicate aggregation if available;
            # otherwise fall back to the original df from the survey design.
            if overall_effective_df is not None:
                df_survey = overall_effective_df
                if survey_metadata is not None:
                    survey_metadata.df_survey = df_survey
            overall_t_stat, overall_p_value, overall_conf_int = safe_inference(
                overall_att, overall_se, alpha=self.alpha, df=df_survey
            )
            overall_se, overall_t_stat, overall_p_value, overall_conf_int = screen.scalar(
                "overall", overall_se, overall_t_stat, overall_p_value, overall_conf_int
            )

            # Event-study / cohort aggregations and the paper's Eq. 4.14 overall are
            # POST-FIT since 4.0 (rows M-014 / M-140 / M-141): results.aggregate()
            # recomputes them from the retained kit (bootstrapped fits replay the
            # multiplier bootstrap from the kit's RNG state).

            # Reject replicate-weight designs for bootstrap — replicate variance
            # is an analytical alternative, not compatible with bootstrap
            if (
                self.n_bootstrap > 0
                and resolved_survey is not None
                and hasattr(resolved_survey, "uses_replicate_variance")
                and resolved_survey.uses_replicate_variance
            ):
                raise NotImplementedError(
                    f"{estimator_name} bootstrap (n_bootstrap > 0) is not "
                    "supported with replicate-weight survey designs. Replicate "
                    "weights provide analytical variance; use n_bootstrap=0 instead."
                )

            # Bootstrap
            bootstrap_results = None
            cband_crit_value = None
            if self.n_bootstrap > 0:
                screen = RoundingScreen(scale)
                bootstrap_results = self._run_multiplier_bootstrap(
                    group_time_effects,
                    influence_func_info,
                    None,
                    None,
                    treatment_groups,
                    time_periods,
                    df_agg,
                    unit,
                    precomputed_agg,
                    self.cband,
                    rounding_screen=screen,
                )
                if bootstrap_results is not None:
                    overall_se = bootstrap_results.overall_att_se
                    overall_t_stat, overall_p_value, overall_conf_int = safe_inference(
                        overall_att, overall_se, alpha=self.alpha, df=df_survey
                    )
                    overall_conf_int = bootstrap_results.overall_att_ci
                    overall_p_value = bootstrap_results.overall_att_p_value

                    # Update group-time effects with bootstrap SEs
                    if bootstrap_results.group_time_ses:
                        for gt_key in group_time_effects:
                            if gt_key in bootstrap_results.group_time_ses:
                                group_time_effects[gt_key]["se"] = bootstrap_results.group_time_ses[
                                    gt_key
                                ]
                                group_time_effects[gt_key]["conf_int"] = (
                                    bootstrap_results.group_time_cis[gt_key]
                                )
                                group_time_effects[gt_key]["p_value"] = (
                                    bootstrap_results.group_time_p_values[gt_key]
                                )
                                t_val, _, _ = safe_inference(
                                    group_time_effects[gt_key]["effect"],
                                    bootstrap_results.group_time_ses[gt_key],
                                    alpha=self.alpha,
                                    df=df_survey,
                                )
                                group_time_effects[gt_key]["t_stat"] = t_val

            screen.warn(estimator_name, ("overall", "cell"))

            n_treated_units = int(np.sum((unit_cohorts > 0) & (eligibility_per_unit == 1)))
            n_control_units = n_units - n_treated_units
            n_never_enabled = int(np.sum(unit_cohorts == 0))
            n_eligible = int(np.sum(eligibility_per_unit == 1))
            n_ineligible = int(np.sum(eligibility_per_unit == 0))

            results = TripleDifferenceResults(
                att=overall_att,
                se=overall_se,
                t_stat=overall_t_stat,
                p_value=overall_p_value,
                conf_int=overall_conf_int,
                n_obs=len(df),
                estimation_method=self.estimation_method,
                alpha=self.alpha,
                inference_method="bootstrap" if bootstrap_results is not None else "analytical",
                vcov_type=None,
                n_bootstrap=self.n_bootstrap if bootstrap_results is not None else None,
                survey_metadata=survey_metadata,
                epv_diagnostics=epv_diagnostics if epv_diagnostics else None,
                epv_threshold=self.epv_threshold,
                pscore_fallback=self.pscore_fallback,
                design="staggered",
                group_time_effects=group_time_effects,
                # Cohorts that actually produced at least one (g, t) cell. A
                # cohort can drop out for several reasons (no eligible treated
                # units, no valid comparison cohort, every base period outside
                # the panel); reporting the INPUT roster made `groups` and
                # `n_groups` claim coverage the estimate does not have. Derived
                # from the realised cells so it is honest for every reason,
                # order-preserving against the sorted input roster.
                groups=[g for g in treatment_groups if g in {gt[0] for gt in group_time_effects}],
                time_periods=time_periods,
                n_treated_units=n_treated_units,
                n_control_units=n_control_units,
                n_never_enabled=n_never_enabled,
                n_eligible=n_eligible,
                n_ineligible=n_ineligible,
                control_group=self.control_group,
                base_period=self.base_period,
                anticipation=self.anticipation,
                pscore_trim=self.pscore_trim,
                bootstrap_results=bootstrap_results,
                cband_crit_value=cband_crit_value,
                comparison_group_counts=comparison_group_counts,
                gmm_weights=gmm_weights_store,
                reference_event_times=reference_event_times,
            )
            # Post-fit aggregation kit (spec section 6): built HERE because
            # neither the eligibility-zeroed `precomputed_agg` nor
            # `influence_func_info` survives fit(). The kit retains the ZEROED
            # copy - the aggregation weights use the eligible-treated
            # population P(S=g, Q=1), the REGISTRY "Deviation from R" - so a
            # post-fit aggregate() reproduces the fit-time numbers. The builder
            # is annotated for CallawaySantAnna but reads only alpha /
            # anticipation / cband / _BOOTSTRAP_LABEL (the DMLDiD precedent).
            kit = _build_aggregation_kit(
                cast(Any, self),
                precomputed_agg,
                influence_func_info,
                group_time_effects,
                is_survey_fit=survey_metadata is not None,
                bootstrap_results=bootstrap_results,
                covariates=covariates,
            )
            if kit is not None:
                # The Eq. 4.14 overall's df rule needs the fit's sentinelled,
                # PRE-mutation survey df (None on plain fits -> normal
                # reference; the survey df on survey fits; 0 on replicate
                # designs with undefined df). The whitelisted `df_survey`
                # bookkeeping key is the RAW precomputed value, so carry the
                # engine's resolved one as a fit-time derived key.
                kit.bookkeeping["ddd_df_survey_original"] = df_survey_original
                kit.bookkeeping["outcome_scale"] = scale
                # "unit_cohorts" there has the ineligible units zeroed; the event
                # study's support counts need the four groups of each contrast.
                kit.bookkeeping["ddd_groups"] = (unit_cohorts, eligibility_per_unit)
            results._aggregation_kit = kit
            results._headline_se_withheld = ("overall", None) in screen.withheld
            self.results_ = results
            self.is_fitted_ = True
            return self.results_
        finally:
            self._warn_frame_offset = 0

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    def _validate_inputs(
        self,
        df: pd.DataFrame,
        outcome: str,
        unit: str,
        time: str,
        first_treat: str,
        eligibility: str,
        covariates: Optional[List[str]],
        *,
        partition_label: str = "eligibility",
    ) -> None:
        """Validate input data."""
        required_cols = [outcome, unit, time, first_treat, eligibility]
        if covariates:
            required_cols.extend(covariates)
        missing = [c for c in required_cols if c not in df.columns]
        if missing:
            raise ValueError(f"Missing columns: {missing}")

        elig_vals = df[eligibility].dropna().unique()
        if not set(elig_vals).issubset({0, 1, 0.0, 1.0}):
            raise ValueError(
                f"{partition_label.capitalize()} column '{eligibility}' must be binary (0/1). "
                f"Found values: {sorted(elig_vals)}"
            )
        elig_by_unit = df.groupby(unit)[eligibility].nunique()
        varying = elig_by_unit[elig_by_unit > 1]
        if len(varying) > 0:
            raise ValueError(
                f"{partition_label.capitalize()} must be time-invariant within units. "
                f"Found {len(varying)} units with varying {partition_label}."
            )
        for col in [outcome, first_treat, eligibility]:
            if df[col].isna().any():
                raise ValueError(f"Column '{col}' contains missing values.")

        # Reject non-finite outcomes (Inf/-Inf)
        if not np.all(np.isfinite(df[outcome])):
            raise ValueError(
                f"Column '{outcome}' contains non-finite values (Inf/-Inf). "
                "All outcome values must be finite."
            )

        # Reject non-finite covariates
        if covariates:
            for cov in covariates:
                if df[cov].isna().any():
                    raise ValueError(f"Covariate '{cov}' contains missing values.")
                if not np.all(np.isfinite(df[cov])):
                    raise ValueError(f"Covariate '{cov}' contains non-finite values.")
        if df[eligibility].nunique() < 2:
            raise ValueError(
                "Need both eligible (Q=1) and ineligible (Q=0) units. "
                f"Only found Q={df[eligibility].unique()[0]}."
            )

        # Check unique (unit, time) pairs — no duplicate rows
        dup = df.duplicated(subset=[unit, time], keep=False)
        if dup.any():
            raise ValueError(
                f"Duplicate (unit, time) rows found. "
                f"{int(dup.sum())} duplicates detected. Panel must have unique rows."
            )

        # Check balanced panel — every unit observed in exactly the global period set
        global_periods = set(df[time].unique())
        n_global_periods = len(global_periods)
        unit_period_sets = df.groupby(unit)[time].apply(set)
        mismatched = unit_period_sets[unit_period_sets != global_periods]
        if len(mismatched) > 0:
            raise ValueError(
                "Unbalanced panel detected. All units must be observed in "
                f"all {n_global_periods} periods. "
                f"Found {len(mismatched)} units with different period sets."
            )

        # Check time-invariant first_treat
        ft_by_unit = df.groupby(unit)[first_treat].nunique()
        varying_ft = ft_by_unit[ft_by_unit > 1]
        if len(varying_ft) > 0:
            raise ValueError(
                f"first_treat must be time-invariant within units. "
                f"Found {len(varying_ft)} units with varying first_treat."
            )

        # Check time-invariant covariates
        if covariates:
            for cov in covariates:
                cov_nunique = df.groupby(unit)[cov].nunique()
                varying_cov = cov_nunique[cov_nunique > 1]
                if len(varying_cov) > 0:
                    raise ValueError(
                        f"Covariate '{cov}' must be time-invariant within units. "
                        f"Found {len(varying_cov)} units with varying values."
                    )

    # ------------------------------------------------------------------
    # Precomputation
    # ------------------------------------------------------------------

    def _precompute_structures(
        self,
        df: pd.DataFrame,
        outcome: str,
        unit: str,
        time: str,
        eligibility: str,
        covariates: Optional[List[str]],
        resolved_survey=None,
        first_treat: str = "first_treat",
    ) -> PrecomputedData:
        """Build precomputed structures for efficient computation.

        ``first_treat`` names the cohort column of ``df``.
        """
        all_units = np.array(sorted(df[unit].unique()))
        time_periods = sorted(df[time].unique())
        n_units = len(all_units)
        n_periods = len(time_periods)

        unit_to_idx = {u: i for i, u in enumerate(all_units)}
        time_to_col = {t: j for j, t in enumerate(time_periods)}

        outcome_matrix = np.full((n_units, n_periods), np.nan)
        for _, row in df.iterrows():
            u_idx = unit_to_idx[row[unit]]
            t_idx = time_to_col[row[time]]
            outcome_matrix[u_idx, t_idx] = row[outcome]

        unit_df = df.groupby(unit).first().reindex(all_units)
        unit_cohorts = unit_df[first_treat].values.astype(float)
        eligibility_per_unit = unit_df[eligibility].values.astype(int)

        treatment_groups = sorted([g for g in np.unique(unit_cohorts) if g > 0])

        covariate_matrix = None
        if covariates:
            cov_wide = {}
            for cov in covariates:
                cov_vals = np.full(n_units, np.nan)
                for u_id, idx in unit_to_idx.items():
                    u_data = df.loc[df[unit] == u_id, cov]
                    if len(u_data) > 0:
                        cov_vals[idx] = u_data.iloc[0]
                cov_wide[cov] = cov_vals
            covariate_matrix = np.column_stack(list(cov_wide.values()))

        # Extract per-unit survey weights and collapse design to unit level
        survey_weights_arr = None
        resolved_survey_unit = None
        if resolved_survey is not None:
            from diff_diff.survey import collapse_survey_to_unit_level

            survey_weights_arr = (
                pd.Series(resolved_survey.weights, index=df.index)
                .groupby(df[unit])
                .first()
                .reindex(all_units)
                .values.astype(np.float64)
            )
            # Normalize to sum=n for aggregation/rescaling (matches pweight
            # convention). Raw weights preserved in resolved_survey_unit for
            # replicate w_r/w_full ratios — those are inherently scale-invariant.
            sw_sum = np.sum(survey_weights_arr)
            if sw_sum > 0:
                survey_weights_arr = survey_weights_arr * (len(survey_weights_arr) / sw_sum)
            resolved_survey_unit = collapse_survey_to_unit_level(
                resolved_survey, df, unit, all_units
            )

        return {
            "all_units": all_units,
            "unit_to_idx": unit_to_idx,
            "time_periods": time_periods,
            "time_to_col": time_to_col,
            "outcome_matrix": outcome_matrix,
            "unit_cohorts": unit_cohorts,
            "eligibility_per_unit": eligibility_per_unit,
            "treatment_groups": treatment_groups,
            "covariate_matrix": covariate_matrix,
            "n_units": n_units,
            "n_periods": n_periods,
            "survey_weights": survey_weights_arr,
            "resolved_survey_unit": resolved_survey_unit,
            "df_survey": (
                resolved_survey_unit.df_survey if resolved_survey_unit is not None else None
            ),
        }

    # ------------------------------------------------------------------
    # Base period
    # ------------------------------------------------------------------

    def _get_base_period(self, g: Any, t: Any, observed_sorted: List) -> Optional[Any]:
        """Base period of cell ``(g, t)``: an observed period, or None if there is none.

        CallawaySantAnna's positional rule (:func:`select_base_period`): the last
        observed period before ``g - anticipation``, and under the varying base the
        last observed period before ``t`` for pre-treatment cells. Unlike there, the
        varying base counts the cells inside the anticipation window
        (``g - anticipation <= t < g``) as post-treatment, as the ATT does.
        """
        in_window = t >= g - self.anticipation
        return select_base_period(
            "universal" if in_window else self.base_period,
            self.anticipation,
            g,
            t,
            observed_sorted,
        )

    # ------------------------------------------------------------------
    # Three-DiD DDD for one (g, g_c, t) triple
    # ------------------------------------------------------------------

    def _uncovered_message(self, consequence: str = "") -> str:
        return uncovered_message(
            type(self).__name__, list(self._uncovered_cells), consequence, "ATT(g,t) comparison(s)"
        )

    def _compute_ddd_gt_gc(
        self,
        precomputed: PrecomputedData,
        g: Any,
        g_c: Any,
        t: Any,
        base_period_val: Any,
        covariates: Optional[List[str]],
        pscore_cache: Dict,
        epv_diagnostics: Optional[Dict] = None,
    ) -> Optional[Tuple[float, np.ndarray]]:
        """
        Compute DDD ATT for one (g, g_c, t) triple.

        Returns (att_ddd, inf_full) or None. ``inf_full`` is by unit and on the scale of
        its contribution to the estimate: SE = sqrt(sum(inf_full^2)).
        """
        outcome_matrix = precomputed["outcome_matrix"]
        time_to_col = precomputed["time_to_col"]
        unit_cohorts = precomputed["unit_cohorts"]
        eligibility_per_unit = precomputed["eligibility_per_unit"]
        covariate_matrix = precomputed["covariate_matrix"]
        n_units = precomputed["n_units"]
        survey_weights = precomputed.get("survey_weights")

        t_col = time_to_col[t]
        b_col = time_to_col[base_period_val]

        # Four sub-groups within this (g, g_c) cell
        treated_mask = (unit_cohorts == g) & (eligibility_per_unit == 1)  # subgroup 4
        sub_a_mask = (unit_cohorts == g) & (eligibility_per_unit == 0)  # subgroup 3
        sub_b_mask = (unit_cohorts == g_c) & (eligibility_per_unit == 1)  # subgroup 2
        sub_c_mask = (unit_cohorts == g_c) & (eligibility_per_unit == 0)  # subgroup 1

        n_treated = int(np.sum(treated_mask))
        n_a = int(np.sum(sub_a_mask))
        n_b = int(np.sum(sub_b_mask))
        n_c = int(np.sum(sub_c_mask))

        # Check for empty subgroups (by count or by survey weight mass)
        empty = []
        if n_treated == 0:
            empty.append(f"(S={g},Q=1)")
        if n_a == 0:
            empty.append(f"(S={g},Q=0)")
        if n_b == 0:
            empty.append(f"(S={g_c},Q=1)")
        if n_c == 0:
            empty.append(f"(S={g_c},Q=0)")
        # Zero survey-weight mass after subpopulation filtering = effectively empty
        if not empty and survey_weights is not None:
            if np.sum(survey_weights[treated_mask]) <= 0:
                empty.append(f"(S={g},Q=1,mass=0)")
            if np.sum(survey_weights[sub_a_mask]) <= 0:
                empty.append(f"(S={g},Q=0,mass=0)")
            if np.sum(survey_weights[sub_b_mask]) <= 0:
                empty.append(f"(S={g_c},Q=1,mass=0)")
            if np.sum(survey_weights[sub_c_mask]) <= 0:
                empty.append(f"(S={g_c},Q=0,mass=0)")
        if empty:
            warnings.warn(
                f"Empty subgroup(s) {', '.join(empty)} for "
                f"(g={g}, g_c={g_c}, t={t}). "
                "Comparison unidentified, skipping.",
                UserWarning,
                stacklevel=3 + self._warn_frame_offset,
            )
            return None

        if min(n_treated, n_a) < 5:
            warnings.warn(
                _small_cell_message(g, g_c, t),
                UserWarning,
                stacklevel=3 + self._warn_frame_offset,
            )

        # Outcome changes
        delta_y_all = outcome_matrix[:, t_col] - outcome_matrix[:, b_col]
        valid = np.isfinite(delta_y_all)
        for m in [treated_mask, sub_a_mask, sub_b_mask, sub_c_mask]:
            if not np.all(valid[m]):
                return None

        if covariate_matrix is not None:
            X_treated = covariate_matrix[treated_mask]
            w_treated = None if survey_weights is None else survey_weights[treated_mask]
            other = "never-enabled units" if g_c == 0 else f"cohort {g_c}"
            uncovered = False
            for against, masks in (
                ("its own ineligible units", (sub_a_mask,)),
                (other, (sub_b_mask, sub_c_mask)),
            ):
                positions = set()
                for m in masks:
                    w_m = None if survey_weights is None else survey_weights[m]
                    support = ComparisonSupport(covariate_matrix[m], w_m)
                    positions.update(support.uncovered(X_treated, w_treated))
                names = covariate_names(sorted(positions), covariates)
                if names is not None:
                    uncovered = True
                    entry = (f"({g}, {t}) against {against}", names)
                    # The own units are the same for every comparison cohort.
                    self._uncovered_cells[entry] = None
            if uncovered:
                if self.rank_deficient_action == "error":
                    raise ValueError(self._uncovered_message())
                return None

        # Three pairwise DiDs, each on a 2-cell subset
        # Collect per-DiD EPV diagnostics; merge worst into (g,t) key later
        epv_diag_a = {} if epv_diagnostics is not None else None
        epv_diag_b = {} if epv_diagnostics is not None else None
        epv_diag_c = {} if epv_diagnostics is not None else None

        # DiD_A: subgroup 4 vs 3 (treated-eligible vs treated-ineligible)
        pair_a_mask = treated_mask | sub_a_mask
        did_a = self._run_pairwise_did(
            delta_y_all,
            pair_a_mask,
            treated_mask,
            sub_a_mask,
            covariate_matrix,
            pscore_cache,
            (g, g, 0, base_period_val),
            survey_weights=survey_weights,
            context_label=f"cohort g={g}, DiD_A (g_c={g_c})",
            epv_diagnostics_out=epv_diag_a,
        )

        # DiD_B: subgroup 4 vs 2 (treated-eligible vs control-eligible)
        pair_b_mask = treated_mask | sub_b_mask
        did_b = self._run_pairwise_did(
            delta_y_all,
            pair_b_mask,
            treated_mask,
            sub_b_mask,
            covariate_matrix,
            pscore_cache,
            (g, g_c, 1, base_period_val),
            survey_weights=survey_weights,
            context_label=f"cohort g={g}, DiD_B (g_c={g_c})",
            epv_diagnostics_out=epv_diag_b,
        )

        # DiD_C: subgroup 4 vs 1 (treated-eligible vs control-ineligible)
        pair_c_mask = treated_mask | sub_c_mask
        did_c = self._run_pairwise_did(
            delta_y_all,
            pair_c_mask,
            treated_mask,
            sub_c_mask,
            covariate_matrix,
            pscore_cache,
            (g, g_c, 0, base_period_val),
            survey_weights=survey_weights,
            context_label=f"cohort g={g}, DiD_C (g_c={g_c})",
            epv_diagnostics_out=epv_diag_c,
        )

        # Merge per-DiD EPV diagnostics: keep the worst (lowest EPV) entry
        # across all three DiDs for this g_c. If multiple g_c contribute to the
        # same (g, t) cell, retain the overall minimum EPV across all g_c calls.
        if epv_diagnostics is not None:
            candidates = [d for d in [epv_diag_a, epv_diag_b, epv_diag_c] if d]
            if candidates:
                worst = min(candidates, key=lambda d: d.get("epv", float("inf")))
                existing = epv_diagnostics.get((g, t))
                if existing is None or worst.get("epv", float("inf")) < existing.get(
                    "epv", float("inf")
                ):
                    epv_diagnostics[(g, t)] = worst

        if did_a is None or did_b is None or did_c is None:
            return None

        att_a, inf_a = did_a
        att_b, inf_b = did_b
        att_c, inf_c = did_c

        att_ddd = att_a + att_b - att_c

        # A pairwise influence function divided by its number of units is the derivative of
        # the estimate in the unit's (log) weight. Unit counts, with survey weights too. R
        # keeps the factor n: (n_cell / n_pair_j) in att_dr, times n / n_cell in att_gt
        # (triplediff 0.3.0).
        w_3 = 1.0 / (n_treated + n_a)
        w_2 = 1.0 / (n_treated + n_b)
        w_1 = 1.0 / (n_treated + n_c)

        # Scatter pair-level IFs into n_units-length vector
        inf_full = np.zeros(n_units)
        pair_a_idx = np.where(pair_a_mask)[0]
        pair_b_idx = np.where(pair_b_mask)[0]
        pair_c_idx = np.where(pair_c_mask)[0]

        inf_full[pair_a_idx] += w_3 * inf_a
        inf_full[pair_b_idx] += w_2 * inf_b
        inf_full[pair_c_idx] -= w_1 * inf_c

        return att_ddd, inf_full

    # ------------------------------------------------------------------
    # Pairwise DiD (matches R's compute_did)
    # ------------------------------------------------------------------

    def _run_pairwise_did(
        self,
        delta_y_all: np.ndarray,
        pair_mask: np.ndarray,
        treated_mask: np.ndarray,
        control_mask: np.ndarray,
        covariate_matrix: Optional[np.ndarray],
        pscore_cache: Dict,
        pscore_key: Any,
        survey_weights: Optional[np.ndarray] = None,
        context_label: str = "",
        epv_diagnostics_out: Optional[dict] = None,
    ) -> Optional[Tuple[float, np.ndarray]]:
        """
        Compute a single pairwise DiD ATT and IF on a 2-cell subset.

        Matches R's triplediff::compute_did() formulation exactly:
        Riesz/Hajek normalization, PS + OR IF corrections.

        Returns (att, inf_func) where inf_func has length n_pair,
        ordered by pair_mask indices. Returns None if insufficient data.
        """
        pair_idx = np.where(pair_mask)[0]
        n_pair = len(pair_idx)
        if n_pair == 0:
            return None

        delta_y = delta_y_all[pair_idx]
        PA4 = treated_mask[pair_idx].astype(float)
        PAa = control_mask[pair_idx].astype(float)
        sw_pair = survey_weights[pair_idx] if survey_weights is not None else None

        n_t = int(np.sum(PA4))
        n_c = int(np.sum(PAa))
        if n_t == 0 or n_c == 0:
            return None

        has_covariates = covariate_matrix is not None and self.estimation_method != "none"

        # Build covariate matrix with intercept for the pair
        covX = None
        if has_covariates:
            # The flag definition above guarantees this (mypy can't track it).
            assert covariate_matrix is not None
            X_pair = covariate_matrix[pair_idx]
            covX = np.column_stack([np.ones(n_pair), X_pair])

        # Compute nuisance parameters based on estimation method
        pscore = None
        ps_score = None
        or_delta = np.zeros(n_pair)
        or_score = None

        if self.estimation_method in ("ipw", "dr") and covX is not None:
            pscore, ps_score = self._compute_pscore(
                PA4,
                covX,
                pscore_cache,
                pscore_key,
                survey_weights=sw_pair,
                context_label=context_label,
                epv_diagnostics_out=epv_diagnostics_out,
            )

        if self.estimation_method in ("reg", "dr") and covX is not None:
            or_delta, or_score = self._compute_or(
                delta_y,
                PAa,
                covX,
                survey_weights=sw_pair,
            )

        # Compute ATT and IF (R's compute_did formulation)
        return self._compute_did_panel(
            delta_y,
            PA4,
            PAa,
            covX,
            pscore,
            ps_score,
            or_delta,
            or_score,
            survey_weights=sw_pair,
        )

    # ------------------------------------------------------------------
    # Core DR/IPW/RA computation (matches R's compute_did exactly)
    # ------------------------------------------------------------------

    def _compute_did_panel(
        self,
        delta_y: np.ndarray,
        PA4: np.ndarray,
        PAa: np.ndarray,
        covX: Optional[np.ndarray],
        pscore: Optional[np.ndarray],
        ps_score: Optional[np.ndarray],
        or_delta: np.ndarray,
        or_score: Optional[np.ndarray],
        survey_weights: Optional[np.ndarray] = None,
    ) -> Tuple[float, np.ndarray]:
        """
        Pairwise DiD ATT and influence function.
        Matches R's triplediff::compute_did() line-by-line.

        Parameters
        ----------
        delta_y : outcome changes for 2-cell subset (n_pair,)
        PA4 : treated indicator (n_pair,)
        PAa : control indicator (n_pair,)
        covX : covariate matrix with intercept (n_pair, p) or None
        pscore : fitted (not clipped) propensity scores (n_pair,) or None
        ps_score : first_stage_score of the propensity fit (n_pair, p) or None
        or_score : first_stage_score of the outcome fit (n_pair, p) or None
        or_delta : OR predictions (n_pair,), zeros if no covariates
        survey_weights : per-observation survey weights (n_pair,) or None

        Returns
        -------
        (att, inf_func) where inf_func has length n_pair.
        """
        n_pair = len(delta_y)
        est = self.estimation_method

        # Riesz representers (R lines 243-250)
        if est == "reg" or pscore is None:
            w_treat = PA4.copy()
            w_control = PAa.copy()
        else:
            w_treat = PA4.copy()
            # Clipped for the weights only: the logit score keeps the fitted values
            trim = max(self.pscore_trim, 1e-6)
            pscore_safe = np.clip(pscore, trim, 1 - trim)
            w_control = pscore_safe * PAa / (1 - pscore_safe)

        # Incorporate survey weights into Riesz representers
        if survey_weights is not None:
            w_treat = w_treat * survey_weights
            w_control = w_control * survey_weights

        # DR ATT via Hajek normalization (R lines 251-256)
        resid = delta_y - or_delta
        riesz_treat = w_treat * resid
        riesz_control = w_control * resid

        mean_w_treat = np.mean(w_treat)
        mean_w_control = np.mean(w_control)

        if mean_w_treat <= 0 or mean_w_control <= 0:
            return float("nan"), np.zeros(n_pair)

        att_treat = np.mean(riesz_treat) / mean_w_treat
        att_control = np.mean(riesz_control) / mean_w_control
        dr_att = att_treat - att_control

        # Base IF (R lines 302-304)
        inf_treat_did = riesz_treat - w_treat * att_treat
        inf_control_did = riesz_control - w_control * att_control

        # PS correction (R lines 262-273) — IPW and DR only
        inf_control_pscore = 0.0
        if est != "reg" and ps_score is not None and covX is not None:
            # A clipped weight does not move with the logit coefficients
            moves = w_control * odds_move(pscore_safe, pscore)
            M2 = np.mean((moves * (resid - att_control))[:, None] * covX, axis=0)
            if survey_weights is not None:
                score_ps = survey_weights * (PA4 - pscore)
            else:
                score_ps = PA4 - pscore
            inf_control_pscore = score_ps * n_pair * (ps_score @ M2)

        # OR correction (R lines 278-300) — reg and DR only
        inf_treat_or = 0.0
        inf_cont_or = 0.0
        if est != "ipw" and or_score is not None:
            M1 = np.mean(w_treat[:, None] * covX, axis=0)
            M3 = np.mean(w_control[:, None] * covX, axis=0)

            or_w = PAa if survey_weights is None else PAa * survey_weights
            inf_or = -(or_w * resid * n_pair)
            inf_treat_or = inf_or * (or_score @ M1)
            inf_cont_or = inf_or * (or_score @ M3)

        # Final IF assembly (R lines 307-310)
        inf_control = (inf_control_did + inf_control_pscore + inf_cont_or) / mean_w_control
        inf_treat = (inf_treat_did + inf_treat_or) / mean_w_treat
        inf_func = inf_treat - inf_control

        return float(dr_att), inf_func

    # ------------------------------------------------------------------
    # Nuisance parameter computation
    # ------------------------------------------------------------------

    def _compute_pscore(
        self,
        PA4: np.ndarray,
        covX: np.ndarray,
        pscore_cache: Dict,
        pscore_key: Any,
        survey_weights: Optional[np.ndarray] = None,
        context_label: str = "",
        epv_diagnostics_out: Optional[dict] = None,
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """Fit logistic P(PA4=1|X). Returns (pscore, ps_score).

        ps_score is the fit's first_stage_score, with the logit weights
        p (1 - p) times the survey weights; None for the unconditional fallback.
        """
        cached = pscore_cache.get(pscore_key)
        n_pair = len(PA4)

        if cached is not None:
            beta_logistic, cached_diag, ps_kept = cached
            z = np.dot(covX, beta_logistic)
            z = np.clip(z, -500, 500)
            pscore = 1 / (1 + np.exp(-z))
            if epv_diagnostics_out is not None and cached_diag:
                epv_diagnostics_out.update(cached_diag)
        else:
            X_no_intercept = covX[:, 1:]  # solve_logit adds its own intercept
            diag = {}
            try:
                beta_logistic, pscore = solve_logit(
                    X_no_intercept,
                    PA4,
                    rank_deficient_action=self.rank_deficient_action,
                    weights=survey_weights,
                    epv_threshold=self.epv_threshold,
                    context_label=context_label,
                    diagnostics_out=diag,
                )
                _check_propensity_diagnostics(pscore, self.pscore_trim, weights=survey_weights)
                # Zero-fill NaN coefficients (from rank-deficient columns)
                # before caching, so cache reuse doesn't propagate NaN.
                # Cache alongside EPV diagnostics for replay on cache hits.
                ps_kept = np.isfinite(beta_logistic)
                beta_clean = np.where(ps_kept, beta_logistic, 0.0)
                pscore_cache[pscore_key] = (beta_clean, diag, ps_kept)
            except (np.linalg.LinAlgError, ValueError):
                if self.pscore_fallback == "error" or self.rank_deficient_action == "error":
                    raise
                ctx = f" for {context_label}" if context_label else ""
                warnings.warn(
                    f"Propensity score estimation failed{ctx}. "
                    f"Falling back to unconditional propensity "
                    f"(propensity model ignores covariates; outcome "
                    f"regression still uses them for DR). "
                    f"Consider estimation_method='reg' to avoid "
                    f"propensity scores entirely.",
                    UserWarning,
                    stacklevel=5 + self._warn_frame_offset,
                )
                # Use survey-weighted treated share when weights available
                if survey_weights is not None:
                    pos = survey_weights > 0
                    if np.any(pos):
                        p_uc = np.average(PA4[pos], weights=survey_weights[pos])
                    else:
                        p_uc = np.mean(PA4)
                else:
                    p_uc = np.mean(PA4)
                pscore = np.full(n_pair, p_uc)
                pscore = np.clip(pscore, self.pscore_trim, 1 - self.pscore_trim)
                # No ps_score for unconditional fallback
                return pscore, None
            if epv_diagnostics_out is not None and diag:
                epv_diagnostics_out.update(diag)

        W = logit_working_weights(pscore)
        if survey_weights is not None:
            W = W * survey_weights
        return pscore, first_stage_score(
            covX, W, ps_kept, _LOGIT_SOLVE_COND, self._ps_first_stage_tracker
        )

    def _compute_or(
        self,
        delta_y: np.ndarray,
        PAa: np.ndarray,
        covX: np.ndarray,
        survey_weights: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Fit OLS on control outcome changes.

        Returns the predictions for all pair units and the fit's first_stage_score.

        Honors self.rank_deficient_action for collinear covariates. The outcome
        regression is fit through the shared scale-robust solver
        (``solve_ols`` -> column-equilibrated SVD; matches TripleDifference and
        R's lm()/QR), with optional WLS via ``solve_ols(weights=...)``.
        """
        from diff_diff.linalg import solve_ols as _solve_ols

        control_mask = PAa > 0
        n_c = int(np.sum(control_mask))
        if n_c == 0:
            return np.zeros(len(delta_y)), np.zeros(covX.shape)

        X_control = covX[control_mask]
        y_control = delta_y[control_mask]
        sw_control = survey_weights[control_mask] if survey_weights is not None else None

        # Outcome regression via the shared scale-robust solver (`solve_ols` ->
        # column-equilibrated SVD/gelsd; matches TripleDifference and R's
        # lm()/QR). Replaces the prior `cho_solve(X'X)` cache fast path, which
        # was NOT scale-equilibrated (a large-scale covariate would corrupt the
        # OR fit via the normal-equations Cholesky). We only need beta for the
        # OR prediction, so zero the NaN (dropped-column) coefficients.
        beta, _, _ = _solve_ols(
            X_control,
            y_control,
            rank_deficient_action=self.rank_deficient_action,
            weights=sw_control,
            return_vcov=False,
        )
        or_kept = np.isfinite(beta)
        beta = np.where(np.isnan(beta), 0.0, beta)

        fit_weights = PAa if survey_weights is None else PAa * survey_weights
        score = first_stage_score(
            covX, fit_weights, or_kept, _OUTCOME_SOLVE_COND, self._first_stage_tracker
        )
        return covX @ beta, score

    # ------------------------------------------------------------------
    # GMM-optimal combination (matches R's att_gt GMM procedure)
    # ------------------------------------------------------------------

    def _combine_gmm(
        self,
        att_vec: np.ndarray,
        inf_func_matrix: np.ndarray,
        n_units: int,
        fixed_weights: Optional[np.ndarray] = None,
    ) -> Tuple[float, np.ndarray, np.ndarray, float]:
        """
        Combine comparison-group-specific estimates via GMM-optimal weights, or with
        ``fixed_weights`` (they sum to one).

        ``inf_func_matrix`` holds contributions to the estimates (R's influence
        functions divided by ``n_units``), so SE = sqrt(sum(psi^2)).

        Returns (att_gmm, inf_gmm, weights, se_gmm).
        """
        k = len(att_vec)
        # Squares and the inverse are formed on a common scale: neither may leave the
        # floating-point range for an outcome that is inside it.
        scale = float(np.max(np.abs(inf_func_matrix), initial=0.0))
        if scale > 0 and np.isfinite(scale):
            inf_func_matrix = inf_func_matrix / scale
        else:
            scale = 1.0

        if k == 1:
            att_gmm = float(att_vec[0])
            inf_gmm = inf_func_matrix[0] * scale
            se_gmm = scale * float(np.sqrt(np.sum(inf_func_matrix[0] ** 2)))
            return att_gmm, inf_gmm, np.array([1.0]), se_gmm

        if fixed_weights is not None:
            inf_gmm = fixed_weights @ inf_func_matrix
            se_gmm = scale * float(np.sqrt(np.sum(inf_gmm**2)))
            return float(fixed_weights @ att_vec), inf_gmm * scale, fixed_weights, se_gmm

        # R: OMEGA <- cov(inf_mat_local) — sample covariance, ddof=1
        Omega = np.cov(inf_func_matrix)

        ones = np.ones(k)
        # By rank: with rounding error in Omega, inv() often returns a meaningless inverse
        # of a singular matrix instead of raising.
        if not np.isfinite(Omega).all() or np.linalg.matrix_rank(Omega, hermitian=True) == k:
            Omega_inv = np.linalg.inv(Omega)
        else:
            warnings.warn(
                "Singular covariance matrix in GMM combination. " "Using pseudoinverse.",
                UserWarning,
                stacklevel=3 + self._warn_frame_offset,
            )
            Omega_inv = np.linalg.pinv(Omega)

        denom = float(ones @ Omega_inv @ ones)
        if denom <= 0 or not np.isfinite(denom):
            weights = np.full(k, 1.0 / k)
            att_gmm = float(weights @ att_vec)
            inf_gmm = weights @ inf_func_matrix
            se_gmm = scale * float(np.sqrt(np.sum(inf_gmm**2)))
        else:
            weights = (Omega_inv @ ones) / denom
            att_gmm = float(weights @ att_vec)
            inf_gmm = weights @ inf_func_matrix
            # R: gmm_se <- sqrt(1 / (n * sum(inv_OMEGA))), Omega = n^2 * cov(psi)
            se_gmm = scale * float(np.sqrt(n_units / denom))

        return att_gmm, inf_gmm * scale, weights, se_gmm
