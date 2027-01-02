"""
Result containers for the Imputation DiD estimator.

This module contains ImputationBootstrapResults and ImputationDiDResults
dataclasses. Extracted from imputation.py for module size management.
"""

import dataclasses
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from diff_diff._deprecation import (
    LEGACY_OVERALL_QUINTET,
    migrate_event_study_reference_sentinel,
    migrate_renamed_state_keys,
)
from diff_diff._imputation_rounding import imputation_screen, screen_events
from diff_diff._lone_clusters import imputed_sides
from diff_diff._treated_support import SUPPORT_ATTR
from diff_diff.aggregation import (
    AggregationMixin,
    AggregationResult,
    absent_bootstrap_surface_message,
    build_total_relay_row,
)
from diff_diff.imputation_aggregation import (
    _IMP_WORKING_COLS,
    _ImputationAggregationMixin,
    lead_support,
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


class _ImputationKitAggregator(_ImputationAggregationMixin):
    """Throwaway per-call host for the post-fit recompute (M-021/M-118).

    Hosts the moved aggregation methods with exactly the mixin's declared
    host-attribute contract, populated from KIT SNAPSHOTS — never from the
    live estimator (whose config may have been mutated since the fit) and
    never from mutable public results fields. A fresh instance per
    ``aggregate()`` call; the moved methods write nothing to ``self``, so
    the kit stays immutable either way.
    """

    def __init__(
        self,
        *,
        alpha: float,
        anticipation: int,
        horizon_max: Optional[int],
        pretrends: bool,
        aux_partition: str,
        leave_one_out: bool,
        rank_deficient_action: str,
        df_convention: str,
    ) -> None:
        self.alpha = alpha
        self.anticipation = anticipation
        self.horizon_max = horizon_max
        self.pretrends = pretrends
        self.aux_partition = aux_partition
        self.leave_one_out = leave_one_out
        self.rank_deficient_action = rank_deficient_action
        self.df_convention = df_convention

    @classmethod
    def from_kit(cls, kit: Any) -> "_ImputationKitAggregator":
        """Host with the settings of the fit that made ``kit``."""
        bk = kit.bookkeeping
        return cls(
            alpha=kit.alpha,
            anticipation=kit.anticipation,
            horizon_max=bk["horizon_max"],
            pretrends=bk["pretrends"],
            aux_partition=bk["aux_partition"],
            leave_one_out=bk["leave_one_out"],
            rank_deficient_action=bk["rank_deficient_action"],
            df_convention=bk["df_convention"],
        )


__all__ = [
    "ImputationBootstrapResults",
    "ImputationDiDResults",
]


@dataclass
class ImputationBootstrapResults:
    """
    Results from ImputationDiD bootstrap inference.

    Bootstrap is a library extension beyond Borusyak et al. (2024), which
    proposes only analytical inference via the conservative variance estimator.
    Provided for consistency with CallawaySantAnna and SunAbraham.

    Attributes
    ----------
    n_bootstrap : int
        Number of bootstrap iterations.
    weight_type : str
        Type of bootstrap weights: "rademacher", "mammen", or "webb".
    alpha : float
        Significance level used for confidence intervals.
    overall_att_se : float
        Bootstrap standard error for overall ATT.
    overall_att_ci : tuple
        Bootstrap confidence interval for overall ATT.
    overall_att_p_value : float
        Bootstrap p-value for overall ATT.
    event_study_ses : dict, optional
        Bootstrap SEs for event study effects.
    event_study_cis : dict, optional
        Bootstrap CIs for event study effects.
    event_study_p_values : dict, optional
        Bootstrap p-values for event study effects.
    group_ses : dict, optional
        Bootstrap SEs for group effects.
    group_cis : dict, optional
        Bootstrap CIs for group effects.
    group_p_values : dict, optional
        Bootstrap p-values for group effects.
    bootstrap_distribution : np.ndarray, optional
        Full bootstrap distribution of overall ATT.
    """

    n_bootstrap: int
    weight_type: str
    alpha: float
    overall_att_se: float
    overall_att_ci: Tuple[float, float]
    overall_att_p_value: float
    event_study_ses: Optional[Dict[int, float]] = None
    event_study_cis: Optional[Dict[int, Tuple[float, float]]] = None
    event_study_p_values: Optional[Dict[int, float]] = None
    group_ses: Optional[Dict[Any, float]] = None
    group_cis: Optional[Dict[Any, Tuple[float, float]]] = None
    group_p_values: Optional[Dict[Any, float]] = None
    bootstrap_distribution: Optional[np.ndarray] = field(default=None, repr=False)


@dataclass
class ImputationDiDResults(BaseResults, AggregationMixin):
    """
    Results from Borusyak-Jaravel-Spiess (2024) imputation DiD estimation.

    Attributes
    ----------
    treatment_effects : pd.DataFrame
        Unit-level treatment effects with columns: unit, time, tau_hat,
        rel_time, weight. If the unit or time column is itself named
        ``tau_hat``, ``rel_time`` or ``weight``, the added column takes that
        name followed by ``_`` (as many as it takes to be free), so no user
        column is replaced.
    att : float
        Overall average treatment effect on the treated.
    se : float
        Standard error of overall ATT.
    t_stat : float
        T-statistic for overall ATT.
    p_value : float
        P-value for overall ATT.
    conf_int : tuple
        Confidence interval for overall ATT.
    event_study_effects : dict, optional
        Dictionary mapping relative time h to effect dict with keys:
        'effect', 'se', 't_stat', 'p_value', 'conf_int' and, on estimated
        rows, 'n_obs'; the reference row carries ``'is_reference': True``
        and no count.
    group_effects : dict, optional
        Dictionary mapping cohort g to effect dict.
    groups : list
        List of treatment cohorts.
    time_periods : list
        List of all time periods.
    n_obs : int
        Total number of observations.
    n_treated_obs : int
        Number of treated observations (:math:`|\\Omega_1|`).
    n_untreated_obs : int
        Number of untreated observations (:math:`|\\Omega_0|`).
    n_treated_units : int
        Number of ever-treated units.
    n_control_units : int
        Number of units contributing to Omega_0.
    alpha : float
        Significance level used.
    pretrend_results : dict, optional
        Populated by pretrend_test().
    bootstrap_results : ImputationBootstrapResults, optional
        Bootstrap inference results.
    event_study_df : float or None
        Scalar survey df governing the event-study rows' t-inference (the
        FINAL replicate-override value on replicate fits; leads included
        on survey fits). ``None`` on non-survey fits, on bootstrapped
        fits, when no fit-time event-study surface was built, and for the
        replicate-undefined ``0`` sentinel.
    """

    treatment_effects: pd.DataFrame
    att: float
    se: float
    t_stat: float
    p_value: float
    conf_int: Tuple[float, float]
    event_study_effects: Optional[Dict[int, Dict[str, Any]]]
    group_effects: Optional[Dict[Any, Dict[str, Any]]]
    groups: List[Any]
    time_periods: List[Any]
    n_obs: int
    n_treated_obs: int
    n_untreated_obs: int
    n_treated_units: int
    n_control_units: int
    alpha: float = 0.05
    anticipation: int = 0
    pretrend_results: Optional[Dict[str, Any]] = field(default=None, repr=False)
    bootstrap_results: Optional[ImputationBootstrapResults] = field(default=None, repr=False)
    # Unused, always None on a new fit: a result reads its own fit data from
    # ``_aggregation_kit``. Kept so the positional ``__init__`` order and older
    # pickles stay valid.
    _estimator_ref: Optional[Any] = field(default=None, repr=False)
    # Survey design metadata (SurveyMetadata instance from diff_diff.survey)
    survey_metadata: Optional[Any] = field(default=None, repr=False)
    # Variance-estimator metadata (Phase 1b interstitial #3).
    # vcov_type is permanently narrow to {"hc1"} per the IF-based variance
    # contract (see REGISTRY.md). cluster_name + n_clusters are populated
    # only under bare cluster=; suppressed under survey designs (the survey
    # block in summary() already renders the design's PSU/strata metadata).
    vcov_type: str = field(default="hc1")
    cluster_name: Optional[str] = field(default=None)
    n_clusters: Optional[int] = field(default=None)
    # BJS 2024 Supp. App. A.9 leave-one-out finite-sample variance refinement
    # (opt-in). Recorded here so reported SEs are self-describing.
    leave_one_out: bool = field(default=False)
    # The estimator's df_convention configuration echoed onto the results
    # ("residual" | "cluster" | "normal"; added 3.9). It governs only the
    # pretrends lead regression's per-lead t/p/CI - the BJS overall /
    # post-treatment inference is knob-independent.
    df_convention: Optional[str] = None
    # Private panel-backed post-fit aggregation kit (rows M-021/M-118),
    # attached by ImputationDiD.fit(). None on results unpickled from a
    # pre-3.9 release (aggregate() then fails with the re-fit message).
    # New fields are appended AFTER this one (the generated __init__
    # positional indexes are public API).
    _aggregation_kit: Optional[Any] = field(default=None, repr=False, compare=False)
    # Scalar survey df governing the event-study rows' t-inference (leads
    # included on survey fits). None on non-survey fits, on bootstrapped
    # fits (percentile inference used no df), when no event-study surface
    # was built, and for the replicate-undefined 0 sentinel. Appended last
    # per the positional-__init__ convention above.
    event_study_df: Optional[float] = None

    # Post-fit aggregation vocabulary (M-021). balance_e keeps the mixin
    # default ("event_study",) - CS precedent, do not redeclare.
    _AGGREGATE_SUPPORTED = ("simple", "event_study", "group", "total")

    def __setstate__(self, state: Dict[str, Any]) -> None:
        """Migrate 3.x pickles written under the ``overall_*`` storage names.

        Legacy keys are rewritten on load so the fields populate under their
        canonical names and ``overall_*`` never reappear in ``__dict__``.
        """
        state = migrate_renamed_state_keys(state, LEGACY_OVERALL_QUINTET)
        if "event_study_effects" in state:
            # 3.x surfaces marked the reference row with the n_obs == 0
            # sentinel (retired at 4.0, row M-093).
            state = dict(state)
            state["event_study_effects"] = migrate_event_study_reference_sentinel(
                state["event_study_effects"]
            )
        self.__dict__.update(state)

    # --- Post-fit aggregation (M-021/M-118) ------------------------------

    def _aggregate_compute(
        self, level: str, *, weights: Optional[str], balance_e: Optional[int]
    ) -> Any:
        kit = self._aggregation_kit
        if kit is None:
            raise ValueError(
                "This ImputationDiDResults carries no aggregation kit - it is "
                "attached by ImputationDiD.fit(), so a result unpickled from "
                "an older release will not have one. Re-fit with "
                "diff-diff >= 3.9 to aggregate post-fit."
            )
        # Per-level bootstrap policy (v4-design section 6, converged with row
        # M-027): 'simple' is a bit-exact RELAY of the stored overall quintet
        # - faithful under any inference regime, bootstrap included - so it
        # dispatches BEFORE the bootstrap branch. (This supersedes the
        # uniform-conservatism decision recorded with M-021; its rationale is
        # honored by the relay's NaN df column.)
        if level == "simple":
            return self._aggregate_simple_result(kit)
        if level == "total":
            return self._aggregate_total_result(kit)
        bk = dict(kit.bookkeeping)
        if self.bootstrap_results is not None:  # the fit's bootstrap SUCCEEDED
            # 4.0 PR 3c: bootstrapped fits materialize ES + group at fit
            # (balance_e=None, percentile overrides applied, df cleared); no
            # replay state is retained, so RELAY the stored surface with
            # kit-snapshot provenance (StackedDiD view mechanics). The relay
            # reads the MUTABLE public field by definition (a view); only
            # alpha/anticipation/survey metadata come from kit snapshots.
            cls_name = type(self).__name__
            if level == "group":
                if self.group_effects is None:
                    raise ValueError(absent_bootstrap_surface_message(cls_name, "group"))
                return self._group_effects_to_aggregation(self.group_effects, kit)
            if balance_e is not None:
                raise NotImplementedError(
                    "aggregate('event_study', balance_e=...) is not available on a "
                    "bootstrapped ImputationDiD fit: the fit-time percentile surface "
                    "was computed with balance_e=None and the per-target draws are "
                    "not retained. Call aggregate('event_study') for the stored "
                    "surface, or re-fit with n_bootstrap=0 to recompute with "
                    "balance_e."
                )
            if self.event_study_effects is None:
                raise ValueError(absent_bootstrap_surface_message(cls_name, "event_study"))
            meta = bk["survey_metadata"]
            carrier = dataclasses.replace(
                self,
                survey_metadata=(dataclasses.replace(meta) if meta is not None else None),
                anticipation=kit.anticipation,
                alpha=kit.alpha,
                event_study_df=None,  # percentile inference governs no df
            )
            return build_event_study_surface(carrier)
        # bootstrap_results is None: n_bootstrap == 0, OR the fit's bootstrap
        # failed and the fit fell back to analytical inference (imputation.py
        # stores no surface then) - the analytical kit RECOMPUTE below matches
        # the fit's analytical provenance.
        if level == "event_study" and bk["uses_replicate"] and bk["pretrends"]:
            # The pre-period lead regression's per-replicate refits are not
            # implemented, and the replicate replay re-estimates
            # post-treatment targets only.
            raise NotImplementedError(
                "aggregate('event_study') is not available on this fit: it "
                "used pretrends=True with a replicate-weight survey design, "
                "and the pre-period lead regression's per-replicate refits "
                "are not yet implemented. Re-fit with pretrends=False, "
                "or use an analytical (strata/PSU/FPC) survey design."
            )
        # Fresh throwaway host per call, populated from KIT snapshots only
        # (estimator/config mutation after fit() must not leak in), and a
        # call-local projection cache (the id()-keyed cache keys are the
        # kit's own mask objects, so reuse within the call is exact).
        agg = _ImputationKitAggregator.from_kit(kit)
        proj_cache: Dict[Any, Any] = {}
        lone = imputed_sides(bk, "tau_hat", _IMP_WORKING_COLS)
        screen = imputation_screen(bk, "tau_hat", _IMP_WORKING_COLS)
        estimator = type(self).__name__.replace("Results", "")
        common: Dict[str, Any] = dict(
            df=bk["df"],
            outcome=bk["outcome"],
            unit=bk["unit"],
            time=bk["time"],
            first_treat=bk["first_treat"],
            covariates=bk["covariates"],
            omega_0_mask=bk["omega_0_mask"],
            omega_1_mask=bk["omega_1_mask"],
            unit_fe=bk["unit_fe"],
            time_fe=bk["time_fe"],
            grand_mean=bk["grand_mean"],
            delta_hat=bk["delta_hat"],
            cluster_var=bk["cluster_var"],
            treatment_groups=bk["treatment_groups"],
            kept_cov_mask=bk["kept_cov_mask"],
            survey_weights=bk["survey_weights"],
            survey_df=bk["survey_df_seed"],
            resolved_survey=(None if bk["uses_replicate"] else bk["resolved_survey"]),
            proj_cache=proj_cache,
            # Older pickled kits predate stored names: they used the defaults.
            working_cols=bk.get("working_cols"),
            lone=lone,
        )
        if level == "group":
            effects = agg._aggregate_group(**common)
            if lone is not None:
                lone.withhold("group", effects)
                lone.warn(estimator, ["group"])
            if bk["uses_replicate"]:
                # Replays [overall, groups] (see the replay docstring).
                agg._replicate_override_aggregates(
                    df=bk["df"],
                    outcome=bk["outcome"],
                    unit=bk["unit"],
                    time=bk["time"],
                    first_treat=bk["first_treat"],
                    covariates=bk["covariates"],
                    kept_cov_mask=bk["kept_cov_mask"],
                    omega_0_mask=bk["omega_0_mask"],
                    omega_1_mask=bk["omega_1_mask"],
                    resolved_survey=bk["resolved_survey"],
                    overall_att=bk["overall_att"],
                    event_study_effects=None,
                    group_effects=effects,
                    balance_e=None,
                    survey_df_seed=bk["survey_df_seed"],
                    working_cols=bk.get("working_cols"),
                )
            screen.rows(effects, "group")
            screen.warn(estimator, ["group"])
            return self._group_effects_to_aggregation(effects, kit)
        # level == "event_study" (the mixin validated the vocabulary)
        es = agg._aggregate_event_study(**common, balance_e=balance_e, screen=screen)
        if lone is not None:
            lone.withhold("event", es)
            lone.warn(estimator, ["event"])
        replay_df: Optional[int] = None
        if bk["uses_replicate"]:
            _, _, replay_df = agg._replicate_override_aggregates(
                df=bk["df"],
                outcome=bk["outcome"],
                unit=bk["unit"],
                time=bk["time"],
                first_treat=bk["first_treat"],
                covariates=bk["covariates"],
                kept_cov_mask=bk["kept_cov_mask"],
                omega_0_mask=bk["omega_0_mask"],
                omega_1_mask=bk["omega_1_mask"],
                resolved_survey=bk["resolved_survey"],
                overall_att=bk["overall_att"],
                event_study_effects=es,
                group_effects=None,
                balance_e=balance_e,
                survey_df_seed=bk["survey_df_seed"],
                working_cols=bk.get("working_cols"),
            )
        screen_events(screen, es, first=-kit.anticipation)
        screen.warn(estimator, ["event"])
        # Carrier + shared builder: ImputationDiD is a _from_relative_dict
        # producer, so the recomputed dict rides the same route as the
        # fit-time surface (``is_reference``-keyed reference marking,
        # n_kind="obs"). The carrier's metadata is a copy-on-use of the
        # KIT's fit-final metadata copy (never the mutable public field);
        # on a replicate replay its df_survey is the REPLAYED
        # value, normalized by the same rule fit applies.
        meta = bk["survey_metadata"]
        if meta is not None:
            if bk["uses_replicate"]:
                meta = dataclasses.replace(
                    meta, df_survey=(replay_df if replay_df and replay_df > 0 else None)
                )
            else:
                meta = dataclasses.replace(meta)
        # Per-row df provenance: the df this route's ES rows actually used —
        # the replayed value on replicate replays, the seed df otherwise;
        # 0-sentinel normalized.
        _es_df = replay_df if bk["uses_replicate"] else bk["survey_df_seed"]
        carrier = dataclasses.replace(
            self,
            event_study_effects=es,
            survey_metadata=meta,
            anticipation=kit.anticipation,
            alpha=kit.alpha,
            event_study_df=(float(_es_df) if _es_df is not None and _es_df > 0 else None),
        )
        surface = build_event_study_surface(carrier)
        if bk["pretrends"] and balance_e is None:
            setattr(surface, SUPPORT_ATTR, lead_support(bk, es, kit.anticipation, lone))
        return surface

    def _aggregate_simple_result(self, kit: Any) -> AggregationResult:
        """One-row relay of the stored overall inference (bit-exact).

        ``n = n_treated_obs`` (|Omega_1|) with ``n_kind="obs"``:
        ImputationDiD's ``n_treated_units``/``n_control_units`` unit sets
        OVERLAP (a treated unit with pre-periods counts in both), so the
        CS/EDiD disjoint-units convention cannot apply (the StackedDiD
        carve-out class); the treated-observation count is the population
        the overall ATT averages over and matches every other Imputation
        row's n semantics. Of that population, only finite-tau-hat
        observations enter the average - ``n`` reports the raw count, so
        on partially unidentified fits (which warn at fit time) ``n``
        exceeds the averaged support.

        ``df`` is the kit's ``survey_df_final`` snapshot - the exact value
        the STORED overall ``safe_inference`` received.
        None → all-NaN df column; the replicate-undefined 0 sentinel NaNs
        out via post_init. Bootstrapped fits relay the stored quintet
        verbatim with a NaN df column - no df governs percentile
        inference (the per-level policy converged with row M-027).
        """
        return AggregationResult(
            level="simple",
            label=np.array(["overall"], dtype=object),
            target=np.array(["att"], dtype=object),
            att=np.array([self.att], dtype=float),
            se=np.array([self.se], dtype=float),
            t_stat=np.array([self.t_stat], dtype=float),
            p_value=np.array([self.p_value], dtype=float),
            conf_int_lower=np.array([self.conf_int[0]], dtype=float),
            conf_int_upper=np.array([self.conf_int[1]], dtype=float),
            n=np.array([kit.bookkeeping["n_treated_obs"]], dtype=float),
            df=(
                np.nan if self.bootstrap_results is not None else kit.bookkeeping["survey_df_final"]
            ),
            alpha=kit.alpha,
            n_kind="obs",
            weight=np.array([1.0], dtype=float),
            estimator=type(self).__name__.replace("Results", ""),
        )

    def _aggregate_total_result(self, kit: Any) -> AggregationResult:
        """The estimator-owned total incremental outcome as a one-row table.

        Exact relay ``C x overall`` CONDITIONAL on the realized aggregation
        mass, with ``C`` the FINITE-tau complete-case support snapshot
        (``total_support``, stashed at kit build) - the finite support is
        what the overall averages over, so ``C x overall = sum(tau)``
        exactly, fixing the documented raw-|Omega_1| overcount of the
        ``scale="auto"`` route ('simple''s ``n`` stays raw by contract).
        Zero support (the all-unidentified fit, where overall is already
        NaN) maps to a NaN mass -> all-NaN row. Fails closed on fits
        declaring a ``survey_design=`` (see the REGISTRY Note).
        """
        bk = kit.bookkeeping
        support = bk.get("total_support")
        if support is None:
            raise NotImplementedError(
                "aggregate('total') needs fit-time state this result "
                "predates: it was fitted before aggregate('total') existed - "
                "refit to use it."
            )
        if bk["survey_metadata"] is not None:
            raise NotImplementedError(
                "aggregate('total') is not available on fits declaring a "
                "survey_design: the realized-mass relay omits the survey "
                "mass-uncertainty variance term, and design-aware "
                "population-scale totals are not implemented (retained "
                "weight scale differs by design family). For an unweighted clustered fit, cluster= "
                "(without survey_design) supports totals."
            )
        mass = float(support) if support > 0 else float(np.nan)
        return build_total_relay_row(
            mass=mass,
            att=self.att,
            se=self.se,
            t_stat=self.t_stat,
            p_value=self.p_value,
            conf_int=self.conf_int,
            df=(np.nan if self.bootstrap_results is not None else bk["survey_df_final"]),
            alpha=kit.alpha,
            estimator=type(self).__name__.replace("Results", ""),
        )

    def _group_effects_to_aggregation(
        self, effects: Dict[Any, Dict[str, Any]], kit: Any
    ) -> AggregationResult:
        """Per-cohort AggregationResult from the recomputed group dict.

        ``df`` relays the PER-ROW ``df_used`` key each row's
        ``safe_inference`` recorded (capture-at-use: the analytical writer
        and the replicate override genuinely use different values on
        replicate fits; the all-NaN cohort branch writes no key, read via
        ``.get`` → NaN). ``weight=None``: cohort means over their own
        observations carry no cross-cohort mass (the CS rationale).
        ``n_kind="obs"``: ``n_obs`` counts the cohort's treated
        observations, matching the ES surface's n semantics.
        """
        labels = list(effects.keys())
        df_arr = np.array(
            [
                (np.nan if effects[g].get("df_used") is None else float(effects[g]["df_used"]))
                for g in labels
            ],
            dtype=float,
        )
        return AggregationResult(
            level="group",
            label=np.array(labels, dtype=object),
            target=np.array(["att"] * len(labels), dtype=object),
            att=np.array([effects[g]["effect"] for g in labels], dtype=float),
            se=np.array([effects[g]["se"] for g in labels], dtype=float),
            t_stat=np.array([effects[g]["t_stat"] for g in labels], dtype=float),
            p_value=np.array([effects[g]["p_value"] for g in labels], dtype=float),
            conf_int_lower=np.array([effects[g]["conf_int"][0] for g in labels], dtype=float),
            conf_int_upper=np.array([effects[g]["conf_int"][1] for g in labels], dtype=float),
            n=np.array([effects[g]["n_obs"] for g in labels], dtype=float),
            df=df_arr,
            alpha=kit.alpha,
            n_kind="obs",
            weight=None,
            estimator=type(self).__name__.replace("Results", ""),
        )

    def __repr__(self) -> str:
        """Concise string representation."""
        sig = _get_significance_stars(self.p_value)
        return (
            f"ImputationDiDResults(ATT={self.att:.4f}{sig}, "
            f"SE={self.se:.4f}, "
            f"n_groups={len(self.groups)}, "
            f"n_treated_obs={self.n_treated_obs})"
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
            "Imputation DiD Estimator Results (Borusyak et al. 2024)".center(85),
            "=" * 85,
            "",
            f"{'Total observations:':<30} {self.n_obs:>10}",
            f"{'Treated observations:':<30} {self.n_treated_obs:>10}",
            f"{'Untreated observations:':<30} {self.n_untreated_obs:>10}",
            f"{'Treated units:':<30} {self.n_treated_units:>10}",
            f"{'Control units:':<30} {self.n_control_units:>10}",
            f"{'Treatment cohorts:':<30} {len(self.groups):>10}",
            f"{'Time periods:':<30} {len(self.time_periods):>10}",
            "",
        ]

        # Survey design info
        if self.survey_metadata is not None:
            sm = self.survey_metadata
            lines.extend(_format_survey_block(sm, 85))

        # Inference / variance metadata. Two suppression rules — match the
        # canonical DiDResults pattern at diff_diff/results.py:213-226:
        #   1. Survey designs: the survey block above already names the
        #      design + n_psu + df; the analytical SE is TSL on the combined
        #      IF (or replicate reweighting), not the raw HC1/CR1 sandwich.
        #   2. Bootstrap fits: fit() overwrites the reported SE/CI/p-value
        #      with bootstrap_results, so the analytical variance-family
        #      label would misstate the actual inference source. Surface an
        #      "Inference method: bootstrap" + replication count instead.
        if self.bootstrap_results is not None:
            lines.append(f"{'Inference method:':<30} {'bootstrap':>15}")
            lines.append(
                f"{'Bootstrap replications:':<30} {self.bootstrap_results.n_bootstrap:>15}"
            )
        elif self.survey_metadata is None:
            # Analytical, non-survey path: render the variance-family label.
            # For cluster=None ImputationDiD still clusters at unit by default
            # (Theorem 3 equation 7 conservative variance on per-unit IF
            # sums), so cluster_name is populated with the unit column name
            # and _format_vcov_label renders the unit-cluster CR0 label (no G/(G-1) factor).
            from diff_diff.results import _format_vcov_label

            vcov_label = _format_vcov_label(
                self.vcov_type,
                cluster_name=self.cluster_name,
                n_clusters=self.n_clusters,
                n_obs=self.n_obs,
                small_sample_factor=False,
            )
            if vcov_label:
                lines.append(f"{'Variance estimator:':<30} {vcov_label:>15}")
        if self.n_clusters is not None and self.bootstrap_results is None:
            lines.append(f"{'Number of clusters:':<30} {self.n_clusters:>15}")
        if self.leave_one_out:
            lines.append(f"{'Leave-one-out variance:':<30} {'A.9 (BJS 2024)':>15}")

        lines.append("")

        # Overall ATT
        lines.extend(
            [
                "-" * 85,
                "Overall Average Treatment Effect on the Treated".center(85),
                "-" * 85,
                f"{'Parameter':<15} {'Estimate':>12} {'Std. Err.':>12} "
                f"{'t-stat':>10} {p_heading:>10} {'Sig.':>6}",
                "-" * 85,
            ]
        )

        t_str = f"{self.t_stat:>10.3f}" if np.isfinite(self.t_stat) else f"{'NaN':>10}"
        p_str = f"{self.p_value:>10.4f}" if np.isfinite(self.p_value) else f"{'NaN':>10}"
        sig = _get_significance_stars(self.p_value)

        lines.extend(
            [
                f"{'ATT':<15} {self.att:>12.4f} {self.se:>12.4f} " f"{t_str} {p_str} {sig:>6}",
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
        if self.event_study_effects:
            # The bootstrap leaves out the pre-trend leads: their p-values come from the lead
            # regression (Test 1), also after a bootstrap fit.
            leads = self.bootstrap_results is not None and any(
                h < -self.anticipation and np.isfinite(eff["p_value"])
                for h, eff in self.event_study_effects.items()
            )
            es_p_heading = "p-value" if leads else p_heading
            lines.extend(
                [
                    "-" * 85,
                    "Event Study (Dynamic) Effects".center(85),
                    "-" * 85,
                    f"{'Rel. Period':<15} {'Estimate':>12} {'Std. Err.':>12} "
                    f"{'t-stat':>10} {es_p_heading:>10} {'Sig.':>6}",
                    "-" * 85,
                ]
            )

            for h in sorted(self.event_study_effects.keys()):
                eff = self.event_study_effects[h]
                if eff.get("is_reference", False):
                    # Reference period row (explicit marker since 4.0, M-093)
                    lines.append(
                        f"[ref: {h}]" f"{'0.0000':>17} {'---':>12} {'---':>10} {'---':>10} {'':>6}"
                    )
                elif np.isnan(eff["effect"]):
                    lines.append(f"{h:<15} {'NaN':>12} {'NaN':>12} {'NaN':>10} {'NaN':>10} {'':>6}")
                else:
                    e_sig = _get_significance_stars(eff["p_value"])
                    e_t = (
                        f"{eff['t_stat']:>10.3f}" if np.isfinite(eff["t_stat"]) else f"{'NaN':>10}"
                    )
                    e_p = (
                        f"{eff['p_value']:>10.4f}"
                        if np.isfinite(eff["p_value"])
                        else f"{'NaN':>10}"
                    )
                    lines.append(
                        f"{h:<15} {eff['effect']:>12.4f} {eff['se']:>12.4f} "
                        f"{e_t} {e_p} {e_sig:>6}"
                    )

            if leads:
                lines.append(
                    f"p-value: lead regression before period {-self.anticipation}, "
                    "bootstrap from there on"
                )
            lines.extend(["-" * 85, ""])

        # Group effects
        if self.group_effects:
            lines.extend(
                [
                    "-" * 85,
                    "Group (Cohort) Effects".center(85),
                    "-" * 85,
                    f"{'Cohort':<15} {'Estimate':>12} {'Std. Err.':>12} "
                    f"{'t-stat':>10} {p_heading:>10} {'Sig.':>6}",
                    "-" * 85,
                ]
            )

            for g in sorted(self.group_effects.keys()):
                eff = self.group_effects[g]
                if np.isnan(eff["effect"]):
                    lines.append(f"{g:<15} {'NaN':>12} {'NaN':>12} {'NaN':>10} {'NaN':>10} {'':>6}")
                else:
                    g_sig = _get_significance_stars(eff["p_value"])
                    g_t = (
                        f"{eff['t_stat']:>10.3f}" if np.isfinite(eff["t_stat"]) else f"{'NaN':>10}"
                    )
                    g_p = (
                        f"{eff['p_value']:>10.4f}"
                        if np.isfinite(eff["p_value"])
                        else f"{'NaN':>10}"
                    )
                    lines.append(
                        f"{g:<15} {eff['effect']:>12.4f} {eff['se']:>12.4f} "
                        f"{g_t} {g_p} {g_sig:>6}"
                    )

            lines.extend(["-" * 85, ""])

        # Pre-trend test
        if self.pretrend_results is not None:
            pt = self.pretrend_results
            left_out = [str(h) for h, c in pt["lead_coefficients"].items() if not np.isfinite(c)]
            lines.extend(
                [
                    "-" * 85,
                    "Pre-Trend Test (Equation 9)".center(85),
                    "-" * 85,
                    f"{'F-statistic:':<30} {pt['f_stat']:>10.3f}",
                    f"{'P-value:':<30} {pt['p_value']:>10.4f}",
                    f"{'Degrees of freedom:':<30} {pt['df']:>10}",
                    f"{'Number of leads:':<30} {pt['n_leads']:>10}",
                    *(["Leads without a coefficient: " + ", ".join(left_out)] * bool(left_out)),
                    "-" * 85,
                    "",
                ]
            )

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

    def to_dataframe(self, level: str = "observation") -> pd.DataFrame:
        """
        Convert results to DataFrame.

        Parameters
        ----------
        level : str, default="observation"
            Level of aggregation:
            - "observation": Unit-level treatment effects
            - "event_study": Event study effects by relative time
            - "group": Group (cohort) effects

            ``level="event_study"`` returns the unified event-study table -
            ``self.aggregate("event_study").to_dataframe()`` - with the pinned
            ``EVENT_STUDY_SCHEMA`` columns (``event_time, att, se, t_stat, p_value,
            conf_int_lower, conf_int_upper, cband_lower, cband_upper, n, df,
            is_reference, estimand``), identical across estimators.
            Analytical fits recompute the surface from the retained kit
            (a replicate-weight survey fit with ``pretrends=True`` raises
            ``NotImplementedError``, as ``aggregate('event_study')`` does);
            bootstrapped fits relay the fit-time percentile surface.

        Returns
        -------
        pd.DataFrame
            Results as DataFrame.
        """
        if level == "observation":
            return self.treatment_effects.copy()

        elif level == "event_study":
            return self.aggregate("event_study").to_dataframe()

        elif level == "group":
            if self.group_effects is None:
                raise ValueError(
                    "Group effects not stored on this fit. Use "
                    "results.aggregate('group') - analytical fits recompute "
                    "from the retained kit; bootstrapped fits relay the "
                    "surface computed at fit. A result unpickled from a "
                    "pre-3.9 release carries no kit and must be re-fit."
                )
            rows = []
            for g, data in sorted(self.group_effects.items()):
                rows.append(
                    {
                        "group": g,
                        "effect": data["effect"],
                        "se": data["se"],
                        "t_stat": data["t_stat"],
                        "p_value": data["p_value"],
                        "conf_int_lower": data["conf_int"][0],
                        "conf_int_upper": data["conf_int"][1],
                        "n_obs": data.get("n_obs", np.nan),
                    }
                )
            return pd.DataFrame(rows)

        else:
            raise ValueError(
                f"Unknown level: {level}. Use 'observation', 'event_study', or 'group'."
            )

    def to_dict(self) -> Dict[str, Any]:
        """
        Convert results to a dictionary.

        Provides flat headline aliases (``att``/``se``/``t_stat``/``p_value``/
        ``conf_int_lower``/``conf_int_upper``) plus variance-estimator
        metadata (``vcov_type``, optional ``cluster_name``/``n_clusters``,
        optional ``n_bootstrap``, ``inference_method``).

        Returns
        -------
        Dict[str, Any]
            Dictionary containing the headline overall ATT and inference
            metadata. Per-cohort / per-horizon detail is exposed via
            :meth:`to_dataframe`.
        """
        result: Dict[str, Any] = {
            "att": self.att,
            "se": self.se,
            "t_stat": self.t_stat,
            "p_value": self.p_value,
            "conf_int_lower": self.conf_int[0],
            "conf_int_upper": self.conf_int[1],
            "n_obs": self.n_obs,
            "n_treated_obs": self.n_treated_obs,
            "n_untreated_obs": self.n_untreated_obs,
            "n_treated_units": self.n_treated_units,
            "n_control_units": self.n_control_units,
            "alpha": self.alpha,
            "anticipation": self.anticipation,
            "vcov_type": self.vcov_type,
            "leave_one_out": self.leave_one_out,
        }
        if self.cluster_name is not None:
            result["cluster_name"] = self.cluster_name
        if self.n_clusters is not None:
            result["n_clusters"] = self.n_clusters
        if self.df_convention is not None:
            result["df_convention"] = self.df_convention
        if self.bootstrap_results is not None:
            result["n_bootstrap"] = self.bootstrap_results.n_bootstrap
            result["inference_method"] = "bootstrap"
        elif self.survey_metadata is not None:
            result["inference_method"] = "survey"
        elif self.n_clusters is not None:
            result["inference_method"] = "cluster"
        else:
            result["inference_method"] = "analytical"
        return result

    def pretrend_test(self, n_leads: Optional[int] = None) -> Dict[str, Any]:
        """
        Run a pre-trend test (Equation 9 of Borusyak et al. 2024).

        Adds pre-treatment lead indicators to the Step 1 OLS and tests
        their joint significance via a Wald F-test (cluster-robust, or
        design-based survey VCV when survey_design was provided at fit).
        The test uses the data and settings of the fit that made this result,
        whatever the estimator is used for afterwards.

        The leads are measured from the reference period: the last event time
        before the treatment and its anticipation window that occurs in the
        data (-1 on periods one apart, -2 when they are two apart). Cohorts
        that share no such event time with the others have their own reference,
        and a warning names the groups; the test covers all their leads.

        Parameters
        ----------
        n_leads : int, optional
            Number of pre-treatment leads to include. If None, uses all
            pre-treatment event times except the reference period. Otherwise
            the ``n_leads`` latest of them, over all cohorts. The event times
            left out then join the baseline: the leads are measured from the
            reference period and those event times, pooled by the regression.
            ``horizon_max`` applies to the event study only, not to this test.

        Returns
        -------
        dict
            Dictionary with keys: 'f_stat', 'p_value', 'df', 'n_leads',
            'lead_coefficients'. 'n_leads' (and 'df') is the number of leads
            tested. Leads that the data do not identify are left out, with a
            warning, and have a NaN coefficient. The covariates come first,
            then the leads from the one closest to the treatment backwards, so
            usually the earliest tied leads are left out. The test does not
            depend on which ones are, but the coefficients of the others are
            relative to those: a deviation at a lead left out moves them, with
            a size and sign that depend on the design. If a lead and the
            covariates are too close to collinear to be told apart, all leads
            and the test are NaN, with a warning.
            ``rank_deficient_action="error"`` raises in both cases.
            Without never-treated units the test cannot detect a trend that is
            the same linear function of event time in every cohort (such a trend
            biases the ATT only if it stops or changes at treatment).

            'f_stat' and 'p_value' are NaN, with a
            warning, when the covariance of the leads is singular, as with
            fewer clusters or PSUs than leads; use a smaller ``n_leads``. The
            same holds for a survey design without degrees of freedom (one PSU
            in every stratum), and when a tested lead rests on a single cluster
            or unit on the treated or comparison side. They are NaN without a
            warning when there is no lead besides the reference period
            (``n_leads`` is 0 in the result). Without ``survey_design=``, a lead
            regression with a single cluster raises ``ValueError``.
        """
        kit = self._aggregation_kit
        if kit is None:
            raise RuntimeError(
                "This ImputationDiDResults does not carry its fit data (it was "
                "built by hand or unpickled from a release before 3.9). "
                "Re-fit the model to run the pre-trend test."
            )
        result = _ImputationKitAggregator.from_kit(kit)._pretrend_test(
            kit.bookkeeping, n_leads=n_leads
        )
        self.pretrend_results = result
        return result

    @property
    def is_significant(self) -> bool:
        """Check if overall ATT is significant."""
        return bool(self.p_value < self.alpha)

    @property
    def significance_stars(self) -> str:
        """Significance stars for overall ATT."""
        return _get_significance_stars(self.p_value)
