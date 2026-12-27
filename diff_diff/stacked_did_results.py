"""
Result containers for the Stacked DiD estimator.

This module contains StackedDiDResults dataclass for Wing, Freedman &
Hollingsworth (2024) stacked difference-in-differences estimation.
"""

from dataclasses import dataclass, field
from typing import Any, ClassVar, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from diff_diff._deprecation import (
    LEGACY_OVERALL_QUINTET,
    migrate_event_study_reference_sentinel,
    migrate_renamed_state_keys,
)
from diff_diff.aggregation import AggregationMixin, AggregationResult
from diff_diff.results import _format_survey_block, _get_significance_stars
from diff_diff.results_base import (
    BaseResults,
    _coverage_pct,
    _require_fit_alpha,
    build_event_study_surface,
)

__all__ = [
    "StackedDiDResults",
]


@dataclass
class StackedDiDResults(BaseResults, AggregationMixin):
    """
    Results from Stacked DiD estimation (Wing, Freedman & Hollingsworth 2024).

    Attributes
    ----------
    att : float
        Overall average treatment effect on the treated (average of
        post-treatment event-study coefficients).
    se : float
        Standard error of overall ATT (delta method on VCV).
    t_stat : float
        T-statistic for overall ATT.
    p_value : float
        P-value for overall ATT.
    conf_int : tuple
        Confidence interval for overall ATT.
    event_study_effects : dict, optional
        Dictionary mapping event time h to effect dict with keys:
        'effect', 'se', 't_stat', 'p_value', 'conf_int' and, on estimated
        rows, 'n_obs'; the reference row carries ``'is_reference': True``
        and no count.
        Always populated on a fresh fit (the pooled regression always
        includes the event-time interactions and the surface is always
        extracted); None only on results pickled by older releases. View it as
        the unified container via ``aggregate('event_study')``.
    group_effects : dict, optional
        Dictionary mapping cohort g to effect dict.
    stacked_data : pd.DataFrame
        Full stacked dataset with _sub_exp, _event_time, _D_sa,
        _Q_weight columns (and _b_sa when balancing). Accessible for custom
        analysis. These working columns keep these names unless the input data
        already has a column of that name; then the working column takes the
        name with ``_`` appended (as many times as it takes to be free), and the
        user's column keeps its name. Its values are those the stack holds for
        every input column: the cohort column, for example, codes never-treated
        units as ``inf`` whether the input used ``0`` or ``inf``.
    groups : list
        Adoption events in the trimmed set (Omega_kappa) whose
        sub-experiment was built: IC1 and IC2 hold and at least one
        treated unit and one clean control are observed at every event
        time of the window.
    trimmed_groups : list
        Adoption events excluded by IC1/IC2, or left without a treated
        unit or clean control observed at every event time of the window.
    time_periods : list
        All time periods in the original data.
    n_obs : int
        Number of observations in the original data.
    n_stacked_obs : int
        Number of observations in the stacked dataset.
    n_sub_experiments : int
        Number of sub-experiments in the stack.
    n_treated_units : int
        Distinct treated units in the stack (units observed at every
        event time of their sub-experiment window).
    n_control_units : int
        Distinct control units in the stack (same rule).
    kappa_pre : int
        Pre-treatment event-time window size.
    kappa_post : int
        Post-treatment event-time window size.
    weighting : str
        Weighting scheme used.
    control_group : str
        Control-group (clean-control) definition used.
    alpha : float
        Significance level used.
    event_study_vcov : np.ndarray, optional
        Full event-study variance-covariance matrix: the sub-block of the
        pooled stacked-regression coefficient covariance over the estimated
        ``D_sa x event-time`` interaction columns, ordered by
        ``event_study_vcov_index``. The reported per-event-time SEs are
        exactly ``sqrt(diag())`` of this matrix in every inference mode
        (analytical hc1/hc2_bm sandwich, survey replicate refit, and survey
        TSL all produce the coefficient covariance the SEs are read from).
        The reference period is synthesized, never a regression column, so
        it is absent from the index, and so is an event time whose standard
        error was withheld as rounding-level. None when every event time was
        withheld, and on results pickled by older releases.
    event_study_vcov_index : list of int, optional
        Event-time labels ordering ``event_study_vcov``'s rows/columns
        (the estimated event times, without the reference and withheld ones).
    event_study_df : dict, optional
        Per-event-time inference degrees of freedom PROVENANCE: maps each
        estimated event time to the df actually passed to
        ``safe_inference`` for its stored p-value/CI (per-event
        Bell-McCaffrey Satterthwaite df under ``hc2_bm``; the scalar survey
        df under survey designs; the ``df_convention``-resolved analytical
        fallback otherwise — ``G − 1`` under the default "cluster",
        the finite residual df under "residual"), or NaN when the row used normal theory
        (``df_convention="normal"``), the df was undefined, or hc2_bm
        failed closed. Always populated on a fresh fit; None
        only on results pickled by older releases.
    df_convention : str, optional
        The estimator's ``df_convention`` configuration echoed onto the
        results ("residual" | "cluster" | "normal").
    inference_df : float, optional
        The df the stored overall-ATT p-value/CI's ``safe_inference``
        actually received: the BM contrast df under ``hc2_bm``, the
        survey/replicate df on survey fits, else the
        ``df_convention``-resolved analytical fallback. None when the
        overall inference used normal theory or failed closed.
    control_cutoff_includes_anticipation : bool, optional
        True when later-adopter controls were selected with the
        anticipation-adjusted cutoff (``A_s > a + kappa_post + anticipation``,
        plus ``kappa_pre`` under ``"strict"``), which every fit now does.
        None when the result does not record it: a result saved by diff-diff
        4.1.0 or earlier, whose cutoff ignored ``anticipation``. Only matters
        when ``anticipation > 0``.
    """

    att: float
    se: float
    t_stat: float
    p_value: float
    conf_int: Tuple[float, float]
    event_study_effects: Optional[Dict[int, Dict[str, Any]]]
    group_effects: Optional[Dict[Any, Dict[str, Any]]]
    stacked_data: pd.DataFrame = field(repr=False)
    groups: List[Any] = field(default_factory=list)
    trimmed_groups: List[Any] = field(default_factory=list)
    time_periods: List[Any] = field(default_factory=list)
    n_obs: int = 0
    n_stacked_obs: int = 0
    n_sub_experiments: int = 0
    n_treated_units: int = 0
    n_control_units: int = 0
    kappa_pre: int = 1
    kappa_post: int = 1
    weighting: str = "aggregate"
    control_group: str = "not_yet_treated"
    alpha: float = 0.05
    anticipation: int = 0
    # Analytical variance family configured at fit time (Phase 1b 2/8). When
    # survey_design= is supplied the survey TSL/replicate variance overrides
    # the analytical family; this field still records the configured value.
    vcov_type: str = "hc1"
    # Cluster identity ("unit" or "unit_subexp") and realized cluster count
    # at fit time. Used by summary() to render the correct CR1/CR2-BM label
    # via `_format_vcov_label(cluster_name=, n_clusters=)`. Per CI codex R2
    # P2: passing cluster_name=None mislabelled clustered StackedDiD fits
    # as one-way HC1/HC2-BM. StackedDiD is intrinsically clustered.
    cluster_name: Optional[str] = None
    n_clusters: Optional[int] = None
    # Survey design metadata (SurveyMetadata instance from diff_diff.survey)
    survey_metadata: Optional[Any] = field(default=None)
    # --- Covariate balancing (CBWSDID, Ustyuzhanin 2026) ---
    # balance: "none" (default, plain weighted stacked DID) or "entropy". When
    # "entropy", `covariates` lists the balanced columns and `balance_diagnostics`
    # maps each sub-experiment a to {n_treated, n_control, effective_control_mass
    # (Ñ^C_a), ess, max_imbalance_pre, max_imbalance_post, balance_solver}. When
    # balancing, `stacked_data` carries `_b_sa` (raw design weights) and the
    # `_Q_weight` column holds the composed final weights W_sa.
    balance: str = "none"
    covariates: Optional[List[str]] = None
    balance_diagnostics: Optional[Dict[Any, Dict[str, Any]]] = field(default=None)
    # Unified event-study surface support (spec section 5, row M-092): the
    # full ES VCV sub-block + ordered horizon index + per-event df actually
    # used. See the class docstring for semantics.
    event_study_vcov: Optional[np.ndarray] = field(default=None, repr=False)
    event_study_vcov_index: Optional[List[int]] = field(default=None, repr=False)
    event_study_df: Optional[Dict[int, float]] = field(default=None, repr=False)
    # Appended LAST (generated __init__ positional indexes are public API).
    df_convention: Optional[str] = None
    inference_df: Optional[float] = None
    # Clean-control provenance. True when later-adopter controls were selected
    # with the anticipation-adjusted cutoff (every fit since that rule landed).
    # None on a result that does not record it: one saved by diff-diff 4.1.0 or
    # earlier, whose cutoff ignored ``anticipation``, or one built by hand. The
    # report descriptions read it to state the rule the fit actually used.
    control_cutoff_includes_anticipation: Optional[bool] = None
    # True when fit() withheld the SE as rounding residue. No annotation, so it is
    # not a dataclass field.
    _headline_se_withheld = False

    def __setstate__(self, state: Dict[str, Any]) -> None:
        """Migrate 3.x pickles: the ``clean_control`` -> ``control_group``
        rename and the ``overall_*`` -> canonical-quintet storage change.
        Legacy keys are rewritten on load so each field populates under its
        canonical name."""
        if "clean_control" in state and "control_group" not in state:
            state = dict(state)
            state["control_group"] = state.pop("clean_control")
        state = migrate_renamed_state_keys(state, LEGACY_OVERALL_QUINTET)
        if "event_study_effects" in state:
            # 3.x surfaces marked the reference row with the n_obs == 0
            # sentinel (retired at 4.0, row M-093).
            state = dict(state)
            state["event_study_effects"] = migrate_event_study_reference_sentinel(
                state["event_study_effects"]
            )
        self.__dict__.update(state)

    # ------------------------------------------------------------------
    # Container-consumer provenance (rows M-024 / M-093). Class-level
    # attrs, deliberately NOT dataclass fields: the generated __init__'s
    # positional indexes are public API, and both values are derivable.
    # ------------------------------------------------------------------
    #: Every sub-experiment normalizes against the single omitted
    #: reference ``e = -1 - anticipation`` - universal-base semantics in
    #: the CallawaySantAnna vocabulary. Read by ``_provenance_kwargs``
    #: so honest_did's cannot-verify-universal-base fail-safe stays
    #: silent on StackedDiD containers.
    base_period: ClassVar[str] = "universal"

    @property
    def reference_event_times(self) -> Tuple[int, ...]:
        """The singleton common reference event time, ``(-1 - anticipation,)``.

        StackedDiD has exactly one omitted reference shared by every
        sub-experiment, so the container consumers' common-reference
        guard always sees a single entry.
        """
        return (-1 - int(self.anticipation),)

    # ------------------------------------------------------------------
    # Post-fit aggregation (row M-024, on the M-122 contract). Both
    # levels are pure VIEWS over stored fields - the event-study surface
    # is always materialized at fit since 3.9, and "simple" relays the
    # stored overall inference bit-exactly. Nothing is recomputed, so
    # every inference mode (survey TSL, replicate refit, hc2_bm) relays
    # faithfully.
    # ------------------------------------------------------------------
    # ClassVar: on a dataclass a bare annotation would turn this routing
    # configuration into an ``__init__`` field.
    _AGGREGATE_SUPPORTED: ClassVar[Tuple[str, ...]] = ("simple", "event_study")
    # StackedDiD has no balance_e machinery on any aggregation level
    # (kappa trimming already balances every retained cohort's window).
    _AGGREGATE_BALANCE_E_TYPES: ClassVar[Tuple[str, ...]] = ()

    def _aggregate_compute(
        self, level: str, *, weights: Optional[str], balance_e: Optional[int]
    ) -> Any:
        if level == "event_study":
            # The unified container over ``event_study_effects`` (always
            # populated on 3.9+ fits; pre-3.9 pickles raise the absent-
            # surface error with a re-fit hint).
            return build_event_study_surface(self)

        # level == "simple": one-row view relaying the stored overall
        # inference. ``n`` is the TREATED-unit count: StackedDiD's treated
        # and control sets OVERLAP (a later-treated unit is treated in its
        # own sub-experiment and a clean control in earlier ones), so a
        # disjoint total does not exist as a stored scalar and summing the
        # two counts would double-count - deliberately narrower in scope
        # than CallawaySantAnna's treated+control "units" (REGISTRY
        # StackedDiD M-024 Note; cross-container ``n`` comparisons are out
        # of contract for this estimator). ``target`` is "att" per the CS
        # precedent: ``att`` is the equally-weighted average of
        # post-treatment event-study coefficients, NOT the per-event-time
        # trimmed aggregate ATT, so weighting-specific target strings
        # would misstate the scalar (``describe_target_parameter`` is the
        # estimand's prose source of truth).
        ci = self.conf_int if self.conf_int is not None else (np.nan, np.nan)
        return AggregationResult(
            level="simple",
            label=np.array(["overall"], dtype=object),
            target=np.array(["att"], dtype=object),
            att=np.array([self.att], dtype=float),
            se=np.array([self.se], dtype=float),
            t_stat=np.array([self.t_stat], dtype=float),
            p_value=np.array([self.p_value], dtype=float),
            conf_int_lower=np.array([ci[0]], dtype=float),
            conf_int_upper=np.array([ci[1]], dtype=float),
            n=np.array([float(self.n_treated_units)], dtype=float),
            df=np.array(
                [float(self.inference_df) if self.inference_df is not None else float("nan")],
                dtype=float,
            ),
            alpha=self.alpha,
            n_kind="units",
            weight=np.array([1.0], dtype=float),
            estimator=type(self).__name__.replace("Results", ""),
        )

    def __repr__(self) -> str:
        """Concise string representation."""
        sig = _get_significance_stars(self.p_value)
        return (
            f"StackedDiDResults(ATT={self.att:.4f}{sig}, "
            f"SE={self.se:.4f}, "
            f"n_sub_exp={self.n_sub_experiments}, "
            f"n_stacked_obs={self.n_stacked_obs})"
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

        lines = [
            "=" * 85,
            "Stacked DiD Estimator Results (Wing, Freedman & Hollingsworth 2024)".center(85),
            "=" * 85,
            "",
            f"{'Original observations:':<30} {self.n_obs:>10}",
            f"{'Stacked observations:':<30} {self.n_stacked_obs:>10}",
            f"{'Sub-experiments:':<30} {self.n_sub_experiments:>10}",
            f"{'Treated units:':<30} {self.n_treated_units:>10}",
            f"{'Control units:':<30} {self.n_control_units:>10}",
            f"{'Treatment cohorts:':<30} {len(self.groups):>10}",
            f"{'Trimmed cohorts:':<30} {len(self.trimmed_groups):>10}",
            f"{'Event window:':<30} {'[' + str(-self.kappa_pre) + ', ' + str(self.kappa_post) + ']':>10}",
            f"{'Weighting:':<30} {self.weighting:>10}",
            f"{'Control group:':<30} {self.control_group:>10}",
            "",
        ]

        # Variance family label (per CI codex R1 P2): surface the analytical
        # vcov_type when the survey path didn't override. Per R2 P2: pass
        # cluster_name + n_clusters so the label renders as "CR1 cluster-
        # robust at unit, G=N" rather than the one-way "HC1 heteroskedasticity-
        # robust" — StackedDiD is intrinsically clustered.
        if self.survey_metadata is None and self.vcov_type:
            from diff_diff.results import _format_vcov_label

            label = _format_vcov_label(
                self.vcov_type,
                cluster_name=self.cluster_name,
                n_clusters=self.n_clusters,
                n_obs=self.n_stacked_obs,
            )
            if label is not None:
                lines.append(f"{'Variance:':<30} {label:>50}")
                lines.append("")

        # Add survey design info
        if self.survey_metadata is not None:
            sm = self.survey_metadata
            lines.extend(_format_survey_block(sm, 85))

        # Overall ATT
        lines.extend(
            [
                "-" * 85,
                "Overall Average Treatment Effect on the Treated".center(85),
                "-" * 85,
                f"{'Parameter':<15} {'Estimate':>12} {'Std. Err.':>12} "
                f"{'t-stat':>10} {'P>|t|':>10} {'Sig.':>6}",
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
            lines.extend(
                [
                    "-" * 85,
                    "Event Study (Dynamic) Effects".center(85),
                    "-" * 85,
                    f"{'Rel. Period':<15} {'Estimate':>12} {'Std. Err.':>12} "
                    f"{'t-stat':>10} {'P>|t|':>10} {'Sig.':>6}",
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

            lines.extend(["-" * 85, ""])

        # Group effects
        if self.group_effects:
            lines.extend(
                [
                    "-" * 85,
                    "Group (Cohort) Effects".center(85),
                    "-" * 85,
                    f"{'Cohort':<15} {'Estimate':>12} {'Std. Err.':>12} "
                    f"{'t-stat':>10} {'P>|t|':>10} {'Sig.':>6}",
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
            event-study / group tables are available via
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
            "n_stacked_obs": self.n_stacked_obs,
            "n_sub_experiments": self.n_sub_experiments,
            "n_treated_units": self.n_treated_units,
            "n_control_units": self.n_control_units,
            "kappa_pre": self.kappa_pre,
            "kappa_post": self.kappa_post,
            "weighting": self.weighting,
            "control_group": self.control_group,
            "anticipation": self.anticipation,
            "alpha": self.alpha,
            "vcov_type": self.vcov_type,
        }
        if self.cluster_name is not None:
            result["cluster_name"] = self.cluster_name
        if self.n_clusters is not None:
            result["n_clusters"] = self.n_clusters
        if self.df_convention is not None:
            result["df_convention"] = self.df_convention
        if self.inference_df is not None:
            result["inference_df"] = self.inference_df
        return result

    def to_dataframe(self, level: str = "event_study") -> pd.DataFrame:
        """
        Convert results to DataFrame.

        Parameters
        ----------
        level : str, default="event_study"
            Level of aggregation:
            - "event_study": Event study effects by relative time
            - "group": Group (cohort) effects

            ``level="event_study"`` returns the unified event-study table -
            ``self.aggregate("event_study").to_dataframe()`` - with the pinned
            ``EVENT_STUDY_SCHEMA`` columns (``event_time, att, se, t_stat, p_value,
            conf_int_lower, conf_int_upper, cband_lower, cband_upper, n, df,
            is_reference, estimand``), identical across estimators.

        Returns
        -------
        pd.DataFrame
            Results as DataFrame.
        """
        if level == "event_study":
            # A pre-3.9 pickle (no stored surface) raises the builder's
            # "re-fit with diff-diff >= 3.9" hint; 3.9+ fits always carry it.
            return self.aggregate("event_study").to_dataframe()

        elif level == "group":
            raise ValueError(
                "Group aggregation is not supported by StackedDiD. "
                "The pooled stacked regression cannot produce cohort-specific "
                "effects. Use CallawaySantAnna or ImputationDiD for "
                "cohort-level estimates."
            )

        else:
            raise ValueError(f"Unknown level: {level}. Use 'event_study' or 'group'.")

    @property
    def is_significant(self) -> bool:
        """Check if overall ATT is significant."""
        return bool(self.p_value < self.alpha)

    @property
    def significance_stars(self) -> str:
        """Significance stars for overall ATT."""
        return _get_significance_stars(self.p_value)
