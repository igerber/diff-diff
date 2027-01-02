import warnings
from dataclasses import replace
from typing import Any, Dict, Iterable, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from scipy.linalg import qr

from diff_diff import _input_boundary
from diff_diff._base import BaseEstimator
from diff_diff._covariate_support import (
    lone_in_mean_prediction,
    uncovered_covariates,
    uncovered_message,
)
from diff_diff._dr_scores import _OUTCOME_SOLVE_COND, first_stage_score
from diff_diff._lone_clusters import (
    LoneSide,
    LoneSides,
    moving_outcomes,
    sampling_levels,
    warn_lone_sides,
)
from diff_diff._working_names import _unused_names
from diff_diff.linalg import (
    _RANK_GUARD_SE_NOTE,
    InvalidClusterKAdjustment,
    _detect_rank_deficiency,
    _unidentified_effects,
    solve_ols,
)
from diff_diff.lpdid_results import LPDiDResults
from diff_diff.utils import (
    ClusterArg,
    RoundingScreen,
    absorbed_fe_rank,
    cluster_nested_fe_dims,
    outcome_scale,
    resolve_tail_df,
    safe_inference,
    validate_cluster,
    validate_df_convention,
)

__all__ = ["LPDiD", "LPDiDResults"]


class LPDiD(BaseEstimator):
    def __init__(
        self,
        pre_window: int = 2,
        post_window: int = 0,
        control_group: str = "clean",
        reweight: bool = False,
        no_composition: bool = False,
        pmd: Optional[Union[str, int]] = None,
        alpha: float = 0.05,
        cluster: ClusterArg = None,
        rank_deficient_action: str = "warn",
        non_absorbing: Optional[str] = None,
        stabilization_window: Optional[int] = None,
        df_convention: str = "cluster",
    ):
        self.pre_window = pre_window
        self.post_window = post_window
        self.control_group = control_group
        self.reweight = reweight
        self.no_composition = no_composition
        self.pmd = pmd
        self.alpha = alpha
        self.cluster = validate_cluster(cluster)
        self.rank_deficient_action = rank_deficient_action
        self.non_absorbing = non_absorbing
        self.stabilization_window = stabilization_window
        self.df_convention = df_convention
        self._validate_params()
        self.is_fitted_ = False
        self.results_: Optional[LPDiDResults] = None

    def _validate_params(self) -> None:
        for _name, _val in (("pre_window", self.pre_window), ("post_window", self.post_window)):
            if not isinstance(_val, int) or isinstance(_val, bool) or _val < 0:
                raise ValueError(f"{_name} must be a non-negative integer")
        if (
            isinstance(self.alpha, bool)
            or not isinstance(self.alpha, (int, float))
            or not (0.0 < float(self.alpha) < 1.0)
        ):
            raise ValueError("alpha must be a float in (0, 1)")
        if self.control_group not in ("clean", "never_treated"):
            raise ValueError("control_group must be 'clean' or 'never_treated'")
        if self.rank_deficient_action not in ("warn", "error", "silent"):
            raise ValueError("rank_deficient_action must be 'warn', 'error', or 'silent'")
        if self.pmd is not None and not (
            self.pmd == "max"
            or (isinstance(self.pmd, int) and not isinstance(self.pmd, bool) and self.pmd > 0)
        ):
            raise ValueError("pmd must be None, 'max', or a positive integer")
        if self.non_absorbing not in (None, "first_entry", "effect_stabilization"):
            raise ValueError(
                "non_absorbing must be None (absorbing treatment), 'first_entry' "
                "(Dube et al. 2025 Eq. 12), or 'effect_stabilization' (Eq. 13)"
            )
        if self.non_absorbing == "effect_stabilization":
            if (
                isinstance(self.stabilization_window, bool)
                or not isinstance(self.stabilization_window, int)
                or self.stabilization_window < 1
            ):
                raise ValueError(
                    "stabilization_window (the paper's L) must be a positive integer when "
                    "non_absorbing='effect_stabilization'"
                )
        elif self.stabilization_window is not None:
            raise ValueError(
                "stabilization_window only applies when non_absorbing='effect_stabilization'; "
                "leave it None for absorbing or first_entry modes"
            )
        if self.non_absorbing is not None and self.control_group == "never_treated":
            raise ValueError(
                "control_group='never_treated' is not supported with a non-absorbing mode "
                "(the estimand becomes ambiguous); use control_group='clean' (the default)"
            )
        # LPDiD's DEFAULT is "cluster" — its t(G-1) reference is the Stata
        # lpdid convention; since the 4.0 flip it is the library-wide default
        # too (LPDiD adopted it at 3.9, ahead of the other knob surfaces).
        validate_df_convention(self.df_convention)

    def _working_names(self, data, *, ylags=0, dylags=0, n_pooled=0):
        """Working-column names for one fit, keyed by their readable names.

        Each name is the readable one (``_treated``, ``_y_lag_1``, ...) unless a
        column of ``data`` already uses it (e.g. an outcome, unit, time or
        treatment column named ``_entry``), in which case it takes a free name
        (see :func:`diff_diff._working_names._unused_names`).
        """
        bases = [
            "_treated",
            "_cluster",
            "_unit",
            "_observed",
            "_first_treat",
            "_entry",
            "_delta_d",
            "_switch_cum",
            "_d_cum",
            "_unit_min_t",
            "_pmd_all_baseline",
            "_pmd_k_baseline",
            "_dy_current",
            "_common_event_ok",
            "_common_pooled_ok",
            "_baseline_time",
            "_target_time",
            "_baseline_outcome",
            "_target_outcome",
            "horizon",
            "_event_time",
            "_long_diff",
            "_pooled_diff",
            "_rw_event_weight",
            "_domain_weight",
            "_rw_pooled_weight",
            *(f"_y_lag_{lag}" for lag in range(1, ylags + 1)),
            *(f"_dy_lag_{lag}" for lag in range(1, dylags + 1)),
            *(f"_target_time_{idx}" for idx in range(n_pooled)),
            *(f"_target_outcome_{idx}" for idx in range(n_pooled)),
        ]
        return dict(zip(bases, _unused_names(bases, data)))

    def _rhs_column_names(self, covariates=None, ylags=0, dylags=0, *, wn):
        rhs_columns = list(covariates or [])
        rhs_columns.extend([wn[f"_y_lag_{lag}"] for lag in range(1, ylags + 1)])
        rhs_columns.extend([wn[f"_dy_lag_{lag}"] for lag in range(1, dylags + 1)])
        return rhs_columns

    def _survey_columns(self, survey_design):
        """Survey design column names (weights/strata/psu/fpc) to carry through the
        panel and every per-horizon sample, so that the design of the panel can be
        aligned with the realized estimation rows. Empty when no survey design.

        ``survey_design`` is threaded from ``fit()`` as a local (data-binding), matching
        the library-wide convention; it is never stored on the estimator instance."""
        if survey_design is None:
            return []
        sd = survey_design
        return [c for c in (sd.weights, sd.strata, sd.psu, sd.fpc) if c is not None]

    def _prepare_panel(
        self,
        data,
        outcome,
        unit,
        time,
        treatment,
        cluster,
        covariates=None,
        ylags=0,
        dylags=0,
        absorb=None,
        survey_design=None,
        wn=None,
    ):
        if wn is None:
            wn = self._working_names(data, ylags=ylags, dylags=dylags)
        selected_columns = list(
            dict.fromkeys(
                [
                    unit,
                    time,
                    outcome,
                    treatment,
                    cluster,
                    *(covariates or []),
                    *(absorb or []),
                    *self._survey_columns(survey_design),
                ]
            )
        )
        panel = data[selected_columns].copy()
        panel = panel.sort_values([unit, time]).reset_index(drop=True)

        if panel.duplicated([unit, time]).any():
            raise ValueError("LPDiD requires unique unit-time observations")

        treated_numeric = pd.to_numeric(panel[treatment], errors="coerce")
        if treated_numeric.isna().any() or not treated_numeric.isin([0, 1]).all():
            raise ValueError(
                "treatment must contain binary numeric 0/1 values with no missing data"
            )

        panel[wn["_treated"]] = treated_numeric.astype(int)
        panel[wn["_cluster"]] = panel[cluster]
        if panel[wn["_cluster"]].isna().any():
            raise ValueError(
                f"cluster column '{cluster}' contains missing values; LPDiD cannot form "
                "cluster-robust standard errors with missing cluster labels (the affected "
                "rows would silently drop from the variance)."
            )

        # Absorbing-path validation and entry detection run on the OBSERVED rows,
        # BEFORE any calendar reindex below (the absorbing fill would otherwise make
        # the monotonicity check trivially pass, and gap rows carry NaN clusters).
        if self.non_absorbing is None:
            treated_cummax = panel.groupby(unit)[wn["_treated"]].cummax()
            if (treated_cummax > panel[wn["_treated"]]).any():
                raise ValueError(
                    "LPDiD requires an absorbing treatment path (once treated, always "
                    "treated) unless non_absorbing is set to 'first_entry' or "
                    "'effect_stabilization' (Dube et al. 2025 Section 4.2)"
                )
        # Entry = first OBSERVED treated period (documented convention; an unobserved
        # pre-onset gap is unknowable). For an absorbing path this is min(t | D=1).
        first_treat = panel.loc[panel[wn["_treated"]].eq(1)].groupby(unit)[time].min()

        # LP-DiD's per-unit features (outcome lags, first differences, premean
        # baselines) are CALENDAR quantities (t-1, t-k, t+h). Computing them with
        # row-order ops (shift/diff/rolling) silently equates "previous observed row"
        # with "calendar t-1", which is wrong when a unit has an interior time gap.
        # Reindex each unit to its complete interior calendar grid so every row-order
        # op is calendar-correct, compute the features on the grid, then restrict back
        # to the observed rows so the synthetic NaN gap rows never enter a regression.
        # A gap-free panel skips this entirely and is bit-identical to before.
        span = panel.groupby(unit)[time].agg(["min", "max", "nunique"])
        has_gap = bool((span["nunique"] != (span["max"] - span["min"] + 1)).any())
        if self.non_absorbing is not None and has_gap:
            raise ValueError(
                "LPDiD non-absorbing modes require gap-free panels within each unit's "
                "observed span: the [t-L, t+h] window conditions cannot be verified across "
                "an interior time gap. Fill or regularize the panel, or use the absorbing "
                "path. (Interior gaps are not supported for non-absorbing treatment.)"
            )
        if has_gap:
            panel[wn["_observed"]] = True
            grid = pd.concat(
                [
                    pd.DataFrame({unit: u, time: np.arange(int(lo), int(hi) + 1)})
                    for u, lo, hi in zip(span.index, span["min"], span["max"])
                ],
                ignore_index=True,
            )
            # The gap rows have no labels. As missing values in an integer column they would turn
            # it into floats, where labels above 2**53 can become equal.
            labels = {wn["_cluster"]}
            if survey_design is not None:
                labels |= {survey_design.strata, survey_design.psu} & set(panel.columns)
            for column in labels - {unit, time, outcome, *(covariates or [])}:
                if pd.api.types.is_integer_dtype(panel[column]):
                    panel[column] = panel[column].astype(object)
            panel = grid.merge(panel, on=[unit, time], how="left")
            panel[wn["_observed"]] = panel[wn["_observed"]].fillna(False).astype(bool)
            panel = panel.sort_values([unit, time]).reset_index(drop=True)
            panel[wn["_first_treat"]] = panel[unit].map(first_treat).astype(float).fillna(np.inf)
            # Absorbing fill: treatment is fully determined by the entry period, so the
            # filled gap rows are consistent and observed rows are reproduced exactly.
            panel[wn["_treated"]] = (panel[time] >= panel[wn["_first_treat"]]).astype(int)
            panel[wn["_entry"]] = (panel[time] == panel[wn["_first_treat"]]).astype(float)
        else:
            panel[wn["_first_treat"]] = panel[unit].map(first_treat).astype(float).fillna(np.inf)
            panel[wn["_entry"]] = (panel[time] == panel[wn["_first_treat"]]).astype(float)

        if self.non_absorbing is not None:
            # Non-absorbing window operators (Dube et al. 2025 Section 4.2 / online
            # Appendix C). Non-absorbing requires a gap-free panel (enforced above), so
            # each unit's observed rows ARE its complete calendar grid and the groupby
            # shift/cumsum below are calendar-correct. `_treated` here is the GENUINE
            # treatment (the absorbing fill above is skipped for non-absorbing), so off
            # periods are preserved. Boundary convention (extends Deviation 5): periods
            # before a unit's first observed period are untreated with no change, so the
            # first first-difference uses fill_value=0 and the mask lookups clamp
            # pre-`_unit_min_t` offsets to 0.
            prev_treated = panel.groupby(unit)[wn["_treated"]].shift(1, fill_value=0)
            panel[wn["_delta_d"]] = panel[wn["_treated"]].astype(float) - prev_treated.astype(float)
            # `_switch_cum` = cumulative count of treatment CHANGES (for "no change in
            # window" conditions); `_d_cum` = cumulative SUM of D (for "D=0 across window"
            # level conditions). Both keyed by calendar time for offset lookups.
            panel[wn["_switch_cum"]] = panel[wn["_delta_d"]].abs().groupby(panel[unit]).cumsum()
            panel[wn["_d_cum"]] = panel[wn["_treated"]].astype(float).groupby(panel[unit]).cumsum()
            panel[wn["_unit_min_t"]] = panel.groupby(unit)[time].transform("min")

        # Premean ("max") baseline = mean of all AVAILABLE strictly-prior outcomes.
        # It must NOT depend on the base row's own outcome y_t: PMD replaces the
        # t-1 baseline with the premean of prior periods, and the long difference is
        # y_{t+h} - premean, so a base row with a missing current outcome (but
        # observed priors and target) stays identified. fillna(0) before the
        # cumulative sum makes the numerator the strictly-prior non-missing sum even
        # when y_t (or an interior period) is missing; the denominator counts
        # strictly-prior non-missing outcomes (not rows). Bit-identical to a plain
        # cumsum when no outcome is NaN.
        _filled_outcome = panel[outcome].fillna(0.0)
        outcome_history_sum = _filled_outcome.groupby(panel[unit]).cumsum() - _filled_outcome
        prior_nonnull = panel[outcome].notna().astype(int)
        history_count = prior_nonnull.groupby(panel[unit]).cumsum() - prior_nonnull
        panel[wn["_pmd_all_baseline"]] = outcome_history_sum / history_count.replace(0, np.nan)

        lagged_outcome = panel.groupby(unit)[outcome].shift(1)
        if isinstance(self.pmd, int):
            panel[wn["_pmd_k_baseline"]] = (
                lagged_outcome.groupby(panel[unit])
                .rolling(window=self.pmd, min_periods=self.pmd)
                .mean()
                .reset_index(level=0, drop=True)
            )

        for lag in range(1, ylags + 1):
            panel[wn[f"_y_lag_{lag}"]] = panel.groupby(unit)[outcome].shift(lag)

        panel[wn["_dy_current"]] = panel.groupby(unit)[outcome].diff()
        for lag in range(1, dylags + 1):
            panel[wn[f"_dy_lag_{lag}"]] = panel.groupby(unit)[wn["_dy_current"]].shift(lag)

        if has_gap:
            # Drop the synthetic gap rows. The features above are now calendar-correct
            # on the observed rows (a lag/difference spanning a gap is NaN, so the
            # observation fails closed via the downstream dropna), and no NaN-outcome /
            # NaN-cluster phantom row reaches estimation or the reweight denominators.
            panel = (
                panel.loc[panel[wn["_observed"]]]
                .drop(columns=wn["_observed"])
                .sort_values([unit, time])
                .reset_index(drop=True)
            )
        return panel

    def _baseline_column(self, *, wn):
        if self.pmd == "max":
            return wn["_pmd_all_baseline"]
        if isinstance(self.pmd, int):
            return wn["_pmd_k_baseline"]
        return wn["_baseline_outcome"]

    def _clean_control_mask(self, panel: pd.DataFrame, *, time: str, horizon: int, wn) -> pd.Series:
        if self.control_group == "never_treated":
            return panel[wn["_treated"]].eq(0) & np.isinf(panel[wn["_first_treat"]])

        control_mask = panel[wn["_treated"]].eq(0) & panel[time].lt(panel[wn["_first_treat"]])
        if horizon >= 0:
            control_mask &= (panel[time] + horizon).lt(panel[wn["_first_treat"]])
        return control_mask

    def _nonabsorbing_masks(self, sample, panel, *, unit, time, horizon, wn):
        """Mode-aware (treated_event, clean_control) masks for non-absorbing treatment.

        Dube et al. (2025) Section 4.2 / online Appendix C. Window conditions over
        ``[t-L, t+h]`` are evaluated with offset key-lookups against ``panel``'s
        cumulative columns (``_switch_cum`` = running count of treatment CHANGES, for
        "no change in window"; ``_d_cum`` = running SUM of D, for "D=0 across window").
        Lookups clamp to 0 for periods before a unit's first observed period (boundary
        convention; gap-free panels are enforced in ``_prepare_panel`` so every in-range
        period is present). Returns boolean Series indexed like ``sample``.
        """
        u = sample[unit].to_numpy()
        t = sample[time].to_numpy()
        min_t = sample[wn["_unit_min_t"]].to_numpy()
        th = t + horizon

        switch_by_key = panel.set_index([unit, time])[wn["_switch_cum"]]
        d_by_key = panel.set_index([unit, time])[wn["_d_cum"]]

        def _at(series, times):
            keys = pd.MultiIndex.from_arrays([u, np.asarray(times)])
            vals = series.reindex(keys).to_numpy(dtype=float)
            return np.where(np.asarray(times) < min_t, 0.0, vals)

        if self.non_absorbing == "first_entry":
            # Eq. 12: treated = first entry that stays treated through t+h; control =
            # untreated from start through t+h (== absorbing clean control, reused).
            treated = sample[wn["_entry"]].to_numpy(dtype=float) == 1.0
            if horizon >= 0:
                # no exit in (t, t+h]
                treated = treated & (_at(switch_by_key, th) - _at(switch_by_key, t) == 0.0)
            control = self._clean_control_mask(sample, time=time, horizon=horizon, wn=wn).to_numpy()
        else:
            # Eq. 13 (effect stabilization, window L).
            L = self.stabilization_window
            delta_d = sample[wn["_delta_d"]].to_numpy(dtype=float)
            if horizon >= 0:
                # treated = fresh entry untreated in [t-L, t-1] (level sum 0) with no other
                # change in (t, t+h]; control = no treatment change in [t-L, t+h] (admits
                # stabilized already-treated units as controls).
                clean_pre = (_at(d_by_key, t - 1) - _at(d_by_key, t - L - 1)) == 0.0
                treated = (delta_d == 1.0) & clean_pre
                treated = treated & (_at(switch_by_key, th) - _at(switch_by_key, t) == 0.0)
                control = (_at(switch_by_key, th) - _at(switch_by_key, t - L - 1)) == 0.0
            else:
                # Placebo horizons: the long-difference y_{t+h} - y_{t-1} reaches back to
                # the target t+h, so the clean window must cover the whole pre-span widened
                # to the stabilization length: [t-M, t-1] with M = max(L, -h). Treated must
                # be untreated across it (a fresh entry contaminated at an earlier period is
                # excluded); controls must have no treatment change across it.
                m = max(L, -horizon)
                clean_pre = (_at(d_by_key, t - 1) - _at(d_by_key, t - m - 1)) == 0.0
                treated = (delta_d == 1.0) & clean_pre
                control = (_at(switch_by_key, t - 1) - _at(switch_by_key, t - m - 1)) == 0.0

        treated_mask = pd.Series(np.asarray(treated, dtype=bool), index=sample.index)
        control_mask = pd.Series(np.asarray(control, dtype=bool), index=sample.index)
        # Treated events have a change at t, clean controls have none -> disjoint by
        # construction; enforce defensively so a row is never classified as both.
        control_mask = control_mask & ~treated_mask
        return treated_mask, control_mask

    def _common_clean_sample_indicator(
        self, panel: pd.DataFrame, *, unit: str, time: str, outcome: str, max_post_horizon: int, wn
    ) -> pd.Series:
        if self.non_absorbing is None:
            common_sample = panel[wn["_entry"]].eq(1.0) | self._clean_control_mask(
                panel,
                time=time,
                horizon=max_post_horizon,
                wn=wn,
            )
        else:
            _treated_mask, _control_mask = self._nonabsorbing_masks(
                panel, panel, unit=unit, time=time, horizon=max_post_horizon, wn=wn
            )
            common_sample = _treated_mask | _control_mask
        # Fixed composition requires the active baseline AND every post-treatment
        # target outcome (h = 0..max_post_horizon) to be NON-MISSING for each base
        # observation -- not merely that the target row exists. This keeps the
        # realized post sample fixed across all post horizons under any missingness
        # encoding (absent rows OR present-but-NaN outcomes).
        outcome_by_key = panel.set_index([unit, time])[outcome]

        def _value_available(horizon: int) -> pd.Series:
            keys = pd.MultiIndex.from_arrays(
                [panel[unit].to_numpy(), (panel[time] + horizon).to_numpy()]
            )
            return pd.Series(outcome_by_key.reindex(keys).notna().to_numpy(), index=panel.index)

        if self.pmd is None:
            available = _value_available(-1)  # t-1 baseline outcome
        else:
            available = panel[self._baseline_column(wn=wn)].notna()
        for h in range(0, max_post_horizon + 1):
            available &= _value_available(h)
        return common_sample & available

    def _rw_weights_from_sample(self, sample: pd.DataFrame, *, wn) -> pd.Series:
        """Equal-weighting weights from the REALIZED estimation sample.

        Computed after all row drops and clean-control restrictions, so the
        per-event-time denominator matches the regression's actual risk set.
        Computing from the pre-drop panel would silently change the estimand
        (and break the Callaway-Sant'Anna equivalence) on unbalanced panels.
        For each event time, weight = N_clean_control_sample / N_control.
        """
        if sample.empty:
            return pd.Series(dtype=float)
        group_stats = sample.groupby(wn["_event_time"])[wn["_entry"]].agg(["sum", "count"])
        treated_counts = group_stats["sum"]
        control_counts = group_stats["count"] - treated_counts

        valid = (treated_counts > 0) & (control_counts > 0)
        if not valid.any():
            return pd.Series(dtype=float)

        return (group_stats.loc[valid, "count"] / control_counts.loc[valid]).astype(float)

    def _build_horizon_sample(
        self,
        panel,
        *,
        outcome,
        unit,
        time,
        horizon,
        covariates=None,
        ylags=0,
        dylags=0,
        absorb=None,
        apply_no_composition: bool = True,
        survey_design=None,
        wn,
    ):
        rhs_columns = self._rhs_column_names(
            covariates=covariates, ylags=ylags, dylags=dylags, wn=wn
        )
        base_columns = list(
            dict.fromkeys(
                [
                    unit,
                    time,
                    wn["_treated"],
                    wn["_entry"],
                    wn["_first_treat"],
                    wn["_cluster"],
                    wn["_common_event_ok"],
                    *(
                        [wn["_delta_d"], wn["_unit_min_t"]]
                        if self.non_absorbing is not None
                        else []
                    ),
                    *rhs_columns,
                    *(absorb or []),
                    *self._survey_columns(survey_design),
                ]
            )
        )
        if self.pmd == "max":
            base_columns.append(wn["_pmd_all_baseline"])
        elif isinstance(self.pmd, int):
            base_columns.append(wn["_pmd_k_baseline"])

        base = panel[base_columns].copy()
        base[wn["_baseline_time"]] = base[time] - 1
        base[wn["_target_time"]] = base[time] + horizon

        outcomes = panel[[unit, time, outcome]].copy()

        baseline = outcomes.rename(
            columns={time: wn["_baseline_time"], outcome: wn["_baseline_outcome"]}
        )
        target = outcomes.rename(columns={time: wn["_target_time"], outcome: wn["_target_outcome"]})

        sample = base.merge(baseline, on=[unit, wn["_baseline_time"]], how="left")
        sample = sample.merge(target, on=[unit, wn["_target_time"]], how="left")
        baseline_column = self._baseline_column(wn=wn)
        # Require the ACTIVE baseline column only: under PMD the long difference
        # uses the premean baseline, so a missing exact t-1 outcome must not drop
        # an otherwise-identified observation (matters on unbalanced panels).
        required_columns = [baseline_column, wn["_target_outcome"], *rhs_columns, *(absorb or [])]
        sample = sample.dropna(subset=required_columns).copy()

        if self.non_absorbing is None:
            treated_mask = sample[wn["_entry"]].eq(1.0)
            if self.control_group == "never_treated":
                control_mask = sample[wn["_entry"]].eq(0.0) & np.isinf(sample[wn["_first_treat"]])
            else:
                control_mask = self._clean_control_mask(sample, time=time, horizon=horizon, wn=wn)
        else:
            treated_mask, control_mask = self._nonabsorbing_masks(
                sample, panel, unit=unit, time=time, horizon=horizon, wn=wn
            )

        sample = sample.loc[treated_mask | control_mask].copy()
        if self.non_absorbing is not None:
            # The per-horizon clean-treated indicator becomes the regression's treatment
            # variable and the treated/control key in every downstream path (estimator,
            # RA split, reweight denominators, identification check). For absorbing and
            # first_entry this equals the original first-entry _entry on the realized
            # sample; under effect_stabilization it also marks re-entry events (which have
            # _entry==0) as treated.
            sample[wn["_entry"]] = treated_mask.loc[sample.index].astype(float)
        # Fixed composition is a POST-treatment contract: apply it only to post
        # horizons; pre-treatment placebos use whatever pre-period data exists.
        if self.no_composition and apply_no_composition and horizon >= 0:
            sample = sample.loc[sample[wn["_common_event_ok"]]].copy()
        sample[wn["_unit"]] = sample[unit]
        sample[wn["horizon"]] = horizon
        sample[wn["_event_time"]] = sample[time]
        sample[wn["_long_diff"]] = sample[wn["_target_outcome"]] - sample[baseline_column]
        return sample[
            list(
                dict.fromkeys(
                    [
                        wn["horizon"],
                        wn["_event_time"],
                        wn["_long_diff"],
                        wn["_entry"],
                        wn["_cluster"],
                        wn["_unit"],
                        *rhs_columns,
                        *(absorb or []),
                        *self._survey_columns(survey_design),
                    ]
                )
            )
        ]

    def _sample_is_identified(self, sample: pd.DataFrame, *, wn) -> bool:
        return len(sample) > 0 and sample[wn["_entry"]].nunique() >= 2

    def _build_feature_frame(
        self,
        sample: pd.DataFrame,
        *,
        rhs_columns=None,
        absorb_columns=None,
        include_time_fe: bool = True,
        time_levels=None,
        absorb_levels=None,
        wn,
    ) -> pd.DataFrame:
        rhs_columns = list(rhs_columns or [])
        absorb_columns = list(absorb_columns or [])
        feature_blocks = []

        for col in rhs_columns:
            values = pd.to_numeric(sample[col], errors="coerce")
            if values.isna().any():
                raise ValueError(
                    f"LPDiD requires numeric covariate-style columns, got invalid values in '{col}'"
                )
            feature_blocks.append(
                pd.DataFrame({col: values.to_numpy(dtype=float)}, index=sample.index)
            )

        if include_time_fe:
            time_categories = list(
                time_levels if time_levels is not None else pd.unique(sample[wn["_event_time"]])
            )
            time_dummies = pd.get_dummies(
                pd.Categorical(sample[wn["_event_time"]], categories=time_categories),
                prefix="time",
                drop_first=True,
                dtype=float,
            )
            if not time_dummies.empty:
                time_dummies.index = sample.index
                feature_blocks.append(time_dummies)

        for col in absorb_columns:
            categories = list(
                absorb_levels[col] if absorb_levels is not None else pd.unique(sample[col])
            )
            dummies = pd.get_dummies(
                pd.Categorical(sample[col], categories=categories),
                prefix=col,
                drop_first=True,
                dtype=float,
            )
            if not dummies.empty:
                dummies.index = sample.index
                feature_blocks.append(dummies)

        if not feature_blocks:
            return pd.DataFrame(index=sample.index)
        return pd.concat(feature_blocks, axis=1)

    def _survey_psus(self, panel, survey_design, *, wn):
        """One row of ``panel`` per sampled PSU, for :meth:`_resolve_on_full_design`.

        ``None`` without a survey design, and when each row is its own PSU
        (``cluster=False`` without a PSU column): a stacked row has no counterpart then.
        """
        if survey_design is None or (survey_design.psu is None and self.cluster is False):
            return None
        psu = wn["_cluster"] if survey_design.psu is None else survey_design.psu
        columns = list(dict.fromkeys([*self._survey_columns(survey_design), wn["_cluster"]]))
        labels = [psu] if survey_design.strata is None else [survey_design.strata, psu]
        return panel[columns].drop_duplicates(labels)

    def _resolve_on_full_design(self, sample, survey_design, psus, *, wn):
        """The survey design by row of ``sample``, followed by the PSUs without a row there.

        Those PSUs were sampled too. They keep a row of weight zero, so that strata, PSU
        counts, FPC and degrees of freedom are the ones of the whole panel (the domain
        estimator, Lumley 2004 section 3.4). Returns the design and its cluster labels.
        """
        n = len(sample)
        rows = sample
        if psus is not None:
            labels = [wn["_cluster"] if survey_design.psu is None else survey_design.psu]
            if survey_design.strata is not None:
                labels.insert(0, survey_design.strata)
            present = pd.MultiIndex.from_frame(sample[labels])
            absent = psus.loc[~pd.MultiIndex.from_frame(psus[labels]).isin(present)]
            if len(absent):
                columns = list(psus.columns)
                if survey_design.weights not in (None, *columns):  # the one with the domain
                    columns.append(survey_design.weights)
                    absent = absent.assign(**{survey_design.weights: 0.0})
                rows = pd.concat([sample[columns], absent[columns]], ignore_index=True)
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore", message="pweight weights normalized", category=UserWarning
            )
            resolved = survey_design.resolve(rows)
        if len(rows) > n:
            # Here and not in the column, which can also hold the strata. The mean over the
            # rows of the regression stays one, as without the added rows.
            weights = resolved.weights.copy()
            weights[n:] = 0.0
            weights *= n / weights.sum()
            resolved = replace(resolved, weights=weights)
        return resolved, rows[wn["_cluster"]].to_numpy()

    def _clusters_differ_from_units(self, sample, *, wn) -> bool:
        """Whether ``cluster=`` names a column that groups the rows other than by unit."""
        # As codes: labels of different types can compare equal without being the same
        units, clusters = (pd.factorize(sample[wn[c]])[0] for c in ("_unit", "_cluster"))
        return isinstance(self.cluster, str) and not np.array_equal(units, clusters)

    def _withhold_lone_side(
        self,
        estimate,
        sample,
        *,
        weights=None,
        status=None,
        psu=None,
        by_period,
        wn,
        alone=None,
        moves=None,
    ):
        """``estimate`` without inference if a side of ``sample`` is one cluster or unit.

        Every row is a long difference, so it holds its own baseline. ``by_period``: the
        treated effects are averaged with weights that do not depend on how many clean
        controls an event time has (``reweight=True``), so one event time with a single
        control is enough. The variance-weighted regression gives such a time little weight.
        Event times without a treated entry, or without a clean control, of positive weight
        identify nothing and do not count. ``alone`` is what the regression adjustment found
        for part of the covariates or absorbed effects. ``status`` is ``variance_status`` by
        row under a survey design. ``moves`` gives the rows whose outcomes
        move the estimate: next to PSUs that do not count, only these do.
        """
        units, clusters = (sample[wn[c]].to_numpy() for c in ("_unit", "_cluster"))
        named = self._clusters_differ_from_units(sample, wn=wn)
        treated = sample[wn["_entry"]].to_numpy(dtype=float) == 1.0
        periods = pd.factorize(sample[wn["_event_time"]])[0]
        lone = LoneSides(
            treated,
            sampling_levels(
                unit=(None, units),
                cluster=(self.cluster, clusters) if named else None,
                psu=psu,
                survey=status is not None,
            ),
            weights=weights,
            status=status,
        )
        used = np.ones(len(sample), dtype=bool) if weights is None else np.asarray(weights) > 0
        both = np.intersect1d(periods[used & treated], periods[used & ~treated])
        if not np.isfinite(estimate["coefficient"]):
            return estimate
        target = np.isin(periods, both)
        if moves is not None and not lone.counts_all:
            target = target & moves()
        if lone.check(
            "it",
            target,
            periods=periods if by_period else None,
            part="event period",
        ):
            alone = lone.withheld["it"]
        if alone is not None:
            t_stat, p_value, conf_int = safe_inference(
                estimate["coefficient"], np.nan, alpha=self.alpha
            )
            estimate.update(
                se=np.nan,
                t_stat=t_stat,
                p_value=p_value,
                conf_low=conf_int[0],
                conf_high=conf_int[1],
                df=np.nan,
                lone_side=alone,
            )
        return estimate

    def _estimate_regression_adjustment_sample(
        self,
        sample: pd.DataFrame,
        *,
        response_column: Optional[str] = None,
        include_time_fe: bool = True,
        rhs_columns=None,
        absorb_columns=None,
        wn,
    ) -> Dict[str, Any]:
        if response_column is None:
            response_column = wn["_long_diff"]
        rhs_columns = list(rhs_columns or [])
        absorb_columns = list(absorb_columns or [])
        dropna_columns = [*rhs_columns, *absorb_columns]
        if dropna_columns:
            sample = sample.dropna(subset=dropna_columns).copy()

        n_obs = int(len(sample))
        empty_result = {
            "coefficient": np.nan,
            "se": np.nan,
            "t_stat": np.nan,
            "p_value": np.nan,
            "conf_low": np.nan,
            "conf_high": np.nan,
            "n_obs": n_obs,
            "n_clusters": np.nan,
            "df": np.nan,
        }
        if n_obs == 0 or sample[wn["_entry"]].nunique() < 2:
            return empty_result

        controls = sample.loc[sample[wn["_entry"]].eq(0.0)].copy()
        treated = sample.loc[sample[wn["_entry"]].eq(1.0)].copy()
        if controls.empty or treated.empty:
            return empty_result

        # The RA counterfactual for a treated observation is the predicted long
        # difference from the clean-control regression at that event time. An
        # event time with treated units but no clean control has an unidentified
        # time fixed effect, so those treated observations cannot be imputed:
        # drop them (and surface the drop) rather than extrapolate off a
        # rank-deficient fit.
        if include_time_fe:
            control_event_times = set(controls[wn["_event_time"]].unique())
            identified = treated[wn["_event_time"]].isin(control_event_times)
            if not bool(identified.all()):
                n_drop = int((~identified).sum())
                warnings.warn(
                    f"LPDiD regression adjustment: dropped {n_drop} treated observation(s) "
                    "at event time(s) with no clean control (counterfactual unidentified).",
                    UserWarning,
                    stacklevel=2,
                )
                treated = treated.loc[identified].copy()
                if treated.empty:
                    return empty_result
                sample = pd.concat([controls, treated])
                n_obs = int(len(sample))

        # Absorbed-factor overlap: a treated observation whose absorbed level is
        # absent from the clean controls has an all-zero control dummy for that
        # level, so its counterfactual would be extrapolated through an unidentified
        # coefficient. Drop those treated observations (and surface the drop) rather
        # than impute off a non-identified fit. Mirrors the event-time check above.
        if absorb_columns:
            unsupported = pd.Series(False, index=treated.index)
            for col in absorb_columns:
                control_levels = set(controls[col].unique())
                unsupported = unsupported | ~treated[col].isin(control_levels)
            if bool(unsupported.any()):
                n_drop = int(unsupported.sum())
                warnings.warn(
                    f"LPDiD regression adjustment: dropped {n_drop} treated observation(s) "
                    "with an absorbed-factor level absent from the clean controls "
                    "(counterfactual unidentified -- no overlap).",
                    UserWarning,
                    stacklevel=2,
                )
                treated = treated.loc[~unsupported].copy()
                if treated.empty:
                    return empty_result
                sample = pd.concat([controls, treated])
                n_obs = int(len(sample))

        time_levels = list(pd.unique(sample[wn["_event_time"]])) if include_time_fe else None
        absorb_levels = {col: list(pd.unique(sample[col])) for col in absorb_columns}
        control_features = self._build_feature_frame(
            controls,
            rhs_columns=rhs_columns,
            absorb_columns=absorb_columns,
            include_time_fe=include_time_fe,
            time_levels=time_levels,
            absorb_levels=absorb_levels,
            wn=wn,
        )
        treated_features = self._build_feature_frame(
            treated,
            rhs_columns=rhs_columns,
            absorb_columns=absorb_columns,
            include_time_fe=include_time_fe,
            time_levels=time_levels,
            absorb_levels=absorb_levels,
            wn=wn,
        )

        # No number when the clean controls do not cover the treated rows. ``fit``
        # turns "uncovered" into one warning.
        uncovered = uncovered_covariates(
            treated_features.to_numpy(dtype=float),
            control_features.to_numpy(dtype=float),
            control_features.columns.tolist(),
        )
        if uncovered is not None:
            n_time = len(time_levels) - 1 if time_levels else 0
            time_names = control_features.columns[len(rhs_columns) : len(rhs_columns) + n_time]
            named = [name for name in uncovered if name not in time_names] or list(uncovered)
            if self.rank_deficient_action == "error":
                raise ValueError(uncovered_message(type(self).__name__, [(None, named)]))
            return {**empty_result, "n_obs": n_obs, "uncovered": named}

        control_design = np.column_stack(
            [np.ones(len(controls), dtype=float), control_features.to_numpy(dtype=float)]
        )
        treated_design = np.column_stack(
            [np.ones(len(treated), dtype=float), treated_features.to_numpy(dtype=float)]
        )
        column_names = ["intercept", *control_features.columns.tolist()]
        n_columns = len(column_names)
        control_y = controls[response_column].to_numpy(dtype=float)
        # ``solve_ols`` refuses more columns than rows, also when dummies only repeat others,
        # as with nested effects. Without those it is the regression on the finest effects.
        wide = (
            len(column_names) > len(controls)
            and self.rank_deficient_action != "error"
            and bool(np.isfinite(control_design).all())
        )
        if wide:
            columns = self._independent_indicators(control_design)
            if len(columns) < len(column_names) and self.rank_deficient_action == "warn":
                warnings.warn(
                    f"LPDiD: dropped {len(column_names) - len(columns)} redundant dummy column(s) "
                    "in the regression adjustment.",
                    UserWarning,
                    stacklevel=2,
                )
            control_design, treated_design = control_design[:, columns], treated_design[:, columns]
            column_names = [column_names[i] for i in columns]
            if len(column_names) <= len(controls) and (
                len(_detect_rank_deficiency(control_design)[1])
            ):
                raise ValueError(self._inseparable_message(n_columns, len(controls)))
        control_coef, _, _ = solve_ols(
            control_design,
            control_y,
            return_vcov=False,
            rank_deficient_action=self.rank_deficient_action,
            column_names=column_names,
        )
        # The solver marks dropped coefficients with NaN under "warn" or
        # "silent". Record the retained columns for inference before setting
        # the redundant contributions to zero for predictions and residuals.
        control_kept = np.isfinite(control_coef)
        k0_kept = int(np.count_nonzero(control_kept))
        control_coef = np.where(control_kept, control_coef, 0.0)

        untreated_prediction = treated_design @ control_coef
        treated_residual = treated[response_column].to_numpy(dtype=float) - untreated_prediction

        # Before the variance branch: with one cluster there is no standard error,
        # but the effect still rests on the truncated fit. Only the kept columns go
        # in, so ``truncated`` ignores dropped ones, which the solver reports itself.
        truncated: List[float] = []
        control_score = first_stage_score(
            control_design[:, control_kept],
            np.ones(len(controls)),
            np.ones(k0_kept, dtype=bool),
            _OUTCOME_SOLVE_COND,
            truncated,
        )
        if truncated and wide:
            raise ValueError(self._inseparable_message(n_columns, len(controls)))
        if truncated and self.rank_deficient_action != "silent":
            warnings.warn(
                "LPDiD: rank-deficient first-stage fit in the regression adjustment "
                "(a covariate direction was dropped). " + _RANK_GUARD_SE_NOTE,
                UserWarning,
                stacklevel=2,
            )

        effect = float(treated_residual.mean())
        se = np.nan
        cluster_ids = sample[wn["_cluster"]].to_numpy()
        unclustered = self.cluster is False
        n_clusters: Optional[int] = None if unclustered else len(pd.unique(cluster_ids))
        # Hoisted above the branch: the "residual" df resolution below needs
        # n_total on every lane (including G>=2 with a non-finite effect,
        # where today's G-1 df is still reported alongside the NaN se).
        n_total = len(sample)
        if (unclustered or (n_clusters is not None and n_clusters >= 2)) and np.isfinite(effect):
            n_treated = len(treated)
            control_projection = control_score @ treated_design[:, control_kept].mean(axis=0)
            phi = np.zeros(n_total, dtype=float)
            treated_mask = sample[wn["_entry"]].to_numpy(dtype=float) == 1.0
            phi[treated_mask] = (n_total / n_treated) * (treated_residual - effect)
            control_residual = (
                controls[response_column].to_numpy(dtype=float) - control_design @ control_coef
            )
            phi[~treated_mask] = -n_total * control_projection * control_residual

            if unclustered:
                # 4.0 (M-080): cluster=False - the unclustered IF variance
                # sum(phi_i^2) / n^2 (no small-sample factor, like the clustered
                # lane; REGISTRY LPDiD Note 2).
                vcov_scalar = float(phi @ phi) / float(n_total**2)
            else:
                cluster_scores = pd.Series(phi).groupby(cluster_ids).sum().to_numpy(dtype=float)
                vcov_scalar = float(cluster_scores @ cluster_scores) / float(n_total**2)
            if np.isfinite(vcov_scalar) and vcov_scalar >= 0:
                se = float(np.sqrt(vcov_scalar))

        # Tail df: the resolver runs whenever n_clusters >= 2 — matching
        # today's expression `n_clusters - 1 if n_clusters > 1 else None`,
        # which applies G-1 even when the effect is non-finite — so the
        # default "cluster" reproduces today's values bit-for-bit. The
        # G<=1 degenerate lane keeps the literal df=None (normal theory +
        # NaN provenance) under ALL conventions and never touches the
        # resolver. "residual" = n_total - k0_kept - 1: the RA contrast is
        # a pooled M-estimator over all n_total rows estimating the k0
        # kept nuisance coefficients PLUS the ATT (library convention, no
        # external anchor - Stata teffects ra reports z; see the REGISTRY
        # LPDiD note for the derivation).
        if unclustered or (n_clusters is not None and n_clusters >= 2):
            df = resolve_tail_df(
                self.df_convention,
                residual_df=float(n_total - k0_kept - 1),
                n_clusters=None if unclustered else n_clusters,
            )
        else:
            df = None
        t_stat, p_value, conf_int = safe_inference(effect, se, alpha=self.alpha, df=df)
        estimate = {
            "coefficient": effect,
            "se": se,
            "t_stat": t_stat,
            "p_value": p_value,
            "conf_low": conf_int[0],
            "conf_high": conf_int[1],
            "n_obs": n_obs,
            "n_clusters": n_clusters,
            # df provenance for the unified surface: the exact value handed
            # to safe_inference above (NaN when None -> normal theory).
            "df": float(df) if df is not None else np.nan,
        }
        alone = None
        if np.isfinite(se):
            unit, cluster = wn["_unit"], wn["_cluster"]
            # What to check, and the scores of the treated entries if they are not by that
            checks = [(unit, np.arange(len(treated)) if unclustered else None, "unit")]
            if self._clusters_differ_from_units(sample, wn=wn):
                checks = [(cluster, None, f"{self.cluster!r} cluster")]
                if sample.groupby(unit)[cluster].nunique().max() > 1:
                    # Clusters that split units do not make a unit's rows independent.
                    checks.append((unit, treated[cluster].to_numpy(), "unit"))
            for label, scores, level in checks:
                alone = alone or lone_in_mean_prediction(
                    control_design[:, 1:],
                    treated_design[:, 1:],
                    controls[label].to_numpy(),
                    treated[label].to_numpy(),
                    scores,
                    level,
                )
        return self._withhold_lone_side(estimate, sample, by_period=True, wn=wn, alone=alone)

    @staticmethod
    def _independent_indicators(design: np.ndarray) -> np.ndarray:
        """Columns of ``design`` without two-valued ones that repeat the intercept or others.

        Other columns stay: sums of indicators are exact, but a covariate can be close to
        a combination of columns without repeating it.
        """
        low, high = design.min(axis=0), design.max(axis=0)
        indicator = np.all((design == low) | (design == high), axis=0)
        indicator[0] = False  # the intercept
        columns = np.flatnonzero(indicator)
        # As 0/1, whatever the coding
        centered = (design[:, columns] == high[columns]).astype(float)
        centered -= centered.mean(axis=0)
        r, pivot = qr(centered, mode="r", pivoting=True)
        kept = columns[pivot[: int(np.sum(np.abs(np.diag(r)) > 1e-8))]]
        return np.sort(np.concatenate([np.flatnonzero(~indicator), kept]))

    @staticmethod
    def _inseparable_message(n_columns: int, n_controls: int) -> str:
        return (
            f"LPDiD: the regression adjustment has more columns ({n_columns}) than clean "
            f"controls ({n_controls}). Without the redundant dummies, some covariates are still "
            "a combination of the other columns, or too close to one to be told apart. Leave "
            "out such a covariate, or absorb fewer effects."
        )

    @staticmethod
    def _level_dummies(sample, column, prefix, weight):
        """Dummies of ``column`` without the first level.

        With a ``weight`` column, levels without positive weight get none: they would be
        zero columns in the weighted regression.
        """
        dummies = pd.get_dummies(sample[column], prefix=prefix, dtype=float)
        if weight is not None:
            in_domain = sample[weight].astype(float).gt(0).to_numpy(dtype=float)
            dummies = dummies.loc[:, in_domain @ dummies.to_numpy() > 0]
        return dummies.iloc[:, 1:]

    def _without_redundant_dummies(self, design, names, start, n_covariates, weights):
        """Drop dummies from column ``start`` on that repeat the intercept or other dummies.

        Covariates (after the intercept and treatment) do not count: sums of dummies are
        exact, but a covariate can be close to a dummy without repeating it. Returns the
        inputs unchanged when the other columns span the treatment column, so no drop can
        identify the treatment effect.
        """
        rows = design if weights is None else design[weights > 0]
        others = np.delete(rows, 1, axis=1)
        indicators = np.column_stack([rows[:, 0], rows[:, 2 + n_covariates : start]])
        dummies = rows[:, start:]
        left = dummies - indicators @ np.linalg.lstsq(indicators, dummies, rcond=None)[0]
        r, pivot = qr(left, mode="r", pivoting=True)
        keep = np.sort(pivot[: int(np.sum(np.abs(np.diag(r)) > 1e-8))])
        treatment = rows[:, 1]
        fitted = others @ np.linalg.lstsq(others, treatment, rcond=None)[0]
        if np.linalg.norm(treatment - fitted) < 1e-8:
            return design, names
        columns = np.r_[np.arange(start), start + keep]
        if len(columns) < len(names) and self.rank_deficient_action == "warn":
            warnings.warn(
                f"LPDiD: dropped {len(names) - len(columns)} redundant absorb dummy column(s).",
                UserWarning,
                stacklevel=3,
            )
        return design[:, columns], [names[i] for i in columns]

    def _entry_effect(
        self, design: np.ndarray, coef: np.ndarray, weights: Optional[np.ndarray]
    ) -> float:
        # A finite coefficient is not necessarily identified: a dropped covariate
        # can contain the treatment entry. Check the same positive-weight rows
        # as the solver, rather than relying on which column it left out.
        if _unidentified_effects(design, coef, [1], weights)[0]:
            if self.rank_deficient_action == "warn":
                warnings.warn(
                    "LPDiD: Treatment effect cannot be identified due to collinearity. "
                    "The data cannot separate the treatment entry from the other columns. "
                    "The estimate and its inference are NaN.",
                    UserWarning,
                    stacklevel=3,
                )
            return np.nan
        return float(coef[1])

    def _estimate_sample(
        self,
        sample: pd.DataFrame,
        *,
        response_column: Optional[str] = None,
        include_time_fe: bool = True,
        rhs_columns=None,
        absorb_columns=None,
        weight_column: Optional[str] = None,
        survey_design=None,
        survey_psus=None,
        wn,
    ) -> Dict[str, Optional[float]]:
        if response_column is None:
            response_column = wn["_long_diff"]
        rhs_columns = list(rhs_columns or [])
        absorb_columns = list(absorb_columns or [])
        dropna_columns = [*rhs_columns, *absorb_columns]
        if weight_column is not None:
            dropna_columns.append(weight_column)
        if dropna_columns:
            sample = sample.dropna(subset=dropna_columns).copy()

        n_obs = int(len(sample))
        empty_result = {
            "coefficient": np.nan,
            "se": np.nan,
            "t_stat": np.nan,
            "p_value": np.nan,
            "conf_low": np.nan,
            "conf_high": np.nan,
            "n_obs": n_obs,
            "n_clusters": np.nan,
            "df": np.nan,
        }

        if n_obs == 0 or sample[wn["_entry"]].nunique() < 2:
            return empty_result

        weight = None
        if include_time_fe:
            # Clean-control support: a treated observation at an event time with no
            # clean control has a time fixed effect collinear with the treatment
            # indicator. The rank handler could then drop that time dummy and
            # identify the treatment effect off invalid cross-event-time
            # comparisons, so drop those unsupported treated observations (and
            # surface the drop) rather than emit a spurious estimate. Mirrors the
            # regression-adjustment path's event-time identification check.
            event_time = sample[wn["_event_time"]]
            treated = sample[wn["_entry"]].eq(1.0)
            unsupported = treated & ~event_time.isin(event_time[~treated])
            reason = "no clean control"
            outside = unsupported & False
            if survey_design is not None and survey_design.weights is not None:
                # Zero-weight rows stay in the survey design, but cannot supply
                # either side of a within-period comparison.
                weight = survey_design.weights
                in_domain = sample[weight].astype(float).gt(0)
                controls = event_time[in_domain & ~treated]
                outside = in_domain & treated & ~unsupported & ~event_time.isin(controls)
                reason = "no clean control of positive weight"
            left_out = unsupported | outside
            if bool(left_out.any()):
                n_drop = int(left_out.sum())
                periods = sorted(event_time[left_out].unique().tolist())
                warnings.warn(
                    f"LPDiD: dropped {n_drop} treated observation(s) with {reason} "
                    f"at event time(s) {periods} (the treatment effect is unidentified there).",
                    UserWarning,
                    stacklevel=2,
                )
                sample = sample.loc[~unsupported].copy()
                if survey_design is not None and bool(outside.any()):
                    # Outside the estimation domain, but their PSUs were sampled. In a
                    # column of its own: the design may use the weight column elsewhere.
                    masked = sample[weight].astype(float)
                    weight = wn["_domain_weight"]
                    sample[weight] = masked.mask(outside[~unsupported].to_numpy(), 0.0)
                    survey_design = replace(survey_design, weights=weight)
                n_obs = int(len(sample))
                if n_obs == 0 or sample[wn["_entry"]].nunique() < 2:
                    return {**empty_result, "n_obs": n_obs}
            if weight is not None:
                in_domain = sample[weight].astype(float).gt(0)
                treated = sample[wn["_entry"]].eq(1.0)
                if not bool((in_domain & treated).any()):
                    if not bool(left_out.any()):
                        periods = sorted(sample.loc[treated, wn["_event_time"]].unique().tolist())
                        warnings.warn(
                            "LPDiD: no treated observation has positive weight at event "
                            f"time(s) {periods} (the treatment effect is unidentified).",
                            UserWarning,
                            stacklevel=2,
                        )
                    return {**empty_result, "n_obs": n_obs}
        design_columns = [
            np.ones(n_obs, dtype=float),
            sample[wn["_entry"]].to_numpy(dtype=float),
        ]
        column_names = ["intercept", "treatment_entry"]

        for col in rhs_columns:
            values = pd.to_numeric(sample[col], errors="coerce")
            if values.isna().any():
                raise ValueError(
                    f"LPDiD requires numeric covariate-style columns, got invalid values in '{col}'"
                )
            design_columns.append(values.to_numpy(dtype=float))
            column_names.append(col)

        if include_time_fe:
            time_dummies = self._level_dummies(sample, wn["_event_time"], "time", weight)
            if not time_dummies.empty:
                design_columns.append(time_dummies.to_numpy(dtype=float))
                column_names.extend(time_dummies.columns.tolist())

        absorb_start = len(column_names)
        for col in absorb_columns:
            dummies = self._level_dummies(sample, col, col, weight)
            if not dummies.empty:
                design_columns.append(dummies.to_numpy(dtype=float))
                column_names.extend(dummies.columns.tolist())

        design = np.column_stack(design_columns)
        response = sample[response_column].to_numpy(dtype=float)
        cluster_ids = sample[wn["_cluster"]].to_numpy()
        unclustered = self.cluster is False
        weights = None if weight_column is None else sample[weight_column].to_numpy(dtype=float)
        # Nested absorbed effects repeat columns, which must not count as parameters.
        # Only for a design with no residual row, so other fits do not change.
        if (
            len(column_names) > absorb_start
            and n_obs <= design.shape[1]
            and self.rank_deficient_action != "error"
        ):
            row_weights = weights
            if survey_design is not None and weight is not None:
                row_weights = sample[weight].to_numpy(dtype=float)
            design, column_names = self._without_redundant_dummies(
                design, column_names, absorb_start, len(rhs_columns), row_weights
            )
        if survey_design is not None:
            # Complex-survey path: WLS point estimate weighted by the survey design,
            # stratified-PSU Taylor-linearization (Binder TSL) sandwich variance.
            # reweight is rejected upstream when survey_design is set, so weight_column
            # is None here (the survey weights are the only observation weights).
            return self._estimate_survey_sample(
                sample, design, response, column_names, n_obs, survey_design, survey_psus, wn=wn
            )
        if n_obs <= design.shape[1]:
            coef, _, _ = solve_ols(
                design,
                response,
                return_vcov=False,
                rank_deficient_action=self.rank_deficient_action,
                column_names=column_names,
                weights=weights,
            )
            saturated = {
                "coefficient": self._entry_effect(design, coef, weights),
                "se": np.nan,
                "t_stat": np.nan,
                "p_value": np.nan,
                "conf_low": np.nan,
                "conf_high": np.nan,
                "n_obs": n_obs,
                "n_clusters": None if unclustered else len(pd.unique(cluster_ids)),
                "df": np.nan,
            }
            return self._withhold_lone_side(saturated, sample, by_period=self.reweight, wn=wn)

        use_cluster_vcov = (not unclustered) and len(pd.unique(cluster_ids)) >= 2
        vcov = None
        if unclustered:
            # 4.0 (M-080): cluster=False - the plain HC1 sandwich on this explicit-
            # dummy design (no absorbed FE here, so no full-K rescale is needed);
            # the tail df is the residual df below.
            coef, _, vcov = solve_ols(
                design,
                response,
                return_vcov=True,
                rank_deficient_action=self.rank_deficient_action,
                column_names=column_names,
                weights=weights,
            )
        elif use_cluster_vcov:
            # Clustered-CR1 K_reference adjustment (variance-conventions.md
            # D1 family): LPDiD's built-in `_event_time` dummies ARE its time
            # FE (the authors' reference recipe absorbs time FE), and inline
            # absorb dummies are user FE — both SUBTRACT their joint rank
            # when nested in the cluster. The nested test runs on the same
            # `sample` rows/cluster the solve uses.
            _lp_fe_dims = []
            if include_time_fe:
                _lp_fe_dims.append(wn["_event_time"])
            _lp_fe_dims.extend(absorb_columns)
            _cr1_k_adj_lp = 0
            if _lp_fe_dims:
                _nested_lp = cluster_nested_fe_dims(
                    sample, _lp_fe_dims, cluster_ids, weights=weights
                )
                if _nested_lp:
                    _cr1_k_adj_lp = -absorbed_fe_rank(
                        sample,
                        _nested_lp,
                        has_intercept_col=True,
                        weights=weights,
                        lower_bound=True,
                    )
            try:
                coef, _, vcov = solve_ols(
                    design,
                    response,
                    cluster_ids=cluster_ids,
                    cluster_k_adjustment=_cr1_k_adj_lp,
                    return_vcov=True,
                    rank_deficient_action=self.rank_deficient_action,
                    column_names=column_names,
                    weights=weights,
                )
            except (ValueError, ZeroDivisionError) as _lp_exc:
                # NEVER swallow a K-adjustment contract violation into a
                # silent unclustered se=NaN refit (no-silent-failure rule).
                if isinstance(_lp_exc, InvalidClusterKAdjustment):
                    raise
                coef, _, _ = solve_ols(
                    design,
                    response,
                    return_vcov=False,
                    rank_deficient_action=self.rank_deficient_action,
                    column_names=column_names,
                    weights=weights,
                )
        else:
            coef, _, _ = solve_ols(
                design,
                response,
                return_vcov=False,
                rank_deficient_action=self.rank_deficient_action,
                column_names=column_names,
                weights=weights,
            )

        effect = self._entry_effect(design, coef, weights)
        se = np.nan
        if (
            np.isfinite(effect)
            and vcov is not None
            and vcov.shape[0] > 1
            and np.isfinite(vcov[1, 1])
            and vcov[1, 1] >= 0
        ):
            se = float(np.sqrt(vcov[1, 1]))

        n_clusters: Optional[int] = None if unclustered else len(pd.unique(cluster_ids))
        # Tail df: the resolver runs only on the healthy clustered lane —
        # matching today's expression `n_clusters - 1 if vcov is not None
        # and n_clusters > 1 else None` — so the default "cluster"
        # reproduces today's values bit-for-bit (raw-unique G, deliberately
        # NOT effective_cluster_count: LPDiD's reweights are strictly
        # positive, so the two cannot diverge — REGISTRY LPDiD note). The
        # degenerate lanes (vcov is None: the unclustered-refit fallback
        # above, or G<=1) keep the literal df=None (normal theory + NaN
        # provenance) under ALL conventions and never touch the resolver.
        # "residual" = n_eff - k_kept of this per-horizon design.
        if (
            np.isfinite(effect)
            and vcov is not None
            and (unclustered or (n_clusters is not None and n_clusters >= 2))
        ):
            _n_eff_lp = (
                int(np.count_nonzero(np.asarray(weights, dtype=float) > 0))
                if weights is not None
                else int(design.shape[0])
            )
            df = resolve_tail_df(
                self.df_convention,
                residual_df=float(_n_eff_lp - int(np.count_nonzero(np.isfinite(coef)))),
                n_clusters=None if unclustered else n_clusters,
            )
        else:
            df = None
        t_stat, p_value, conf_int = safe_inference(effect, se, alpha=self.alpha, df=df)
        estimate = {
            "coefficient": effect,
            "se": se,
            "t_stat": t_stat,
            "p_value": p_value,
            "conf_low": conf_int[0],
            "conf_high": conf_int[1],
            "n_obs": n_obs,
            "n_clusters": n_clusters,
            # df provenance for the unified surface: the exact value handed
            # to safe_inference above (NaN when None -> normal theory).
            "df": float(df) if df is not None else np.nan,
        }
        return self._withhold_lone_side(estimate, sample, by_period=self.reweight, wn=wn)

    @staticmethod
    def _withhold_rounding_level(estimates, panel, *, outcome, unit):
        """Withhold inference from survey standard errors that are only rounding error.

        ``estimates`` are changed in place. They have one cutoff, from the outcomes of the
        units behind any of them (REGISTRY, "standard errors at rounding level"). Returns the
        screen; only survey estimates carry their ``units``, so for others it does nothing.
        """
        used = [u for u in (e.pop("units", None) for e in estimates.values()) if u is not None]
        if not used:
            return RoundingScreen(None)
        rows = panel[unit].isin(np.concatenate(used))
        screen = RoundingScreen(outcome_scale([panel.loc[rows, outcome]]))
        for (kind, key), estimate in estimates.items():
            if not np.isfinite(estimate["p_value"]):
                continue
            if np.isnan(screen.se([estimate["se"]], [(kind, key)])[0]):
                estimate.update(
                    {k: np.nan for k in ("se", "t_stat", "p_value", "conf_low", "conf_high", "df")}
                )
        return screen

    def _estimate_survey_sample(
        self, sample, design, response, column_names, n_obs, survey_design, survey_psus, *, wn
    ):
        """Complex-survey variance for the (variance-weighted) long-difference
        regression: WLS point estimate weighted by the survey design, stratified-PSU
        Taylor-linearization sandwich (Binder TSL). Mirrors ``survey::svyglm`` on the
        stacked long difference. ``reweight`` is rejected upstream when a survey design
        is set, so the survey weights are the only observation weights.

        ``df`` is the survey degrees of freedom (``n_PSU - n_strata``) of the whole panel,
        whose PSUs all stay in the variance. The reported ``n_clusters`` is the realized
        number of PSUs in this sample.
        """
        from diff_diff.survey import (
            _inject_cluster_as_psu,
            _resolve_effective_cluster,
            _warn_lonely_implicit_psu,
            compute_survey_vcov,
            variance_status,
        )

        resolved, cluster_ids = self._resolve_on_full_design(
            sample, survey_design, survey_psus, wn=wn
        )
        unclustered = self.cluster is False
        if resolved.psu is None and not unclustered:
            # No explicit PSU: cluster LP-DiD's unit (the default cluster) as the
            # effective PSU. The rebind is load-bearing -- _inject_cluster_as_psu
            # returns a NEW object; dropping it would leave each observation its own
            # PSU and silently deflate the SE. Under cluster=False (4.0, M-080)
            # that implicit per-observation PSU IS the requested off-switch.
            resolved = _inject_cluster_as_psu(resolved, cluster_ids)
        elif resolved.psu is not None:
            # Explicit survey PSU wins; warn only if the user ALSO set an explicit
            # cluster that partitions differently (None under the default unit
            # clustering and under cluster=False, which suppresses the warning).
            _resolve_effective_cluster(
                resolved, cluster_ids, cluster_name=None if unclustered else self.cluster
            )
        # user -> fit -> _estimate_horizon/_window -> _estimate_sample -> this method
        _warn_lonely_implicit_psu(resolved, stacklevel=7)

        # The rows after n_obs belong to PSUs outside this sample: no weight and no score
        weights = resolved.weights[:n_obs]
        # solve_ols returns the original-scale residuals computed on the IDENTIFIED
        # (rank-reduced) design and NaNs the coefficients of any dropped collinear
        # columns ("error" mode raises and propagates, matching the non-survey path).
        coef, residuals, _ = solve_ols(
            design,
            response,
            return_vcov=False,
            rank_deficient_action=self.rank_deficient_action,
            column_names=column_names,
            weights=weights,
        )
        effect = self._entry_effect(design, coef, weights)
        se = np.nan
        kept = np.isfinite(coef)
        # Build the Binder sandwich on the kept-column design only. A redundant
        # direct-inclusion covariate / absorbed dummy / lag is dropped by the rank
        # handler; feeding the UNREDUCED design into compute_survey_vcov would
        # singularize the X'WX bread (or NaN the kept-coef variance) and collapse an
        # otherwise-identified treatment SE to NaN, breaking the library's
        # rank-deficient contract (solve_ols reduces its own vcov the same way). When
        # treatment is not identified (whether dropped or part of a dropped column),
        # effect is NaN and the SE stays NaN. Fail closed on a genuinely
        # under-identified sample (n_obs <= k_kept,
        # singular X'WX -> compute_survey_vcov raises) or an unidentified design-based
        # variance (e.g. all strata removed by lonely_psu='remove' -> NaN meat).
        # With no residual row the residuals are rounding error, and so is their variance.
        if np.isfinite(effect) and np.count_nonzero(weights > 0) > np.count_nonzero(kept):
            try:
                n_outside = len(resolved.weights) - n_obs
                vcov = compute_survey_vcov(
                    np.pad(design[:, kept], ((0, n_outside), (0, 0))),
                    np.pad(residuals, (0, n_outside)),
                    resolved,
                )
                treat_pos = int(kept[:1].sum())  # treatment's index among kept columns
                if (
                    vcov.shape[0] > treat_pos
                    and np.isfinite(vcov[treat_pos, treat_pos])
                    and vcov[treat_pos, treat_pos] >= 0
                ):
                    se = float(np.sqrt(vcov[treat_pos, treat_pos]))
            except (ValueError, np.linalg.LinAlgError):
                se = np.nan

        df = resolved.df_survey if np.isfinite(effect) else None
        t_stat, p_value, conf_int = safe_inference(effect, se, alpha=self.alpha, df=df)
        estimate = {
            "coefficient": effect,
            "se": se,
            "t_stat": t_stat,
            "p_value": p_value,
            "conf_low": conf_int[0],
            "conf_high": conf_int[1],
            "n_obs": n_obs,
            "n_clusters": None if unclustered else len(np.unique(resolved.psu[:n_obs])),
            # df provenance for the unified surface: recorded iff the value
            # governed a t-reference (finite, > 0; the df<=0 sentinel and
            # None both yield non-t inference).
            "df": (float(df) if df is not None and np.isfinite(df) and df > 0 else np.nan),
            "units": pd.unique(sample[wn["_unit"]].to_numpy()[weights > 0]),
        }
        return self._withhold_lone_side(
            estimate,
            sample,
            weights=weights,
            status=variance_status(resolved)[:n_obs],
            moves=lambda: moving_outcomes(design, [1], coef, weights)[:, 0],
            # The default clustering is by unit, which is checked as such.
            psu=(
                resolved.psu[:n_obs]
                if survey_design.psu is not None or isinstance(self.cluster, str)
                else None
            ),
            by_period=False,
            wn=wn,
        )

    def _estimate_horizon(
        self,
        panel,
        *,
        outcome,
        unit,
        time,
        horizon,
        covariates=None,
        ylags=0,
        dylags=0,
        absorb=None,
        survey_design=None,
        wn,
    ):
        rhs_columns = self._rhs_column_names(
            covariates=covariates, ylags=ylags, dylags=dylags, wn=wn
        )
        sample = self._build_horizon_sample(
            panel,
            outcome=outcome,
            unit=unit,
            time=time,
            horizon=horizon,
            covariates=covariates,
            ylags=ylags,
            dylags=dylags,
            absorb=absorb,
            survey_design=survey_design,
            wn=wn,
        )
        ra_required = self.reweight and bool(rhs_columns or absorb)
        if ra_required:
            return self._estimate_regression_adjustment_sample(
                sample,
                rhs_columns=rhs_columns,
                absorb_columns=absorb,
                wn=wn,
            )
        if self.reweight:
            weight_map = self._rw_weights_from_sample(sample, wn=wn)
            sample[wn["_rw_event_weight"]] = sample[wn["_event_time"]].map(weight_map)
        return self._estimate_sample(
            sample,
            rhs_columns=rhs_columns,
            absorb_columns=absorb,
            weight_column=wn["_rw_event_weight"] if self.reweight else None,
            survey_design=survey_design,
            survey_psus=self._survey_psus(panel, survey_design, wn=wn),
            wn=wn,
        )

    def _build_pooled_sample(
        self,
        panel,
        *,
        outcome,
        unit,
        time,
        horizons,
        kind: str,
        covariates=None,
        ylags=0,
        dylags=0,
        absorb=None,
        survey_design=None,
        wn,
    ):
        rhs_columns = self._rhs_column_names(
            covariates=covariates, ylags=ylags, dylags=dylags, wn=wn
        )
        base_columns = list(
            dict.fromkeys(
                [
                    unit,
                    time,
                    wn["_treated"],
                    wn["_entry"],
                    wn["_first_treat"],
                    wn["_cluster"],
                    wn["_common_pooled_ok"],
                    *(
                        [wn["_delta_d"], wn["_unit_min_t"]]
                        if self.non_absorbing is not None
                        else []
                    ),
                    *rhs_columns,
                    *(absorb or []),
                    *self._survey_columns(survey_design),
                ]
            )
        )
        if self.pmd == "max":
            base_columns.append(wn["_pmd_all_baseline"])
        elif isinstance(self.pmd, int):
            base_columns.append(wn["_pmd_k_baseline"])

        base = panel[base_columns].copy()
        base[wn["_baseline_time"]] = base[time] - 1

        outcomes = panel[[unit, time, outcome]].copy()
        baseline = outcomes.rename(
            columns={time: wn["_baseline_time"], outcome: wn["_baseline_outcome"]}
        )
        sample = base.merge(baseline, on=[unit, wn["_baseline_time"]], how="left")

        target_columns = []
        for idx, horizon in enumerate(horizons):
            target_time_col = wn[f"_target_time_{idx}"]
            target_outcome_col = wn[f"_target_outcome_{idx}"]
            sample[target_time_col] = sample[time] + horizon
            target = outcomes.rename(columns={time: target_time_col, outcome: target_outcome_col})
            sample = sample.merge(target, on=[unit, target_time_col], how="left")
            target_columns.append(target_outcome_col)

        baseline_column = self._baseline_column(wn=wn)
        # Require the ACTIVE baseline column only (see _build_horizon_sample).
        required_columns = [baseline_column, *target_columns, *rhs_columns, *(absorb or [])]
        sample = sample.dropna(subset=required_columns).copy()

        if self.non_absorbing is None:
            treated_mask = sample[wn["_entry"]].eq(1.0)
            if self.control_group == "never_treated":
                control_mask = sample[wn["_entry"]].eq(0.0) & np.isinf(sample[wn["_first_treat"]])
            else:
                control_horizon = max(horizons) if kind == "post" else 0
                control_mask = self._clean_control_mask(
                    sample, time=time, horizon=control_horizon, wn=wn
                )
        else:
            # Pre pooling reaches back to the MOST NEGATIVE horizon, so the
            # non-absorbing clean window must cover it (the effect_stabilization
            # placebo window widens to [t - max(L, -h), t-1]); using horizon=0 would
            # only clean [t-L, t] and leak prior treatment changes inside the pooled
            # pre reach-back. (Absorbing pre uses horizon=0 above: not-yet-treated at t
            # implies clean across the whole pre-span, so it is unaffected.)
            control_horizon = max(horizons) if kind == "post" else min(horizons)
            treated_mask, control_mask = self._nonabsorbing_masks(
                sample, panel, unit=unit, time=time, horizon=control_horizon, wn=wn
            )

        sample = sample.loc[treated_mask | control_mask].copy()
        if self.non_absorbing is not None:
            sample[wn["_entry"]] = treated_mask.loc[sample.index].astype(float)
        if self.no_composition and kind == "post":
            sample = sample.loc[sample[wn["_common_pooled_ok"]]].copy()
        sample[wn["_unit"]] = sample[unit]
        sample[wn["_event_time"]] = sample[time]
        sample[wn["_pooled_diff"]] = sample[target_columns].mean(axis=1) - sample[baseline_column]
        return sample[
            list(
                dict.fromkeys(
                    [
                        wn["_event_time"],
                        wn["_pooled_diff"],
                        wn["_entry"],
                        wn["_cluster"],
                        wn["_unit"],
                        *rhs_columns,
                        *(absorb or []),
                        *self._survey_columns(survey_design),
                    ]
                )
            )
        ]

    def _estimate_window(
        self,
        panel,
        *,
        outcome,
        unit,
        time,
        horizons: Iterable[int],
        kind: str,
        covariates=None,
        ylags=0,
        dylags=0,
        absorb=None,
        survey_design=None,
        wn,
    ):
        horizons = list(horizons)
        if not horizons:
            raise ValueError(
                f"pooled {kind} window is empty (no horizons to pool); a pooled pre "
                "window requires pre_window >= 2. Use only_event=True or widen the window."
            )
        unidentified_horizons = [
            horizon
            for horizon in horizons
            if not self._sample_is_identified(
                self._build_horizon_sample(
                    panel,
                    outcome=outcome,
                    unit=unit,
                    time=time,
                    horizon=horizon,
                    covariates=covariates,
                    ylags=ylags,
                    dylags=dylags,
                    absorb=absorb,
                    # Base identification only; pooled estimation applies its own
                    # (pooled-window) composition mask via _common_pooled_ok.
                    apply_no_composition=False,
                    wn=wn,
                ),
                wn=wn,
            )
        ]
        if unidentified_horizons:
            raise ValueError(f"unidentified pooled {kind} horizons: {unidentified_horizons}")

        rhs_columns = self._rhs_column_names(
            covariates=covariates, ylags=ylags, dylags=dylags, wn=wn
        )
        pooled_sample = self._build_pooled_sample(
            panel,
            outcome=outcome,
            unit=unit,
            time=time,
            horizons=horizons,
            kind=kind,
            covariates=covariates,
            ylags=ylags,
            dylags=dylags,
            absorb=absorb,
            survey_design=survey_design,
            wn=wn,
        )
        if pooled_sample.empty:
            raise ValueError(f"pooled {kind} window did not contain any horizons")
        ra_required = self.reweight and bool(rhs_columns or absorb)
        if ra_required:
            return self._estimate_regression_adjustment_sample(
                pooled_sample,
                response_column=wn["_pooled_diff"],
                include_time_fe=True,
                rhs_columns=rhs_columns,
                absorb_columns=absorb,
                wn=wn,
            )
        if self.reweight:
            weight_map = self._rw_weights_from_sample(pooled_sample, wn=wn)
            pooled_sample[wn["_rw_pooled_weight"]] = pooled_sample[wn["_event_time"]].map(
                weight_map
            )
        return self._estimate_sample(
            pooled_sample,
            response_column=wn["_pooled_diff"],
            include_time_fe=True,
            rhs_columns=rhs_columns,
            absorb_columns=absorb,
            weight_column=wn["_rw_pooled_weight"] if self.reweight else None,
            survey_design=survey_design,
            survey_psus=self._survey_psus(panel, survey_design, wn=wn),
            wn=wn,
        )

    def _resolve_pooled_horizons(self, pooled, *, kind):
        if isinstance(pooled, bool):
            raise ValueError(f"{kind}_pooled must be None, an int, or a length-2 tuple (not bool)")
        if kind == "pre":
            default = list(range(-self.pre_window, -1))
            if isinstance(pooled, int):
                horizons = list(range(-pooled, -1))
            elif pooled is None:
                horizons = default
        else:
            default = list(range(0, self.post_window + 1))
            if isinstance(pooled, int):
                horizons = list(range(0, pooled + 1))
            elif pooled is None:
                horizons = default

        if isinstance(pooled, tuple) and len(pooled) == 2:
            start, end = pooled
            horizons = list(range(start, end + 1))
        elif not (pooled is None or isinstance(pooled, int)):
            raise ValueError(f"{kind}_pooled must be None, an int, or a length-2 tuple")

        if kind == "pre":
            # Exclude h=-1: it is the fixed base-period reference (coefficient 0),
            # not an estimable placebo, so it cannot enter a pooled pre window.
            supported_horizons = set(range(-self.pre_window, -1))
        else:
            supported_horizons = set(range(0, self.post_window + 1))

        invalid_horizons = [horizon for horizon in horizons if horizon not in supported_horizons]
        if invalid_horizons:
            raise ValueError(
                f"Requested pooled {kind} horizons {invalid_horizons} fall outside the supported {kind} "
                f"window {sorted(supported_horizons)}"
            )

        return horizons

    def fit(
        self,
        data,
        outcome,
        unit,
        time,
        treatment,
        covariates=None,
        ylags=0,
        dylags=0,
        absorb=None,
        post_pooled=None,
        pre_pooled=None,
        only_event=False,
        only_pooled=False,
        survey_design=None,
    ):
        self.results_ = None
        self.is_fitted_ = False
        self._fit_meta = None
        # Input contract (docs/input-contract.md): one shared entry check.
        data = _input_boundary.check_inputs(
            data,
            owner=type(self).__name__,
            outcome=outcome,
            missing_outcome="unobserved",
            unit_time=(unit, time),
            labels=(time,),
            label_exempt=("IC-14",),  # gaps are refused below
            covariates=covariates,
            survey_design=survey_design,
        )
        # IC-03 exemption (REGISTRY.md, LPDiD): a missing outcome is unobserved; the
        # row still supplies treatment and timing.
        if isinstance(data, pd.DataFrame) and outcome in data.columns:
            _n_missing = int(data[outcome].isna().sum())
            if _n_missing:
                warnings.warn(
                    f"LPDiD: outcome column '{outcome}' has {_n_missing} missing "
                    "value(s); they are treated as unobserved: a long difference or "
                    "pre-mean baseline that needs one is skipped, while the row still "
                    "supplies treatment and timing. See docs/input-contract.md, IC-03.",
                    UserWarning,
                    stacklevel=2,
                )

        # `survey_design` (complex-survey design: probability weights + optional
        # strata/PSU/FPC) is a fit()-time data-binding threaded through as a local,
        # matching the library-wide convention; it is never stored on the instance and
        # is not a get_params() config field. Supported only on the variance-weighted
        # default path (rejected with reweight=True).
        if survey_design is not None and self.reweight:
            raise NotImplementedError(
                "survey_design is not supported with reweight=True. The survey "
                "Taylor-linearization (TSL) standard errors are implemented for the "
                "variance-weighted default path (reweight=False), which has a runnable "
                "survey::svyglm reference; the reweighted equally-weighted ATT and the "
                "regression-adjustment influence-function path have no validated survey "
                "reference yet. Set reweight=False to use survey_design."
            )

        # Validate covariate/absorb shape and reserved names BEFORE building the
        # required-columns list, so a string (e.g. absorb="region") raises the
        # precise "must be a list" error rather than an iterate-characters
        # missing-column error, and a name colliding with an LPDiD working column
        # is rejected up front.
        for _arg_name, _arg in (("covariates", covariates), ("absorb", absorb)):
            if isinstance(_arg, str):
                raise ValueError(f"{_arg_name} must be a list of column names, not a string")
            for _col in _arg or []:
                if isinstance(_col, str) and (_col.startswith("_") or _col == "horizon"):
                    raise ValueError(
                        f"{_arg_name} column '{_col}' collides with an LPDiD reserved/internal "
                        "name (names starting with '_' or named 'horizon' are reserved by the "
                        "estimator's working columns); rename it."
                    )

        required = [outcome, unit, time, treatment]
        if covariates:
            required.extend(covariates)
        if absorb:
            required.extend(absorb)
        if isinstance(self.cluster, str):
            required.append(self.cluster)
        missing = [col for col in required if col not in data.columns]
        if missing:
            raise ValueError(f"Missing columns: {missing}")
        if only_event and only_pooled:
            raise ValueError("only_event and only_pooled cannot both be True")
        if not isinstance(ylags, int) or isinstance(ylags, bool) or ylags < 0:
            raise ValueError("ylags must be a non-negative integer")
        if not isinstance(dylags, int) or isinstance(dylags, bool) or dylags < 0:
            raise ValueError("dylags must be a non-negative integer")
        if not pd.api.types.is_numeric_dtype(data[time]):
            raise ValueError(
                "LPDiD requires a numeric `time` column with integer-spaced periods: "
                "long differences use t-1 / t+h arithmetic on the time labels. Map "
                "irregular or datetime periods to consecutive integers first."
            )
        _unique_times = np.sort(pd.unique(data[time]))
        if not np.allclose(_unique_times, np.round(_unique_times)):
            raise ValueError(
                "LPDiD requires integer-valued `time` labels (e.g. 0, 1, 2 or 2000, "
                "2001, ...): the per-unit calendar grid is built with t-1 / t+h integer "
                "arithmetic. Map fractional or datetime periods to consecutive integers first."
            )
        if len(_unique_times) > 1 and not np.allclose(np.diff(_unique_times), 1.0):
            raise ValueError(
                "LPDiD requires integer-spaced `time` periods (consecutive, spaced by 1); "
                "the global time grid is irregular (e.g. 2000, 2002, ...). Remap periods "
                "to consecutive integers first so t-1 / t+h horizons are well defined."
            )
        if (covariates or absorb or ylags or dylags) and not self.reweight:
            warnings.warn(
                "LPDiD: covariate-style controls (covariates, outcome lags `ylags`, "
                "first-difference lags `dylags`, and absorbed factors) are entering the "
                "long-difference regression by direct inclusion (reweight=False). Per "
                "Dube, Girardi, Jorda & Taylor (2025) online Appendix B.2.2, direct "
                "inclusion preserves the non-negative LP-DiD weighting result only under "
                "linear and homogeneous control effects (Assumption 6 / Appendix B.2.1); "
                "otherwise the implied weights are not guaranteed non-negative. For the "
                "recommended regression-adjustment path, set reweight=True "
                "(Appendix B.2.2 / Section 4.1).",
                UserWarning,
                stacklevel=2,
            )

        # Fit-time re-check of the shared cluster contract (str | None | False,
        # [M-155]). cluster=False (4.0, M-080) is the explicit off-switch: every
        # per-horizon regression runs unclustered (plain HC1 / unclustered IF
        # variance / implicit per-observation survey PSUs); `panel["_cluster"]`
        # keeps the unit for bookkeeping only and is never read on that lane.
        validate_cluster(self.cluster)
        unclustered = self.cluster is False
        cluster = unit if (self.cluster is None or self.cluster is False) else self.cluster

        survey_metadata = None
        survey_n_strata = None
        survey_n_psu = None
        survey_cluster_name: Optional[str] = None if unclustered else cluster
        if survey_design is not None:
            from diff_diff.survey import (
                SurveyDesign,
                _inject_cluster_as_psu,
                _resolve_survey_for_fit,
                _validate_unit_constant_survey,
                compute_survey_metadata,
            )

            # Type-check up front so a non-SurveyDesign argument raises the intended
            # TypeError rather than an incidental AttributeError from _survey_columns
            # (which reads survey_design.weights/strata/...). _resolve_survey_for_fit
            # re-checks below; this just moves the public error before first access.
            if not isinstance(survey_design, SurveyDesign):
                raise TypeError("survey_design must be a SurveyDesign instance")
            resolved_panel, _, _, _ = _resolve_survey_for_fit(survey_design, data, "analytical")
            if resolved_panel.weight_type != "pweight":
                raise ValueError(
                    "LPDiD survey support requires weight_type='pweight' (probability "
                    f"weights); got '{resolved_panel.weight_type}'. Frequency (fweight) and "
                    "analytic (aweight) weight types are not supported."
                )
            if resolved_panel.uses_replicate_variance:
                raise NotImplementedError(
                    "LPDiD does not yet support replicate-weight survey designs (BRR/Fay/"
                    "JK1/JKn/SDR); use a Taylor-linearization design (weights + optional "
                    "strata/PSU/FPC)."
                )
            _validate_unit_constant_survey(data, unit, survey_design)
            # Panel-level effective design for the REPORTED metadata: inject the unit
            # (LP-DiD's default cluster) as the PSU when no explicit PSU is given, so the
            # reported design dimensions describe unit-level clustering (not implicit
            # per-observation PSUs). The per-horizon SE uses the same PSUs
            # (see _resolve_on_full_design); the headline G in the
            # SE-family line is the realized pooled-post PSU count.
            if resolved_panel.psu is None and not unclustered:
                resolved_panel = _inject_cluster_as_psu(resolved_panel, data[cluster].to_numpy())
            raw_weights = (
                data[survey_design.weights].to_numpy(dtype=float)
                if survey_design.weights is not None
                else np.ones(len(data), dtype=float)
            )
            survey_metadata = compute_survey_metadata(resolved_panel, raw_weights)
            survey_n_strata = int(resolved_panel.n_strata)
            # Under cluster=False no PSU was injected: follow the metadata's
            # implicit per-observation-PSU convention (n_psu = n_obs; the
            # resolved design itself carries n_psu=0 when psu is None).
            survey_n_psu = (
                int(survey_metadata.n_psu)
                if (unclustered and survey_metadata.n_psu is not None)
                else int(resolved_panel.n_psu)
            )
            survey_cluster_name = survey_design.psu or (None if unclustered else cluster)

        pre_horizons = self._resolve_pooled_horizons(pre_pooled, kind="pre")
        post_horizons = self._resolve_pooled_horizons(post_pooled, kind="post")
        wn = self._working_names(
            data,
            ylags=ylags,
            dylags=dylags,
            n_pooled=max(len(pre_horizons), len(post_horizons)),
        )
        panel = self._prepare_panel(
            data,
            outcome=outcome,
            unit=unit,
            time=time,
            treatment=treatment,
            cluster=cluster,
            covariates=covariates,
            ylags=ylags,
            dylags=dylags,
            absorb=absorb,
            survey_design=survey_design,
            wn=wn,
        )
        panel[wn["_common_event_ok"]] = self._common_clean_sample_indicator(
            panel,
            unit=unit,
            time=time,
            outcome=outcome,
            max_post_horizon=self.post_window,
            wn=wn,
        )
        panel[wn["_common_pooled_ok"]] = self._common_clean_sample_indicator(
            panel,
            unit=unit,
            time=time,
            outcome=outcome,
            max_post_horizon=max(post_horizons) if post_horizons else 0,
            wn=wn,
        )
        treatment_by_unit = panel.groupby(unit)[wn["_treated"]].max()
        event_study = None
        pooled = None
        lone_sides: Dict[Union[int, str], LoneSide] = {}
        uncovered: List[Tuple[str, List[str]]] = []

        event_study_df: Optional[Dict[int, float]] = None
        pooled_df: Optional[Dict[str, float]] = None
        estimates: Dict[Tuple[str, Any], Dict[str, Any]] = {}
        if not only_pooled:
            event_study_df = {}
            for horizon in range(-self.pre_window, self.post_window + 1):
                if horizon == -1:
                    estimate = {
                        "coefficient": 0.0,
                        "se": np.nan,
                        "t_stat": np.nan,
                        "p_value": np.nan,
                        "conf_low": np.nan,
                        "conf_high": np.nan,
                        "n_obs": np.nan,
                    }
                else:
                    estimate = self._estimate_horizon(
                        panel,
                        outcome=outcome,
                        unit=unit,
                        time=time,
                        horizon=horizon,
                        covariates=covariates,
                        ylags=ylags,
                        dylags=dylags,
                        absorb=absorb,
                        survey_design=survey_design,
                        wn=wn,
                    )
                estimates["horizon", horizon] = estimate

        if not only_event:
            pre_estimate = self._estimate_window(
                panel,
                outcome=outcome,
                unit=unit,
                time=time,
                horizons=pre_horizons,
                kind="pre",
                covariates=covariates,
                ylags=ylags,
                dylags=dylags,
                absorb=absorb,
                survey_design=survey_design,
                wn=wn,
            )
            post_estimate = self._estimate_window(
                panel,
                outcome=outcome,
                unit=unit,
                time=time,
                horizons=post_horizons,
                kind="post",
                covariates=covariates,
                ylags=ylags,
                dylags=dylags,
                absorb=absorb,
                survey_design=survey_design,
                wn=wn,
            )
            estimates["window", "pre"] = pre_estimate
            estimates["window", "post"] = post_estimate

        screen = self._withhold_rounding_level(estimates, panel, outcome=outcome, unit=unit)

        if event_study_df is not None:
            event_rows = []
            for (kind, horizon), estimate in estimates.items():
                if kind != "horizon":
                    continue
                # Pop the df provenance BEFORE building the frame row so the
                # native event_study schema is unchanged; the synthetic
                # horizon == -1 base row carries no df key and gets no entry.
                _lone = estimate.pop("lone_side", None)
                if _lone is not None:
                    lone_sides[horizon] = _lone
                _names = estimate.pop("uncovered", None)
                if _names is not None:
                    uncovered.append((f"horizon {horizon}", _names))
                _df_h = estimate.pop("df", None)
                if _df_h is not None:
                    event_study_df[horizon] = float(_df_h)
                event_rows.append(
                    {
                        "horizon": horizon,
                        **estimate,
                    }
                )
            event_study = pd.DataFrame(event_rows)

        if not only_event:
            # Capture the pooled windows' df provenance BEFORE building the
            # frame so the native pooled schema stays unchanged (it feeds
            # summary()'s table). Each value is the df that window's
            # safe_inference actually received; NaN when it used normal
            # theory or the df was undefined.
            for _window, _estimate in (("pre", pre_estimate), ("post", post_estimate)):
                _lone = _estimate.pop("lone_side", None)
                if _lone is not None:
                    lone_sides[_window] = _lone
                _names = _estimate.pop("uncovered", None)
                if _names is not None:
                    uncovered.append((f"the pooled {_window} window", _names))
            _pre_df = pre_estimate.pop("df", None)
            _post_df = post_estimate.pop("df", None)
            pooled_df = {
                "pre": float(_pre_df) if _pre_df is not None else float("nan"),
                "post": float(_post_df) if _post_df is not None else float("nan"),
            }
            pooled = pd.DataFrame(
                [
                    {
                        "window": "pre",
                        **pre_estimate,
                    },
                    {
                        "window": "post",
                        **post_estimate,
                    },
                ]
            )

        if uncovered:
            warnings.warn(
                uncovered_message(type(self).__name__, uncovered, what="estimate(s)"),
                UserWarning,
                stacklevel=2,
            )
        warn_lone_sides(
            type(self).__name__,
            lone_sides,
            {
                key: f"horizon {key}" if isinstance(key, int) else f"the pooled {key} window"
                for key in lone_sides
            },
        )

        screen.warn(type(self).__name__, ["horizon", "window"])

        # Headline G = realized clusters in the pooled-post (headline ATT) sample
        # when computed; otherwise the panel-level cluster count. Per-horizon rows
        # carry their own realized n_clusters in the event_study/pooled tables.
        headline_n_clusters: Optional[int] = int(panel[wn["_cluster"]].nunique())
        if survey_n_psu is not None:
            # Under a survey design the effective variance cluster is the PSU, and
            # cluster_name reports the PSU column. Use the panel-level PSU count so the
            # headline G matches that label even for only_event fits (pooled is None);
            # an explicit PSU design can have n_psu != n_units. The pooled-post override
            # below still prefers the realized survey-sample count when available.
            headline_n_clusters = survey_n_psu
        if pooled is not None:
            _post = pooled.loc[pooled["window"] == "post", "n_clusters"]
            if not _post.empty and pd.notna(_post.iloc[0]):
                headline_n_clusters = int(_post.iloc[0])
        if unclustered:
            # 4.0 (M-080): an unclustered fit reports no cluster count.
            headline_n_clusters = None

        self.results_ = LPDiDResults(
            event_study=event_study,
            pooled=pooled,
            event_study_df=event_study_df,
            pooled_df=pooled_df,
            df_convention=self.df_convention,
            n_obs=len(data),
            n_treated_units=int(treatment_by_unit.gt(0).sum()),
            n_control_units=int(treatment_by_unit.eq(0).sum()),
            pre_window=self.pre_window,
            post_window=self.post_window,
            control_group=self.control_group,
            reweight=self.reweight,
            no_composition=self.no_composition,
            pmd=self.pmd,
            alpha=self.alpha,
            cluster_name=survey_cluster_name,
            n_clusters=headline_n_clusters,
            vcov_type=(
                "survey_tsl"
                if survey_design is not None
                else (
                    ("if_robust" if unclustered else "if_cluster")
                    if (self.reweight and bool(covariates or ylags or dylags or absorb))
                    else "hc1"
                )
            ),
            rank_deficient_action=self.rank_deficient_action,
            covariates=list(covariates) if covariates else None,
            absorb=list(absorb) if absorb else None,
            ylags=ylags,
            dylags=dylags,
            non_absorbing=self.non_absorbing,
            stabilization_window=self.stabilization_window,
            survey_metadata=survey_metadata,
            n_strata=survey_n_strata,
            n_psu=survey_n_psu,
        )
        if ("window", "post") in screen.withheld:
            self.results_._headline_se_withheld = True
        if "post" in lone_sides:
            self.results_._headline_se_withheld = True
            self.results_._inference_withheld_reason = lone_sides["post"].reason
        self._fit_meta = {"cluster": cluster, "outcome": outcome, "unit": unit, "time": time}
        self.is_fitted_ = True
        return self.results_

    # get_params/set_params come from BaseEstimator.
