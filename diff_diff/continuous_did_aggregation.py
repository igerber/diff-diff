"""
Shared event-study aggregation machinery for ContinuousDiD.

Leaf module: hosts ``_ContinuousDiDAggregationMixin``, the binarized
event-study aggregation shared between the fit-time surface a BOOTSTRAPPED
``fit()`` materializes (relayed by ``aggregate("event_study")``) and the
post-fit ``ContinuousDiDResults.aggregate("event_study")`` recompute on
analytic fits. The import
DAG forces the split: ``continuous_did.py`` imports
``continuous_did_results.py``, so the results module cannot reach the
estimator module - both instead import this leaf (numpy + diff_diff.utils
/ diff_diff.survey only).

The mixin's two methods:

- ``_aggregate_event_study`` - the per-relative-period reweighting of
  per-(g, t) binarized ``att_glob`` values (cohort survey mass or
  ``n_treated`` weights).
- ``_compute_event_study_inference`` - the analytical ES-SE block: plain /
  TSL-survey / replicate-weight variance of the per-bin influence functions,
  and ``safe_inference`` at the fit's ``alpha`` and survey df.

The influence functions themselves are module functions, shared with the
estimator's overall / dose targets and with its multiplier bootstrap:
``_att_glob_influence`` (one cell), ``_cohort_share_influence`` (the sampling
variability of the cohort shares) and ``_event_study_influence`` (one bin).

The post-fit route calls both on a throwaway
``_ContinuousKitAggregator`` host (``continuous_did_results.py``) whose
inputs come exclusively from the fit-built ``AggregationKit``; fit()
calls them with its locals. Neither method writes ``self`` state.
"""

from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

import numpy as np

from diff_diff.survey import compute_survey_if_variance
from diff_diff.utils import RoundingScreen, outcome_scale, safe_inference

if TYPE_CHECKING:
    from diff_diff.survey import ResolvedSurveyDesign


def _domain_unit_design(
    resolved_panel: "ResolvedSurveyDesign",
    design_rows: np.ndarray,
    n_kept: int,
) -> "ResolvedSurveyDesign":
    """Unit-level variance design with the dropped units appended at zero weight.

    ``design_rows`` gives one panel row per unit of ``resolved_panel``: the
    ``n_kept`` estimation units first, then any units the fit dropped (treated
    units with zero dose). The dropped units keep their strata, PSUs and FPC
    in the design but carry zero weight and, through ``_pad_to_design``, zero
    influence: the domain estimator of REGISTRY *Subpopulation Analysis*.
    Estimation units occupy positions ``0..n_kept-1``, so consumers that index
    the design by estimation-unit position are unaffected.

    Replicate designs are never given dropped units (the fit keeps the
    retained-row design there, which is already the domain answer).
    """
    design_rows = np.asarray(design_rows)
    assert not resolved_panel.uses_replicate_variance or n_kept == len(design_rows)
    unit_w = np.array(resolved_panel.weights[design_rows], dtype=np.float64)
    unit_w[n_kept:] = 0.0
    return resolved_panel.subset_to_units_by_row_idx(design_rows, unit_weights=unit_w)


def _pad_to_design(psi: np.ndarray, design: "ResolvedSurveyDesign") -> np.ndarray:
    """Append zero influence for the design's dropped units (no-op if none)."""
    psi = np.asarray(psi, dtype=np.float64)
    n_design = len(design.weights)
    if psi.shape[0] == n_design:
        return psi
    out = np.zeros(n_design, dtype=np.float64)
    out[: psi.shape[0]] = psi
    return out


def _att_glob_influence(info: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray]:
    """Unit positions and influence of one cell's binarized ATT.

    In the 1/n convention (SE ``sqrt(sum(IF^2))``), carrying the survey weights
    once. Reads only keys the pruned post-fit payload keeps.
    """
    cov_if = info.get("cov_if")
    if cov_if is not None:
        return cov_if["cell_indices"], cov_if["if_att_glob"]
    score = info["delta_y_treated"] - info["att_glob"] - info["mu_0"]
    n_t, n_c = info["n_treated"], info["n_control"]
    if "w_treated" in info:
        # ``ee_control`` already carries the control weights.
        score = info["w_treated_arr"] * score
        n_t, n_c = info["w_treated"], info["w_control"]
    return (
        np.concatenate([info["treated_indices"], info["control_indices"]]),
        np.concatenate([score / n_t, -info["ee_control"] / n_c]),
    )


def _share_members(
    cohort: Any,
    info: Dict[str, Any],
    unit_cohorts: np.ndarray,
    unit_survey_weights: Optional[np.ndarray],
) -> np.ndarray:
    """Units whose weight makes up the cohort's mass in the point estimate.

    The survey mass sums the weights of the whole cohort; without weights the
    mass is the cell's treated count, which leaves out units with a missing dose.
    """
    if unit_survey_weights is None and info:
        return np.asarray(info["treated_indices"])
    return np.flatnonzero(unit_cohorts == cohort)


def _cohort_share_influence(
    theta_by_cohort: Dict[Any, np.ndarray],
    members_by_cohort: Dict[Any, np.ndarray],
    n_units: int,
    unit_survey_weights: Optional[np.ndarray],
) -> np.ndarray:
    """Influence of the estimated cohort shares on cohort-size-weighted averages.

    ``theta_by_cohort`` maps each contributing cohort to its value of every
    target, shape ``(k,)``; the aggregate is ``sum_g pi_g theta_g`` with
    ``pi_g`` the cohort's share of the (survey-weighted) contributing treated
    units, ``members_by_cohort`` (see ``_share_members``). A treated unit of cohort ``g`` contributes
    ``w_i (theta_g - theta) / sum(w)``, every other unit 0: the closed form of
    CallawaySantAnna's weight influence function. Returns ``(n_units, k)``.

    Deviations are taken from one cohort rather than from the aggregate, so
    cohorts with equal effects give exactly 0.
    """
    unit_w = np.ones(n_units) if unit_survey_weights is None else unit_survey_weights
    cohorts = list(theta_by_cohort)
    theta = np.array([np.atleast_1d(theta_by_cohort[g]) for g in cohorts], dtype=float)
    out = np.zeros((n_units, theta.shape[1]))
    if len(cohorts) < 2:
        return out
    members = [members_by_cohort[g] for g in cohorts]
    mass = np.array([float(np.sum(unit_w[idx])) for idx in members])
    deviation = theta - theta[0]
    deviation = deviation - (mass / mass.sum()) @ deviation
    for idx, dev in zip(members, deviation):
        out[idx] = np.outer(unit_w[idx], dev) / mass.sum()
    return out


def _missing_error_units(gt_payload: Dict[Tuple, Dict]) -> np.ndarray:
    """Sorted units with an exact-fit plug-in term in any cell (Note #14)."""
    units: set = set()
    for info in gt_payload.values():
        if info:
            units.update(int(u) for u in info.get("missing_error_es_units", ()))
            units.update(int(u) for u in info.get("missing_error_units", ()))
    return np.array(sorted(units), dtype=int)


def _event_study_influence(
    e_val: int,
    gt_summary: Dict[Tuple, Dict],
    gt_payload: Dict[Tuple, Dict],
    unit_cohorts: np.ndarray,
    unit_survey_weights: Optional[np.ndarray],
) -> Optional[Tuple[np.ndarray, bool, np.ndarray, np.ndarray]]:
    """Per-unit influence of one event-study bin, and whether to withhold its SE.

    The cells of relative period ``e_val`` are averaged by cohort mass, as in
    ``_aggregate_event_study``; the estimated shares add
    ``_cohort_share_influence``. None when the bin has no cell with mass.
    Also returns the bin's exact-fit plug-in term (REGISTRY ContinuousDiD
    Note #14): ``m_bin`` for the units ``units_bin`` (a unit is in one cell
    of a bin). ``.get`` keeps payloads pickled without the keys aggregating
    as before.
    """
    masses: Dict[Tuple, float] = {}
    for gt, summary in gt_summary.items():
        if gt[1] - gt[0] != e_val:
            continue
        if unit_survey_weights is not None:
            mass = float(np.sum(unit_survey_weights[unit_cohorts == gt[0]]))
        else:
            mass = float(summary["n_treated"])
        if mass > 0:
            masses[gt] = mass
    if not masses:
        return None
    total = sum(masses.values())

    theta = {gt[0]: np.array([gt_summary[gt]["att_glob"]]) for gt in masses}
    members = {
        gt[0]: _share_members(gt[0], gt_payload.get(gt, {}), unit_cohorts, unit_survey_weights)
        for gt in masses
    }
    psi = _cohort_share_influence(theta, members, len(unit_cohorts), unit_survey_weights)[:, 0]
    withheld = False
    m_parts: List[np.ndarray] = []
    u_parts: List[np.ndarray] = []
    for gt, mass in masses.items():
        info = gt_payload.get(gt)
        if not info:
            continue
        # A cell whose control-side (REGISTRY ContinuousDiD Deviation #11) or
        # whole-cohort treated-side (Note #15) variance is not identified leaves
        # the bin without a valid SE. ``.get`` keeps payloads pickled before a
        # flag existed on their old behaviour.
        withheld = (
            withheld
            or bool(info.get("control_variance_unidentified", False))
            or bool(info.get("treated_variance_unidentified", False))
            # One sampling unit holds the cell's whole treated weight (Note #21).
            or bool(info.get("treated_mean_unidentified", False))
            or bool(info.get("missing_error_es_unidentified", False))
            # Note #17: the controls leave the cell's binarized score to the
            # solver's choice.
            or bool(info.get("covariate_es_unidentified", False))
        )
        idx, if_cell = _att_glob_influence(info)
        psi[idx] += mass / total * if_cell
        me_units = info.get("missing_error_es_units")
        if me_units is not None and len(me_units):
            u_parts.append(np.asarray(me_units, dtype=int))
            m_parts.append(mass / total * np.asarray(info["missing_error_es_load"]))
    units_bin = np.concatenate(u_parts) if u_parts else np.zeros(0, dtype=int)
    m_bin = np.concatenate(m_parts) if m_parts else np.zeros(0)
    return psi, withheld, m_bin, units_bin


class _DoseRoundingScreen(RoundingScreen):
    """The shared rounding screen, with names for the dose-response estimates."""

    _NAMES = {
        **RoundingScreen._NAMES,
        "att_d": "ATT(d) at",
        "acrt_d": "ACRT(d) (cutoff per unit of dose) at",
        "overall_acrt": "the overall ACRT (cutoff per unit of dose)",
    }

    def event_rows(
        self, rows: Dict[int, Dict[str, Any]], cell_scales: Dict[Tuple, Optional[float]]
    ) -> None:
        """Screen event-study rows, each against the outcomes of its own cells."""
        for e, row in rows.items():
            own = [s for (g, t), s in cell_scales.items() if t - g == e and s is not None]
            screen = _DoseRoundingScreen(outcome_scale([own]))
            screen.rows({e: row}, "event")
            self.withheld.extend(screen.withheld)


class _ContinuousDiDAggregationMixin:
    """Binarized event-study aggregation shared by fit-time and post-fit.

    Host attribute contract (the throwaway kit aggregator sets exactly
    this; ``ContinuousDiD`` carries it as an ``__init__`` param):

    - ``alpha`` - significance level for ``safe_inference``.
    """

    alpha: float

    def _aggregate_event_study(
        self,
        gt_results: Dict[Tuple, Dict],
        gt_bootstrap_info: Optional[Dict[Tuple, Dict]] = None,
        unit_survey_weights: Optional[np.ndarray] = None,
        unit_cohorts: Optional[np.ndarray] = None,
        anticipation: int = 0,
    ) -> Dict[int, Dict[str, Any]]:
        """Aggregate the binarized ATT by relative period."""
        effects_by_e: Dict[int, List[Tuple[float, float, Tuple]]] = {}

        for (g, t), r in gt_results.items():
            e = t - g
            if anticipation > 0 and e < -anticipation:
                continue
            if e not in effects_by_e:
                effects_by_e[e] = []
            # Compute weight for this (g,t) cell
            if unit_survey_weights is not None and unit_cohorts is not None:
                # Survey-weighted: sum of survey weights for treated units in group g
                g_mask = unit_cohorts == g
                cell_weight = float(np.sum(unit_survey_weights[g_mask]))
            else:
                cell_weight = float(r["n_treated"])
            att_glob = r["att_glob"]
            if gt_bootstrap_info is not None:
                # Note #17: a cell ATT the controls do not identify (the kit's
                # gt_summary already stores it as NaN).
                cov_unid = (gt_bootstrap_info.get((g, t)) or {}).get("covariate_unidentified")
                if cov_unid is not None and cov_unid["est"][0]:
                    att_glob = np.nan
            effects_by_e[e].append((att_glob, cell_weight, (g, t)))

        result = {}
        for e, entries in sorted(effects_by_e.items()):
            effects = np.array([x[0] for x in entries])
            weights = np.array([x[1] for x in entries])
            if np.sum(weights) > 0:
                w = weights / np.sum(weights)
                agg = float(np.sum(w * effects))
            else:
                agg = np.nan
            result[e] = {
                "effect": agg,
                "se": np.nan,
                "t_stat": np.nan,
                "p_value": np.nan,
                "conf_int": (np.nan, np.nan),
            }
            if all(gt_results[gt].get("_is_reference_cell", False) for _, _, gt in entries):
                result[e]["is_reference"] = True
        return result

    def _compute_event_study_inference(
        self,
        event_study_effects: Dict[int, Dict[str, Any]],
        gt_summary: Dict[Tuple, Dict],
        gt_es_payload: Dict[Tuple, Dict],
        n_units: int,
        unit_cohorts: np.ndarray,
        unit_survey_weights: Optional[np.ndarray],
        unit_first_panel_row: np.ndarray,
        resolved_survey: Optional["ResolvedSurveyDesign"],
        survey_df: Optional[int],
        design_unit_rows: Optional[np.ndarray] = None,
        jackknife_se: Optional[Dict[int, float]] = None,
    ) -> None:
        """Fill analytical se/t/p/CI on the binarized event-study rows.

        Mutates ``event_study_effects`` rows in place. Since
        4.0 the post-fit kit recompute is the only caller (the analytical
        fit-time arm was deleted - analytic fits materialize no ES surface);
        it passes the kit's ``gt_summary`` / pruned ``gt_es_payload``
        (key-compatible with fit's full ``gt_results`` /
        ``gt_bootstrap_info`` locals by construction). Only runs when the
        fit was analytical with post-treatment cells - the caller owns
        that gating.

        ``design_unit_rows`` (kits built by fits that record it) are the unit
        rows of ``resolved_survey`` the fit used for variance: on TSL fits
        that drop zero-dose treated units they include those units, appended
        at zero weight (REGISTRY ContinuousDiD Note #13). Kits pickled before
        the key existed pass None and keep the collapse at
        ``unit_first_panel_row``, which matches the design they stored.

        ``jackknife_se`` (fits with strata, an FPC, PSUs or replicate weights) replaces
        the standard error of the linear score, by relative period (REGISTRY
        ContinuousDiD Note #21); the degrees of freedom stay. Older kits pass None.
        """
        # Build unit-level ResolvedSurveyDesign once (reused per bin)
        unit_resolved_es = None
        if resolved_survey is not None:
            if design_unit_rows is not None:
                unit_resolved_es = _domain_unit_design(resolved_survey, design_unit_rows, n_units)
            else:
                unit_resolved_es = resolved_survey.subset_to_units_by_row_idx(
                    unit_first_panel_row, unit_weights=unit_survey_weights
                )

        for e_val, info_e in event_study_effects.items():
            influence = _event_study_influence(
                e_val, gt_summary, gt_es_payload, unit_cohorts, unit_survey_weights
            )
            if influence is None:
                continue
            if_es, bin_withheld, m_bin, _ = influence

            # Compute SE: design-based variance of the once-weighted IF
            # (TSL or replicate), or sqrt(sum(IF^2)) without a survey design
            es_df: Optional[int] = survey_df
            if unit_resolved_es is not None:
                if unit_resolved_es.uses_replicate_variance:
                    from diff_diff.survey import compute_replicate_if_variance

                    variance, _nv = compute_replicate_if_variance(if_es, unit_resolved_es)
                    es_se = float(np.sqrt(max(variance, 0.0))) if np.isfinite(variance) else np.nan
                    # Statistic-local df: a dropped replicate can only lower
                    # the fit's working df for THIS horizon, never raise it
                    # (survey.reduced_replicate_df; None = keep survey_df).
                    if _nv < unit_resolved_es.n_replicates:
                        from diff_diff.survey import reduced_replicate_df

                        _reduced_df = reduced_replicate_df(survey_df, _nv)
                        if _reduced_df is not None:
                            es_df = _reduced_df
                else:
                    variance = compute_survey_if_variance(
                        _pad_to_design(if_es, unit_resolved_es), unit_resolved_es
                    )
                    es_se = (
                        float(np.sqrt(max(variance, 0.0) + np.sum(m_bin**2)))
                        if np.isfinite(variance)
                        else np.nan
                    )
            else:
                es_se = float(np.sqrt(np.sum(if_es**2) + np.sum(m_bin**2)))

            if jackknife_se is not None and np.isfinite(es_se):
                es_se = jackknife_se[e_val]
            if bin_withheld:
                es_se = np.nan
            t_stat, p_val, ci_es = safe_inference(info_e["effect"], es_se, self.alpha, df=es_df)
            info_e["se"] = es_se
            info_e["t_stat"] = t_stat
            info_e["p_value"] = p_val
            info_e["conf_int"] = ci_es
