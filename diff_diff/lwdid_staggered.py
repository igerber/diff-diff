"""Cohort-time estimation and joint aggregation for LWDiD."""

from __future__ import annotations

import warnings
from dataclasses import replace
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from diff_diff._covariate_support import (
    UNCOVERED_COVARIATES,
    covariate_names,
    poor_overlap_message,
    uncovered_message,
)
from diff_diff._lone_clusters import LoneSide, lone_arm, warn_lone_sides
from diff_diff.lwdid_results import LWDiDResults
from diff_diff.utils import safe_inference

CellKey = Tuple[Any, Any]


def _guard_standard_error(effect: float, se: float, scale: float = 0.0) -> float:
    """Return NaN for numerically degenerate finite standard errors.

    The tolerance is RELATIVE to the problem's magnitude - the larger of
    the effect and the caller-supplied data ``scale`` (e.g. the cell's
    max |transformed outcome|). Round-6 review: the former
    ``max(1, |effect|)`` floor made inference depend on the outcome's
    UNITS - rescaling a valid fit by 1e-10 turned its finite SE into NaN
    while the t-statistic is scale-invariant. Because every reference
    (effect, scale, se) scales linearly with the outcome, the decision is
    scale-equivariant; an exactly-fitting design (residuals at roundoff
    of the DATA scale, e.g. the pure-trend zero-effect panel, or the G=2
    exactly-identified case that reported t ~ 5e15 pre-guard) still fails
    closed because its se is roundoff RELATIVE TO ``scale``. Non-positive
    and non-finite SEs are always rejected.
    """
    tolerance = np.sqrt(np.finfo(float).eps) * max(abs(effect), abs(scale))
    if not np.isfinite(se) or se <= tolerance or se <= 0.0:
        return np.nan
    return float(se)


def _effective_influence(
    influence: np.ndarray,
    cluster_ids: Optional[np.ndarray],
) -> np.ndarray:
    if cluster_ids is None:
        return influence
    return pd.DataFrame(influence).groupby(cluster_ids, sort=False).sum().to_numpy()


def _combine_influence(
    keys: List[CellKey],
    weights: np.ndarray,
    cell_influence: Dict[CellKey, np.ndarray],
    n_units: int,
) -> Optional[np.ndarray]:
    if any(key not in cell_influence for key in keys):
        return None
    combined = np.zeros(n_units, dtype=float)
    for key, weight in zip(keys, weights):
        combined += float(weight) * cell_influence[key]
    return combined


def _inference_from_influence(
    effect: float,
    influence: Optional[np.ndarray],
    alpha: float,
    cluster_ids: Optional[np.ndarray],
    *,
    df_unclustered: Optional[int] = None,
    contributing_mask: Optional[np.ndarray] = None,
) -> Tuple[float, float, float, Tuple[float, float], Optional[int]]:
    """Aggregate-level inference from a combined influence vector.

    Reference-distribution policy (fix-wave WS6): clustered aggregates use
    ``G - 1`` where G counts the clusters CONTRIBUTING to the aggregate
    (``contributing_mask``; clusters supplying no estimated cell must not
    inflate the df); unclustered aggregates composed of EXACTLY ONE cell
    use that cell's residual df (``df_unclustered`` - matching the
    common-timing rules, so a single-post-period staggered fit and the
    common-timing fit of the same data agree); unclustered multi-cell
    aggregates keep the large-sample normal reference (units recur across
    cells with overlapping influence functions, so no residual-df pooling
    is valid - documented in REGISTRY).
    """
    if influence is None:
        return np.nan, np.nan, np.nan, (np.nan, np.nan), None
    effective = _effective_influence(influence[:, None], cluster_ids)[:, 0]
    se = _guard_standard_error(effect, float(np.sqrt(np.sum(effective**2))))
    if not np.isfinite(se):
        return np.nan, np.nan, np.nan, (np.nan, np.nan), None
    if cluster_ids is not None:
        ids = cluster_ids if contributing_mask is None else cluster_ids[contributing_mask]
        df: Optional[int] = max(len(np.unique(ids)) - 1, 1)
    else:
        df = df_unclustered
    t_stat, p_value, conf_int = safe_inference(effect, se, alpha=alpha, df=df)
    return se, t_stat, p_value, conf_int, df


def _lone_side(
    keys: List[CellKey],
    cell_members: Dict[CellKey, np.ndarray],
    cell_lone_controls: Dict[CellKey, LoneSide],
    treated_positions: Dict[Any, np.ndarray],
    cluster: Optional[Tuple[str, np.ndarray]],
) -> Optional[LoneSide]:
    """Whether an average of these cells rests on one unit or cluster on a side.

    The treated units are pooled over the cells. The comparison side is judged in every
    cell: each cell has its own comparison, and its variance enters the average.
    """
    treated = np.zeros(len(next(iter(treated_positions.values()))), dtype=bool)
    for key in keys:
        treated |= cell_members[key] & treated_positions[key[0]]
    labels = None if cluster is None else (cluster[0], cluster[1][treated])
    lone = lone_arm(np.ones(int(treated.sum())), labels)
    if lone is not None:
        return lone
    found = next((cell_lone_controls[key] for key in keys if key in cell_lone_controls), None)
    if found is not None and len(keys) > 1:
        found = replace(found, part="cohort-time cell")
    return found


def _empty_cell(
    g: Any,
    t: Any,
    reason: str,
    n_treated: int = 0,
    n_control: int = 0,
) -> Dict[str, Any]:
    return {
        "cohort": g,
        "time": t,
        "relative_time": t - g,
        "att": np.nan,
        "se": np.nan,
        "t_stat": np.nan,
        "p_value": np.nan,
        "conf_int": (np.nan, np.nan),
        "n_treated": n_treated,
        "n_control": n_control,
        "df": None,
        "skip_reason": reason,
        "inference_status": "not_estimable",
    }


def _transform_for_cohort(
    estimator: Any,
    frame: pd.DataFrame,
    outcome: str,
    unit: str,
    time: str,
    g: Any,
    season_col: Optional[str] = None,
) -> pd.DataFrame:
    pre_mask = frame[time] < g
    if estimator.rolling == "demean":
        return estimator._transform_demean(frame, outcome, unit, pre_mask)
    if estimator.rolling == "detrend":
        return estimator._transform_detrend(frame, outcome, unit, time, pre_mask)
    if estimator.rolling == "demeanq":
        return estimator._transform_demeanq(
            frame, outcome, unit, time, pre_mask, season_col=season_col
        )
    return estimator._transform_detrendq(
        frame, outcome, unit, time, pre_mask, season_col=season_col
    )


def compute_event_study_bands(
    estimator: Any,
    event_effects: Dict[int, Dict[str, Any]],
    event_influence: Dict[int, np.ndarray],
    cluster_ids: Optional[np.ndarray],
) -> Tuple[
    Optional[np.ndarray],
    Optional[np.ndarray],
    Optional[str],
    Optional[float],
    Optional[int],
]:
    """Analytical event-study covariance plus optional multiplier bootstrap.

    Shared by the staggered and common-timing paths. The analytical
    covariance of the event-study effects is the cross-product of their
    effective (cluster-summed) influence columns. When
    ``estimator.n_bootstrap > 0`` the Rademacher multiplier bootstrap
    replaces the analytical per-event SEs in ``event_effects`` in place,
    attaches sup-t simultaneous ``cband_conf_int`` bounds, and suppresses
    the (now inconsistent) analytical covariance.

    Returns
    -------
    tuple
        ``(event_vcov, event_vcov_index, cband_method, cband_crit_value,
        cband_n_bootstrap)``.
    """
    # Defense in depth (round-16 review): a label whose accepted SE is
    # non-finite must not contribute a covariance row - its inference is
    # NaN and a 0.0 diagonal would present it as known without
    # uncertainty.
    event_labels = sorted(
        label
        for label in event_influence
        if np.isfinite(event_effects.get(label, {}).get("se", np.nan))
    )
    event_vcov = None
    event_vcov_index = None
    cband_method = None
    cband_crit_value = None
    cband_n_bootstrap = None
    if event_labels:
        influence_matrix = np.column_stack([event_influence[label] for label in event_labels])
        effective = _effective_influence(influence_matrix, cluster_ids)
        event_vcov = effective.T @ effective
        event_vcov_index = np.array(event_labels)
        if estimator.n_bootstrap > 0:
            rng = np.random.default_rng(estimator.seed)
            centered = effective - effective.mean(axis=0, keepdims=True)
            multipliers = rng.choice([-1.0, 1.0], size=(estimator.n_bootstrap, centered.shape[0]))
            draws = multipliers @ centered
            bootstrap_se = np.std(draws, axis=0, ddof=1)
            valid = np.isfinite(bootstrap_se) & (bootstrap_se > 0)
            if valid.any():
                sup_t = np.max(np.abs(draws[:, valid]) / bootstrap_se[valid], axis=1)
                cband_crit_value = float(np.quantile(sup_t, 1 - estimator.alpha))
                cband_method = "multiplier_bootstrap_sup_t"
                cband_n_bootstrap = estimator.n_bootstrap
            invalid_labels = [label for index, label in enumerate(event_labels) if not valid[index]]
            if invalid_labels:
                # Fail closed: a requested-bootstrap cell whose draws are
                # degenerate must not silently keep its analytical SE (an
                # undocumented mixture of inference families - review
                # round 2). Point retained, inference NaN.
                warnings.warn(
                    f"Multiplier bootstrap produced degenerate draws for "
                    f"event time(s) {invalid_labels}; their inference is "
                    f"set to NaN (points retained) rather than silently "
                    f"reverting to analytical standard errors.",
                    UserWarning,
                    stacklevel=3,
                )
            for index, label in enumerate(event_labels):
                row = event_effects[label]
                if not valid[index]:
                    row["se"] = float("nan")
                    row["t_stat"], row["p_value"], row["conf_int"] = safe_inference(
                        row["effect"], float("nan"), alpha=estimator.alpha
                    )
                    row["inference_status"] = "degenerate_bootstrap"
                    continue
                row["se"] = float(bootstrap_se[index])
                row["t_stat"], row["p_value"], row["conf_int"] = safe_inference(
                    row["effect"], row["se"], alpha=estimator.alpha, df=row.get("df")
                )
                if cband_crit_value is not None:
                    row["cband_conf_int"] = (
                        row["effect"] - cband_crit_value * row["se"],
                        row["effect"] + cband_crit_value * row["se"],
                    )
            # Bootstrap SEs replace the analytical diagonal, so do not expose
            # an inconsistent analytical covariance matrix.
            event_vcov = None
            event_vcov_index = None
    return event_vcov, event_vcov_index, cband_method, cband_crit_value, cband_n_bootstrap


def fit_staggered(
    estimator: Any,
    df: pd.DataFrame,
    outcome: str,
    unit: str,
    time: str,
    cohort: str,
    cluster: Optional[str],
    controls: List[str],
    season_col: Optional[str] = None,
    label_maps: Optional[Dict[str, Dict[int, Any]]] = None,
) -> LWDiDResults:
    """Estimate all supported cohort-time cells and aggregate them jointly.

    ``season_col`` names the calendar-quarter column of a frame whose time
    scale was encoded as positions (``_encode_staggered_time_scale``), or is None.
    ``label_maps`` holds the user's labels of those positions, for warnings.
    """
    varying = df.groupby(unit)[cohort].nunique(dropna=False)
    if (varying > 1).any():
        raise ValueError(
            f"Cohort must be time-invariant. Found {int((varying > 1).sum())} "
            "unit(s) with varying cohort."
        )
    # Unit-constancy of covariate and cluster columns is enforced by the
    # shared fit() validation layer (LWDiD._validate_inputs), which covers
    # this path and the common-timing path alike.

    unit_rows = df.drop_duplicates(subset=[unit], keep="first").set_index(unit)
    all_units = unit_rows.index.to_list()
    unit_to_index = {value: index for index, value in enumerate(all_units)}
    cohort_by_unit = unit_rows[cohort]
    never_mask = cohort_by_unit.isna() | (cohort_by_unit == 0)
    never_units = cohort_by_unit.index[never_mask].to_list()
    treated_cohorts = sorted(
        value for value in pd.unique(df[cohort]) if pd.notna(value) and value > 0
    )
    if not treated_cohorts:
        raise ValueError("No treated cohorts found.")
    if estimator.control_group == "never_treated" and len(never_units) < 2:
        raise ValueError(
            "control_group='never_treated' requires at least 2 never-treated "
            f"units for valid estimation; found {len(never_units)}."
        )
    if estimator.control_group == "not_yet_treated" and not never_units:
        raise ValueError(
            "All units are eventually treated: control_group='not_yet_treated' "
            "requires at least one never-treated unit (or an explicit "
            "reference cohort, which is not supported). Without one, the "
            "latest cohort-time cells have no valid control group and the "
            "estimand would be silently truncated."
        )

    all_times = sorted(pd.unique(df[time]))
    # Integer event-time contract (round-9 review): aggregation stores
    # effects under int(t - g), so a fractional horizon (numeric calendar
    # with non-integer spacing relative to a cohort) would silently MERGE
    # distinct event times, overwriting estimates and covariance entries.
    # Datetime/Period panels are already position-encoded (integral by
    # construction); numeric panels are validated here and fail closed.
    for g in treated_cohorts:
        for t in all_times:
            rel = float(t) - float(g)
            if abs(rel - round(rel)) > 1e-9:
                raise ValueError(
                    f"Event time t - g = {rel!r} (period {t!r}, cohort "
                    f"{g!r}) is not an integer: the event-study surface "
                    f"stores integer event-time keys and cannot represent "
                    f"fractional horizons without silently merging them. "
                    f"Encode the time and cohort columns as consecutive "
                    f"integer periods or as datetime/Period values."
                )
    # Anchors are the last pre-treatment event times that occur in the data
    # (-1, or -2 and -1, on consecutive periods).
    n_anchors = 1 if estimator.rolling in ("demean", "demeanq") else 2
    observed_pre = {int(round(t - g)) for g in treated_cohorts for t in all_times if t < g}
    reference_periods = tuple(sorted(observed_pre)[-n_anchors:])
    global_cluster_ids = None
    if cluster is not None:
        if cluster == unit:
            # The unit column was consumed by set_index; read it from the index.
            global_cluster_ids = unit_rows.index.to_numpy()
        else:
            global_cluster_ids = unit_rows[cluster].to_numpy()

    cell_effects: Dict[CellKey, Dict[str, Any]] = {}
    cell_influence: Dict[CellKey, np.ndarray] = {}
    cell_members: Dict[CellKey, np.ndarray] = {}
    single_cluster_cells: List[CellKey] = []
    # Matching has no inference to withhold. The classical variance takes a lone unit's
    # variance from the other arm, so every cell keeps its inference (averages: lone_side_of).
    judge_sides = estimator.estimation_method != "psm"
    classical = estimator.vcov_type == "classical"
    lone_sides: Dict[Tuple[str, Any], LoneSide] = {}
    cell_lone_controls: Dict[CellKey, LoneSide] = {}
    skipped: List[Tuple[Any, Any, str]] = []
    # Cells whose control units do not cover the covariates of the treated ones.
    uncovered: List[Tuple[str, Tuple[str, ...]]] = []
    poor_overlap: List[Tuple[str, float]] = []
    maps = label_maps or {"cohort": {}, "time": {}}
    cohort_sizes: Dict[Any, int] = {}

    for g in treated_cohorts:
        treated_units = cohort_by_unit.index[cohort_by_unit == g].to_list()
        cohort_sizes[g] = len(treated_units)
        if estimator.control_group == "never_treated":
            control_superset = never_units
        else:
            later = cohort_by_unit.index[cohort_by_unit > g].to_list()
            control_superset = never_units + later
        relevant_units = list(dict.fromkeys(treated_units + control_superset))
        cohort_frame = df.loc[df[unit].isin(relevant_units)].copy()
        n_pre_periods = len([value for value in all_times if value < g])
        required_pre = 2 if estimator.rolling in ("detrend", "detrendq") else 1
        if n_pre_periods < required_pre:
            for t in all_times:
                if (t - g) not in reference_periods:
                    key = (g, t)
                    cell_effects[key] = _empty_cell(g, t, "insufficient_pre_periods")
                    skipped.append((g, t, "insufficient_pre_periods"))
            continue

        transformed = _transform_for_cohort(
            estimator, cohort_frame, outcome, unit, time, g, season_col=season_col
        )
        for t in all_times:
            relative_time = t - g
            if relative_time in reference_periods:
                continue
            key = (g, t)
            if estimator.control_group == "never_treated":
                valid_controls = set(never_units)
            else:
                threshold = max(g, t)
                valid_controls = set(never_units)
                valid_controls.update(cohort_by_unit.index[cohort_by_unit > threshold].to_list())

            sample_units = set(treated_units) | valid_controls
            columns = [unit, "_ydot"] + controls
            if cluster is not None and cluster not in columns:
                columns.append(cluster)
            cell = transformed.loc[
                (transformed[time] == t) & transformed[unit].isin(sample_units), columns
            ].drop_duplicates(subset=[unit], keep="first")
            finite = np.isfinite(cell["_ydot"].to_numpy(dtype=float))
            if controls:
                finite &= np.all(np.isfinite(cell[controls].to_numpy(dtype=float)), axis=1)
            cell = cell.loc[finite].copy()
            treatment = cell[unit].isin(treated_units).to_numpy(dtype=float)
            n_treated = int(treatment.sum())
            n_control = int(len(treatment) - n_treated)
            if n_treated == 0 or n_control == 0:
                cell_effects[key] = _empty_cell(g, t, "zero_treated_control", n_treated, n_control)
                skipped.append((g, t, "zero_treated_control"))
                continue
            if estimator.control_group == "never_treated" and n_control < 2:
                # Registry: the NT-only design requires at least 2
                # never-treated controls. The raw-unit guard runs pre-fit,
                # but transformation drops / unbalanced availability can
                # leave a single control in a cell (round-4 review) - mark
                # it non-estimable rather than estimate on one control.
                cell_effects[key] = _empty_cell(
                    g, t, "insufficient_never_treated_controls", n_treated, n_control
                )
                skipped.append((g, t, "insufficient_never_treated_controls"))
                continue

            y = cell["_ydot"].to_numpy(dtype=float)
            controls_matrix = cell[controls].to_numpy(dtype=float) if controls else None
            cluster_ids = None
            cell_single_cluster = False
            if cluster is not None:
                cluster_ids = cell[cluster].to_numpy()
                if len(np.unique(cluster_ids)) < 2:
                    # Cluster ids are re-derived per cell, so a cell whose
                    # units share one cluster can exist with G >= 2
                    # globally. Estimate the POINT unclustered and fail the
                    # inference closed below (campaign finding: ipw/dr
                    # silently fell back to unclustered variance here under
                    # a CR1 label; reg raised mid-fit).
                    cell_single_cluster = True
                    cluster_ids = None
            info: Dict[str, Any] = {}
            try:
                att, se, _, _, n_params, influence = estimator._dispatch_estimator(
                    y, treatment, controls_matrix, cluster_ids, len(cell), diagnostics_out=info
                )
            except ValueError as exc:
                if "Invalid exact-inference design" in str(exc):
                    # Non-estimable cell (Registry: NaN, not a mid-fit raise).
                    cell_effects[key] = _empty_cell(
                        g, t, "insufficient_sample", n_treated, n_control
                    )
                    skipped.append((g, t, "insufficient_sample"))
                    continue
                raise
            cell_label = f"({maps['cohort'].get(g, g)}, {maps['time'].get(t, t)})"
            gap_names = covariate_names(info.get("uncovered", ()), controls)
            if gap_names is not None:
                cell_effects[key] = _empty_cell(g, t, UNCOVERED_COVARIATES, n_treated, n_control)
                uncovered.append((cell_label, gap_names))
                continue
            # Matching leaves treated units without a match out of the ATT, so they carry
            # no weight in the aggregates either (#1131).
            contributing = info.get("contributing", np.ones(len(cell), dtype=bool))
            n_treated = int(treatment[contributing].sum())
            if not np.isfinite(att):
                cell_effects[key] = _empty_cell(g, t, "non_finite_estimate", n_treated, n_control)
                skipped.append((g, t, "non_finite_estimate"))
                continue
            if "poor_overlap" in info:
                poor_overlap.append((cell_label, info["poor_overlap"]))

            se = _guard_standard_error(att, se, scale=float(np.max(np.abs(y))))
            if cell_single_cluster:
                # Fail closed: point retained, inference NaN; aggregates
                # that include this cell inherit NaN inference (deliberate
                # - see the aggregated warning below and REGISTRY).
                single_cluster_cells.append(key)
                se = np.nan
                influence = None
            if cluster_ids is not None:
                df_cell = max(len(np.unique(cluster_ids)) - 1, 1)
            else:
                # n_params is the fitted design's parameter count, so the
                # residual df is design-coherent for every method.
                # Raw residual df: safe_inference fails the tuple closed
                # when df <= 0 (no fabricated df=1 - review finding).
                df_cell = len(cell) - n_params
            has_se = np.isfinite(se)
            if judge_sides:
                # cluster_ids is None when the whole cell is one cluster
                clusters = None if cluster is None else (str(cluster), cell[cluster].to_numpy())
                control = treatment == 0
                lone = lone_arm(
                    np.zeros(n_control),
                    None if clusters is None else (str(cluster), clusters[1][control]),
                )
                if lone is not None:
                    cell_lone_controls[key] = lone
                # The covariates are judged also when an arm has a finding of its own. A unit
                # they leave alone has no residual, so its noise is missing in every average
                # with this cell too, whichever side it is on.
                by_covariates = estimator._lone_for_covariates(treatment, controls_matrix, clusters)
                if by_covariates is not None:
                    cell_lone_controls.setdefault(key, by_covariates)
                lone = lone_arm(treatment, clusters) or by_covariates
                # hc2 and hc3, and a cell that is one cluster, have their own warning
                told = not has_se and (cell_single_cluster or estimator.vcov_type != "hc1")
                if lone is not None and not told and not classical:
                    lone_sides[("cell", key)] = lone
                    se = np.nan
            t_stat, p_value, conf_int = safe_inference(att, se, alpha=estimator.alpha, df=df_cell)
            cell_effects[key] = {
                "cohort": g,
                "time": t,
                "relative_time": relative_time,
                "att": float(att),
                "se": se,
                "t_stat": t_stat,
                "p_value": p_value,
                "conf_int": conf_int,
                "n_treated": n_treated,
                "n_control": n_control,
                "df": df_cell,
                "skip_reason": None,
                "inference_status": (
                    "ok"
                    if np.isfinite(se)
                    else "one_unit_or_cluster_on_a_side" if has_se else "degenerate"
                ),
            }
            member_mask = np.zeros(len(all_units), dtype=bool)
            for unit_value in cell.loc[contributing, unit].unique():
                member_mask[unit_to_index[unit_value]] = True
            cell_members[key] = member_mask
            # A cell withheld for a lone unit keeps its influence function: an aggregate
            # that also rests on other units has a standard error.
            if influence is not None and has_se:
                global_influence = np.zeros(len(all_units), dtype=float)
                for local_index, unit_value in enumerate(cell[unit].to_list()):
                    global_influence[unit_to_index[unit_value]] = influence[local_index]
                cell_influence[key] = global_influence

    if single_cluster_cells:
        listed = ", ".join(str(k) for k in single_cluster_cells[:6])
        suffix = (
            "" if len(single_cluster_cells) <= 6 else f"; plus {len(single_cluster_cells) - 6} more"
        )
        warnings.warn(
            f"LWDiD: cohort-time cell(s) {listed}{suffix} contain fewer than "
            "2 clusters, so their cluster-robust inference is not identified. "
            "Cell points are retained with NaN inference; any aggregate that "
            "includes such a cell reports NaN inference as well (fail-closed).",
            UserWarning,
            stacklevel=2,
        )
    if skipped:
        preview = ", ".join(f"({g}, {t}): {reason}" for g, t, reason in skipped[:6])
        suffix = "" if len(skipped) <= 6 else f"; plus {len(skipped) - 6} more"
        warnings.warn(
            f"LWDiD skipped {len(skipped)} unsupported cohort-time cell(s): " f"{preview}{suffix}.",
            UserWarning,
            stacklevel=2,
        )

    owner = type(estimator).__name__
    if uncovered:
        warnings.warn(
            uncovered_message(
                owner,
                uncovered,
                "They are NaN, and the overall ATT and all other averages use the "
                "remaining cells only.",
                "cohort-time cell(s)",
            ),
            UserWarning,
            stacklevel=3,
        )
    if poor_overlap:
        warnings.warn(
            poor_overlap_message(owner, poor_overlap, what="cohort-time cell(s)"),
            UserWarning,
            stacklevel=3,
        )

    cohort_effects: Dict[Any, Dict[str, Any]] = {}
    cohort_influence: Dict[Any, np.ndarray] = {}
    # Treated-unit positions per cohort, for CONTRIBUTING-mass weighting
    # (round-23 review: cohort_sizes counts RAW cohort members, so a
    # treated unit contributing to no estimable post cell still raised
    # its cohort's overall weight on non-tau_omega paths).
    treated_positions_by_cohort: Dict[Any, np.ndarray] = {}
    for g in treated_cohorts:
        positions = np.zeros(len(all_units), dtype=bool)
        for u in cohort_by_unit.index[cohort_by_unit == g]:
            positions[unit_to_index[u]] = True
        treated_positions_by_cohort[g] = positions

    def lone_side_of(keys: List[CellKey]) -> Optional[LoneSide]:
        if not judge_sides:
            return None
        sample = cell_members[keys[0]]
        if classical and all(np.array_equal(sample, cell_members[key]) for key in keys):
            # The lone unit is in all cells, but its residual is 0 in each, so only the
            # units of the other arm carry the covariance of the cells. With the same units
            # in every cell it is the right one, with others it is too small.
            return None
        return _lone_side(
            keys,
            cell_members,
            cell_lone_controls,
            treated_positions_by_cohort,
            None if cluster is None else (cluster, global_cluster_ids),
        )

    def withheld(label: Tuple[str, Any], keys: List[CellKey], se: float) -> bool:
        """Whether to withhold this SE of an average of cells; notes it for the warning."""
        lone = lone_side_of(keys) if np.isfinite(se) else None
        if lone is not None:
            lone_sides[label] = lone
        return lone is not None

    contributing_sizes: Dict[Any, int] = {}
    for g in treated_cohorts:
        keys = [
            key
            for key, value in cell_effects.items()
            if key[0] == g and key[1] >= g and np.isfinite(value["att"])
        ]
        if not keys:
            continue
        # Within-cohort CELL-MASS convention (documented deviation from
        # LW 2026 eq. 7.10 on unbalanced panels - see the REGISTRY
        # within-cohort aggregation Note): cells weight by contributing
        # treated mass, the same convention as the WATT(r) event axis
        # (E.1) and the package's Post_avg display; equals the eq. 7.10
        # unit-average estimand on balanced NT designs.
        masses = np.array([cell_effects[key]["n_treated"] for key in keys], dtype=float)
        weights = masses / masses.sum()
        effect = float(np.dot(weights, [cell_effects[key]["att"] for key in keys]))
        influence = _combine_influence(keys, weights, cell_influence, len(all_units))
        mask = np.zeros(len(all_units), dtype=bool)
        for key in keys:
            mask |= cell_members.get(key, False)
        se, t_stat, p_value, conf_int, df_group = _inference_from_influence(
            effect,
            influence,
            estimator.alpha,
            global_cluster_ids,
            df_unclustered=(cell_effects[keys[0]]["df"] if len(keys) == 1 else None),
            contributing_mask=mask,
        )
        if withheld(("cohort", g), keys, se):
            se = np.nan
            t_stat, p_value, conf_int = safe_inference(effect, se, alpha=estimator.alpha)
        contributing_sizes[g] = int((mask & treated_positions_by_cohort[g]).sum())
        cohort_effects[g] = {
            "cohort": g,
            "att": effect,
            "se": se,
            "t_stat": t_stat,
            "p_value": p_value,
            "conf_int": conf_int,
            "n_treated": contributing_sizes[g],
            "n_control": max(cell_effects[key]["n_control"] for key in keys),
            "n_cells": len(keys),
            "df": df_group,
        }
        if influence is not None:
            cohort_influence[g] = influence

    if not cohort_effects:
        message = "No supported post-treatment cohort-time cells were estimable."
        if uncovered:
            message += " " + uncovered_message(owner, uncovered, what="cohort-time cell(s)")
        raise ValueError(message)

    valid_cohorts = list(cohort_effects)
    overall_keys = [
        key
        for key, value in cell_effects.items()
        if key[0] in cohort_effects and key[1] >= key[0] and np.isfinite(value["att"])
    ]
    overall_cluster_mask = np.zeros(len(all_units), dtype=bool)
    for key in overall_keys:
        overall_cluster_mask |= cell_members.get(key, False)
    # Overall masses from treated units CONTRIBUTING to each cohort's
    # estimable post cells (the Registry's contributing-sample rule; raw
    # cohort membership previously weighted non-contributing units in).
    cohort_masses = np.array([contributing_sizes[g] for g in valid_cohorts], dtype=float)
    cohort_weights = cohort_masses / cohort_masses.sum()
    for g, weight in zip(valid_cohorts, cohort_weights):
        cohort_effects[g]["weight"] = float(weight)
    overall_effect = float(
        np.dot(cohort_weights, [cohort_effects[g]["att"] for g in valid_cohorts])
    )
    # LW 2026 (7.16)/(7.18): with never-treated controls, regression
    # adjustment and no covariates, the overall estimand is tau_omega --
    # the coefficient on D in the composite-outcome cross-sectional
    # regression, which averages each unit's transformed outcome over its
    # OBSERVED post periods. The composite is defined for the plain
    # demean/detrend transforms only (the q variants have no seasonal
    # composite; their overall is the cohort-mass-weighted average of
    # seasonal cohort ATTs).
    tau_omega_config = (
        estimator.control_group == "never_treated"
        and estimator.estimation_method == "reg"
        and not controls
        and estimator.rolling in ("demean", "detrend")
    )
    use_composite = tau_omega_config and estimator.vcov_type == "classical" and cluster is None
    # Complete-case resolution: the composite is computed ONCE for every
    # tau_omega-eligible configuration. With ZERO complete-case drops the
    # composite point is reported on BOTH vcov routes (status quo: the
    # classical route pairs it with the composite's own SE, hc1/clustered
    # with the joint-IF SE -- the documented approximation in REGISTRY).
    # With ANY drops, `.att` is the IF-weighted cohort-mass point on ALL
    # routes (the same point under every vcov setting -- a variance
    # selection must never move the point) and the complete-case composite
    # is exposed as the diagnostic `att_tau_omega_complete_case`.
    att_tau_omega_complete_case: Optional[float] = None
    n_composite_treated_dropped = 0
    n_composite_controls_dropped = 0
    composite_is_att = False
    comp_att = comp_se = np.nan
    comp_df = 0
    comp_scale = 0.0
    comp_surviving_sizes: Dict[Any, int] = {}
    if tau_omega_config:
        (
            comp_att,
            comp_se,
            comp_df,
            n_composite_treated_dropped,
            n_composite_controls_dropped,
            comp_scale,
            comp_surviving_sizes,
        ) = estimator._composite_regression_aggregation(df, outcome, unit, time, cohort)
        composite_drops = n_composite_treated_dropped + n_composite_controls_dropped
        if composite_drops == 0 and np.isfinite(comp_att):
            composite_is_att = True
        else:
            att_tau_omega_complete_case = float(comp_att) if np.isfinite(comp_att) else None
            diagnostic = (
                "The complete-case composite is available as `att_tau_omega_complete_case`."
                if att_tau_omega_complete_case is not None
                else "The complete-case composite cannot be estimated."
            )
            warnings.warn(
                "LWDiD: the tau_omega composite required complete-case "
                f"drops ({n_composite_treated_dropped} treated, "
                f"{n_composite_controls_dropped} control unit(s)) on this "
                "unbalanced panel, so `.att` reports the influence-weighted "
                "cohort-mass point (identical under every vcov setting) "
                f"instead of tau_omega. {diagnostic} See "
                "docs/methodology/REGISTRY.md (LWDiD).",
                UserWarning,
                stacklevel=2,
            )
    if tau_omega_config and not composite_is_att and comp_surviving_sizes:
        # DROPS route: the Registry complete-case rule fixes cohort masses
        # on the SURVIVING treated sample (round-12 review: the raw masses
        # still weighted dropped treated units into `.att` and its
        # combined influence function).
        surviving_masses = np.array(
            [comp_surviving_sizes.get(g, 0) for g in valid_cohorts], dtype=float
        )
        if surviving_masses.sum() > 0:
            cohort_weights = surviving_masses / surviving_masses.sum()
            for g, weight in zip(valid_cohorts, cohort_weights):
                cohort_effects[g]["weight"] = float(weight)
            overall_effect = float(
                np.dot(cohort_weights, [cohort_effects[g]["att"] for g in valid_cohorts])
            )
    if composite_is_att:
        overall_effect = float(comp_att)
    if use_composite and composite_is_att:
        overall_se = _guard_standard_error(overall_effect, comp_se, scale=comp_scale)
        overall_df = comp_df
        inference_basis = "composite_regression"
    else:
        overall_influence = None
        missing = [g for g in valid_cohorts if g not in cohort_influence]
        if not missing:
            overall_influence = sum(
                float(weight) * cohort_influence[g]
                for g, weight in zip(valid_cohorts, cohort_weights)
            )
        overall_se, _, _, _, overall_df = _inference_from_influence(
            overall_effect,
            overall_influence,
            estimator.alpha,
            global_cluster_ids,
            df_unclustered=(
                cell_effects[overall_keys[0]]["df"] if len(overall_keys) == 1 else None
            ),
            contributing_mask=overall_cluster_mask,
        )
        if overall_influence is not None:
            inference_basis = "joint_influence_function"
        elif estimator.estimation_method == "psm":
            inference_basis = "unavailable_matching"
            warnings.warn(
                "LWDiD: propensity-score matching has no influence-function "
                "representation, so cohort effects cannot be combined without "
                "assuming independence. Overall inference is reported as NaN; "
                "use estimation_method='dr' for a doubly robust alternative "
                "with valid joint inference.",
                UserWarning,
                stacklevel=2,
            )
        else:
            inference_basis = "unavailable_degenerate_cells"
            listed = ", ".join(str(g) for g in missing)
            warnings.warn(
                f"LWDiD: cohort(s) {listed} contain cohort-time cells with a "
                "degenerate or non-finite standard error, so no joint influence "
                "function is available. Overall inference is reported as NaN.",
                UserWarning,
                stacklevel=2,
            )
    one_regression = inference_basis == "composite_regression"  # not an average of cells
    if not one_regression and withheld(("overall", None), overall_keys, overall_se):
        overall_se = np.nan
    overall_t, overall_p, overall_ci = safe_inference(
        overall_effect, overall_se, alpha=estimator.alpha, df=overall_df
    )

    event_effects: Dict[int, Dict[str, Any]] = {}
    event_influence: Dict[int, np.ndarray] = {}
    for relative_time in sorted({value["relative_time"] for value in cell_effects.values()}):
        keys = [
            key
            for key, value in cell_effects.items()
            if value["relative_time"] == relative_time and np.isfinite(value["att"])
        ]
        if not keys:
            continue
        masses = np.array([cell_effects[key]["n_treated"] for key in keys], dtype=float)
        weights = masses / masses.sum()
        effect = float(np.dot(weights, [cell_effects[key]["att"] for key in keys]))
        influence = _combine_influence(keys, weights, cell_influence, len(all_units))
        mask = np.zeros(len(all_units), dtype=bool)
        for key in keys:
            mask |= cell_members.get(key, False)
        se, t_stat, p_value, conf_int, df_event = _inference_from_influence(
            effect,
            influence,
            estimator.alpha,
            global_cluster_ids,
            df_unclustered=(cell_effects[keys[0]]["df"] if len(keys) == 1 else None),
            contributing_mask=mask,
        )
        if withheld(("event", int(relative_time)), keys, se):
            se = np.nan
            t_stat, p_value, conf_int = safe_inference(effect, se, alpha=estimator.alpha)
        event_effects[int(relative_time)] = {
            "effect": effect,
            "se": se,
            "t_stat": t_stat,
            "p_value": p_value,
            "conf_int": conf_int,
            "n_treated": int(masses.sum()),
            "n_cells": len(keys),
            "df": df_event,
        }
        if influence is not None and np.isfinite(se):
            # Round-16 review: storing a degenerate-influence column
            # (NaN-inference row) exposed a 0.0 covariance diagonal for a
            # row whose se/t/p/CI are all NaN. Matches the common-timing
            # guard (influence is not None AND finite se).
            event_influence[int(relative_time)] = influence

    (
        event_vcov,
        event_vcov_index,
        cband_method,
        cband_crit_value,
        cband_n_bootstrap,
    ) = compute_event_study_bands(estimator, event_effects, event_influence, global_cluster_ids)

    # Sample metadata describes the CELL-ESTIMATION sample: units actually
    # contributing to at least one estimated cell (campaign finding: the
    # previous counts covered every input unit, overstating the sample
    # whenever cell-level drops occurred). Complete-case composite drops
    # are reported separately via n_composite_*_dropped.
    contributing_units_mask = np.zeros(len(all_units), dtype=bool)
    for member_mask in cell_members.values():
        contributing_units_mask |= member_mask
    contributing_index = np.flatnonzero(contributing_units_mask)
    contributing_ids = [all_units[i] for i in contributing_index]
    never_set = set(never_units)
    n_contrib_control = sum(1 for u in contributing_ids if u in never_set)
    # Treated units behind the headline ATT: a unit in the sample only as a control, or only
    # in pre-treatment cells, is not one of them.
    n_contrib_treated = sum(contributing_sizes.values())
    n_contrib = len(contributing_ids)
    if composite_is_att:
        # The composite regression has its own sample, and it is the headline only when it
        # dropped no unit: every never-treated unit is a control in it.
        n_contrib_treated = sum(comp_surviving_sizes.values())
        n_contrib_control = len(never_units)
        n_contrib = n_contrib_treated + n_contrib_control
    result = LWDiDResults(
        att=float(overall_effect),
        se=float(overall_se),
        t_stat=overall_t,
        p_value=overall_p,
        conf_int=overall_ci,
        n_obs=n_contrib,
        n_treated=n_contrib_treated,
        n_control=n_contrib_control,
        rolling=estimator.rolling,
        estimation_method=estimator.estimation_method,
        vcov_type=estimator.vcov_type,
        alpha=estimator.alpha,
        df_inference=overall_df,
        cluster_name=cluster,
        control_group=estimator.control_group,
        n_bootstrap=estimator.n_bootstrap,
        seed=estimator.seed,
        pscore_trim=(
            estimator.pscore_trim if estimator.estimation_method in ("ipw", "dr", "psm") else None
        ),
        psm_config=(
            {
                "pscore_trim": estimator.pscore_trim,
                "n_neighbors": estimator.n_neighbors,
                "caliper": estimator.caliper,
                "with_replacement": estimator.with_replacement,
            }
            if estimator.estimation_method == "psm"
            else None
        ),
        n_clusters=(
            len(np.unique(global_cluster_ids[overall_cluster_mask]))
            if global_cluster_ids is not None
            else None
        ),
        cohort_effects=cohort_effects,
        cohort_time_effects=cell_effects,
        inference_basis=inference_basis,
        att_tau_omega_complete_case=att_tau_omega_complete_case,
        n_composite_treated_dropped=n_composite_treated_dropped,
        n_composite_controls_dropped=n_composite_controls_dropped,
        event_study_effects=event_effects,
        event_study_vcov=event_vcov,
        event_study_vcov_index=event_vcov_index,
        event_study_df={
            label: value["df"]
            for label, value in event_effects.items()
            if value.get("df") is not None
        },
        reference_periods=reference_periods,
        cband_method=cband_method,
        cband_crit_value=cband_crit_value,
        cband_n_bootstrap=cband_n_bootstrap,
    )
    order = {"overall": 0, "cohort": 1, "event": 2, "cell": 3}
    names = {"overall": "the overall ATT", "cohort": "cohort {}", "event": "event time {}"}
    lone_sides = dict(sorted(lone_sides.items(), key=lambda item: order[item[0][0]]))
    warn_lone_sides(
        "LWDiD",
        lone_sides,
        {
            (kind, key): (
                f"ATT(g={key[0]}, t={key[1]})" if kind == "cell" else names[kind].format(key)
            )
            for kind, key in lone_sides
        },
        advice=(
            " With vcov_type='classical', an average over several cohort-time cells needs the "
            "same units in all of them. control_group='never_treated' gets the overall ATT "
            "from one regression instead (rolling='demean' or 'detrend', no covariates), if no "
            "unit has to be dropped from it."
            if classical
            else None
        ),
    )
    # Also when the SE was NaN already and nothing was warned about: simulate_power() needs it
    lone_overall = None if one_regression else lone_side_of(overall_keys)
    if lone_overall is not None:
        result._headline_se_withheld = True
        result._inference_withheld_reason = lone_overall.reason
    return result
