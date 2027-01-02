"""
Continuous Difference-in-Differences estimator.

Implements Callaway, Goodman-Bacon & Sant'Anna (2024),
"Difference-in-Differences with a Continuous Treatment" (NBER WP 32117).

Estimates dose-response curves ATT(d) and ACRT(d), as well as summary
parameters ATT^{glob} and ACRT^{glob}, with optional multiplier bootstrap
inference.
"""

import dataclasses
import hashlib
import math
import warnings
from fractions import Fraction
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.special import ndtr

from diff_diff import _input_boundary
from diff_diff._base import BaseEstimator
from diff_diff._dr_scores import (
    _LOGIT_PROB_FLOOR,
    _OUTCOME_SOLVE_COND,
    _normal_equation_score,
    drdid_panel_inf_func,
)
from diff_diff.aggregation import AggregationKit
from diff_diff.bootstrap_utils import (
    compute_bootstrap_pvalue,
    compute_effect_bootstrap_stats,
    generate_bootstrap_weights_batch,
)
from diff_diff.continuous_did_aggregation import (
    _att_glob_influence,
    _cohort_share_influence,
    _ContinuousDiDAggregationMixin,
    _domain_unit_design,
    _DoseRoundingScreen,
    _event_study_influence,
    _missing_error_units,
    _pad_to_design,
    _share_members,
)
from diff_diff.continuous_did_bspline import (
    SATURATED_TOL,
    bspline_derivative_design_matrix,
    bspline_design_matrix,
    build_bspline_basis,
    default_dose_grid,
    saturated_derivative_design_matrix,
    saturated_design_matrix,
    saturated_dose_levels,
)
from diff_diff.continuous_did_results import (
    ContinuousDiDResults,
    DoseResponseCurve,
)
from diff_diff.linalg import _detect_rank_deficiency, solve_logit, solve_ols
from diff_diff.staggered import select_base_period
from diff_diff.survey import (
    _copy_layout,
    _replicate_center,
    _replicate_scale_of_weights,
    _replicate_term_factors,
    _resolve_survey_for_fit,
    _validate_unit_constant_survey,
    _warn_lonely_implicit_psu,
    build_unit_first_row_index,
    compute_survey_if_variance,
)
from diff_diff.utils import (
    ROUNDING_SE_RTOL,
    outcome_scale,
    safe_inference,
    validate_anticipation,
    validate_n_bootstrap,
    validate_pscore_trim,
)

if TYPE_CHECKING:
    from diff_diff.survey import ResolvedSurveyDesign, SurveyDesign


__all__ = ["ContinuousDiD", "ContinuousDiDResults", "DoseResponseCurve"]


#: Pruned per-cell payload keys the post-fit event-study recompute reads.
#: Exactly the ``_bootstrap_info`` subset
#: ``_event_study_influence`` consumes - the K-dimensional spline
#: machinery (bread_root, ee_treated, Psi_eval, dPsi_*, beta_pred) is
#: deliberately NOT retained and dies with fit(). ``w_treated``/
#: ``w_control``/``w_treated_arr`` are copied only when present because
#: the consumer's survey-mass branch keys on ``"w_treated" in b_info``.
_ES_PAYLOAD_KEYS = (
    "treated_indices",
    "control_indices",
    "n_treated",
    "n_control",
    "att_glob",
    "mu_0",
    "delta_y_treated",
    "ee_control",
    "w_treated",
    "w_control",
    "w_treated_arr",
    "control_variance_unidentified",
    "treated_variance_unidentified",
    "treated_mean_unidentified",
    "missing_error_es_units",
    "missing_error_es_load",
    "missing_error_es_unidentified",
    "covariate_es_unidentified",
)

#: Leverage at or above this marks a control the covariate outcome regression
#: fits exactly (its residual, and so its variance contribution, is zero).
_EXACT_FIT_LEVERAGE = 1.0 - 1e-8
#: Singular values at or below this fraction of the largest are dropped by the
#: dose solve (``_equilibrated_lstsq``'s gelsd ``cond``, and the Rust SVD).
_SOLVER_COND = _OUTCOME_SOLVE_COND
#: A dropped covariate column within this relative distance of a combination of
#: the kept ones is a duplicate (Note #17). Recomputing a covariate (units,
#: standardizing, sums) costs well under this; a float32 copy is about 6e-8 away.
_DUPLICATE_TOL = 1e-12
#: Residual degrees of freedom a pool needs before it estimates the error
#: scale of an exactly fitted treated unit (REGISTRY ContinuousDiD Note #14).
_MIN_ERROR_DF = 20.0
#: The same between sampling units, where some hold several of the pool's units
#: (REGISTRY ContinuousDiD Note #20).
_MIN_BETWEEN_DF = 10.0
# Replicate columns compared per block by the replicate-cluster check.
_REP_CHECK_BLOCK = 16


def _native(v: Any) -> Any:
    """Return a NumPy scalar as the matching Python scalar (for messages)."""
    return v.item() if hasattr(v, "item") else v


def _control_design_info(
    unit_resolved: Optional["ResolvedSurveyDesign"],
) -> Optional[Dict[str, Any]]:
    """Unit-level PSU ids and known-zero-variance flags for the control rule.

    A unit is "known zero" when its stratum's design variance is zero by
    contract: a singleton-PSU stratum under ``lonely_psu="certainty"``, or a
    full-census stratum (``n_psu / fpc >= 1``). The classification mirrors the
    branch order of ``survey._compute_stratified_psu_meat`` (singleton strata
    before the FPC check; the unstratified branch needs two PSUs) and counts
    PSUs (the copies of the units, under frequency weights without a PSU) over ALL
    units of the unit-level design, zero-weight subpopulation units included, as
    the variance code does. Returns None without a survey
    design. A replicate-weight design has no PSU ids; it returns instead
    references to the replicate weights (no copy), whether they are combined
    with the full-sample weights, and the mask of replicate columns that enter
    ``compute_replicate_if_variance`` (a column with no positive weight gives
    no replicate estimate; a JK1/JKn column with scale 0, or a default-scale
    JKn column alone in its replicate stratum, adds nothing), so the
    cell rule can detect controls that every contributing replicate keeps or
    drops together.
    """
    if unit_resolved is None:
        return None
    n = len(unit_resolved.weights)
    if unit_resolved.uses_replicate_variance:
        rep = unit_resolved.replicate_weights
        assert rep is not None
        active = np.max(rep, axis=0) > 0
        rscales = unit_resolved.replicate_rscales
        if rscales is not None and unit_resolved.replicate_method in ("JK1", "JKn"):
            active &= np.asarray(rscales) > 0
        rep_strata = unit_resolved.replicate_strata
        if rscales is None and unit_resolved.replicate_method == "JKn" and rep_strata is not None:
            # Default JKn weights a replicate stratum by (n_h - 1) / n_h, which
            # is 0 for a stratum with a single replicate column.
            labels, counts = np.unique(np.asarray(rep_strata), return_counts=True)
            n_h = dict(zip(labels.tolist(), counts.tolist()))
            active &= np.array([n_h[h] > 1 for h in np.asarray(rep_strata).tolist()])
        return {
            "psu": None,
            "known_zero": np.zeros(n, dtype=bool),
            "rep_weights": rep,
            "rep_full_weights": unit_resolved.weights,
            "rep_combined": bool(unit_resolved.combined_weights),
            "rep_active": active,
            "weight_type": unit_resolved.weight_type,
            "weights_only": False,
            "copies": None,
            "root": _DesignRoot(unit_resolved, active),
        }
    strata = unit_resolved.strata
    psu = unit_resolved.psu
    fpc = unit_resolved.fpc
    copies = unit_resolved.psu_copies
    known_zero = np.zeros(n, dtype=bool)
    if copies is not None:  # each copy of a unit is a PSU
        layout = _copy_layout(unit_resolved)
        zero = (layout.n_h >= 2) & (layout.fraction >= 1)
        if layout.stratified and layout.lonely_psu == "certainty":
            zero |= layout.n_h == 1
        known_zero = zero[layout.psu_stratum[layout.psu_codes]]
    elif strata is None and psu is None:
        if fpc is not None and n >= float(fpc[0]):
            known_zero[:] = True
    elif strata is None:
        assert psu is not None
        n_psu = len(np.unique(psu))
        if n_psu >= 2 and fpc is not None and n_psu >= float(fpc[0]):
            known_zero[:] = True
    else:
        for h in np.unique(strata):
            mask_h = strata == h
            n_psu_h = len(np.unique(psu[mask_h])) if psu is not None else int(mask_h.sum())
            if n_psu_h < 2:
                if unit_resolved.lonely_psu == "certainty":
                    known_zero[mask_h] = True
                continue
            if fpc is not None and n_psu_h >= float(fpc[mask_h][0]):
                known_zero[mask_h] = True
    return {
        "psu": psu,
        "known_zero": known_zero,
        "weight_type": unit_resolved.weight_type,
        # Such designs get the leverage correction (Note #18), others the
        # missing design variance (Note #20).
        "weights_only": strata is None and psu is None and fpc is None,
        # By unit, how many PSUs it stands for (frequency weights without a PSU)
        "copies": copies,
        "root": _DesignRoot(unit_resolved),
    }


# Rounding allowance, in ulps, when replicate ratios are compared for equality.
_REP_RATIO_ULPS = 64
# Numbers held at once while a design's variance is summed.
_DESIGN_BLOCK = 2**24
#: A side of a cell with at most this share of its weight outside one sampling unit
#: rests on that unit alone (REGISTRY ContinuousDiD Note #21).
_SIDE_LOST = 1e-9


class _DesignRoot:
    """A matrix ``R`` with ``|R s|^2`` the design variance of unit scores ``s``.

    The same quadratic form as ``compute_survey_if_variance`` (PSU totals centred
    within strata, FPC, ``lonely_psu``) or ``compute_replicate_if_variance`` (the
    centred and scaled replicate ratios), over all units of the variance design.
    Under frequency weights without a PSU a unit is ``c`` PSUs, its copies, each with the
    score ``s_i / c``. Their rows are equal, so one row per unit carries ``sqrt(c)``.
    Built when first used: most fits need it for no cohort. REGISTRY
    ContinuousDiD Note #20.
    """

    def __init__(self, resolved: "ResolvedSurveyDesign", active: Optional[np.ndarray] = None):
        self._resolved = resolved
        self._active = active  # the contributing replicate columns
        self._layout: Optional[Dict[str, Any]] = None
        self._codes: Optional[np.ndarray] = None

    def _taylor(self) -> Dict[str, Any]:
        if self._layout is None:
            d = self._resolved
            n = len(d.weights)
            strata = np.zeros(n, dtype=int)
            if d.strata is not None:
                strata = np.unique(d.strata, return_inverse=True)[1]
            codes = np.arange(n)
            if d.psu is not None:
                # A PSU label repeated in another stratum is another PSU.
                labels = pd.factorize(np.asarray(d.psu))[0]
                codes = pd.factorize(strata * (int(labels.max()) + 1) + labels)[0]
            _, first = np.unique(codes, return_index=True)
            of_psu = strata[first]
            copies = np.ones(len(first)) if d.psu_copies is None else d.psu_copies[first]
            n_h = np.bincount(of_psu, weights=copies)
            size = np.full(len(n_h), np.inf)
            if d.fpc is not None:
                size = np.asarray(d.fpc, dtype=float)[np.unique(strata, return_index=True)[1]]
            # The variance code rejects a population below the sample.
            # A stratum without copies may have any size, also 0.
            share = np.where(size >= n_h, n_h / np.where(size > 0, size, 1.0), 0.0)
            factor = np.where(n_h > 1, (1.0 - share) * n_h / np.maximum(n_h - 1, 1), 0.0)
            single = (n_h == 1) & (d.strata is not None and d.lonely_psu == "adjust")
            self._layout = {
                "codes": codes,
                "stratum": of_psu,
                "n_h": n_h,
                "copies": np.where(copies > 0, copies, 1.0),  # a divisor
                "root": np.sqrt(np.where(single, 1.0, factor))[of_psu] * np.sqrt(copies),
                "single": single[of_psu],
            }
        return self._layout

    @property
    def n_rows(self) -> int:
        if self._resolved.uses_replicate_variance:
            return int(self._resolved.n_replicates)
        return len(self._taylor()["stratum"])

    def _moves(self, idx: np.ndarray) -> np.ndarray:
        """The scaled and centred replicate ratios of the units ``idx`` (one per column).

        Each unit's weights are centred before the scores enter, whatever their
        scale. Taking off a common value first (the full-sample weight with
        ``mse``, else a replicate that counts) leaves exactly 0 for a unit whose
        weight never moves.
        """
        d = self._resolved
        rep = d.replicate_weights
        assert rep is not None
        # A column that is positive only on units of zero full weight is no replicate.
        valid = self._effective()
        if int(valid.sum()) < 2:
            return np.zeros((0, len(idx)))
        factors = _replicate_term_factors(d, valid, d.n_replicates)
        counts = np.all([np.asarray(f) > 0 for f in factors], axis=0)
        weight = d.weights[idx] if d.combined_weights else np.ones(len(idx))
        moves = rep[idx][:, valid].T
        moves = moves - (weight if d.mse else moves[int(np.argmax(counts))])
        moves -= _replicate_center(moves, d, valid, 0.0)
        moves /= weight
        for f in factors:
            moves *= np.sqrt(f)[:, np.newaxis]
        return moves

    def moved(self, idx: np.ndarray) -> np.ndarray:
        """Whether the design gives each of the units ``idx`` any variance."""
        if self._resolved.uses_replicate_variance:
            return np.any(self._moves(idx) != 0, axis=0)
        lay = self._taylor()
        # Under ``adjust`` every unit enters the grand mean of the singleton strata.
        adjusted = bool(lay["single"].any()) and len(lay["stratum"]) > 1
        return adjusted | ((lay["root"] > 0) & ~lay["single"])[lay["codes"][idx]]

    def size(self, idx: np.ndarray) -> float:
        """The largest entry of ``R[:, idx]``, up to a small factor; 0 if all are 0."""
        if self._resolved.uses_replicate_variance:
            return float(np.max(np.abs(self._moves(idx)), initial=0.0))
        if not self.moved(idx).any():
            return 0.0
        lay = self._taylor()
        # At least the entries that a singleton stratum's grand mean gives all units.
        entry = lay["root"] / lay["copies"]
        return max(float(np.max(entry[lay["codes"][idx]])), 1.0 / float(np.sum(lay["n_h"])))

    def rows(self, idx: np.ndarray, X: np.ndarray) -> np.ndarray:
        """``R[:, idx] @ X``: the scores ``X`` of the units ``idx``, others zero."""
        if self._resolved.uses_replicate_variance:
            return self._moves(idx) @ X
        lay = self._taylor()
        n_psu = len(lay["stratum"])
        totals = _group_sums(lay["codes"][idx], X, n_psu)
        return self._centred(totals) * lay["root"][:, np.newaxis]

    def _centred(self, totals: np.ndarray) -> np.ndarray:
        """PSU totals, per copy, less their stratum's mean, or all PSUs' under ``adjust``."""
        lay = self._taylor()
        n_h = np.maximum(lay["n_h"], 1)[:, np.newaxis]
        centre = (_group_sums(lay["stratum"], totals, len(n_h)) / n_h)[lay["stratum"]]
        centre[lay["single"]] = np.sum(totals, axis=0) / np.sum(lay["n_h"])
        return totals / lay["copies"][:, np.newaxis] - centre

    def _effective(self) -> np.ndarray:
        """The replicate columns that give some unit of the sample a weight."""
        rep = self._resolved.replicate_weights
        assert rep is not None
        has_weight = self._resolved.weights > 0
        return np.max(rep, axis=0, where=has_weight[:, np.newaxis], initial=0.0) > 0

    def _contributing(self) -> np.ndarray:
        """The replicate columns that enter the variance: a weight and a positive scale."""
        d = self._resolved
        every = np.ones(d.n_replicates, dtype=bool)
        factors = _replicate_term_factors(d, every, d.n_replicates)
        return self._effective() & np.all([np.asarray(f) > 0 for f in factors], axis=0)

    def changed_totals(self, X: np.ndarray) -> np.ndarray:
        """Column sums of ``X`` in the samples whose spread is the variance.

        ``X`` has one row per unit of the fit and carries the full weights. Taylor
        designs: one row per PSU, which is left out while the other PSUs of its stratum
        take its weight (under ``adjust`` a PSU alone in its stratum is replaced by the
        average PSU). A unit of several copies loses one of them. Replicate designs:
        one row per contributing replicate.
        """
        d = self._resolved
        if d.uses_replicate_variance:
            rep = d.replicate_weights
            assert rep is not None
            if d.combined_weights:
                w = d.weights[: len(X), np.newaxis]
                X = np.divide(X, w, out=np.zeros_like(X), where=w > 0)
            return (rep[: len(X)].T @ X)[self._contributing()]
        lay = self._taylor()
        totals = _group_sums(lay["codes"][: len(X)], X, len(lay["stratum"]))
        n_h = lay["n_h"][lay["stratum"]]
        step = np.where(n_h > 1, n_h / np.maximum(n_h - 1, 1), 1.0)
        return np.sum(X, axis=0) - step[:, np.newaxis] * self._centred(totals)

    def contrast_rows(self, C: np.ndarray) -> np.ndarray:
        """Rows whose sum of squares is the variance, from the changes of the targets.

        ``C`` holds, per row of ``changed_totals``, the target in that sample less its
        full-sample value. For a target linear in the totals these are the rows of
        ``rows``. A PSU the design treats as fixed adds nothing, whatever its change.
        """
        d = self._resolved
        if d.uses_replicate_variance:
            valid = self._contributing()
            if not len(C):
                return C
            C = C - _replicate_center(C, d, valid, 0.0)
            for f in _replicate_term_factors(d, valid, d.n_replicates):
                C = C * np.sqrt(f)[:, np.newaxis]
            return C
        lay = self._taylor()
        n_h = lay["n_h"][lay["stratum"]]
        size = lay["root"] * np.where(n_h > 1, (n_h - 1) / np.maximum(n_h, 1), 1.0)
        return np.where(size[:, np.newaxis] > 0, -size[:, np.newaxis] * C, 0.0)

    def counting_rows(self) -> np.ndarray:
        """Which rows of ``changed_totals`` enter the variance: not those of fixed PSUs."""
        if self._resolved.uses_replicate_variance:
            return np.ones(int(self._contributing().sum()), dtype=bool)
        return self._taylor()["root"] > 0

    def sampling_units(self) -> np.ndarray:
        """A code per unit, equal for units that are always sampled together.

        The PSU, or the unit with all its copies: these do not show how a side of a
        cell varies. For replicate weights, the units with the same ratios on every
        contributing column, up to rounding: per column the ratios are sorted and
        a new group starts where the gap is above that rounding, so the grouping
        does not depend on the order of the units.
        """
        if self._codes is None:
            d = self._resolved
            if not d.uses_replicate_variance:
                self._codes = self._taylor()["codes"]
                return self._codes
            rep = d.replicate_weights
            assert rep is not None and self._active is not None
            pos = np.flatnonzero(d.weights > 0)
            codes = np.zeros(len(pos), dtype=np.int64)
            for j in np.flatnonzero(self._active):
                ratio = rep[pos, j] / d.weights[pos] if d.combined_weights else rep[pos, j]
                inverse, values = pd.factorize(ratio)
                order = np.argsort(values)
                gap = np.diff(values[order]) > _REP_RATIO_ULPS * np.spacing(np.max(np.abs(ratio)))
                group = np.empty(len(values), dtype=np.int64)
                group[order] = np.r_[0, np.cumsum(gap)]
                codes = pd.factorize(codes * (int(group.max()) + 1) + group[inverse])[0]
            self._codes = np.full(len(d.weights), -1, dtype=np.int64)
            self._codes[pos] = codes
        return self._codes


def _group_sums(codes: np.ndarray, X: np.ndarray, n_groups: int) -> np.ndarray:
    """Column sums of ``X`` per group, as an ``n_groups x k`` matrix."""
    n = len(codes)
    member = sparse.csr_matrix((np.ones(n), (codes, np.arange(n))), shape=(n_groups, n))
    return np.asarray(member @ X)


def _column_norms(rows: np.ndarray) -> np.ndarray:
    """Euclidean norm of each column, NaN where an entry is not finite."""
    top = np.max(np.abs(rows), axis=0, initial=0.0)
    ok = np.isfinite(top)
    unit = np.where(ok & (top > 0), top, 1.0)
    with np.errstate(invalid="ignore"):
        return np.where(ok, unit * np.linalg.norm(rows / unit, axis=0), np.nan)


def _rests_on_one_unit(design: Dict[str, Any], idx: np.ndarray, w: np.ndarray) -> bool:
    """Whether the units ``idx`` have no weight to speak of without one sampling unit.

    ``w`` are their (positive) weights. A sampling unit the design treats as fixed (a
    certainty or census stratum) is never left out. For replicate weights only units
    that all move together count here; ``_jackknife_means`` checks each replicate.
    """
    if len(idx) == 0 or bool(np.all(design["known_zero"][idx])):
        return False
    if _shares_one_sampling_unit(design, idx):
        return True
    if design.get("rep_weights") is not None:
        return False
    codes = pd.factorize(design["root"].sampling_units()[idx])[0]
    mass = np.bincount(codes, weights=w)
    top = int(np.argmax(mass))
    if bool(np.all(design["known_zero"][idx[codes == top]])):
        return False
    # Summed without the largest unit: a difference of totals would only be rounding.
    return float(np.sum(w[codes != top])) <= _SIDE_LOST * float(mass[top])


def _jackknife_means(
    design: Dict[str, Any],
    gt_results: Dict[Tuple, Dict],
    infos: Dict[Tuple, Dict],
    cell_weights: Dict[Tuple, float],
    unit_cohorts: np.ndarray,
    unit_weights: np.ndarray,
) -> Optional[Dict[str, Any]]:
    """Jackknife standard errors of the overall ATT and the event-study bins.

    Each is an average of treated minus control means, by cohort mass. It is computed
    again in every sample of ``_DesignRoot.changed_totals``: without one PSU, or under
    one replicate. Unlike the linear score, this counts the whole move of a mean that
    rests mostly on one PSU. Doses play no part. REGISTRY ContinuousDiD Note #21.

    Returns ``overall`` and ``event_study`` (by relative period), NaN where a
    contributing replicate leaves out a side of a cell; ``lost``, those cells with the
    number of such replicates for the treated and the control side;
    ``control_excess``, per cohort of the overall ATT the change of its average control
    mean in each sample beyond the linear one; ``mass`` and ``changed_mass``, each
    cohort's weight in the full sample and in each of the others; and ``kept``, the total
    weight of each replicate relative to the full one (None without replicates).
    ``None`` in place of it all (which tests and benchmarks patch in) leaves the linear
    standard errors in place.
    """
    root = design["root"]
    n = len(unit_cohorts)
    cohorts = list(dict.fromkeys(g for g, _ in gt_results))
    member = np.column_stack([np.where(unit_cohorts == g, unit_weights, 0.0) for g in cohorts])
    mass = dict(zip(cohorts, member.sum(axis=0)))
    changed_mass = dict(zip(cohorts, root.changed_totals(member).T))
    n_rows = len(changed_mass[cohorts[0]])
    kept = None
    if design.get("rep_weights") is not None:
        # Each replicate's total weight relative to the full one: a side is lost when it
        # has no weight next to the rest of its own replicate, whatever the column's scale.
        kept = root.changed_totals(unit_weights[:, np.newaxis])[:, 0] / np.sum(unit_weights)

    change: Dict[Tuple, np.ndarray] = {}
    lost: Dict[Tuple, Tuple[int, int]] = {}
    excess: Dict[Any, np.ndarray] = {}
    # Four columns per cell, and a few arrays of that size at once.
    step = max(1, _DESIGN_BLOCK // (16 * max(n, n_rows, 1)))
    for g in cohorts:
        own = [
            gt
            for gt, r in gt_results.items()
            if gt[0] == g and infos.get(gt) and not r.get("_is_reference_cell", False)
        ]
        in_overall = [gt for gt in own if cell_weights.get(gt, 0.0) > 0]
        for start in range(0, len(own), step):
            block = own[start : start + step]
            X = np.zeros((n, 4 * len(block)))
            for k, gt in enumerate(block):
                info = infos[gt]
                treated, control = info["treated_indices"], info["control_indices"]
                w_t = info["w_treated_arr"]
                X[treated, 4 * k] = w_t * (
                    info["delta_y_treated"] - info["att_glob"] - info["mu_0"]
                )
                X[treated, 4 * k + 1] = w_t
                X[control, 4 * k + 2] = info["ee_control"]
                X[control, 4 * k + 3] = info["w_control_arr"]
            T = root.changed_totals(X)
            for k, gt in enumerate(block):
                s_t, w_t, s_c, w_c = T[:, 4 * k : 4 * k + 4].T
                full_t, full_c = infos[gt]["w_treated"], infos[gt]["w_control"]
                with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                    control_change = s_c / w_c
                    change[gt] = s_t / w_t - control_change
                    if gt in in_overall:
                        part = (control_change - s_c / full_c) / len(in_overall)
                        excess[g] = excess.get(g, 0.0) + part
                if kept is not None:
                    gone = (
                        int(np.sum(w_t <= _SIDE_LOST * kept * full_t)),
                        int(np.sum(w_c <= _SIDE_LOST * kept * full_c)),
                    )
                    if any(gone):
                        lost[gt] = gone

    still = np.zeros(n_rows)

    def standard_error(cells: Dict[Any, List[Tuple]]) -> float:
        """Of the average, by mass, of each cohort's equal-weight mean over its cells."""
        if any(gt in lost for own in cells.values() for gt in own):
            return float("nan")
        level = {
            g: float(np.mean([gt_results[gt]["att_glob"] for gt in own]))
            for g, own in cells.items()
        }
        # Relative to one cohort, so that equal cohorts leave no rounding.
        base = level[next(iter(cells))]
        total = sum(mass[g] for g in cells)
        contrast = np.zeros(n_rows)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            changed_total = np.sum([changed_mass[g] for g in cells], axis=0)
            for g, own in cells.items():
                share = changed_mass[g] / changed_total
                moved = np.mean([change.get(gt, still) for gt in own], axis=0)
                contrast += share * moved + (share - mass[g] / total) * (level[g] - base)
            return float(_column_norms(root.contrast_rows(contrast[:, np.newaxis]))[0])

    overall: Dict[Any, List[Tuple]] = {}
    for gt, w in cell_weights.items():
        if w > 0:
            overall.setdefault(gt[0], []).append(gt)
    bins: Dict[Any, Dict[Any, List[Tuple]]] = {}
    for gt in gt_results:
        if mass[gt[0]] > 0:
            bins.setdefault(gt[1] - gt[0], {})[gt[0]] = [gt]
    return {
        "overall": standard_error(overall) if overall else float("nan"),
        "event_study": {e: standard_error(cells) for e, cells in bins.items()},
        "lost": lost,
        "control_excess": excess,
        "mass": mass,
        "changed_mass": changed_mass,
        "kept": kept,
    }


def _error_components(
    basis: np.ndarray, sw: np.ndarray, v: np.ndarray, codes: np.ndarray, resid: np.ndarray
) -> Tuple[float, float, float, bool]:
    """``sigma^2`` and ``tau^2`` of errors ``sigma^2 V + tau^2 Z Z'``, and between-unit df.

    ``resid`` is ``M e`` with ``M = I - F^{-1/2} U U' F^{1/2}`` (``basis`` ``U``,
    ``sw`` the root of the fit weights ``F``), ``v`` the diagonal of ``V`` and
    ``Z`` the membership of the sampling units ``codes``. The total and the
    within-sampling-unit sum of squares, weighted by ``1 / v``, are set equal to
    their expectations under that ``M``. A negative component is set to 0 and the
    other taken from the total; ``tau^2`` is left out when no two units share a
    sampling unit, where ``sigma^2`` covers both. The third value is the trace of
    the between-unit part of ``M``. The fourth is False when units do share one but
    the two equations are not distinct, so that nothing estimates ``tau^2``. REGISTRY ContinuousDiD Note #20.
    """
    n, k = basis.shape
    codes = pd.factorize(codes)[0]
    n_groups = int(codes.max()) + 1
    root = 1.0 / np.sqrt(v)
    # In the scale where V is the identity, M = I - G Q'.
    G, Q = basis * (root / sw)[:, np.newaxis], basis * (sw / root)[:, np.newaxis]
    y = root * resid
    mass = np.bincount(codes, weights=root**2)
    share = root / mass[codes]

    def within(X: np.ndarray) -> np.ndarray:
        """``X`` less its projection on the sampling units (columns of ``Z``)."""
        return (
            X - share[:, np.newaxis] * _group_sums(codes, root[:, np.newaxis] * X, n_groups)[codes]
        )

    GG, QQ = G.T @ G, Q.T @ Q
    total = float(y @ y)
    of_total = n - 2.0 * k + float(np.sum(GG * QQ))
    E = _group_sums(codes, root[:, np.newaxis] * G, n_groups)
    C = _group_sums(codes, root[:, np.newaxis] * Q, n_groups)
    df_between = n_groups - float(np.sum(E * C / mass[:, np.newaxis]))
    if of_total <= 1e-9 * n:
        return 0.0, 0.0, df_between, n_groups == n
    alone = total / of_total
    if n_groups == n:
        return alone, 0.0, df_between, True
    CC = C.T @ C
    Gw = within(G)
    GGw = Gw.T @ Gw
    inside = float(np.sum(within(y[:, np.newaxis]) ** 2))
    a = np.array(
        [
            [of_total, float(np.sum(mass)) - 2.0 * float(np.sum(E * C)) + float(np.sum(GG * CC))],
            [
                n - n_groups - 2.0 * float(np.sum(Gw * Q)) + float(np.sum(GGw * QQ)),
                np.sum(GGw * CC),
            ],
        ]
    )
    size = np.linalg.norm(a, axis=0)
    if size[1] <= 1e-9 * float(np.sum(mass)):
        return alone, 0.0, df_between, False
    sv = np.linalg.svd(a / size, compute_uv=False)
    if sv[1] <= 1e-8 * sv[0]:
        return alone, 0.0, df_between, False
    sigma2, tau2 = np.linalg.solve(a / size, [total, inside]) / size
    if tau2 < 0:
        return alone, 0.0, df_between, True
    if sigma2 < 0:
        return 0.0, total / a[0, 1], df_between, True
    return float(sigma2), float(tau2), df_between, True


def _design_missing_variance(
    design: Dict[str, Any], infos: List[Dict[str, Any]], weights: List[float]
) -> Dict[str, Any]:
    """Design variance the raw dose-fit residuals of one cohort leave out.

    ``infos`` are the cohort's post cells and ``weights`` their aggregation
    weights. The cells share one dose fit, so the cohort's scores are those of a
    single regression on its averaged outcome changes, with residuals ``r = M e``.
    The design variance is a quadratic form ``s'As`` in the scores. For errors of
    variance ``Omega`` (``_error_components``) the raw residuals miss, for the fit's
    directions ``k`` and ``l``, ``B_kl = tr(A_kl (Omega - M Omega M'))``, ``A_kl``
    being ``A`` scaled by the two loadings.

    Returns ``rows``, whose cross-product is the variance to add per target column
    (as ``_missing_error_terms``), and for the units the fit reproduces exactly
    ``exact_units`` and ``exact_doses``, ``exempt`` (True where the design gives the
    unit's error no variance). ``withheld``: some are not exempt and the error
    variance cannot be estimated, or nothing estimates the variance of a shock that
    units of a sampling unit share (``no_shock``). REGISTRY ContinuousDiD Note #20.
    """
    first = infos[0]["design_fit"]
    root, weight_type = design["root"], design["weight_type"]
    precision = weight_type in ("aweight", "fweight")
    codes = root.sampling_units()
    share = np.asarray(weights, dtype=float) / np.sum(weights)

    w_all = infos[0].get("w_treated_arr")
    w_all = np.ones(infos[0]["n_treated"]) if w_all is None else w_all
    pos = w_all > 0
    w, units = w_all[pos], infos[0]["treated_indices"][pos]
    op = first["op"]
    U, sw = op["basis"][pos], np.sqrt(w)
    v = 1.0 / w if precision else np.ones(len(w))
    resid = np.asarray(sum(c * i["design_fit"]["residuals"][pos] for c, i in zip(share, infos)))

    def pool(
        basis: np.ndarray, weight: np.ndarray, who: np.ndarray, r: np.ndarray
    ) -> Tuple[float, float, bool, bool]:
        """Error components, whether the pool has the df for them, and whether it
        tells the shared shock from the unit noise."""
        rows = np.ones(len(r), dtype=bool)
        if design["copies"] is not None:  # each copy is a PSU and a residual: no shared shock
            norm, den, df, _ = _error_pool(basis, r, weight, weight, rows, "fweight")
            return (norm**2 / den if den > 0 else 0.0), 0.0, _enough_df(df), True
        # In a named PSU a frequency-weighted unit is one residual of variance sigma^2 / w.
        kind = "aweight" if precision else weight_type
        df = _error_pool(basis, r, weight, weight, rows, kind)[2]
        var = 1.0 / weight if precision else np.ones(len(r))
        sigma2, tau2, between, told = _error_components(basis, np.sqrt(weight), var, codes[who], r)
        grouped = len(np.unique(codes[who])) < len(who)
        enough = _enough_df(df) and (not grouped or _enough_df(between, _MIN_BETWEEN_DF))
        return sigma2, tau2, enough, told

    # Relative to the largest residual, so that no square over- or underflows.
    dev: Optional[np.ndarray] = None
    top = float(np.max(np.abs(resid), initial=0.0))
    sigma2, tau2, enough, told = pool(U, w, units, resid / (top or 1.0))
    if not enough or not told:
        # Treated and control units together: those that are controls in all cells.
        common = infos[0]["control_indices"]
        for info in infos[1:]:
            common = np.intersect1d(common, info["control_indices"])
        at = [np.searchsorted(i["control_indices"], common) for i in infos]
        w_c = infos[0].get("w_control_arr")
        w_c = np.ones(len(common)) if w_c is None else w_c[at[0]]
        kept = w_c > 0
        if int(kept.sum()) > 1:
            w_c = w_c[kept]
            dev = np.asarray(
                sum(
                    c * i["design_fit"]["control_change"][k][kept]
                    for c, i, k in zip(share, infos, at)
                )
            )
            dev = dev - np.average(dev, weights=w_c)
            both = np.r_[resid, dev]
            top = float(np.max(np.abs(both), initial=0.0))
            mean = np.sqrt(w_c / np.sum(w_c))[:, np.newaxis]
            sigma2, tau2, enough, told = pool(
                np.block([[U, np.zeros((len(U), 1))], [np.zeros((len(mean), U.shape[1])), mean]]),
                np.r_[w, w_c],
                np.r_[units, common[kept]],
                both / (top or 1.0),
            )

    exact = np.flatnonzero(first["exact"][pos])
    exempt = ~root.moved(units[exact])
    # The size of the design's contrasts, 0 where it gives the treated units no
    # variance. Taken out below, so that squares stay in range at any weight scale.
    size = root.size(units)
    no_shock = not told and size > 0
    withheld = no_shock or bool(not enough and np.any(~exempt))
    targets = first["targets"]
    out = {
        "rows": np.zeros((0, 1 + len(targets))),
        "exact_units": units[exact],
        "exact_doses": first["doses"][pos][exact],
        "exempt": exempt,
        "withheld": withheld,
        "no_shock": no_shock,
    }
    if withheld or top == 0 or size == 0 or not (sigma2 > 0 or tau2 > 0):
        return out

    # P = G Q' is the fit, and Omega - M Omega M' = G H' + H G'.
    K = U.shape[1]
    G, Q = U / sw[:, np.newaxis], U * sw[:, np.newaxis]
    member = pd.factorize(codes[units])[0]
    OQ = sigma2 * v[:, np.newaxis] * Q
    if tau2 > 0:
        OQ = OQ + tau2 * _group_sums(member, Q, int(member.max()) + 1)[member]
    H = OQ - 0.5 * G @ (Q.T @ OQ)

    def scores(X: np.ndarray) -> np.ndarray:
        """``R diag(x) Q`` for each column ``x`` of ``X``, stacked: one column per direction."""
        out = root.rows(units, (X[:, :, np.newaxis] * Q[:, np.newaxis, :]).reshape(len(X), -1))
        return out.reshape(-1, K) / size

    # A few columns of G and H at a time, to bound the memory.
    half = np.zeros((K, K))
    step = max(1, _DESIGN_BLOCK // max(1, K * max(root.n_rows, len(U))))
    for a in range(0, K, step):
        half += scores(G[:, a : a + step]).T @ scores(H[:, a : a + step])
    lam, vec = np.linalg.eigh(half + half.T)
    # A factor on the coefficients of the dose basis with one sign convention, so
    # that seeded draws do not depend on the LAPACK build.
    coef = op["vs"] / op["col_norm"][:, np.newaxis]
    factor = np.linalg.qr(np.sqrt(np.maximum(lam, 0.0))[:, np.newaxis] * (coef @ vec).T, mode="r")
    factor = factor * np.where(np.diagonal(factor) < 0, -1.0, 1.0)[:, np.newaxis]
    rows = factor @ targets.T * (size * top * float(np.sum(weights)))
    out["rows"] = np.hstack([np.zeros((len(rows), 1)), rows])
    return out


def _shares_one_sampling_unit(design: Dict[str, Any], idx: np.ndarray) -> bool:
    """Whether the units ``idx`` form a single sampling unit of the design.

    True when they all lie in one PSU or, on a replicate-weight design, carry
    the same replicate ratios on every contributing replicate column (each
    replicate keeps or drops them together). Their scores, centered within
    ``idx``, then cancel in every PSU or replicate total. ``design`` comes from
    ``_control_design_info``; ``idx`` holds positive-weight units only. The
    known-zero (certainty / census) exemption is the caller's.
    """
    if len(idx) == 0:
        return False
    if design["psu"] is not None and len(np.unique(design["psu"][idx])) == 1:
        return True
    rep = design.get("rep_weights")
    active = design.get("rep_active")
    if rep is None or active is None or not active.any():
        return False
    # The replicate ratios the variance code applies (w_r / w for combined
    # weights), on the contributing columns and these units only, gathered in
    # bounded column blocks with an early exit.
    cols = np.flatnonzero(active)
    w_idx = design["rep_full_weights"][idx][:, np.newaxis]
    for start in range(0, len(cols), _REP_CHECK_BLOCK):
        r = rep[np.ix_(idx, cols[start : start + _REP_CHECK_BLOCK])]
        if design["rep_combined"]:
            r = r / w_idx
        # The test is for exact sharing: the only tolerance is the floating
        # rounding of the ratio itself (64 ulps, ``np.spacing``, of the
        # column's largest ratio).
        # Any larger spread is a contrast the variance can weight, whatever the
        # Fay factor or replicate scale. Symmetric in the units, so the answer
        # does not depend on their order (input contract IC-07).
        spread = np.max(r, axis=0) - np.min(r, axis=0)
        if np.any(spread > _REP_RATIO_ULPS * np.spacing(np.max(np.abs(r), axis=0))):
            return False
    return True


def _dose_fit_operator(
    Psi_k: np.ndarray, w: Optional[np.ndarray], normalize: bool = True
) -> Dict[str, np.ndarray]:
    """The linear map the dose solve applies, on the directions it keeps.

    ``solve_ols`` fits ``W^{1/2} Psi`` on its kept columns by gelsd on
    unit-norm columns, dropping singular values at or below ``_SOLVER_COND``
    times the largest (the Rust kernel does the same). This repeats that
    factorisation and returns:

    - ``basis``: an orthonormal basis ``U`` of the column space the solve uses
      (whitened scale), so the whitened hat is ``U U'`` and ``lev`` its
      diagonal;
    - the factors of ``B`` (kept columns x units), ``beta_kept = B @ dY`` -
      the exact derivative of the fitted coefficients with respect to each
      unit's outcome change; ``_coef_columns`` forms the columns of the units
      that need them.

    ``normalize=False`` keeps the columns' own scale, for a design whose
    columns share one (``_cached_covariate_design``).

    REGISTRY ContinuousDiD Note #14.
    """
    n = Psi_k.shape[0]
    sw = np.sqrt(w) if w is not None else np.ones(n)
    Xw = Psi_k * sw[:, np.newaxis]
    col_norm = np.linalg.norm(Xw, axis=0) if normalize else np.ones(Xw.shape[1])
    col_norm[col_norm == 0] = 1.0
    if Xw.shape[1] == 0:
        return {
            "basis": np.zeros((n, 0)),
            "lev": np.zeros(n),
            "vs": np.zeros((0, 0)),
            "sw": sw,
            "col_norm": col_norm,
        }
    u_r, s_r, v_r = _truncated_svd(Xw / col_norm)
    return {
        "basis": u_r,
        "lev": np.sum(u_r**2, axis=1),
        "vs": v_r / s_r,
        "sw": sw,
        "col_norm": col_norm,
    }


def _truncated_svd(A: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """SVD of ``A`` keeping singular values above ``_SOLVER_COND`` times the largest."""
    u, sv, vt = np.linalg.svd(A, full_matrices=False)
    keep = sv > _SOLVER_COND * sv[0] if sv.size and sv[0] > 0 else np.zeros(sv.size, dtype=bool)
    return u[:, keep], sv[keep], vt[keep].T


def _coef_columns(op: Dict[str, Any], idx: np.ndarray) -> np.ndarray:
    """Columns ``idx`` of the dose solve's coefficient map ``B`` (kept x len(idx))."""
    return (
        (op["vs"] @ op["basis"][idx].T) * op["sw"][np.newaxis, idx] / op["col_norm"][:, np.newaxis]
    )


def _collinear_covariates(
    r_k: np.ndarray,
    kept: np.ndarray,
    names: Sequence[str],
    dropped: Callable[[], List[str]],
) -> Tuple[bool, List[str]]:
    """Whether a regression on ``[1, X]`` lost a direction the data tell apart.

    ``r_k`` is the triangular factor of the unit-norm columns ``kept`` by the
    rank check. The solver cuts a direction at or below ``_SOLVER_COND``; a
    column the rank check dropped counts when ``dropped()`` names it, that is
    unless it is a duplicate up to rounding (``_dropped_column_differs``).
    Returns the covariates involved too. REGISTRY ContinuousDiD Notes #17, #19.
    """
    _, sv, vt = np.linalg.svd(r_k)
    lost = sv <= _SOLVER_COND * sv[0]
    if lost.any():
        load = np.max(np.abs(vt[lost]), axis=0)
        return True, [
            names[int(j) - 1]
            for j, v in zip(np.flatnonzero(kept), load)
            if j > 0 and v > 1e-3 and j <= len(names)
        ]
    differs = [] if kept.all() else dropped()
    return bool(differs), differs


def _treated_covariate_basis(
    X: np.ndarray, names: Sequence[str]
) -> Tuple[np.ndarray, Optional[List[str]], Tuple[np.ndarray, np.ndarray]]:
    """Orthogonal basis of the treated covariates about their treated mean.

    Each column has mean square 1, so that its products with an orthonormal
    dose basis are on the scale of that basis.
    The second value names the covariates when some are nearly collinear among
    the treated units, else None. Constant and duplicated covariates add
    nothing to the basis. The third value is the pair ``(D, T)`` with the
    basis equal to ``D @ T``: the scaled covariates it was formed from, whose
    terms can be far larger than the basis. REGISTRY ContinuousDiD Note #19.
    """
    n, p = X.shape
    W = X - X[0]  # a constant covariate becomes exact zeros
    D = np.column_stack([np.ones(n), W - W.mean(axis=0)])
    kept = np.ones(p + 1, dtype=bool)
    kept[_detect_rank_deficiency(D)[1]] = False
    Dk = D[:, kept]
    norm = np.linalg.norm(Dk, axis=0)
    norm[norm == 0] = 1.0
    q, r = np.linalg.qr(Dk / norm)
    collinear, involved = _collinear_covariates(
        r, kept, names, lambda: _dropped_column_differs(np.zeros((0, p)), X, kept, names)
    )
    to_basis = np.linalg.pinv(r)[:, 1:] * np.sqrt(n)
    return q[:, 1:] * np.sqrt(n), involved if collinear else None, (Dk / norm, to_basis)


def _block_fit_operator(Z: np.ndarray, groups: np.ndarray, q: int) -> Dict[str, np.ndarray]:
    """``_dose_fit_operator`` for ``Z = [Q, Q (x) C]`` at discrete doses.

    ``Q`` holds the scaled indicators of the ``q`` dose levels (``groups``: each
    unit's level), so every level has its own regression. Factorised level by
    level, no unit enters another level's coefficients, not even by rounding.
    The directions kept are those above the cutoff of the whole design.
    """
    n, n_z = Z.shape
    r = n_z // q - 1
    parts = []
    for j in range(q):
        units = np.flatnonzero(groups == j)
        cols = np.r_[j, q + j * r : q + (j + 1) * r]
        parts.append((units, cols, *np.linalg.svd(Z[np.ix_(units, cols)], full_matrices=False)))
    cutoff = _SOLVER_COND * max(sv[0] for _, _, _, sv, _ in parts)
    keeps = [sv > cutoff for _, _, _, sv, _ in parts]
    rank = sum(int(k.sum()) for k in keeps)
    basis, vs, at = np.zeros((n, rank)), np.zeros((n_z, rank)), 0
    for (units, cols, u, sv, vt), keep in zip(parts, keeps):
        to = np.arange(at, at + int(keep.sum()))
        basis[np.ix_(units, to)] = u[:, keep]
        vs[np.ix_(cols, to)] = vt[keep].T / sv[keep]
        at += len(to)
    return {
        "basis": basis,
        "lev": np.sum(basis**2, axis=1),
        "vs": vs,
        "sw": np.ones(n),
        "col_norm": np.ones(n_z),
    }


def _covariate_dose_fit(
    design: Tuple[np.ndarray, Dict[str, Any]],
    delta_y: np.ndarray,
    C: np.ndarray,
    q: int,
    terms: Tuple[np.ndarray, np.ndarray],
    groups: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Regression of the treated outcome changes on dose, covariates and products.

    The design is ``Z = [Q, Q (x) C]``: ``Q`` the orthonormal basis of the dose
    solve, ``C`` that of the centred covariates. It spans the same model as the
    dose basis with a separate covariate slope per term, without its scaling
    problems at close doses or rescaled covariates. The outcome is centred at
    its treated mean, so a large common level does not round the slopes. In
    the result ``b`` holds the coefficients on ``Q`` (the curve at the average
    treated covariates), ``slopes`` those on the products (terms x covariates)
    and ``size`` the magnitude of the fitted terms before they cancel, with the
    slopes on the covariates themselves (``terms`` of
    ``_treated_covariate_basis``): where large covariates nearly cancel, the
    basis carries their rounding.
    ``design`` is ``Z`` with its factorisation, ``q`` the number of columns of
    ``Q``. With discrete doses (``groups``) each level is measured from
    ``refs``, the outcome change of its first unit, so that the outcomes at one
    dose do not round the others. REGISTRY ContinuousDiD Note #19.
    """
    Z, op = design
    y = delta_y - delta_y[0]
    y = y - y.mean()
    refs, y_fit = None, y
    if groups is not None:
        refs = delta_y[np.unique(groups, return_index=True)[1]]
        y_fit = delta_y - refs[groups]
    coef = (op["vs"] @ (op["basis"].T @ y_fit)) / op["col_norm"]
    slopes = coef[q:].reshape(q, C.shape[1])
    D, to_basis = terms
    of_covariates = np.abs(Z[:, :q]) * (np.abs(D) @ np.abs(to_basis @ slopes.T))
    return {
        "op": op,
        "design": Z,
        "C": C,
        "y": y,
        "refs": refs,
        "b": coef[:q],
        "slopes": slopes,
        "residuals": y_fit - Z @ coef,
        "size": np.abs(Z[:, :q]) @ np.abs(coef[:q]) + of_covariates.sum(axis=1),
    }


def _covariate_outside_design(curve: Dict[str, Any], rows: np.ndarray) -> np.ndarray:
    """Targets (rows on ``Q``) the treated units do not identify for all covariates.

    ``ATT(d)`` averages the effect over every treated unit, so a target needs
    its value at the average covariates and its slope in each covariate
    direction: each must lie, on its own, in the row space of ``Z`` as solved.
    """
    op, r = curve["op"], curve["C"].shape[1]
    n_z = curve["design"].shape[1]
    out = np.zeros(len(rows), dtype=bool)
    if op["basis"].shape[1] == n_z:  # full rank: everything is identified
        return out
    q = rows.shape[1]
    space = op["vs"] / np.linalg.norm(op["vs"], axis=0)  # orthonormal
    size = np.linalg.norm(rows, axis=1)
    for j in range(r + 1):
        block = np.zeros((len(rows), n_z))
        if j == 0:
            block[:, :q] = rows
        else:
            block[:, q + j - 1 :: r] = rows
        lost = np.linalg.norm(block - (block @ space) @ space.T, axis=1)
        out |= lost > _ROW_SPACE_TOL * np.where(size > 0, size, np.inf)
    return out


def _bread_root(op: Dict[str, Any], kept: np.ndarray, mass: float) -> np.ndarray:
    """``R`` (K x rank) with ``R R' = (Psi'W Psi / mass)^+`` on the solve's directions.

    The cell's influence function uses the directions the dose solve kept, so
    its variance is that of the reported estimate (REGISTRY ContinuousDiD,
    rank-guarded ACRT-variance bread). Apply it as ``(scores @ R) @ (rows @ R).T``:
    ``R R'`` itself squares the design's condition number. Dropped columns get
    zero rows.
    """
    root = np.zeros((len(kept), op["vs"].shape[1]))
    root[kept] = op["vs"] / op["col_norm"][:, np.newaxis] * np.sqrt(mass)
    return root


def _exact_fit_mask(
    lev: np.ndarray, w: np.ndarray, weight_type: Optional[str]
) -> Tuple[np.ndarray, bool]:
    """Positive-weight units the fit reproduces exactly, and whether one is alone.

    A unit is fitted exactly at whitened leverage 1. Under frequency weights a
    unit stands for ``w_i`` observations, each at leverage ``h_ii / w_i``, so
    only a unit of weight 1 can be; a cohort is a single unit only when its
    total frequency is 1. REGISTRY ContinuousDiD Note #14.
    """
    pos = w > 0
    if weight_type == "fweight":
        safe_w = np.where(pos, w, 1.0)
        exact = pos & (lev / safe_w >= _EXACT_FIT_LEVERAGE)
        lone = bool(abs(float(np.sum(w[pos])) - 1.0) <= 1e-9)
    else:
        exact = pos & (lev >= _EXACT_FIT_LEVERAGE)
        lone = int(np.count_nonzero(pos)) == 1
    return exact | (pos & lone), lone


def _scaled_norm(x: np.ndarray) -> float:
    """Euclidean norm whose squares neither underflow nor overflow."""
    top = float(np.max(np.abs(x), initial=0.0))
    return top * float(np.linalg.norm(x / top)) if 0 < top < np.inf else top


def _error_pool(
    basis: np.ndarray,
    resid: np.ndarray,
    fit_w: np.ndarray,
    w: np.ndarray,
    rows: np.ndarray,
    weight_type: Optional[str],
) -> Tuple[float, float, float, np.ndarray]:
    """Root sum of squares, its expectation factor, effective df and row factors.

    ``basis`` is an orthonormal basis of ``F^{1/2} X`` for the fit actually
    run (``F`` = ``fit_w``, the weights that fit used), so its residual maker is
    ``M = F^{-1/2} (I - U U') F^{1/2}``. With error variances ``sigma^2 v_j``
    and pooling weights ``a_j = 1 / v_j`` over ``rows``, ``E sum a_j r_j^2 =
    sigma^2 sum a_j (M V M')_jj`` and ``(M V M')_jj = v_j (1 - 2 h_jj) +
    U_j' (U' F V U) U_j / f_j``. Sampling and no weights take ``v = 1``;
    precision (``aweight``) weights ``v = 1 / w``. A frequency-weighted fit
    (``fit_w = w``) is the fit of the expanded data: each unit is ``w_j``
    observations at leverage ``h_jj / w_j``, so the pool is
    ``sum w_j r_j^2`` over ``sum (w_j - h_jj)``, with that many residual df.
    Otherwise the pool is ``sigma^2 sum_k lambda_k chi^2_1`` over the
    eigenvalues of ``K = A^{1/2} M_P V M_P' A^{1/2}`` (rows ``P``), and its
    effective df is Satterthwaite's ``tr(K)^2 / tr(K^2)``: unequal sampling
    weights concentrate the pool on few units and lower it below
    ``tr(K)``. ``K`` is a diagonal plus a rank-``2r`` term, so ``tr(K^2)``
    costs ``O(|P| r^2)``. REGISTRY ContinuousDiD Note #14.
    """
    lev = np.sum(basis**2, axis=1)
    # The root, not the sum: small weights times small squares would underflow.
    root = np.sqrt(w[rows]) if weight_type in ("aweight", "fweight") else 1.0
    norm = _scaled_norm(root * resid[rows])
    if weight_type == "fweight" and np.array_equal(fit_w, w):
        factors = np.maximum(w[rows] - lev[rows], 0.0)
        den = float(np.sum(factors))
        return norm, den, den, factors
    precision = weight_type in ("aweight", "fweight")
    safe_w = np.where(w > 0, w, 1.0)
    v = 1.0 / safe_w if precision else np.ones(len(w))
    q = fit_w * v
    inner = basis.T @ (basis * q[:, np.newaxis])
    quad = np.einsum("ij,jk,ik->i", basis[rows], inner, basis[rows]) / fit_w[rows]
    m = np.maximum(v[rows] * (1.0 - 2.0 * lev[rows]) + quad, 0.0)
    a = 1.0 / v[rows]
    factors = a * m
    den = float(np.sum(factors))
    # K = diag(lam) + Z B Z' with Z = [d U_P, d q_P U_P], d = sqrt(a / f).
    r = basis.shape[1]
    d = np.sqrt(a / fit_w[rows])
    lam = a * q[rows] / fit_w[rows]
    Z = np.hstack([d[:, np.newaxis] * basis[rows], (d * q[rows])[:, np.newaxis] * basis[rows]])
    Bm = np.block([[inner, -np.eye(r)], [-np.eye(r), np.zeros((r, r))]])
    zbz = np.einsum("ij,jk,ik->i", Z, Bm, Z)
    bz = Bm @ (Z.T @ Z)
    tr_k2 = float(np.sum(lam**2) + 2.0 * np.sum(lam * zbz) + np.trace(bz @ bz))
    df = den**2 / tr_k2 if tr_k2 > 0 else 0.0
    return norm, den, df, factors


# Reflected standardized residuals (sorted), probabilities, variance of their mean.
_ErrorPool = Tuple[np.ndarray, np.ndarray, float]
# A peer is drawn from only if its own error makes up this share of its residual's variance.
_MIN_SHAPE_SHARE = 0.8 - 1e-8
# Fewer peers than this show too little of the tails: with 200 peers and a jump in 2 to 4% of
# the units, 95% intervals from peer draws covered 90 to 91% (93 to 94% with 500). The
# interval then runs to the outer limits of the ones from peer and from normal draws.
_MANY_PEERS = 500


def _own_error_share(
    basis: np.ndarray,
    factors: np.ndarray,
    fit_w: np.ndarray,
    w: np.ndarray,
    rows: np.ndarray,
    weight_type: Optional[str],
) -> np.ndarray:
    """Share of each residual's variance that is its unit's own error, not the others'.

    ``(1 - h)^2`` over the variance factor of ``_error_pool``, per observation. That is
    ``1 - h`` unless sampling weights give a unit next to a heavier one more error of others.
    """
    lev = np.sum(basis[rows] ** 2, axis=1)
    if weight_type == "fweight" and np.array_equal(fit_w, w):
        lev, factors = lev / w[rows], factors / w[rows]
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(factors > 0, (1.0 - lev) ** 2 / factors, 0.0)


def _error_pool_quantiles(peer: np.ndarray, mass: np.ndarray, quantiles: np.ndarray) -> np.ndarray:
    cdf = np.cumsum(mass)
    index = np.searchsorted(cdf, quantiles * cdf[-1], side="right")
    return peer[np.minimum(index, len(peer) - 1)]


def _standardize_error_pool(
    residuals: np.ndarray,
    frequencies: Optional[np.ndarray],
) -> Optional[_ErrorPool]:
    """A cell's reflected, standardized residuals, probabilities and mean variance."""
    top = float(np.max(np.abs(residuals), initial=0.0))
    if not 0 < top < np.inf:
        return None
    mass = np.ones(len(residuals)) if frequencies is None else frequencies
    peer = residuals / top
    peer -= np.average(peer, weights=mass)
    sd = float(np.sqrt(np.average(peer**2, weights=mass)))
    if not 0 < sd < np.inf:
        return None
    # The bootstrap adds its perturbation, so percentile intervals need -e*.
    peer = -peer / sd
    order = np.argsort(peer)
    peer, mass = peer[order], mass[order]
    total = float(mass.sum())
    return peer, mass / total, 1.0 / total


def _resample_exact_errors(
    draws: np.ndarray, pool: Optional[_ErrorPool], mean_noise: np.ndarray
) -> np.ndarray:
    """Draw from a pool and account for the error in its mean."""
    if pool is None:
        return draws
    peer, prob, mean_variance = pool
    mapped = _error_pool_quantiles(peer, prob, ndtr(draws))
    return (mapped + np.sqrt(mean_variance) * mean_noise) / np.sqrt(1.0 + mean_variance)


def _few_peers(pool: _ErrorPool) -> bool:
    """The variance of the peers' mean is one over their number."""
    return pool[2] > 1.0 / _MANY_PEERS


def _unit_error_sd(sigma: float, w: np.ndarray, weight_type: Optional[str]) -> np.ndarray:
    """Each unit's error SD: ``sigma``, or ``sigma / sqrt(w_i)`` under precision
    or frequency weights (a frequency-weighted unit is the mean of ``w_i`` errors)."""
    if weight_type in ("aweight", "fweight"):
        return sigma / np.sqrt(np.where(w > 0, w, 1.0))
    return np.full(len(w), sigma)


def _observation_leverage(lev: np.ndarray, w: np.ndarray, weight_type: Optional[str]) -> np.ndarray:
    """Leverage of one observation: ``h_i``, or ``h_i / w_i`` under frequency weights."""
    return lev / np.where(w > 0, w, 1.0) if weight_type == "fweight" else lev


def _leverage_corrected(resid: np.ndarray, h: np.ndarray, pooled: bool, scale: float) -> np.ndarray:
    """Treated dose-fit residuals as the influence function uses them.

    The fit follows a unit of leverage ``h_i``, so its residual is smaller than
    its error. The variance of its error is taken as ``r_i^2 / (1 - h_i) +
    h_i s_i^2`` with ``s_i`` the pooled error SD. The first part is this
    score, the second a term of ``_absorbed_error_load``. Where no pool
    estimates ``s_i`` (``pooled`` False) the unit's own ``r_i^2 / (1 - h_i)^2``
    replaces ``s_i^2``, which gives HC3, all in the score. A unit the fit
    reproduces exactly keeps its zero residual, and a residual that is only
    rounding (against ``scale``, the cell's outcome magnitude) is not corrected:
    dividing it by ``1 - h_i`` would lift it over the rounding screen.
    REGISTRY ContinuousDiD Note #18.
    """
    exact = (h >= _EXACT_FIT_LEVERAGE) | (np.abs(resid) <= ROUNDING_SE_RTOL * scale)
    share = 1.0 - np.where(exact, 0.0, h)
    return resid / (np.sqrt(share) if pooled else share)


def _absorbed_error_rows(infos: List[Dict[str, Any]], weights: List[float]) -> np.ndarray:
    """Rows ``M`` whose sum of squares is a cohort's absorbed-error variance.

    ``infos`` are the cohort's post cells and ``weights`` their aggregation
    weights. Per unit and target the variance is ``sum_cc' R_cc' a_c a_c'`` over
    the cells' weighted loads ``a_c`` (``_absorbed_error_load``). ``R`` is the
    correlation, between the cells, of the residuals their error variances were
    pooled from (each copy's, under frequency weights), centred over the units common
    to those pools; with none, all ones (the errors move together). There is one row per coefficient of the dose
    fit, so seeded draws do not depend on the evaluation grid.
    REGISTRY ContinuousDiD Note #18.
    """
    pairs = [
        (info["absorbed_error"], w)
        for info, w in zip(infos, weights)
        if info.get("absorbed_error") is not None
    ]
    if not pairs:
        return np.zeros((0, 0))
    corr = np.ones((len(pairs), 1))  # a square root of R, one row per cell
    if len(pairs) > 1:
        common = pairs[0][0]["pool_units"]
        for a, _ in pairs[1:]:
            common = np.intersect1d(common, a["pool_units"])
        q = np.array([a["pool_resid"][np.isin(a["pool_units"], common)] for a, _ in pairs])
        first = pairs[0][0]
        count = first["pool_count"]  # the copies of a unit are as many residuals
        if count is not None:
            count = count[np.isin(first["pool_units"], common)]
        if q.shape[1]:
            with np.errstate(divide="ignore", invalid="ignore"):
                q = q / np.max(np.abs(q), axis=1, keepdims=True)
                q = q - np.average(q, axis=1, weights=count, keepdims=True)
                # (No spread beyond the rounding of the mean is none.)
                q[np.max(np.abs(q), axis=1) <= ROUNDING_SE_RTOL] = 0.0
                if count is not None:
                    q = q * np.sqrt(count)
                q = q / np.linalg.norm(q, axis=1, keepdims=True)
            if np.isfinite(q).all():
                corr = q
    # The panel is balanced and doses and weights are fixed per unit, so the
    # cells share one dose fit and their loads differ by sigma only. Relative to
    # the largest sigma, so that no ratio overflows.
    top = max((a for a, _ in pairs), key=lambda a: a["sigma"])
    ratio = np.array([w * (a["sigma"] / top["sigma"]) for a, w in pairs])
    return np.linalg.norm(ratio @ corr) * (top["unit"] @ top["target"])


# Covariate-adjusted targets the controls do not identify (REGISTRY
# ContinuousDiD Note #17): exact arithmetic on the covariates as given.
def _dyadic_ints(columns: np.ndarray) -> np.ndarray:
    """A finite float matrix as exact Python integers, column by column.

    Every float is ``m * 2**e`` with an integer ``m``; multiplying a column by
    ``2**-min(e)`` over its entries makes all of them integers without
    rounding, which leaves the row space and its membership unchanged.
    Returns an object array.
    """
    mant, expo = np.frexp(columns)
    m_int = (mant * 2.0**53).astype(np.int64)
    e_int = expo.astype(np.int64) - 53
    out = np.zeros(columns.shape, dtype=object)
    for k in range(columns.shape[1]):
        nz = m_int[:, k] != 0
        if not nz.any():
            continue
        shift = e_int[:, k] - int(e_int[nz, k].min())
        out[nz, k] = [int(m) << int(e) for m, e in zip(m_int[nz, k], shift[nz])]
    return out


def _full_rank_mod_prime(rows: List[List[int]], p: int) -> bool:
    """Exact certificate that integer rows have rank ``p``.

    The rank modulo a prime never exceeds the rank over the rationals, so
    rank ``p`` modulo ``2**61 - 1`` proves full rank exactly; ``False``
    proves nothing (the caller then decides in exact rationals).
    """
    prime = (1 << 61) - 1
    mat = [[x % prime for x in r] for r in rows]
    rank = 0
    for col in range(p):
        pick = next((i for i in range(rank, len(mat)) if mat[i][col]), None)
        if pick is None:
            return False
        mat[rank], mat[pick] = mat[pick], mat[rank]
        inv = pow(mat[rank][col], prime - 2, prime)
        lead = [x * inv % prime for x in mat[rank]]
        for i in range(rank + 1, len(mat)):
            f = mat[i][col]
            if f:
                mat[i] = [(x - f * y) % prime for x, y in zip(mat[i], lead)]
        rank += 1
    return True


def _exact_rref(rows: List[List[int]], p: int) -> Tuple[List[int], List[List[Fraction]]]:
    """Pivot columns and reduced row-echelon form of integer rows (exact)."""
    mat = [[Fraction(x) for x in r] for r in rows]
    pivots: List[int] = []
    rank = 0
    for col in range(p):
        pick = next((i for i in range(rank, len(mat)) if mat[i][col] != 0), None)
        if pick is None:
            continue
        mat[rank], mat[pick] = mat[pick], mat[rank]
        lead = mat[rank][col]
        mat[rank] = [x / lead for x in mat[rank]]
        for i in range(len(mat)):
            if i != rank and mat[i][col] != 0:
                f = mat[i][col]
                mat[i] = [x - f * y for x, y in zip(mat[i], mat[rank])]
        pivots.append(col)
        rank += 1
        if rank == len(mat):
            break
    return pivots, mat[:rank]


def _exact_null_space(c_int: np.ndarray, chosen: List[int]) -> Optional[np.ndarray]:
    """Integer basis (columns) of the null space of integer rows, exactly.

    Row-reduces the ``chosen`` rows and extends them with any row their null
    space misses, so only a few rows are reduced. ``None`` at full column rank.
    """
    p, chosen = c_int.shape[1], list(chosen)
    while True:
        pivots, rref = _exact_rref([list(c_int[i]) for i in chosen], p)
        if len(pivots) == p:
            return None
        free = [k for k in range(p) if k not in pivots]
        # Null vectors (integers): e_f - sum_r rref[r][f] e_{pivot r}.
        null = np.zeros((p, len(free)), dtype=object)
        for k, f in enumerate(free):
            vec = [Fraction(0)] * p
            vec[f] = Fraction(1)
            for r, pc in enumerate(pivots):
                vec[pc] = -rref[r][f]
            lcm = 1
            for x in vec:
                lcm = lcm * x.denominator // math.gcd(lcm, x.denominator)
            null[:, k] = [int(x * lcm) for x in vec]
        resid_c = c_int.dot(null)
        bad = [i for i in range(len(c_int)) if any(x != 0 for x in resid_c[i])]
        if not bad:
            return null
        chosen.append(bad[0])


def _exact_outside_span(
    Xt_raw: np.ndarray, Xc_raw: np.ndarray, names: Sequence[str]
) -> Optional[Tuple[np.ndarray, np.ndarray, List[str]]]:
    """Treated covariate rows outside the controls' row space, exactly (Note #17).

    On ``[1, X]`` with the floats as given (each an exact dyadic rational),
    an exact basis of the control rows comes from pivoted-QR candidates,
    verified and extended against every control row. When the controls have
    exact full rank (certified on the candidates alone by their rank modulo a
    prime, so the common case costs one ``p x p`` modular elimination) every
    treated row is in their span and
    ``None`` is returned. Otherwise a treated row is outside exactly when its
    loadings ``L_i`` on the exact null space are nonzero (no tolerance).
    Returns the mask, the loadings (``n_t x q`` integers, an object array)
    and the covariates the reaching null vectors involve; ``None`` when no
    treated row is outside.
    """
    import scipy.linalg

    n_t, n_c = Xt_raw.shape[0], Xc_raw.shape[0]
    if n_t == 0 or n_c == 0:
        return None
    controls = np.column_stack([np.ones(n_c), Xc_raw])
    p = controls.shape[1]
    _, _, piv = scipy.linalg.qr(controls.T, mode="economic", pivoting=True)
    chosen = [int(i) for i in piv[:p]]
    if _full_rank_mod_prime([list(r) for r in _dyadic_ints(controls[chosen])], p):
        return None
    ints = _dyadic_ints(np.vstack([np.column_stack([np.ones(n_t), Xt_raw]), controls]))
    t_int, c_int = ints[:n_t], ints[n_t:]
    null = _exact_null_space(c_int, chosen)
    if null is None:
        return None
    loads = t_int.dot(null)
    nonzero = np.array([[x != 0 for x in row] for row in loads], dtype=bool).reshape(
        n_t, null.shape[1]
    )
    outside = nonzero.any(axis=1)
    if not outside.any():
        return None
    involved = np.zeros(p, dtype=bool)
    for k in range(null.shape[1]):
        if nonzero[:, k].any():
            involved |= np.array([x != 0 for x in null[:, k]])
    named = [str(names[j - 1]) for j in range(1, p) if involved[j]]
    return outside, loads, named


def _dropped_column_differs(
    Xt_raw: np.ndarray, Xc_raw: np.ndarray, kept: np.ndarray, names: Sequence[str]
) -> List[str]:
    """Covariates of a dropped direction that is a real difference (Note #17).

    The outcome regression's rank check drops a column of ``[1, X]`` that the
    kept ones reproduce to about ``1e-7`` among the controls. When one
    combination of them reproduces it to rounding for every control and treated
    unit, it is a duplicate and dropping it changes nothing. Otherwise the drop
    discards a difference the data hold, and the counterfactual depends on
    which column goes. "Rounding" is judged unit by unit: ``_DUPLICATE_TOL``
    times the terms added up for that unit on the columns less their control
    medians (or for the median unit, if larger: a conversion through an offset
    leaves the same error on small values), or a few machine epsilons of its
    values as given and of the columns' mean sizes. Medians, so a minority of
    extreme units does not loosen the first bound for the others. A practical
    rule: a difference no larger than rounding could have left is a duplicate.

    A column the controls reproduce exactly (integer arithmetic) and treated
    units do not is left to ``_exact_outside_span``, which withholds by target.
    Returns the names involved, empty when nothing but duplicates was dropped.
    """
    import scipy.linalg
    import scipy.optimize

    eps = np.finfo(np.float64).eps
    n_c = Xc_raw.shape[0]
    raw = np.column_stack([np.ones(n_c + Xt_raw.shape[0]), np.vstack([Xc_raw, Xt_raw])])
    peak = np.max(np.abs(raw), axis=0)
    raw = raw / np.where(peak > 0, peak, 1.0)
    center = np.r_[0.0, np.median(raw[:n_c, 1:], axis=0)]
    X = raw - center
    level = np.abs(raw) + np.abs(raw[:n_c]).mean(axis=0)
    keep, drop = np.flatnonzero(kept), np.flatnonzero(~kept)
    Xk, Xd = X[:, keep], X[:, drop]

    def _judge(coef: np.ndarray, cols: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Residuals of the dropped columns ``cols`` on the kept ones at
        ``coef``, and the rounding allowed for each unit."""
        target = Xd[:, cols]
        size = np.abs(target) + np.abs(Xk) @ np.abs(coef)
        size = np.maximum(size, np.median(size, axis=0))
        given = level[:, drop[cols]] + level[:, keep] @ np.abs(coef)
        return target - Xk @ coef, np.maximum(_DUPLICATE_TOL * size, 2 * eps * given)

    def _fit(rows: slice, cols: np.ndarray, scale: np.ndarray) -> np.ndarray:
        """Least squares over ``rows``, each unit divided by ``scale``."""
        # Relative to the smallest scale, so no weight exceeds 1 (no overflow).
        w = (scale[rows].min() / scale[rows])[:, np.newaxis]
        A = Xk[rows] * w
        size = np.max(np.abs(A), axis=0)
        size[size == 0] = 1.0
        A = A / size
        norm = np.linalg.norm(A, axis=0)
        norm[norm == 0] = 1.0
        pinv = np.linalg.pinv(A / norm, rcond=eps * max(A.shape))
        coef = np.zeros((len(keep), len(cols)))
        for _ in range(3):  # the later passes remove the solve's own rounding
            resid = Xd[:, cols] - Xk @ coef
            coef = coef + (pinv @ (resid[rows] * w)) / norm[:, np.newaxis] / size[:, np.newaxis]
        return coef

    def _some_relation(k: int, scale: np.ndarray) -> bool:
        """Whether any combination of the kept columns reproduces dropped
        column ``k`` within ``scale`` at every unit (then checked against the
        rounding allowed at that combination)."""
        cols = np.array([k])
        coef = _fit(slice(None), cols, scale)
        resid, allowed = _judge(coef, cols)
        if (np.abs(resid) <= allowed).all():
            return True
        with np.errstate(over="ignore"):  # a ratio too large for a float is no match
            ratio = resid[:, 0] / scale
            total = ratio @ ratio
        # This fit has the smallest sum of squares: above n, no combination
        # keeps every ratio within 1.
        if not total <= len(ratio) * (1 + 1e-6):
            return False
        # Otherwise the smallest largest ratio decides (a linear program).
        least = scale.min()
        A = Xk * (least / scale)[:, np.newaxis]
        norm = np.max(np.abs(A), axis=0)
        norm[norm == 0] = 1.0
        A = A / norm
        ones = np.ones((len(A), 1))
        best = scipy.optimize.linprog(
            np.r_[np.zeros(A.shape[1]), 1.0],
            A_ub=np.block([[A, -ones], [-A, -ones]]),
            b_ub=np.r_[ratio, -ratio],
            bounds=[(None, None)] * A.shape[1] + [(0, None)],
            method="highs",
        )
        if best.x is None:
            return False
        resid, allowed = _judge(coef + (best.x[:-1] * (least / norm))[:, np.newaxis], cols)
        return bool((np.abs(resid) <= allowed).all())

    # One relation for everyone, as the controls give it. Nearly collinear
    # controls pin it down poorly where treated units vary more, so where it
    # misses, look for any relation that holds.
    every = np.arange(len(drop))
    coef = _fit(slice(0, n_c), every, np.ones(len(X)))
    resid, allowed = _judge(coef, every)
    close = np.abs(resid) <= allowed
    left = np.flatnonzero(~close.all(axis=0))

    def _dependent(cols: np.ndarray) -> int:
        """How many exact relations tie the dropped columns ``cols`` to the kept
        ones among the controls (integer arithmetic, no tolerance)."""
        used = np.sort(np.r_[keep, drop[cols]])
        _, _, piv = scipy.linalg.qr(raw[:n_c, used].T, mode="economic", pivoting=True)
        chosen = [int(i) for i in piv[: len(used)]]
        ints = _dyadic_ints(np.column_stack([np.ones(n_c), Xc_raw])[:, used])
        if _full_rank_mod_prime([list(ints[i]) for i in chosen], len(used)):
            return 0
        null = _exact_null_space(ints, chosen)
        return 0 if null is None else int(null.shape[1])

    # Exact dependencies first: they keep the rules by target.
    exact = _dependent(left) if left.size else 0
    if exact >= left.size:
        return []
    if exact:
        left = np.array([k for k in left if not _dependent(np.array([k]))], dtype=int)
    if left.size:
        scales = _judge(_fit(slice(None), left, np.ones(len(X))), left)[1]
        left = np.array(
            [
                k
                for k, w in zip(left, scales.T)
                if not ((w > 0).all() and _some_relation(int(k), w))
            ],
            int,
        )
    size_c = np.linalg.norm(X[:n_c], axis=0)
    involved = np.zeros(raw.shape[1], dtype=bool)
    for k in left:
        involved[drop[k]] = True
        involved[keep] |= np.abs(coef[:, k]) * size_c[keep] > 1e-3 * size_c[drop[k]]
    return [str(names[int(j) - 1]) for j in np.flatnonzero(involved) if 0 < j <= len(names)]


def _exact_int_columns(M: np.ndarray) -> Tuple[List[List[int]], List[int]]:
    """Finite floats as exact integers column by column: ``M[i, k] = ints[k][i] * 2**exps[k]``."""
    mant, expo = np.frexp(np.asarray(M, dtype=float).reshape(M.shape[0], -1))
    m_int = (mant * 2.0**53).astype(np.int64)
    e_int = expo.astype(np.int64) - 53
    ints, exps = [], []
    for k in range(m_int.shape[1]):
        nz = m_int[:, k] != 0
        e0 = int(e_int[nz, k].min()) if nz.any() else 0
        ints.append([int(m) << int(e - e0) if m else 0 for m, e in zip(m_int[:, k], e_int[:, k])])
        exps.append(e0)
    return ints, exps


def _exact_centered_design(
    X_raw: np.ndarray, xbar_c: np.ndarray
) -> Tuple[List[List[int]], List[int]]:
    """``[1, X_raw - xbar_c]`` exactly, as integer columns and their exponents."""
    n = X_raw.shape[0]
    cols, exps = [[1] * n], [0]
    stacked = np.vstack([X_raw.reshape(n, -1), np.asarray(xbar_c, dtype=float).reshape(1, -1)])
    ints, e = _exact_int_columns(stacked)
    for k in range(len(ints)):
        cols.append([v - ints[k][n] for v in ints[k][:n]])
        exps.append(e[k])
    return cols, exps


def _exact_dots(cols: List[List[int]], exps: List[int], gamma: np.ndarray) -> Tuple[List[int], int]:
    """``X @ gamma`` exactly: integers ``V`` with ``X_i' gamma = V_i * 2**E``."""
    g_int, g_exp = _exact_int_columns(np.asarray(gamma, dtype=float).reshape(1, -1))
    terms = [
        (cols[k], g_int[k][0], exps[k] + g_exp[k]) for k in range(len(cols)) if g_int[k][0] != 0
    ]
    n = len(cols[0])
    if not terms:
        return [0] * n, 0
    E = min(t[2] for t in terms)
    V = [0] * n
    for col, gk, ek in terms:
        f = gk << (ek - E)
        for i in range(n):
            if col[i]:
                V[i] += col[i] * f
    return V, E


def _to_float(num: int, den: int, exp: int) -> float:
    """``num / den * 2**exp``, correctly rounded (``_float``)."""
    if exp >= 0:
        return _float(Fraction(num << exp, den))
    return _float(Fraction(num, den << -exp))


def _float(x: Fraction) -> float:
    """An exact value rounded to float, NaN beyond float range.

    Only a quantity of a target Note #17 withholds can get there (an
    arbitrary counterfactual of that size); NaN keeps it from aborting the
    fit, and the masks withhold it anyway.
    """
    try:
        return float(x)
    except OverflowError:
        return float("nan")


def _exact_mean_contrast(
    delta_y: np.ndarray, Xt_raw: np.ndarray, xbar_c: np.ndarray, gamma: np.ndarray
) -> Tuple[float, float]:
    """``mean(Delta Y - X_t gamma)`` and ``mean(X_t gamma)``, exactly, rounded once."""
    V, E = _exact_dots(*_exact_centered_design(Xt_raw, xbar_c), gamma)
    n_t = len(V)
    mu_bar = Fraction(sum(V), n_t) * Fraction(2) ** E
    y_bar = sum((Fraction(float(y)) for y in delta_y), Fraction(0)) / n_t
    return _float(y_bar - mu_bar), _float(mu_bar)


def _covariate_unidentified_message(
    cells: Dict[Tuple, Dict[str, Any]], n_grid: int, post: Any, anticipation: int = 0
) -> str:
    """Warning text for covariate-adjusted cells the controls do not identify."""

    def _targets(mask: np.ndarray) -> List[str]:
        out = []
        if mask[0]:
            out.append("the overall ATT")
        if mask[1]:
            out.append("the overall ACRT")
        if mask[2 : 2 + n_grid].any():
            out.append("ATT(d)")
        if mask[2 + n_grid :].any():
            out.append("ACRT(d)")
        return out

    names = sorted({c for cc in cells.values() for c in cc["covariates"]})
    where = ", ".join(f"({g}, {t})" for g, t in sorted(cells))
    parts = []
    post_cells = {gt: cc for gt, cc in cells.items() if gt in post}
    for g in sorted({gt[0] for gt in post_cells}):
        est = np.any([cc["est"] for gt, cc in post_cells.items() if gt[0] == g], axis=0)
        inf = np.any([cc["inf"] for gt, cc in post_cells.items() if gt[0] == g], axis=0)
        bits = []
        if est.any():
            bits.append(f"{', '.join(_targets(est))} withheld")
        if (inf & ~est).any():
            bits.append(f"inference withheld for {', '.join(_targets(inf & ~est))}")
        if bits:
            parts.append(f"cohort {g}: {'; '.join(bits)}, with the event-study bins they enter")
    # Pre-period cells the event study keeps (it drops e < -anticipation
    # when anticipation > 0); the others feed no reported output.
    pre = sorted(
        gt
        for gt in cells
        if gt not in post and not (anticipation > 0 and gt[1] - gt[0] < -anticipation)
    )
    for label, pick in (
        ("event-study bin withheld", lambda cc: bool(cc["est"][0])),
        ("event-study bin inference withheld", lambda cc: bool(cc["inf"][0] and not cc["est"][0])),
    ):
        hit = [gt for gt in pre if pick(cells[gt])]
        if hit:
            parts.append(
                "pre-period cell(s) " + ", ".join(f"({g}, {t})" for g, t in hit) + f": {label}"
            )
    outside_es = sorted(gt for gt in cells if gt not in post and gt not in pre)
    if outside_es:
        parts.append(
            "pre-period cell(s) "
            + ", ".join(f"({g}, {t})" for g, t in outside_es)
            + ": group_time_effects only (outside the event study under anticipation)"
        )
    if all(cc["truncated"] for cc in cells.values()):
        return (
            f"ContinuousDiD: in cell(s) {where}, the covariates "
            f"({', '.join(names) or 'a combination of covariates'}) are so nearly "
            "collinear among the controls that the control outcome regression "
            "dropped a direction in which they differ, so the estimates would "
            f"depend on how the covariates are written. {'; '.join(parts)}. Drop one "
            "of these covariates, or enter their difference in place of one of "
            "them. A copy that storage at lower precision has changed can count as "
            "different (REGISTRY ContinuousDiD Note #17)."
        )
    text = (
        f"ContinuousDiD: in cell(s) {where}, treated units have covariate values "
        f"({', '.join(names) or 'a combination of covariates'}) outside the span of "
        "the controls' covariates, so the control outcome regression does not "
        "identify their counterfactual: it depends on how the covariates are "
        f"written. {'; '.join(parts)}."
    )
    if any(cc["whole_cell"] for cc in cells.values()):
        text += (
            " Under estimation_method='dr' the propensity model has no overlap "
            "there, so the overall ATT of such a cell and all that uses it are withheld."
        )
    return text + (
        " The controls give no comparison for those covariate values; controls "
        "that share them would (REGISTRY ContinuousDiD Note #17)."
    )


def _covariate_curve_message(
    cohorts: Dict[Any, Optional[List[str]]],
    gaps: Dict[str, Any],
    dvals: np.ndarray,
    discrete: bool,
    cells_only: bool = False,
) -> str:
    """Warning text for cohorts whose covariates leave the dose curve unidentified.

    ``cohorts`` maps each to its nearly collinear treated covariates, or None
    when it has too few treated units for them. ``cells_only``: one cohort,
    none of whose cells enters the overall results.
    """
    who = []
    for g, names in sorted(cohorts.items()):
        why = (
            "too few treated units, or too few distinct covariate values, at some doses"
            if names is None
            else f"covariates {', '.join(names) or '(a combination)'} are nearly collinear "
            "among its treated units"
        )
        who.append(f"cohort {_native(g)} ({why})")
    parts = []
    for name, mask in (("ATT(d)", gaps["att_d"]), ("ACRT(d)", gaps["acrt_d"])):
        if mask.any():
            sel = [_fmt_dose(d) for d in dvals[mask]]
            at = ", ".join(sel) if len(sel) <= 5 else f"{len(sel)} doses in [{sel[0]}, {sel[-1]}]"
            parts.append(f"{name} at {at}")
    if gaps["acrt_glob"]:
        parts.append("the overall ACRT")
    if cells_only:
        effect = (
            f"In one or more of its cells in group_time_effects, {', '.join(parts)} are NaN; "
            "the overall results do not use them."
        )
    else:
        effect = f"{', '.join(parts)} are NaN, with NaN inference. " if parts else ""
        if gaps["acrt_glob_inf"] and not gaps["acrt_glob"]:
            effect += (
                "The overall ACRT is identified, but its standard error uses the slope at each "
                "treated dose, which is not: its inference is NaN. "
            )
        effect += "The overall ATT does not use the curve."
    fewer = "" if discrete else "use degree=1 or fewer knots, "
    return (
        "ContinuousDiD: with covariates, ATT(d) averages the effect at dose d over the "
        "covariates of all treated units, which needs a slope in every covariate at that "
        f"dose. The treated units do not identify it for {', '.join(who)}. {effect} Merge "
        f"rare categories, drop a covariate, {fewer}or leave a small cohort out (REGISTRY "
        "ContinuousDiD Note #19)."
    )


def _doses_beyond_covariates(X_t: np.ndarray, level: np.ndarray, n_levels: int) -> np.ndarray:
    """Discrete doses whose units do not surround the average treated covariates.

    ``level`` is each treated unit's dose level. Entry ``[j, k]`` is True when
    the treated mean of covariate ``k`` lies outside the values found at level
    ``j``, so that ``ATT(d_j)`` extrapolates the linear model (REGISTRY
    ContinuousDiD Note #19).
    """
    W = X_t - X_t[0]  # a constant covariate is exactly 0
    mean = W.mean(axis=0)
    beyond = np.zeros((n_levels, W.shape[1]), dtype=bool)
    for j in range(n_levels):
        at = W[level == j]
        if len(at):
            beyond[j] = (mean < at.min(axis=0)) | (mean > at.max(axis=0))
    return beyond


def _covariate_overlap_message(cohorts: Dict[Any, Dict[float, List[str]]]) -> str:
    """Warning text for doses found by ``_doses_beyond_covariates``, by cohort."""
    who = []
    for g, doses in sorted(cohorts.items()):
        items = [f"{_fmt_dose(d)} ({', '.join(names)})" for d, names in sorted(doses.items())]
        more = f" and {len(items) - 5} more" if len(items) > 5 else ""
        who.append(f"cohort {_native(g)} at dose {', '.join(items[:5])}{more}")
    return (
        "ContinuousDiD: with covariates, ATT(d) averages the effect at dose d over the "
        "covariates of all treated units. At some doses the average treated covariate lies "
        f"outside the values found among that dose's units: {'; '.join(who)}. ATT(d) there, "
        "and the ACRT(d) and overall ACRT that use it, extend the linear covariate model "
        "beyond the data. This alone does not withhold an estimate; compare the covariates "
        "across doses before relying on one (REGISTRY ContinuousDiD Note #19)."
    )


def _enough_df(df: float, needed: float = _MIN_ERROR_DF) -> bool:
    """Whether a pool's effective residual df reach ``needed``.

    The trace ratio of an exact projection comes out within rounding of its
    integer rank (20 can come out as 19.999999999999993), so the comparison
    allows a relative ``1e-9``: relabelling the units cannot decide it.
    """
    return bool(df >= needed * (1.0 - 1e-9))


def _step_curve_message(num_knots: int) -> str:
    """Why a degree-0 spline with interior knots reports no slope."""
    return (
        f"ContinuousDiD: degree=0 with {num_knots} interior knot(s) fits a step curve, one "
        "average effect per dose bin. It jumps at the knots, so it has no slope there: "
        "ACRT(d) and the overall ACRT are NaN. ATT(d) and the overall ATT are not affected. "
        "Use degree=1 or higher to estimate ACRT (REGISTRY ContinuousDiD, Edge Cases)."
    )


def _new_withhold(n_grid: int) -> Dict[str, Any]:
    """Empty accumulator of the targets whose inference is withheld."""
    return {
        "att": False,
        "acrt_glob": False,
        "att_d": np.zeros(n_grid, dtype=bool),
        "acrt_d": np.zeros(n_grid, dtype=bool),
    }


def _modelled_dose_mask(dose: np.ndarray, lowest_dose: Optional[float]) -> np.ndarray:
    """Treated doses the dose regression models: finite and above 0, or above
    ``d_L`` by more than ``SATURATED_TOL`` under ``control_group="lowest_dose"``
    (the same comparison the fit uses to select its treated units)."""
    with np.errstate(invalid="ignore"):
        if lowest_dose is None:
            return np.isfinite(dose) & (dose > 0)
        return np.isfinite(dose) & (dose - lowest_dose > SATURATED_TOL)


def _cohort_treated_mask(precomp: Dict[str, Any], g: Any) -> np.ndarray:
    """The treated units of cohort ``g``'s cells: first treated at ``g``, dose > 0.

    Under lowest_dose (Remark 3.1) the lowest-dose group d_L is the comparison, so
    the treated units are those with doses strictly above d_L.
    """
    dose, lowest_dose = precomp["dose_vector"], precomp.get("lowest_dose")
    treated = dose > 0 if lowest_dose is None else dose - lowest_dose > SATURATED_TOL
    return (precomp["unit_cohorts"] == g) & treated


def _cohort_dose_ranges(
    precomp: Dict[str, Any], cohorts: List[Any], lowest_dose: Optional[float]
) -> Dict[Any, Tuple[float, float]]:
    """Each cohort's range of modelled doses (REGISTRY ContinuousDiD Deviation #16).

    Units of the cohort with a finite dose above 0 (above ``d_L`` under
    ``control_group="lowest_dose"``) and, with a survey design, positive
    weight. Cohorts with no such unit are left out.
    """
    dose = precomp["dose_vector"]
    cohort_of = precomp["unit_cohorts"]
    usw = precomp.get("unit_survey_weights")
    keep = _modelled_dose_mask(dose, lowest_dose)
    if usw is not None:
        keep &= usw > 0
    ranges: Dict[Any, Tuple[float, float]] = {}
    for g in cohorts:
        d = dose[keep & (cohort_of == g)]
        if d.size:
            ranges[g] = (float(d.min()), float(d.max()))
    return ranges


# Dose ranges are compared exactly (Deviation #16): the overlap of the cohort
# ranges and the support mask use the observed endpoints, so no gap between
# ranges, however narrow, is bridged. The only slack is for grid points the fit
# computes itself: a default-grid quantile within a few ulps of the common
# range (each endpoint's own ulps) is rounding, and is snapped onto it.
_RANGE_ULPS = 4


def _widened(lo: float, hi: float) -> Tuple[float, float]:
    """A dose range widened by ``_RANGE_ULPS`` ulps at each endpoint."""
    return (
        float(lo - _RANGE_ULPS * np.spacing(abs(lo))),
        float(hi + _RANGE_ULPS * np.spacing(abs(hi))),
    )


def _common_range(ranges: Dict[Any, Tuple[float, float]]) -> Optional[Tuple[float, float]]:
    """Intersection of the cohort ranges, or None when they do not overlap."""
    lo = max(r[0] for r in ranges.values())
    hi = min(r[1] for r in ranges.values())
    return (lo, hi) if lo <= hi else None


def _single_dose_message(single: Dict[Any, float]) -> str:
    """Warning text for contributing cohorts with a single distinct dose."""
    parts = ", ".join(f"cohort {g} (dose {_fmt_dose(d)})" for g, d in sorted(single.items()))
    return (
        "ContinuousDiD: ACRT(d) and overall ACRT are not identified: "
        f"{parts} received a single dose, so the slope of its dose-response "
        "curve is not identified (CGBS Assumption 2-MP); they are NaN, with NaN "
        "inference. ATT(d) at doses inside every cohort's range is kept unless "
        "another cohort's doses do not identify the spline there."
    )


# Relative cutoff for a spline target the treated doses do not identify: the
# share of a target row left outside the design's row space, and its error on a
# curve of unit size over the cohort's own doses.
_ROW_SPACE_TOL = 1e-6


def _outside_row_space(
    design: np.ndarray, rows: np.ndarray, basis: np.ndarray, dropped: bool = False
) -> np.ndarray:
    """Rows ``c`` whose value ``c' beta`` the design does not identify.

    ``c' beta`` is the same for every least-squares solution only when ``c``
    lies in the row space of ``design``; otherwise it depends on which
    columns the rank rule drops. Measured on the column-normalised design,
    projected onto the fitted directions ``basis`` (``U`` of the dose solve), so the answer does not depend on the
    basis scaling. When the solver ``dropped`` a column, the design's own
    leading directions can differ slightly from the fitted ones, and a row must
    lie in both. REGISTRY ContinuousDiD Deviation #16.
    """
    col_norm = np.linalg.norm(design, axis=0)
    col_norm[col_norm == 0] = 1.0
    unit = design / col_norm
    spaces = [np.linalg.svd(basis.T @ unit, full_matrices=False)[2].T]
    if dropped:
        spaces.append(_truncated_svd(unit)[2])
    u = rows / col_norm
    size = np.linalg.norm(u, axis=1)
    resid = np.max([np.linalg.norm(u - (u @ v) @ v.T, axis=1) for v in spaces], axis=0)
    return resid > _ROW_SPACE_TOL * np.where(size > 0, size, np.inf)


def _local_curve_miss(
    op: Dict[str, Any],
    kept: np.ndarray,
    rows: np.ndarray,
    local_rows: np.ndarray,
    local_design: np.ndarray,
) -> np.ndarray:
    """Targets (``rows`` of the spline basis) the dose fit gets wrong.

    ``local_design`` holds functions that span the spline on the cohort's own
    dose range, at the units with positive weight, and ``local_rows`` their true value at
    each target. Fitting each function without noise and reading off the target
    shows what the dropped directions cost, in units of the curve's own size;
    ``_outside_row_space`` sees only how small they are in the pooled basis.
    An error that is not finite counts as a miss.
    """
    used = op["sw"] > 0
    weighted = op["sw"][used, np.newaxis] * local_design
    coef = (op["vs"] @ (op["basis"][used].T @ weighted)) / op["col_norm"][:, np.newaxis]
    error = np.max(np.abs(rows[:, kept] @ coef - local_rows), axis=1)
    return ~(error <= _ROW_SPACE_TOL)


def _local_spline(
    x: np.ndarray, lo: float, hi: float, knots: np.ndarray, degree: int
) -> Tuple[np.ndarray, np.ndarray]:
    """Values and slopes at ``x`` of functions spanning the spline on [lo, hi].

    The powers of the dose, scaled to [-1, 1], and one truncated power per
    interior knot; a knot repeated ``m`` times (heaped doses put quantiles on
    one value) adds the ``m - 1`` next lower powers. Slopes are per unit of
    the scaled dose.
    """
    half = (hi - lo) / 2
    u = (x - (lo + half)) / half
    value = [u**k for k in range(degree + 1)]
    slope = [k * u ** max(k - 1, 0) for k in range(degree + 1)]
    for t, times in zip(*np.unique(knots, return_counts=True)):
        if lo < t < hi:
            past, on = np.maximum((x - t) / half, 0.0), x >= t
            for k in range(degree, max(degree - int(times), -1), -1):
                value.append(past**k * on)
                slope.append(k * past ** max(k - 1, 0) * on)
    return np.column_stack(value), np.column_stack(slope)


def _spline_truncated_message(cohorts: Dict[Any, int], cells_only: bool = False) -> str:
    """Warning text for cohorts whose spline the dose solve cut short.

    ``cells_only``: no cell of these cohorts enters the overall results, so
    only their own ``group_time_effects`` curves are withheld.
    """
    withheld = (
        "The curves (att_d, acrt_d, acrt_glob) of their cells in group_time_effects are NaN; "
        "the overall results do not use them."
        if cells_only
        else "ATT(d), ACRT(d) and overall ACRT are NaN, with NaN "
        "inference; the overall ATT does not use the curve."
    )
    who = ", ".join(f"cohort {g} ({n} distinct doses)" for g, n in sorted(cohorts.items()))
    return (
        f"ContinuousDiD: the dose-response spline of {who} cannot be fitted "
        "numerically: the solver dropped part of it, and the curve that is left can "
        "be far from the spline. The doses are too close together relative to the "
        f"pooled dose range. {withheld} A lower degree or fewer knots can restore "
        "them; so can fitting the cohort on its own (REGISTRY ContinuousDiD "
        "Deviation #16)."
    )


def _spline_unidentified_message(
    cohorts: Dict[Any, int],
    att_d: np.ndarray,
    acrt_d: np.ndarray,
    acrt_glob: bool,
    acrt_glob_inf: bool,
    dvals: np.ndarray,
    degree: int,
    num_knots: int,
) -> str:
    """Warning text for targets a contributing cohort's doses do not identify."""
    who = ", ".join(f"cohort {g} ({n} distinct doses)" for g, n in sorted(cohorts.items()))
    parts = []
    for name, m in (("ATT(d)", att_d), ("ACRT(d)", acrt_d)):
        if m.any():
            sel = dvals[m]
            parts.append(
                f"{name} at {int(m.sum())} grid dose(s) in "
                f"[{_fmt_dose(sel.min())}, {_fmt_dose(sel.max())}]"
            )
    if acrt_glob:
        parts.append("overall ACRT")
    lead = (
        f"ContinuousDiD: the doses of {who} do not identify the dose-response spline "
        f"(degree {degree}, {num_knots} interior knot(s)) at every target: its fitted "
        "curve there depends on which basis columns the solver drops. "
    )
    body = f"{'; '.join(parts)} are NaN, with NaN inference. " if parts else ""
    if acrt_glob_inf:
        body += (
            "The overall ACRT is identified, but its standard error uses the slope at "
            "each treated dose, which is not: its inference is NaN. "
        )
    return (
        lead
        + body
        + ("A lower degree or fewer knots identifies them (REGISTRY ContinuousDiD Deviation #16).")
    )


def _fmt_dose(x: float) -> str:
    """A dose for a message: 4 significant digits unless that changes its value."""
    short = f"{x:.4g}"
    return short if float(short) == float(x) else repr(float(x))


def _dose_support_message(mask: np.ndarray, info: Dict[str, Any]) -> str:
    """Warning text for doses outside a contributing cohort's range.

    Endpoints print at full precision when 4 digits would change them, so a
    printed range can be passed back as ``dvals``.
    """
    parts = []
    for g, (lo, hi, n_out, d_min, d_max) in info["cohorts"].items():
        if lo is None:
            parts.append(f"cohort {g} (no modelled dose)")
            continue
        parts.append(
            f"cohort {g} (doses {_fmt_dose(lo)} to {_fmt_dose(hi)}): {n_out} dose(s) in "
            f"[{_fmt_dose(d_min)}, {_fmt_dose(d_max)}]"
        )
    common = info["common"]
    if any(v[0] is None for v in info["cohorts"].values()):
        remedy = "A contributing cohort has no modelled dose, so no dose is identified for it."
    elif common is not None:
        remedy = (
            "Choose dvals inside every cohort's dose range "
            f"([{_fmt_dose(common[0])}, {_fmt_dose(common[1])}])."
        )
    else:
        remedy = (
            "The cohorts' dose ranges do not overlap, so no dose is identified for "
            "every cohort; estimate each cohort separately."
        )
    return (
        "ContinuousDiD: ATT(d) and ACRT(d) are not identified at doses outside a "
        "contributing cohort's dose range (CGBS Assumption 2-MP); they are NaN at "
        f"{int(mask.sum())} of {mask.size} grid doses: " + "; ".join(parts) + ". " + remedy
    )


def _fold_exposure(withhold: Dict[str, Any], exposure: Dict[str, Any]) -> None:
    withhold["att"] = withhold["att"] or bool(exposure.get("att", True))
    withhold["acrt_glob"] = withhold["acrt_glob"] or bool(exposure["acrt_glob"])
    withhold["att_d"] |= exposure["att_d"]
    withhold["acrt_d"] |= exposure["acrt_d"]


def _accumulate_withhold(withhold: Dict[str, Any], info: Dict[str, Any]) -> None:
    """Fold one weighted cell's variance flags into the accumulator.

    The control-side rule (Deviation #11) always exposes the overall ATT; the
    treated-side rule (Note #15) carries its own exposure, set whenever a
    whole cohort or a discrete dose level is flagged.
    """
    if info.get("control_variance_unidentified", False):
        _fold_exposure(withhold, info["exposure"])
    treated_exposure = info.get("treated_exposure")
    if treated_exposure is not None:
        _fold_exposure(withhold, treated_exposure)
    if info.get("treated_mean_unidentified", False):  # Note #21
        withhold["att"] = True


def _build_continuous_aggregation_kit(
    estimator: "ContinuousDiD",
    gt_results: Dict[Tuple, Dict],
    gt_bootstrap_info: Dict[Tuple, Dict],
    precomp: Dict[str, Any],
    resolved_survey: Optional["ResolvedSurveyDesign"],
    has_post_cells: bool,
    survey_df: Optional[int],
    survey_metadata: Optional[Any],
    design_unit_rows: Optional[np.ndarray] = None,
    cell_scales: Optional[Dict[Tuple, Optional[float]]] = None,
) -> AggregationKit:
    """Build the post-fit aggregation kit for ContinuousDiD (row M-025).

    ``influence`` is empty BY DESIGN: the event-study recompute reads the
    pruned per-cell payload + unit-level arrays in ``bookkeeping``, not a
    per-unit EIF dict on the kit's influence contract; the ``simple`` /
    ``dose`` levels are pure views over stored public results fields and
    never read the kit at all.

    On bootstrap fits (``n_bootstrap > 0``) the kit is SCALARS-ONLY:
    ``aggregate('event_study')`` relays the fit-time surface (the
    percentile event study materialized by ``fit()``) without reading any
    payload, and the views never read the kit, so a populated payload
    there would be pure dead retention. The scalars still distinguish the
    bootstrap relay gate from the legacy-pickle no-kit ValueError.
    """
    is_bootstrap = estimator.n_bootstrap > 0
    gt_summary: Dict[Tuple, Dict[str, Any]] = {}
    gt_es_payload: Dict[Tuple, Dict[str, Any]] = {}
    if not is_bootstrap:
        for gt, r in gt_results.items():
            cov_cell = r.get("_covariate_cell")
            gt_summary[gt] = {
                # NaN where the controls leave the cell's ATT to the solver's
                # choice (Note #17).
                "att_glob": (
                    np.nan if cov_cell is not None and cov_cell["est"][0] else float(r["att_glob"])
                ),
                "n_treated": int(r["n_treated"]),
                "_is_reference_cell": r.get("_is_reference_cell", False),
            }
            b_info = gt_bootstrap_info.get(gt, {})
            if not b_info:
                gt_es_payload[gt] = {}
                continue
            pruned = {k: b_info[k] for k in _ES_PAYLOAD_KEYS if k in b_info}
            cov_if = b_info.get("cov_if")
            pruned["cov_if"] = (
                {
                    "cell_indices": cov_if["cell_indices"],
                    "if_att_glob": cov_if["if_att_glob"],
                }
                if cov_if is not None
                else None
            )
            gt_es_payload[gt] = pruned
    bookkeeping: Dict[str, Any] = {
        "gt_summary": gt_summary,
        "gt_es_payload": gt_es_payload,
        "n_units": None if is_bootstrap else precomp["n_units"],
        "unit_cohorts": None if is_bootstrap else precomp["unit_cohorts"],
        "unit_survey_weights": (None if is_bootstrap else precomp.get("unit_survey_weights")),
        "unit_first_panel_row": (None if is_bootstrap else precomp["unit_first_panel_row"]),
        # PANEL-LEVEL design ref (locked decision: the unit-level collapse
        # stays inside the verbatim recompute body; on replicate designs
        # this carries the (n_obs x R) replicate matrix - documented in
        # the REGISTRY memory contract).
        "resolved_survey": None if is_bootstrap else resolved_survey,
        # Unit rows of ``resolved_survey`` for the variance collapse - the
        # fit's matched (design, rows) pair; with dropped zero-dose units on
        # a TSL design the rows include them, appended at zero weight
        # (REGISTRY ContinuousDiD Note #13). Read with .get by the recompute:
        # kits pickled before the key existed collapse at
        # unit_first_panel_row, matching the design they stored.
        "design_unit_rows": None if is_bootstrap else design_unit_rows,
        "has_post_cells": has_post_cells,
        # Jackknife standard errors by relative period (REGISTRY ContinuousDiD Note
        # #21). Read with .get: older kits, and fits without such a design, use the
        # linear ones.
        "event_study_jackknife": (
            None if is_bootstrap else (precomp.get("jackknife") or {}).get("event_study")
        ),
        # Largest |outcome| per cell, for the rounding-level SE screen.
        "outcome_scales": None if is_bootstrap else cell_scales,
        "survey_df": survey_df,
        "n_bootstrap": estimator.n_bootstrap,
        "base_period": estimator.base_period,
        # Fit-final COPY - the ES carrier metadata source; never the
        # mutable public field (post-fit mutation of replicate_method /
        # df_survey must not reach post-fit provenance).
        "survey_metadata": (
            dataclasses.replace(survey_metadata) if survey_metadata is not None else None
        ),
    }
    return AggregationKit(
        bookkeeping=bookkeeping,
        influence={},
        alpha=estimator.alpha,
        anticipation=estimator.anticipation,
        cband=False,
        bootstrap=None,
    )


class ContinuousDiD(_ContinuousDiDAggregationMixin, BaseEstimator):
    """
    Continuous Difference-in-Differences estimator.

    Implements the methodology from Callaway, Goodman-Bacon & Sant'Anna (2024)
    for estimating dose-response curves when treatment has a continuous intensity.

    Parameters
    ----------
    degree : int, default=3
        B-spline degree (3 = cubic).
    num_knots : int, default=0
        Number of interior knots for the B-spline basis, placed at quantiles
        of the treated doses (of units with positive survey weight). When many
        units share a dose, a knot that falls on the lowest or highest dose, or
        repeats one dose more than ``degree - 1`` times (once for a linear
        spline), is left out with a warning; the results report the number used.
    dvals : array-like, optional
        Custom dose evaluation grid. If None, uses the quantile-based default
        (10th to 99th percentile of the treated doses), restricted on the
        spline path to the doses inside the dose range of every cohort that can
        contribute (one with a post-treatment period and its base period in
        the panel); when those ranges do not overlap, the pooled grid is kept.
        A grid dose, or an explicit value, outside the range of a cohort that
        actually contributes a fitted post-treatment cell
        returns NaN for ATT(d), ACRT(d) and their inference, with a
        ``UserWarning`` (REGISTRY ContinuousDiD Deviation #16); the
        ``ValueError`` for ``dvals <= d_L`` under ``lowest_dose`` and for
        off-level values on the discrete path still applies.
    control_group : str, default="never_treated"
        ``"never_treated"``, ``"not_yet_treated"``, or ``"lowest_dose"``.
        ``"lowest_dose"`` implements Remark 3.1 (CGBS 2024) for settings with no
        never-treated / zero-dose units (``P(D=0) = 0``): the lowest-dose group
        ``d_L`` becomes the comparison and the estimand is ``ATT(d) − ATT(d_L)``.
        Requires a genuine lowest-dose group (``>= 2`` units at ``d_L``, i.e.
        ``P(D=d_L) > 0``) and no never-treated units present. Single-cohort only
        (multi-cohort and ``covariates=`` raise ``NotImplementedError``).
    anticipation : int, default=0
        Number of periods of treatment anticipation. Must be a
        non-negative integer; ``bool`` is rejected.
    base_period : str, default="varying"
        Under both options post-treatment cells are measured from the last
        observed period before ``g - anticipation``. ``"universal"`` uses that
        period for pre-treatment cells too; ``"varying"`` uses the last
        observed period before ``t``. In a bootstrapped event study, an event
        time containing only reference cells has effect zero and NaN inference.
    alpha : float, default=0.05
        Significance level for confidence intervals.
    n_bootstrap : int, default=0
        Number of multiplier bootstrap iterations. 0 for analytical SEs only.
    bootstrap_weights : str, default="rademacher"
        Bootstrap weight type: ``"rademacher"``, ``"mammen"``, or ``"webb"``.
    seed : int, optional
        Random seed for reproducibility.
    rank_deficient_action : str, default="warn"
        Action for rank-deficient B-spline OLS: ``"warn"``, ``"error"``, or ``"silent"``.
    estimation_method : str, default="dr"
        Covariate-adjustment method (only used when ``covariates`` is set):
        ``"reg"`` (outcome regression) or ``"dr"`` (doubly-robust, the default).
        ``"ipw"`` raises ``NotImplementedError``: it has no outcome regression
        to separate the covariates from the dose. ``reg`` and ``dr`` share
        the shape of the dose curve, and ACRT(d) except at the lowest
        discrete dose (measured from the fixed zero-dose baseline, so ``dr``
        also moves the overall ACRT there); ``dr`` differs in the ``att`` /
        ATT(d) level and in its doubly-robust standard errors.
        A covariate collinear among the controls only leaves the treated
        counterfactual unidentified: the targets it moves are withheld, and
        under ``"dr"`` the whole cell (REGISTRY ContinuousDiD Note #17).
    pscore_trim : float, default=0.01
        Propensity-score trimming bound for the ``dr`` path (scores clipped to
        ``[pscore_trim, 1 - pscore_trim]``). Must be in ``(0, 0.5)`` and
        large enough that ``1 - pscore_trim < 1`` in float64 (a sub-ulp
        trim would disable the upper clip).
    epv_threshold : float, default=10.0
        Events-per-variable threshold for the ``dr`` propensity logit diagnostics.
    pscore_fallback : str, default="error"
        Action when ``dr`` propensity estimation raises (the logit IRLS fails
        with a ``LinAlgError`` / ``ValueError``, e.g. perfect separation or rank
        deficiency): ``"error"`` (re-raise — the default, fail-closed so a `dr`
        fit never silently degrades to a non-DR estimate) or ``"unconditional"``
        (fall back to an unconditional propensity with a warning; the affected
        cells are then reg-like — use only when you knowingly accept that). Note:
        low events-per-variable emits a diagnostic warning but does not itself
        trigger the fallback.
    treatment_type : str, default="continuous"
        Dose-response model: ``"continuous"`` (B-spline sieve, the default) or
        ``"discrete"`` (saturated per-dose-level regression, CGBS 2024 Eq. 4.1).
        On the discrete path each distinct dose level gets its own effect
        coefficient — ``ATT(d_j) = mean_{D=d_j}(ΔY) − control`` (a per-level 2×2
        DiD) — and ``ACRT(d_j)`` is the paper's backward finite difference on the
        grid ``{0, d_1, ..., d_J}`` (``ACRT(d_1) = ATT(d_1)/d_1``, so a binary
        dose ``D in {0, 1}`` gives ``ACRT = ATT``). It composes with
        ``covariates`` and ``survey_design``. Without survey weights or
        covariates, and with a single post-treatment ``(g, t)`` cell, the
        analytical standard error of ``ATT(d_j)`` is the per-level 2×2 DiD
        standard error, corrected for leverage (REGISTRY Note #18), except where the
        cell's control-side variance is not identified and the exposed
        inference is NaN - see ``fit`` Warns - and at a level held by a single
        unit, whose error adds a plug-in variance (REGISTRY Note #14).
        Analytical intervals for that term use a normal approximation.
        The bootstrap draws a reflected, standardized peer residual plus a
        normal term for the error in the peers' mean and rescales to variance one.
        Each cell standardizes its own pool and counts frequency weights as
        observations. Overall and dose targets that combine several post-treatment
        cells of the unit keep the normal draws, as does any target whose pool is
        missing or unusable (fewer than 20 suitable peers). With fewer than 500
        suitable peers the interval runs to the outer limits of the ones from peer
        and from normal draws: it is never narrower than with normal draws alone,
        and often covers more than its level. Event-study bins use their own
        cells. Peers must share the unit's error distribution, and a jump that
        hardly any of them shows is missed.
        Several cells average, and
        several cohorts add the sampling variability of the cohort shares. With survey
        weights the analytical SE is the square root of the design-based variance
        of the survey-weighted per-unit influence function (Taylor linearization
        or replicate weights), plus, unless the design has weights only, the part
        its residuals miss (REGISTRY Note #20), with a jackknife for the control
        mean, the cohort shares and overall ACRT's average over doses (Note #21).
        Multi-cohort fits must share the same dose support across cohorts (else
        ``NotImplementedError``); an off-support ``dvals`` value raises
        ``ValueError``. On the default spline path cohorts may differ in dose
        range; ATT(d) and ACRT(d) are reported only at doses inside every
        contributing cohort's range (see ``dvals``).

    Examples
    --------
    >>> from diff_diff import ContinuousDiD, generate_continuous_did_data
    >>> data = generate_continuous_did_data(n_units=200, seed=42)
    >>> est = ContinuousDiD(n_bootstrap=199, seed=42)
    >>> results = est.fit(data, outcome="outcome", unit="unit",
    ...                   time="period", first_treat="first_treat",
    ...                   dose="dose")
    >>> results.att  # doctest: +SKIP
    >>> results.aggregate("dose")  # doctest: +SKIP
    """

    _VALID_CONTROL_GROUPS = {"never_treated", "not_yet_treated", "lowest_dose"}
    _VALID_BASE_PERIODS = {"varying", "universal"}
    _VALID_ESTIMATION_METHODS = {"reg", "dr", "ipw"}
    _VALID_TREATMENT_TYPES = {"continuous", "discrete"}
    # REGISTRY ContinuousDiD Note #17: withhold covariate-adjusted targets the
    # controls do not identify. Private switch; False restores the unguarded
    # fit exactly (benchmarks and old-kit tests).
    _covariate_guard = True

    def __init__(
        self,
        degree: int = 3,
        num_knots: int = 0,
        dvals: Optional[np.ndarray] = None,
        control_group: str = "never_treated",
        anticipation: int = 0,
        base_period: str = "varying",
        alpha: float = 0.05,
        n_bootstrap: int = 0,
        bootstrap_weights: str = "rademacher",
        seed: Optional[int] = None,
        rank_deficient_action: str = "warn",
        estimation_method: str = "dr",
        pscore_trim: float = 0.01,
        epv_threshold: float = 10.0,
        pscore_fallback: str = "error",
        treatment_type: str = "continuous",
    ):
        self.degree = degree
        self.num_knots = num_knots
        self.dvals = np.asarray(dvals, dtype=float) if dvals is not None else None
        self.control_group = control_group
        self.anticipation = anticipation
        self.base_period = base_period
        self.alpha = alpha
        validate_n_bootstrap(n_bootstrap)
        self.n_bootstrap = n_bootstrap
        self.bootstrap_weights = bootstrap_weights
        self.seed = seed
        self.rank_deficient_action = rank_deficient_action
        self.estimation_method = estimation_method
        self.pscore_trim = pscore_trim
        self.epv_threshold = epv_threshold
        self.pscore_fallback = pscore_fallback
        self.treatment_type = treatment_type
        self._validate_constrained_params()

    def _validate_constrained_params(self) -> None:
        """Validate control_group, base_period, and estimation_method values.

        Also validates ``anticipation`` and re-assigns it as a normalized
        Python ``int`` — idempotent on an already-normalized value, so a
        re-run never changes fitted config.
        """
        if self.control_group not in self._VALID_CONTROL_GROUPS:
            raise ValueError(
                f"Invalid control_group: '{self.control_group}'. "
                f"Must be one of {self._VALID_CONTROL_GROUPS}."
            )
        self.anticipation = validate_anticipation(self.anticipation)
        if self.base_period not in self._VALID_BASE_PERIODS:
            raise ValueError(
                f"Invalid base_period: '{self.base_period}'. "
                f"Must be one of {self._VALID_BASE_PERIODS}."
            )
        if self.estimation_method not in self._VALID_ESTIMATION_METHODS:
            raise ValueError(
                f"Invalid estimation_method: '{self.estimation_method}'. "
                f"Must be one of {self._VALID_ESTIMATION_METHODS}."
            )
        if self.pscore_fallback not in {"unconditional", "error"}:
            raise ValueError(
                f"Invalid pscore_fallback: '{self.pscore_fallback}'. "
                "Must be 'unconditional' or 'error'."
            )
        # Shared helper (utils.validate_pscore_trim): rejects 0 (which would
        # disable the overlap clip) and non-real-scalar inputs, coerces to float.
        self.pscore_trim = validate_pscore_trim(self.pscore_trim)
        if not (np.isfinite(self.epv_threshold) and self.epv_threshold > 0):
            raise ValueError(
                f"Invalid epv_threshold: {self.epv_threshold}. Must be finite and > 0."
            )
        if self.treatment_type not in self._VALID_TREATMENT_TYPES:
            raise ValueError(
                f"Invalid treatment_type: '{self.treatment_type}'. "
                f"Must be one of {self._VALID_TREATMENT_TYPES}."
            )

    # get_params/set_params come from BaseEstimator.

    # ------------------------------------------------------------------
    # Main fit
    # ------------------------------------------------------------------

    def fit(
        self,
        data: pd.DataFrame,
        outcome: str,
        unit: str,
        time: str,
        first_treat: str,
        dose: str,
        survey_design: Optional["SurveyDesign"] = None,
        covariates: Optional[List[str]] = None,
    ) -> ContinuousDiDResults:
        """
        Fit the continuous DiD estimator.

        Parameters
        ----------
        data : pd.DataFrame
            Panel data, one row per unit and period; repeated (unit, time)
            rows are refused (input contract IC-09).
        outcome : str
            Outcome column name.
        unit : str
            Unit identifier column.
        time : str
            Time period column.
        first_treat : str
            First treatment period column (0 or inf for never-treated).
        dose : str
            Continuous dose column.
        survey_design : SurveyDesign, optional
            Survey design specification for design-based inference.
            Supports weighted estimation and Taylor series linearization
            variance with strata, PSU, and FPC. Treated units with zero dose
            are dropped from estimation but kept in the variance design at
            zero weight, so strata, PSU counts, FPC and the survey degrees of
            freedom come from the full design (for replicate-weight designs
            this equals using the retained units' design).

        covariates : list of str, optional
            Column names of covariates for **conditional** parallel trends
            (``E[ΔY(0) | D=d, X] = E[ΔY(0) | D=0, X]``). When ``None``
            (default) the estimator uses unconditional parallel trends.
            The overall ATT and the event study use a covariate-adjusted
            per-cell control counterfactual (see ``estimation_method``). The
            dose curve averages the effect at each dose over the covariates of
            all treated units, from a regression among them with a separate
            covariate slope per dose level or spline term; it assumes strong
            parallel trends given ``X`` (REGISTRY ContinuousDiD Note #19).
            Covariates are read from the base period of each ``(g, t)``
            comparison. Not currently
            composable with ``survey_design=`` (raises
            ``NotImplementedError``) or ``control_group="lowest_dose"``.

        Returns
        -------
        ContinuousDiDResults

        Warns
        -----
        UserWarning
            When a cohort has no observed period before ``g - anticipation``
            and so no base period: none of its effects can be estimated, and
            the results average the other cohorts. Its doses still help place
            the spline knots and the default dose grid. The fit raises when no
            cohort has a valid cell.
        UserWarning
            When the replicate weights of a JK1 or JKn design with a
            ``replicate_scale`` are, on average, more than 10% off the scale of
            the full weights. They are put on that scale for every fit, so
            ``replicate_scale`` must not correct for it (REGISTRY ContinuousDiD
            Note #21).
        UserWarning
            When, on a discrete dose, a cohort treated after the panel ends has
            no unit with positive survey weight at some dose level: its
            pre-treatment effects are left out of the event study.
        UserWarning
            When the control-side variance of a ``(g, t)`` cell that a returned
            estimate uses is not identified: the cell has a single
            positive-weight control, a control the covariate outcome
            regression fits exactly, or (under a survey design) every control
            in one PSU or, on a replicate-weight design, in one replicate
            cluster (the same replicate-weight ratios). Point estimates are
            kept (unless REGISTRY ContinuousDiD Note #17 withholds them); the
            standard error,
            t-statistic, p-value and confidence interval are NaN for every
            estimate the cell's control side enters (the overall ATT, ATT(d)
            and the event-study bins; ACRT(d) at the lowest level of a discrete
            dose and the overall ACRT there; every ACRT target of a
            rank-deficient spline design without covariates). Controls
            in a certainty or full-census stratum are exempt. See REGISTRY
            ContinuousDiD Deviation #11.
        UserWarning
            Under a survey design, when two or more positive-weight treated
            units of a ``(g, t)`` cell that a returned estimate uses all lie in
            one PSU or replicate cluster (or, on a discrete dose, all those at
            one dose level do). Point estimates are kept; inference is NaN for
            every estimate the cell enters (overall ATT, ATT(d), ACRT(d),
            overall ACRT, the event-study bins), or for a dose level only for
            the ATT(d) and ACRT(d) that depend on it and the overall ACRT when
            it does. Treated units in a certainty or full-census stratum are
            exempt. See REGISTRY ContinuousDiD Note #15.
        UserWarning
            With strata, an FPC, PSUs or replicate weights, when the mean of a
            ``(g, t)`` cell's treated or control units is gone without one
            sampling unit: a cohort has a single treated unit, one PSU holds all
            the weight of a side, or a replicate gives a side no weight. The
            overall ATT and the event-study bins that use the cell get NaN
            inference (and, for the control side, ATT(d) and the ACRT that uses
            the control mean; for the treated side, overall ACRT, unless the
            slope is the same at every dose); estimates are kept. See REGISTRY ContinuousDiD
            Note #21.
        UserWarning
            On the spline path, when a contributing cohort's doses cover so
            small a share of the pooled range (about 1% or less under the
            default cubic) that the solver can fit only a lower-order curve:
            ATT(d), ACRT(d) and overall ACRT are NaN with NaN inference. A
            cohort with no cell in the overall results loses only its own
            curves in ``group_time_effects``. The rule checks that the fit
            reproduces curves that vary on the scale of the cohort's range; a
            reduced fit can still be reported, with a wrong estimate and
            interval, for a curve with a spike much narrower than that range
            at a knot, or with outcome noise millions of times smaller than
            the curve. See REGISTRY ContinuousDiD Deviation #16.
        UserWarning
            When the dose-response regression fits a treated unit exactly: the
            only positive-weight unit of its cohort at a discrete dose level, or
            the only one that identifies part of the spline (for example one
            unit above the highest interior knot). Its residual is zero, so the
            standard errors add a model-based variance for its error, pooled
            from the cell's other treated units or else its controls (and for a
            cohort's only treated unit, in the overall ATT and the event study of a
            fit without a design or with weights only).
            The warning says when nothing estimates that variance (every dose
            target of the cell gets NaN inference, and the overall ATT for a
            cohort's only treated unit), and when the unit is also a
            not-yet-treated control (that covariance is not included).
            See REGISTRY ContinuousDiD Notes #14 and #20.
        UserWarning
            Under a survey design with PSUs or replicate weights, when nothing
            estimates the variance of a shock shared within a PSU (for example
            as many treated PSUs as basis functions, one dose each, and all
            controls in one certainty PSU): ATT(d), ACRT(d) and the overall ACRT
            get NaN inference. See REGISTRY ContinuousDiD Note #20.
        UserWarning
            On the spline path, when a dose grid value lies outside the dose
            range of a cohort that contributes to the aggregate: the cohort's
            curve there would be extrapolated, so ATT(d), ACRT(d) and their
            inference are NaN at that dose. The overall ATT, overall ACRT and
            the event study are unaffected (on replicate-weight designs a
            withheld dose no longer lowers the survey df they use). The default grid is already
            restricted to the common range, so this comes from explicit
            ``dvals`` or from cohort ranges that do not overlap. See REGISTRY
            ContinuousDiD Deviation #16.
        UserWarning
            On the spline path, when a contributing cohort has a single
            distinct dose: its slope is not identified, so ACRT(d) and
            overall ACRT are NaN with NaN inference (Deviation #16).
        UserWarning
            On the spline path, when a contributing cohort's positive-weight
            treated doses are too few distinct values for the spline (degree
            and knots) to identify a target - an ATT(d) between its doses, an
            ACRT(d), or the overall ACRT - so the fitted value there depends on
            which basis columns the solver drops. Those targets are NaN with
            NaN inference, as are the cohort's own entries in
            ``group_time_effects`` (Deviation #16).
        UserWarning
            With ``covariates=``, when treated units' covariates lie outside
            the span of the controls' covariates (a covariate collinear among
            the controls only, or a category no control has): their
            counterfactual depends on how the covariates are written. The
            overall ATT and every target that uses it (ATT(d); with discrete
            doses the lowest ACRT(d) and the overall ACRT) are NaN with NaN
            inference, or keep the estimate with NaN inference when, under
            ``reg``, the shifts sum to zero. The other slopes use no control
            and are kept. Fires under ``rank_deficient_action="warn"`` and
            ``"silent"``; under ``"error"`` the rank-deficient control design
            raises first. See REGISTRY ContinuousDiD Note #17.
        UserWarning
            With ``covariates=``, when covariates are so nearly collinear among
            the controls that the outcome regression drops a direction
            (singular-value ratio at or below about ``1e-7``) in which they
            differ by more than rounding (a relative ``1e-12``; rounding a
            copy to float32 can exceed that): the overall ATT and the targets
            that use it are NaN with NaN inference, under ``reg`` and ``dr``. Under
            ``rank_deficient_action="error"`` a column dropped by the rank
            check raises first; a direction dropped inside the solve is
            withheld under any action. See REGISTRY ContinuousDiD Note #17.
        UserWarning
            With ``covariates=``, when a contributing cohort's treated units do
            not identify the effect at a dose for all covariates: too few
            units, a category missing at that dose, or treated covariates that
            are nearly collinear. Those ATT(d), ACRT(d) and overall ACRT are
            NaN with NaN inference; the overall ATT does not use them. Raises
            ``ValueError`` under ``rank_deficient_action="error"``. See
            REGISTRY ContinuousDiD Note #19.
        UserWarning
            With ``covariates=`` and discrete doses, when the average treated
            covariate lies outside the values found among a dose's units:
            ATT(d) there extends the linear covariate model beyond the data.
            The estimates are kept. Spline fits are not checked. See REGISTRY
            ContinuousDiD Note #19.
        UserWarning
            Under ``dr``, when fitted propensities come within ``1e-10`` of 0 or 1
            (the solver's numerical floor): the standard errors
            linearize that model and may be wrong. See REGISTRY ContinuousDiD
            Note #5.
        RuntimeWarning
            When a standard error is positive but at most ``1e-12`` of the
            outcome's largest magnitude (for ACRT, in outcome units per dose):
            it cannot be told from rounding, as on an outcome without noise.
            The estimate is kept; its inference is NaN. See REGISTRY,
            "Numerical conventions (all estimators)".
        """
        # Fit-time re-check: __init__ and set_params validate eagerly, so
        # this only catches DIRECT attribute mutation (est.anticipation = ...)
        # — an out-of-domain value silently changes the ESTIMAND. The
        # assignment also re-normalizes a mutated numpy scalar to int.
        self.anticipation = validate_anticipation(self.anticipation)

        # 1. Validate & prepare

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

        resolved_survey, survey_weights, survey_weight_type, survey_metadata = (
            _resolve_survey_for_fit(survey_design, data, "analytical")
        )

        # Validate within-unit constancy for panel survey designs
        if resolved_survey is not None:
            _validate_unit_constant_survey(data, unit, survey_design)

        # Bootstrap + survey supported via PSU-level multiplier bootstrap.

        # covariates= is a fit-time (data-side) spec per the sklearn
        # hyperparameter/data split.
        effective_covariates = covariates
        if self.control_group == "lowest_dose" and effective_covariates is not None:
            # The covariate estimand under lowest-dose-as-control shifts to
            # conditional PT *relative to d_L* (E[ΔY(0)|D=d,X] = E[ΔY(0)|d_L,X]).
            # Deferred (see the TODO.md ContinuousDiD row) rather than silently
            # estimated with the wrong identifying assumption.
            raise NotImplementedError(
                "control_group='lowest_dose' does not yet compose with covariates= "
                "(the conditional-parallel-trends estimand relative to the lowest "
                "dose d_L is not derived). Use covariates=None for the unconditional "
                "lowest-dose fit."
            )

        df = data.copy()
        cov_cols = list(effective_covariates) if effective_covariates else []
        for col in [outcome, unit, time, first_treat, dose, *cov_cols]:
            if col not in df.columns:
                raise ValueError(f"Column '{col}' not found in data.")

        # Snapshot the raw survey-weight column BEFORE any df mutation
        # (never-treated dose zeroing, first_treat inf->0, to_numeric): a
        # design whose weight column aliases a mutable role column (e.g.
        # weights == dose) must still surface the user's ORIGINAL values in
        # survey_metadata. Per-unit via groupby-first so the later
        # dose-filter (which drops whole units) cannot desync alignment.
        raw_unit_w_meta: Optional[pd.Series] = None
        if survey_design is not None and survey_design.weights is not None:
            # `is not None`, not truthiness: resolve() treats any non-None
            # string — an empty-string column name included — as a column.
            raw_unit_w_meta = data.groupby(unit)[survey_design.weights].first()

        # Covariate-path guards (conditional parallel trends).
        if cov_cols:
            if survey_design is not None:
                raise NotImplementedError(
                    "ContinuousDiD does not yet support covariates= together with "
                    "survey_design= (weighted covariate outcome-regression / "
                    "propensity influence functions are not derived). Use one or "
                    "the other."
                )
            if self.estimation_method == "ipw":
                raise NotImplementedError(
                    "estimation_method='ipw' is not supported with covariates on the "
                    "dose-response / event-study aggregation. Pure IPW reweights the "
                    "controls only: it has no outcome regression to separate the "
                    "covariates from the dose among treated units, so it cannot adjust "
                    "the dose-response shape. Use estimation_method='reg' or 'dr'."
                )
            # Fail closed on missing/non-finite covariates: a per-cell fallback to
            # unconditional estimation would silently mix conditional-PT and
            # unconditional-PT cells in the aggregate (no-silent-failures).
            cov_nonfinite = ~np.isfinite(df[cov_cols].to_numpy(dtype=float))
            if cov_nonfinite.any():
                n_bad = int(cov_nonfinite.any(axis=1).sum())
                raise ValueError(
                    f"{n_bad} row(s) have missing/non-finite covariate values. "
                    "ContinuousDiD requires complete covariates (a per-cell fallback "
                    "would mix conditional and unconditional estimands). Drop or "
                    "impute the affected rows, or fit without covariates."
                )

        # Verify dose is time-invariant
        dose_nunique = df.groupby(unit)[dose].nunique()
        if dose_nunique.max() > 1:
            bad_units = dose_nunique[dose_nunique > 1].index.tolist()
            raise ValueError(
                f"Dose must be time-invariant. Units with varying dose: {bad_units[:5]}"
            )

        # Normalize first_treat: +inf → 0 (R-style never-treated encoding).
        # Count rows recategorized so users can see how many units just
        # crossed from "treated at some point" to "never treated" — silent
        # recategorization here would shift the control composition (axis-E
        # silent coercion). Only positive infinity is recoded (to match the
        # existing `.replace([np.inf, float("inf")], 0)` semantics on the
        # next line).
        first_treat_vals = df[first_treat].values
        # Reject NaN first_treat explicitly. NaN survives preprocessing but
        # satisfies neither the treated (g > 0) nor never-treated (g == 0)
        # mask, so affected units would be silently excluded from the
        # estimator (same silent-failure shape as `first_treat < 0`).
        nan_mask = pd.isna(df[first_treat])
        n_nan_first_treat = int(nan_mask.sum())
        if n_nan_first_treat > 0:
            raise ValueError(
                f"{n_nan_first_treat} row(s) have NaN '{first_treat}' "
                f"values. Valid values are 0 (never-treated) or a positive "
                f"treatment period; such units would otherwise be silently "
                f"excluded from both treated and control pools."
            )
        inf_mask = np.isposinf(first_treat_vals)
        n_inf_first_treat = int(inf_mask.sum())
        if n_inf_first_treat > 0:
            warnings.warn(
                f"{n_inf_first_treat} row(s) have inf in '{first_treat}'; "
                f"treating the corresponding units as never-treated.",
                UserWarning,
                stacklevel=2,
            )
        # Reject negative first_treat values (including -inf) explicitly.
        # Without this guard they would survive preprocessing but fall out of
        # both the treated (g > 0) and never-treated (g == 0) masks, silently
        # excluding the affected units.
        negative_mask = first_treat_vals < 0
        n_negative_first_treat = int(negative_mask.sum())
        if n_negative_first_treat > 0:
            raise ValueError(
                f"{n_negative_first_treat} row(s) have negative '{first_treat}' "
                f"values (including -inf). Valid values are 0 (never-treated) "
                f"or a positive treatment period; such units would otherwise "
                f"be silently excluded from both treated and control pools."
            )
        df[first_treat] = df[first_treat].replace([np.inf, float("inf")], 0)

        # Drop units with positive first_treat but zero dose (R convention)
        unit_info = df.groupby(unit).first()[[first_treat, dose]]
        drop_units = unit_info[(unit_info[first_treat] > 0) & (unit_info[dose] == 0)].index
        if len(drop_units) > 0:
            warnings.warn(
                f"Dropping {len(drop_units)} units with positive first_treat but zero dose.",
                UserWarning,
                stacklevel=2,
            )
            # take_rows also drops the categories of the units that left, so a
            # categorical unit column adds no empty unit on pandas < 3.
            df = _input_boundary.take_rows(df, ~df[unit].isin(drop_units).to_numpy(), unit)

        # Leave out treated units without a dose the same way (issue #983): the
        # cells model finite doses only, but the weight of such a unit still
        # counted in the survey cohort masses. ``first()`` skips missing rows, so a
        # dose stated on any row counts.
        no_dose = (unit_info[first_treat] > 0) & unit_info[dose].isna()
        no_dose_units = unit_info.index[no_dose]
        if len(no_dose_units) > 0:
            warnings.warn(
                f"Dropping {len(no_dose_units)} treated units with a missing '{dose}'.",
                UserWarning,
                stacklevel=2,
            )
            df = _input_boundary.take_rows(df, ~df[unit].isin(no_dose_units).to_numpy(), unit)

        # Validate no negative doses among treated units
        treated_doses = df.loc[df[first_treat] > 0, dose]
        if (treated_doses < 0).any():
            n_neg = int((treated_doses < 0).sum())
            raise ValueError(
                f"Found {n_neg} treated unit(s) with negative dose. "
                f"Dose must be strictly positive for treated units (D > 0)."
            )

        # Discrete-dose handling / detection.
        unit_doses = df.loc[df[first_treat] > 0].groupby(unit)[dose].first()
        treated_unit_doses = unit_doses[unit_doses > 0]
        unique_pos_doses = treated_unit_doses.unique()
        if self.treatment_type == "discrete":
            # Saturated regression: warn if the fit is over-parameterized
            # (near-continuous / degenerate per-level SE) so the user can see
            # that a saturated basis is a poor fit for near-continuous dose.
            n_levels = len(unique_pos_doses)
            n_treated_total = int(len(treated_unit_doses))
            min_per_level = int(treated_unit_doses.value_counts().min()) if n_levels else 0
            if n_levels and (min_per_level < 2 or n_levels > n_treated_total / 2):
                warnings.warn(
                    f"treatment_type='discrete' with {n_levels} dose level(s) over "
                    f"{n_treated_total} treated unit(s) (min {min_per_level} unit(s) per "
                    "level). The saturated regression is over-parameterized / "
                    "near-continuous; a level with a single unit is fitted exactly (see "
                    "REGISTRY ContinuousDiD Note #14 for its standard errors). Consider "
                    "treatment_type='continuous' "
                    "(B-spline) if the dose is effectively continuous.",
                    UserWarning,
                    stacklevel=2,
                )
        else:
            # Continuous B-spline path: flag an integer-valued dose so the user
            # knows the saturated regression is available.
            is_integer = len(unique_pos_doses) > 0 and np.allclose(
                unique_pos_doses, np.round(unique_pos_doses)
            )
            if is_integer:
                warnings.warn(
                    f"Dose appears discrete ({len(unique_pos_doses)} unique integer "
                    "values). B-spline smoothing may be inappropriate for discrete "
                    "treatments; pass treatment_type='discrete' for a saturated "
                    "(per-dose-level) regression.",
                    UserWarning,
                    stacklevel=2,
                )

        # Force dose=0 for never-treated units with nonzero dose. Report the
        # affected row count via UserWarning so users can see whether their
        # never-treated rows had unintended nonzero doses — silent zeroing
        # here would quietly shift part of the control trajectory (axis-E
        # silent coercion, paired with the `first_treat=inf -> 0` fix above).
        never_treated_mask = df[first_treat] == 0
        nonzero_dose_rows = never_treated_mask & ((df[dose] != 0) | df[dose].isna())
        n_nonzero_dose_never_treated = int(nonzero_dose_rows.sum())
        if n_nonzero_dose_never_treated > 0:
            warnings.warn(
                f"{n_nonzero_dose_never_treated} row(s) have '{first_treat}'=0 "
                f"(never-treated) but nonzero '{dose}' (or a missing one); zeroing the dose. Pass "
                f"dose=0 for never-treated rows to avoid this coercion.",
                UserWarning,
                stacklevel=2,
            )
            df.loc[never_treated_mask, dose] = 0.0

        # Verify balanced panel
        all_periods = set(df[time].unique())
        unit_periods = df.groupby(unit)[time].apply(set)
        is_unbalanced = unit_periods.apply(lambda s: s != all_periods)
        if is_unbalanced.any():
            n_bad = int(is_unbalanced.sum())
            raise ValueError(
                "Unbalanced panel detected. ContinuousDiD requires a balanced panel. "
                f"{n_bad} unit(s) have missing periods."
            )

        # Identify groups and time periods
        unit_cohort = df.groupby(unit)[first_treat].first()
        treatment_groups = sorted([g for g in unit_cohort.unique() if g > 0])
        time_periods = sorted(df[time].unique())

        if len(treatment_groups) == 0:
            raise ValueError("No treated units found (all first_treat == 0).")

        n_control = int((unit_cohort == 0).sum())
        if self.control_group == "never_treated" and n_control == 0:
            raise ValueError(
                "No never-treated units found. Use control_group='not_yet_treated' "
                "or add never-treated units."
            )

        if self.control_group == "not_yet_treated" and n_control == 0:
            raise ValueError(
                "No never-treated (D=0) units found. With control_group='not_yet_treated', "
                "dose-response curve identification requires P(D=0) > 0. For settings "
                "with no untreated group, use control_group='lowest_dose' (Remark 3.1: "
                "the lowest-dose group becomes the comparison, estimand ATT(d)-ATT(d_L)). "
                "Otherwise add never-treated units or use a dataset with D=0 observations."
            )

        # Remark 3.1 (control_group="lowest_dose"): the lowest-dose group d_L is
        # the comparison. Compute d_L ONCE here (from the treated unit doses,
        # before precompute) and thread it via precomp -> every d_L-referencing
        # consumer runs after this, and fit() stays config-idempotent (no fitted
        # self attr). The d_L cluster (|dose - d_L| <= SATURATED_TOL) is the
        # single source of truth for both the mask and the modelled dose set.
        lowest_dose: Optional[float] = None
        if self.control_group == "lowest_dose":
            if n_control > 0:
                raise ValueError(
                    "control_group='lowest_dose' is for settings with no never-treated "
                    f"units (Remark 3.1, P(D=0)=0), but {n_control} never-treated unit(s) "
                    "were found; they would be silently dropped. Use "
                    "control_group='never_treated' or 'not_yet_treated', or remove the "
                    "never-treated units."
                )
            if len(treatment_groups) > 1:
                # NOTE (deferred multi-cohort follow-up): a future multi-cohort
                # lowest_dose must use a WITHIN-cohort d_L reference and a
                # support-aware cross-cohort aggregation, and must exclude the d_L
                # controls from the survey group/bin mass sums (which key off
                # unit_cohorts==g and would otherwise double-count them). Harmless
                # today because this path is fenced off here.
                raise NotImplementedError(
                    "control_group='lowest_dose' with multiple treatment cohorts is not "
                    f"yet implemented ({len(treatment_groups)} cohorts found). Remark 3.1 "
                    "is defined for a single treatment date; use a single-cohort panel "
                    "(multi-period single-cohort is supported)."
                )
            dose_arr = treated_unit_doses.to_numpy(dtype=float)
            d_L = float(np.min(dose_arr))
            n_dL = int(np.sum(np.abs(dose_arr - d_L) <= SATURATED_TOL))
            if n_dL < 2:
                msg = (
                    f"control_group='lowest_dose' requires a lowest-dose *group* — a mass "
                    f"point at the minimum dose d_L={d_L:g} with >= 2 units (P(D=d_L) > 0), "
                    f"but only {n_dL} unit is at d_L. The reference group must have enough "
                    "units to form its own control variance; a singleton minimum is not a "
                    "lowest-dose group."
                )
                if self.treatment_type != "discrete":
                    msg += (
                        " On a truly continuous dose without a mass point at the minimum, "
                        "Remark 3.1 does not apply."
                    )
                raise ValueError(msg)
            above = dose_arr[dose_arr - d_L > SATURATED_TOL]
            if len(saturated_dose_levels(above)) < 1:
                raise ValueError(
                    f"control_group='lowest_dose': no treated dose above the lowest dose "
                    f"d_L={d_L:g}. The estimand ATT(d)-ATT(d_L) needs at least one dose "
                    "level above d_L, but all treated units share the same dose."
                )
            # A lowest modelled dose d_1 very close to d_L makes the boundary
            # ACRT(d_1)=ATT(d_1)/(d_1-d_L) and its SE explode; warn (not an error).
            d_1 = float(np.min(above))
            dose_span = float(np.max(dose_arr) - d_L)
            if dose_span > 0 and (d_1 - d_L) < 0.01 * dose_span:
                warnings.warn(
                    f"control_group='lowest_dose': the lowest modelled dose d_1={d_1:g} is "
                    f"very close to the reference d_L={d_L:g} (gap {d_1 - d_L:g}, "
                    f"{100 * (d_1 - d_L) / dose_span:.2g}% of the dose range); the boundary "
                    "ACRT(d_1)=ATT(d_1)/(d_1-d_L) and its standard error may be very large.",
                    UserWarning,
                    stacklevel=2,
                )
            lowest_dose = d_L

        # Zero-dose and missing-dose drop under a survey design (REGISTRY ContinuousDiD Note
        # #13): estimation runs on the retained units, but variance keeps the
        # FULL design with the dropped units at zero weight and zero influence
        # (domain estimation, REGISTRY *Subpopulation Analysis*).
        #
        # - The estimation weights come from a resolve on the retained rows,
        #   exactly as before, so point estimates are unchanged. Resolve from
        #   PRISTINE ``data`` rows, not the mutated working frame: df's
        #   role-column coercions (never-treated dose zeroing, first_treat
        #   inf->0, to_numeric) must not leak into a design whose column
        #   aliases a mutated role column. The dose filter drops whole units
        #   and preserves row order, so the pristine unit-mask selection is
        #   row-for-row identical to df. Its warnings are silenced: the
        #   full-data resolve above already reported on the user's design, and
        #   singleton-stratum warnings about the retained-row design would be
        #   false where that design no longer drives variance.
        # - ``_design_rows`` (built after precompute) holds one panel row of
        #   ``resolved_survey`` per unit for the unit-level variance design;
        #   the two are always a matched pair.
        _dropped_first_rows: Optional[np.ndarray] = None
        _kept_row_mask: Optional[np.ndarray] = None
        if resolved_survey is not None and len(df) < len(data):
            _kept_row_mask = data[unit].isin(set(df[unit].unique())).to_numpy()
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                resolved_kept, survey_weights, _, _ = _resolve_survey_for_fit(
                    survey_design, data[_kept_row_mask], "analytical"
                )
            if resolved_kept is not None and resolved_kept.uses_replicate_variance:
                # Replicate designs: the retained-row design is already the
                # domain answer (dropped units would carry zero influence and
                # zero replicate weights, changing no replicate estimate and
                # adding no rank to the df), and keeping it avoids padding,
                # which would change np.sum's grouping at rounding level.
                resolved_survey = resolved_kept
                _kept_row_mask = None
            else:
                _unit_codes = data[unit].to_numpy()
                _first_pos = pd.Series(np.arange(len(data))).groupby(_unit_codes).first()
                _dropped_first_rows = _first_pos.reindex([*drop_units, *no_dose_units]).to_numpy(
                    dtype=np.int64
                )

        # 2. Precompute structures
        precomp = self._precompute_structures(
            df,
            outcome,
            unit,
            time,
            first_treat,
            dose,
            time_periods,
            survey_weights=survey_weights,
            covariates=effective_covariates,
        )
        # Thread the lowest-dose reference d_L (Remark 3.1) to the per-cell
        # dose-response so it swaps the control group and shifts the discrete
        # ACRT reference. None on the never/not-yet-treated paths.
        precomp["lowest_dose"] = lowest_dose

        # Compute dvals (evaluation grid); for discrete treatment, also the
        # saturated dose levels (the global basis support). Under lowest_dose the
        # lowest-dose group d_L is the reference (not modelled): the basis / grid
        # / levels span only the *modelled* doses strictly above d_L.
        all_treated_doses = precomp["dose_vector"][precomp["dose_vector"] > 0]
        if lowest_dose is not None:
            modelled_doses = all_treated_doses[all_treated_doses - lowest_dose > SATURATED_TOL]
            if self.dvals is not None:
                # The comparison that selects the modelled doses (above), so a
                # modelled dose is never refused at the rounding boundary.
                bad = self.dvals[self.dvals - lowest_dose <= SATURATED_TOL]
                if bad.size:
                    raise ValueError(
                        f"control_group='lowest_dose': dvals contain {int(bad.size)} "
                        f"value(s) <= the reference dose d_L={lowest_dose:g}. d_L is the "
                        "omitted reference (ATT(d_L)=0 by construction); evaluate the "
                        "dose-response only at doses strictly above d_L."
                    )
            # Survey subpopulation weights could reduce the d_L control group to
            # zero or a single positive-weight unit, leaving no identified
            # reference to difference against: with one positive-weight d_L unit,
            # mu_0 equals that unit's dY so its ee_control = w*(dY - mu_0) = 0 and
            # the reference contributes zero variance (understated SE). The raw
            # >= 2 guard runs before survey weights, so enforce the same effective
            # >= 2 positive-weight requirement here. Fail closed.
            usw0 = precomp.get("unit_survey_weights")
            if usw0 is not None:
                dv0 = precomp["dose_vector"]
                dL_w = usw0[np.abs(dv0 - lowest_dose) <= SATURATED_TOL]
                n_pos_dL = int(np.count_nonzero(dL_w > 0))
                if n_pos_dL < 2:
                    raise ValueError(
                        f"control_group='lowest_dose': the lowest-dose group d_L="
                        f"{lowest_dose:g} has {n_pos_dL} positive-weight unit(s) after "
                        "survey/subpopulation weighting (< 2 needed for an identified "
                        "reference variance; a single positive-weight reference unit "
                        "contributes zero control-side variance). Widen the subpopulation "
                        "or use a different dose grid."
                    )
        else:
            modelled_doses = all_treated_doses
        usw_all = precomp.get("unit_survey_weights")
        if self.treatment_type != "discrete" and usw_all is not None:
            # Knots and default grid: units outside a subpopulation (weight 0)
            # do not enter the fit, so their doses must not place them. An
            # infinite dose with positive weight stays in: the knots refuse it.
            weighted = precomp["dose_vector"][(precomp["dose_vector"] > 0) & (usw_all > 0)]
            if lowest_dose is not None:
                weighted = weighted[weighted - lowest_dose > SATURATED_TOL]
            if weighted.size:
                modelled_doses = weighted
        levels: Optional[np.ndarray] = None
        if self.treatment_type == "discrete":
            levels = saturated_dose_levels(modelled_doses)
            if self.dvals is not None:
                # A saturated model can only be evaluated at observed dose
                # levels; reject an off-support request (no silent snapping).
                off_support = np.array(
                    [not np.any(np.abs(levels - d) <= SATURATED_TOL) for d in self.dvals]
                )
                if off_support.any():
                    raise ValueError(
                        f"treatment_type='discrete': requested dvals contain "
                        f"{int(off_support.sum())} value(s) that are not observed dose "
                        f"levels {levels.tolist()}. The saturated basis can only be "
                        "evaluated at observed dose levels."
                    )
                dvals = self.dvals
            else:
                dvals = levels
            # Multi-cohort heterogeneous dose support would produce a silent-zero
            # aggregation bias: a cohort missing a global level yields a dropped
            # zero column -> that cell's att_d[level] = 0 -> the plain-sum dose
            # aggregation biases that dose toward zero. Fence it off; support-aware
            # aggregation (average each dose only over the cohorts that observe it)
            # is a deferred follow-up. Single-cohort (incl. multi-period),
            # 2-period, and shared-support multi-cohort are all allowed.
            if len(treatment_groups) > 1:
                for g in treatment_groups:
                    g_doses = precomp["dose_vector"][
                        (precomp["unit_cohorts"] == g) & (precomp["dose_vector"] > 0)
                    ]
                    g_levels = saturated_dose_levels(g_doses)
                    if g_levels.shape != levels.shape or not np.allclose(
                        g_levels, levels, atol=SATURATED_TOL
                    ):
                        raise NotImplementedError(
                            "treatment_type='discrete' with multiple treatment cohorts "
                            "requires every cohort to share the same dose support. "
                            f"Cohort {g} covers {g_levels.tolist()} but the global dose "
                            f"levels are {levels.tolist()}. Support-aware aggregation "
                            "(averaging each dose only over the cohorts that observe it) "
                            "is not yet implemented; use a single cohort or ensure a "
                            "shared dose support."
                        )
            # Survey subpopulation weights could zero out every treated unit at a
            # dose level, leaving that level in the (unweighted) basis support but
            # with zero effective mass -> a dropped column -> a silent-zero ATT(d).
            # Fail closed if any level has no positive treated weight anywhere.
            usw = precomp.get("unit_survey_weights")
            if usw is not None:
                dv = precomp["dose_vector"]
                empty = [
                    float(d) for d in levels if not np.any(usw[np.abs(dv - d) <= SATURATED_TOL] > 0)
                ]
                if empty:
                    raise ValueError(
                        "treatment_type='discrete': dose level(s) "
                        f"{empty} have zero positive survey weight among treated units "
                        "(e.g. removed by a subpopulation filter). The saturated model "
                        "cannot estimate an unweighted level; drop the level from the "
                        "dose grid or widen the subpopulation."
                    )
        elif self.dvals is not None:
            dvals = self.dvals
        else:
            dvals = self._clip_default_grid(
                precomp,
                default_dose_grid(modelled_doses),
                treatment_groups,
                time_periods,
                lowest_dose,
            )

        # Build B-spline knots from the modelled treated doses (excludes zero
        # survey weights and the d_L
        # reference group under lowest_dose; unused on the discrete branch).
        num_knots = 0 if self.treatment_type == "discrete" else self.num_knots
        knots, degree = build_bspline_basis(modelled_doses, degree=self.degree, num_knots=num_knots)
        num_knots = len(knots) - 2 * (degree + 1)
        # Degree 0 with an interior knot is a step curve: it has no slope at a
        # knot, and the 0 between knots describes the basis, not the data (#1266).
        step_curve = self.treatment_type != "discrete" and degree == 0 and num_knots > 0

        # Unit-level survey design, built ONCE and threaded into the cell
        # control-variance rule and the analytical/bootstrap helpers (they
        # previously rebuilt it - on replicate designs that copied the
        # unit-by-replicate matrix twice).
        #
        # ``_design_rows`` index ``resolved_survey``: with dropped zero-dose
        # units (TSL / bootstrap designs) that is the full-data design, the
        # retained units' rows mapped from df to data positions and the
        # dropped units' rows appended (zero weight, zero influence); otherwise
        # it is the precompute collapse. Retained units keep positions
        # 0..n_units-1 either way.
        _unit_resolved_shared = None
        _design_rows: Optional[np.ndarray] = None
        if resolved_survey is not None:
            if _kept_row_mask is not None and _dropped_first_rows is not None:
                _design_rows = np.concatenate(
                    [
                        np.flatnonzero(_kept_row_mask)[precomp["unit_first_panel_row"]],
                        _dropped_first_rows,
                    ]
                )
                _unit_resolved_shared = _domain_unit_design(
                    resolved_survey, _design_rows, precomp["n_units"]
                )
            else:
                _design_rows = np.asarray(precomp["unit_first_panel_row"])
                _unit_resolved_shared = resolved_survey.subset_to_units_by_row_idx(
                    _design_rows,
                    unit_weights=precomp.get("unit_survey_weights"),
                )
            if _unit_resolved_shared.uses_replicate_variance:
                if not _unit_resolved_shared.combined_weights:
                    # A factor on a unit of zero full weight is no weight. A column with
                    # no others is then empty and, as a combined one, no replicate.
                    resolved_survey, _unit_resolved_shared = (
                        (
                            dataclasses.replace(
                                r,
                                replicate_weights=np.where(
                                    r.weights[:, np.newaxis] > 0,
                                    np.asarray(r.replicate_weights),
                                    0.0,
                                ),
                            )
                            if np.any(r.weights <= 0)
                            else r
                        )
                        for r in (resolved_survey, _unit_resolved_shared)
                    )
                # Replicate weights on the scale of the full weights, for every
                # variance of the fit and of ``aggregate()`` (Note #21).
                _rep_scale = _replicate_scale_of_weights(_unit_resolved_shared)
                if _rep_scale != 1.0:
                    resolved_survey, _unit_resolved_shared = (
                        dataclasses.replace(
                            r, replicate_weights=np.asarray(r.replicate_weights) / _rep_scale
                        )
                        for r in (resolved_survey, _unit_resolved_shared)
                    )
                    if (
                        resolved_survey.replicate_scale is not None
                        and resolved_survey.replicate_method in ("JK1", "JKn")
                        and abs(_rep_scale - 1.0) > 0.1
                    ):
                        warnings.warn(
                            "The replicate weights add up to "
                            f"{_rep_scale:.4g} times the full weights on average and were "
                            "divided by that factor. If replicate_scale was chosen to "
                            "correct for it, remove that correction: it would now be "
                            "applied twice.",
                            UserWarning,
                            stacklevel=2,
                        )
            _warn_lonely_implicit_psu(_unit_resolved_shared)
        precomp["control_design"] = _control_design_info(_unit_resolved_shared)

        # 3. Iterate over (g,t) cells
        gt_results = {}
        gt_bootstrap_info = {}

        # A cohort with no observed period before g - anticipation has no base
        # period, so none of its cells can be computed.
        no_base = [g for g in treatment_groups if self._base_period(g, g, time_periods) is None]
        no_base_text = ""
        if no_base:
            before = "treatment" + (
                f" and its anticipation window (anticipation={self.anticipation})"
                if self.anticipation
                else ""
            )
            no_base_text = (
                f"cohort(s) {', '.join(str(g) for g in no_base)} have no observed period "
                f"before {before}: the panel starts at {time_periods[0]}. Without a base "
                "period none of their effects can be estimated"
            )
            if len(no_base) < len(treatment_groups):
                warnings.warn(
                    f"ContinuousDiD: {no_base_text}, so the results average the effects of the "
                    "remaining cohorts only. Their units still count in the reported numbers of "
                    "units, and their doses still help place the spline knots and the default "
                    "dose grid; drop these units before the fit to avoid that.",
                    UserWarning,
                    stacklevel=2,
                )

        # A cohort treated after the panel ends has only pre-treatment cells,
        # which no dose effect reads. If survey weights empty one of its dose
        # levels, the cohort is left out; the cells of the others stay strict.
        skipped = set(no_base)
        usw_cells = precomp.get("unit_survey_weights")
        if self.treatment_type == "discrete" and usw_cells is not None:
            assert levels is not None
            for g in treatment_groups:
                if g in skipped or any(t >= g - self.anticipation for t in time_periods):
                    continue
                in_g = precomp["dose_vector"][_cohort_treated_mask(precomp, g) & (usw_cells > 0)]
                # The columns of the cell regression, so the two always agree.
                filled = saturated_design_matrix(in_g, levels).sum(axis=0) > 0
                empty = [float(d) for d, has_units in zip(levels, filled) if not has_units]
                if empty and len(in_g):
                    skipped.add(g)
                    warnings.warn(
                        f"ContinuousDiD: cohort {g} is treated after the panel ends and has no "
                        f"unit with positive survey weight at dose level(s) {empty}, so its "
                        "pre-treatment effects are not estimated and it is left out of the "
                        "event study. The overall ATT and the dose effects are not affected.",
                        UserWarning,
                        stacklevel=2,
                    )

        for g in treatment_groups:
            if g in skipped:
                continue
            for t in time_periods:
                result = self._compute_dose_response_gt(
                    precomp,
                    g,
                    t,
                    knots,
                    degree,
                    dvals,
                    survey_weights=precomp.get("unit_survey_weights"),
                    resolved_survey=resolved_survey,
                    levels=levels,
                )
                if result is not None:
                    gt_results[(g, t)] = result
                    gt_bootstrap_info[(g, t)] = result.get("_bootstrap_info", {})

        # Filter out NaN cells (e.g., from zero effective survey mass)
        gt_results = {
            gt: r for gt, r in gt_results.items() if np.isfinite(r.get("att_glob", np.nan))
        }

        if len(gt_results) == 0:
            raise ValueError(
                "No valid (g,t) cells computed." + (f" Note: {no_base_text}." if no_base else "")
            )

        # 4. Aggregate
        post_gt = {(g, t): r for (g, t), r in gt_results.items() if t >= g - self.anticipation}
        # For the rounding-level SE screen: each estimate counts its own cells only.
        cell_scales = {gt: r["_outcome_scale"] for gt, r in gt_results.items()}
        y_scale = outcome_scale([cell_scales[gt] for gt in post_gt if cell_scales[gt] is not None])

        # Dose-response aggregation
        n_grid = len(dvals)

        # NaN-initialized SE/CI fields (used when post_gt is empty or as defaults)
        att_d_se = np.full(n_grid, np.nan)
        att_d_ci_lower = np.full(n_grid, np.nan)
        att_d_ci_upper = np.full(n_grid, np.nan)
        acrt_d_se = np.full(n_grid, np.nan)
        acrt_d_ci_lower = np.full(n_grid, np.nan)
        acrt_d_ci_upper = np.full(n_grid, np.nan)
        overall_att_se = np.nan
        overall_att_t = np.nan
        overall_att_p = np.nan
        overall_att_ci = (np.nan, np.nan)
        overall_acrt_se = np.nan
        overall_acrt_t = np.nan
        overall_acrt_p = np.nan
        overall_acrt_ci = (np.nan, np.nan)
        att_d_p = None
        acrt_d_p = None

        # Event study aggregation (binarized) — runs on ALL (g,t) cells.
        # Materialized at fit ONLY where the post-fit route cannot recompute
        # it: a bootstrapped fit (n_bootstrap > 0) needs the ES targets
        # inside the multiplier bootstrap (per-cell draws are not retained;
        # the kit is scalars-only), so the surface is built here and RELAYED
        # by results.aggregate('event_study'). Analytic fits leave it None
        # and recompute from the kit on demand. FAIL-SOFT by design: any
        # exception while materializing leaves the surface None (the
        # bootstrap then covers the overall/dose targets only - today's
        # plain-fit path) and is reported once the bootstrap outcome is
        # known (see the storage rule below).
        # Note #17: one warning for every covariate-adjusted cell the controls
        # do not identify (pre-period cells included).
        _cov_cells = {
            gt: r["_covariate_cell"]
            for gt, r in gt_results.items()
            if r.get("_covariate_cell") is not None
        }
        # One warning per reason: a direction the outcome regression dropped, and
        # treated covariates outside the controls' exact span.
        for truncated in (True, False):
            _cells = {gt: cc for gt, cc in _cov_cells.items() if cc["truncated"] is truncated}
            if _cells:
                warnings.warn(
                    _covariate_unidentified_message(_cells, len(dvals), post_gt, self.anticipation),
                    UserWarning,
                    stacklevel=2,
                )

        event_study_effects: Optional[Dict[int, Dict[str, Any]]] = None
        _surface_failure: Optional[BaseException] = None
        _bootstrap_ran = False
        if self.n_bootstrap > 0:
            try:
                event_study_effects = self._aggregate_event_study(
                    gt_results,
                    gt_bootstrap_info=gt_bootstrap_info,
                    unit_survey_weights=precomp.get("unit_survey_weights"),
                    unit_cohorts=precomp["unit_cohorts"],
                    anticipation=self.anticipation,
                )
            except Exception as exc:  # noqa: BLE001 - fail-soft by design
                _surface_failure = exc
                event_study_effects = None

        _survey_df = None  # Set by analytical branch when survey is active

        # Recompute survey_metadata from the UNIT-level design on EVERY arm
        # (degenerate no-post-cells, bootstrap, analytic) so reported
        # sum_weights/effective_n/n_psu/df_survey describe one granularity —
        # the CS/EfficientDiD convention. ``_unit_resolved_shared`` (built
        # before the cell loop) is byte-identical to the construction inside
        # _run_bootstrap and _compute_analytical_se.
        if resolved_survey is not None and survey_metadata is not None:
            from diff_diff.survey import compute_survey_metadata

            _unit_resolved_meta = _unit_resolved_shared
            # Raw (pre-normalization) unit weights for metadata provenance:
            # compute_survey_metadata expects the ORIGINAL scale (resolve()
            # rescales pweights to mean 1; scale-invariant fields are
            # unaffected either way). ``raw_unit_w_meta`` was snapshotted
            # from pristine ``data`` before the df mutations; reindexing to
            # ``all_units`` (the dose-filtered unit order) keeps alignment —
            # survey weights are unit-constant (validated at resolve time).
            assert survey_design is not None
            raw_w_unit = (
                raw_unit_w_meta.reindex(precomp["all_units"]).to_numpy(dtype=np.float64)
                if raw_unit_w_meta is not None
                else np.ones(precomp["n_units"], dtype=np.float64)
            )
            survey_metadata = compute_survey_metadata(_unit_resolved_meta, raw_w_unit)

        truncated_cohorts: Dict[Any, int] = {}
        curve_gap_cohorts: Dict[Any, Optional[List[str]]] = {}
        if len(post_gt) == 0:
            warnings.warn(
                "No post-treatment (g,t) cells available for aggregation. "
                "This can occur when all treatments start after the last observed "
                "period or all cells were skipped due to insufficient data.",
                UserWarning,
                stacklevel=2,
            )
            overall_att = np.nan
            overall_acrt = np.nan
            agg_att_d = np.full(n_grid, np.nan)
            agg_acrt_d = np.full(n_grid, np.nan)
        else:
            # Compute cell weights: group-proportional (matching R's contdid convention).
            # The shares are estimated; _aggregate_influence carries their variance.
            # Each group g gets weight proportional to its number of treated units.
            # When survey weights present, use sum(w_g) / sum(w) instead of n_g / N.
            # Within each group, weight is divided equally among post-treatment cells.
            group_n_treated = {}
            group_n_post_cells = {}
            unit_sw = precomp.get("unit_survey_weights")
            for (g, t), r in post_gt.items():
                if g not in group_n_treated:
                    if unit_sw is not None:
                        # Survey-weighted group size: sum of weights for treated units in g
                        g_mask = precomp["unit_cohorts"] == g
                        group_n_treated[g] = float(np.sum(unit_sw[g_mask]))
                    else:
                        group_n_treated[g] = float(r["n_treated"])
                    group_n_post_cells[g] = 0
                group_n_post_cells[g] += 1

            total_treated = sum(group_n_treated.values())
            cell_weights = {}
            if total_treated > 0:
                for (g, t), r in post_gt.items():
                    pg = group_n_treated[g] / total_treated
                    cell_weights[(g, t)] = pg / group_n_post_cells[g]

            agg_att_d = np.zeros(n_grid)
            agg_acrt_d = np.zeros(n_grid)
            overall_att = 0.0
            overall_acrt = 0.0

            for gt, w in cell_weights.items():
                r = post_gt[gt]
                agg_att_d += w * r["att_d"]
                agg_acrt_d += w * r["acrt_d"]
                overall_att += w * r["att_glob"]
                overall_acrt += w * r["acrt_glob"]

            # A grid dose outside a contributing cohort's own dose range rests
            # on extrapolation: withhold it (REGISTRY ContinuousDiD Deviation #16).
            # A contributing cohort with a single dose has no identified slope:
            # withhold ACRT(d) and overall ACRT (same Deviation).
            dose_unsupported: Optional[Dict[str, Any]] = None
            if step_curve:
                warnings.warn(_step_curve_message(num_knots), UserWarning, stacklevel=2)
            if self.treatment_type != "discrete":
                out_mask, dose_offenders = self._dose_support(
                    precomp, cell_weights, dvals, lowest_dose
                )
                single = dose_offenders.get("single_dose", {})
                if out_mask.any():
                    warnings.warn(
                        _dose_support_message(out_mask, dose_offenders),
                        UserWarning,
                        stacklevel=2,
                    )
                if single:
                    warnings.warn(_single_dose_message(single), UserWarning, stacklevel=2)
                # Targets a contributing cell's treated doses do not identify
                # (fewer distinct doses than the spline needs): their value
                # depends on the solver's column choice (same Deviation).
                unid_att = np.zeros(n_grid, dtype=bool)
                unid_acrt = np.zeros(n_grid, dtype=bool)
                unid_glob = False
                unid_glob_inf = False
                unid_cohorts: Dict[Any, int] = {}
                for gt, w in cell_weights.items():
                    u = post_gt[gt].get("_unidentified")
                    if w <= 0 or u is None:
                        continue
                    unid_att |= u["att_d"]
                    unid_acrt |= u["acrt_d"]
                    unid_glob = unid_glob or u["acrt_glob"]
                    unid_glob_inf = unid_glob_inf or u["acrt_glob_inf"]
                    flagged = (
                        u["att_d"].any()
                        or u["acrt_d"].any()
                        or u["acrt_glob"]
                        or u["acrt_glob_inf"]
                    )
                    if u["truncated"]:
                        truncated_cohorts[gt[0]] = u["n_doses"]
                    elif flagged and gt[0] not in single:
                        unid_cohorts[gt[0]] = u["n_doses"]
                if truncated_cohorts:
                    warnings.warn(
                        _spline_truncated_message(truncated_cohorts),
                        UserWarning,
                        stacklevel=2,
                    )
                # Report only what the range, single-dose and truncation rules
                # do not already withhold.
                new_att = unid_att & ~out_mask
                slopes_kept = not single and not step_curve
                new_acrt = unid_acrt & ~out_mask & slopes_kept
                new_glob = unid_glob and slopes_kept
                new_glob_inf = unid_glob_inf and not unid_glob and slopes_kept
                if (
                    unid_cohorts
                    and not truncated_cohorts
                    and (new_att.any() or new_acrt.any() or new_glob or new_glob_inf)
                ):
                    warnings.warn(
                        _spline_unidentified_message(
                            unid_cohorts,
                            new_att,
                            new_acrt,
                            new_glob,
                            new_glob_inf,
                            dvals,
                            degree,
                            num_knots,
                        ),
                        UserWarning,
                        stacklevel=2,
                    )
                if (
                    out_mask.any()
                    or single
                    or unid_att.any()
                    or unid_acrt.any()
                    or unid_glob
                    or unid_glob_inf
                    or step_curve
                ):
                    no_slope = bool(single) or step_curve
                    dose_unsupported = {
                        "att_d": out_mask | unid_att,
                        "acrt_d": out_mask | no_slope | unid_acrt,
                        "acrt_glob": no_slope or unid_glob,
                        # Overall ACRT identified, but its dose-mix influence
                        # term is not: the estimate is kept, inference withheld.
                        "acrt_glob_inf": unid_glob_inf,
                    }
                    agg_att_d = np.where(dose_unsupported["att_d"], np.nan, agg_att_d)
                    agg_acrt_d = np.where(dose_unsupported["acrt_d"], np.nan, agg_acrt_d)
                    if dose_unsupported["acrt_glob"]:
                        overall_acrt = np.nan

            # Discrete doses where the curve extrapolates in a covariate (Note #19).
            beyond: Dict[Any, Dict[float, List[str]]] = {}
            for gt, w in cell_weights.items():
                if w > 0:
                    for d, names in (post_gt[gt].get("_covariate_beyond") or {}).items():
                        seen = beyond.setdefault(gt[0], {}).setdefault(d, [])
                        seen.extend(name for name in names if name not in seen)
            if beyond:
                warnings.warn(_covariate_overlap_message(beyond), UserWarning, stacklevel=2)

            # Covariate-adjusted targets the treated units do not identify
            # (Note #19).
            gaps = [
                (gt[0], post_gt[gt]["_covariate_curve"])
                for gt, w in cell_weights.items()
                if w > 0 and post_gt[gt].get("_covariate_curve") is not None
            ]
            if gaps:
                merged: Dict[str, Any] = {
                    key: np.any([u[key] for _, u in gaps], axis=0)
                    for key in ("att_d", "acrt_d", "acrt_glob", "acrt_glob_inf")
                }
                curve_gap_cohorts = {g: u["collinear"] for g, u in gaps}
                text = _covariate_curve_message(
                    curve_gap_cohorts, merged, dvals, self.treatment_type == "discrete"
                )
                if self.rank_deficient_action == "error":
                    raise ValueError(text)
                warnings.warn(text, UserWarning, stacklevel=2)
                if dose_unsupported is not None:
                    merged = {key: mask | dose_unsupported[key] for key, mask in merged.items()}
                dose_unsupported = merged
                agg_att_d = np.where(merged["att_d"], np.nan, agg_att_d)
                agg_acrt_d = np.where(merged["acrt_d"], np.nan, agg_acrt_d)
                if merged["acrt_glob"]:
                    overall_acrt = np.nan

            # Covariate-adjusted targets the controls do not identify (Note
            # #17): an estimate any contributing cell leaves to the solver's
            # choice is withheld; inference is withheld in _aggregate_influence.
            cov_est = np.zeros(2 + 2 * n_grid, dtype=bool)
            for gt, w in cell_weights.items():
                cc = post_gt[gt].get("_covariate_cell")
                if w > 0 and cc is not None:
                    cov_est |= cc["est"]
            if cov_est.any():
                overall_att = np.nan if cov_est[0] else overall_att
                overall_acrt = np.nan if cov_est[1] else overall_acrt
                agg_att_d = np.where(cov_est[2 : 2 + n_grid], np.nan, agg_att_d)
                agg_acrt_d = np.where(cov_est[2 + n_grid :], np.nan, agg_acrt_d)

            # The design variance the dose fits' residuals leave out (Note #20).
            design_of = precomp["control_design"]
            if design_of is not None and not design_of["weights_only"]:
                by_cohort: Dict[Any, List[Tuple]] = {}
                for gt, cw in cell_weights.items():
                    if cw > 0 and gt_bootstrap_info[gt]:
                        by_cohort.setdefault(gt[0], []).append(gt)
                precomp["design_missing"] = {
                    g_m: _design_missing_variance(
                        design_of,
                        [gt_bootstrap_info[gt] for gt in own],
                        [cell_weights[gt] for gt in own],
                    )
                    for g_m, own in by_cohort.items()
                }
                # The means and their averages by jackknife (Note #21).
                self._attach_jackknife(precomp, gt_results, gt_bootstrap_info, cell_weights)

            # 5. Bootstrap / Analytical SE
            if self.n_bootstrap > 0:
                # The engine draws the full weight matrix from the seeded
                # RNG BEFORE any ES work, so the overall/dose draws are the
                # same with or without the surface. Attempt 1 runs WITH the
                # materialized ES surface; if it raises (anything but
                # NotImplementedError, re-raised as today) the surface is
                # dropped and the bootstrap is RETRIED ONCE overall-only -
                # today's plain-fit path; a retry failure propagates, as
                # today. On a seeded fit the retry reproduces attempt 1's
                # draws exactly.
                def _run_stage(_es: Optional[Dict[int, Dict[str, Any]]]) -> Dict[str, Any]:
                    return self._run_bootstrap(
                        precomp,
                        gt_results,
                        gt_bootstrap_info,
                        post_gt,
                        cell_weights,
                        knots,
                        degree,
                        dvals,
                        overall_att,
                        overall_acrt,
                        agg_att_d,
                        agg_acrt_d,
                        _es,
                        resolved_survey=resolved_survey,
                        pre_unit_resolved=_unit_resolved_shared,
                        unsupported=dose_unsupported,
                    )

                if event_study_effects is not None:
                    try:
                        boot_result = _run_stage(event_study_effects)
                    except NotImplementedError:
                        raise  # explicit rejections (replicate designs) propagate
                    except Exception as exc:  # noqa: BLE001 - fail-soft by design
                        _surface_failure = exc
                        event_study_effects = None
                        boot_result = _run_stage(None)
                else:
                    boot_result = _run_stage(None)
                _bootstrap_ran = True
                att_d_se = boot_result["att_d_se"]
                att_d_ci_lower = boot_result["att_d_ci_lower"]
                att_d_ci_upper = boot_result["att_d_ci_upper"]
                acrt_d_se = boot_result["acrt_d_se"]
                acrt_d_ci_lower = boot_result["acrt_d_ci_lower"]
                acrt_d_ci_upper = boot_result["acrt_d_ci_upper"]
                att_d_p = boot_result["att_d_p"]
                acrt_d_p = boot_result["acrt_d_p"]
                overall_att_se = boot_result["overall_att_se"]
                overall_att_t = safe_inference(overall_att, overall_att_se, self.alpha)[0]
                overall_att_p = boot_result["overall_att_p"]
                overall_att_ci = boot_result["overall_att_ci"]
                overall_acrt_se = boot_result["overall_acrt_se"]
                overall_acrt_t = safe_inference(overall_acrt, overall_acrt_se, self.alpha)[0]
                overall_acrt_p = boot_result["overall_acrt_p"]
                overall_acrt_ci = boot_result["overall_acrt_ci"]
                if event_study_effects is not None:
                    for e, info in event_study_effects.items():
                        if e in boot_result.get("es_se", {}):
                            info["se"] = boot_result["es_se"][e]
                            info["t_stat"] = safe_inference(info["effect"], info["se"], self.alpha)[
                                0
                            ]
                            info["p_value"] = boot_result["es_p"][e]
                            info["conf_int"] = boot_result["es_ci"][e]
            else:
                # Analytical SEs via influence functions
                analytic = self._compute_analytical_se(
                    precomp,
                    gt_results,
                    gt_bootstrap_info,
                    post_gt,
                    cell_weights,
                    knots,
                    degree,
                    dvals,
                    agg_att_d,
                    agg_acrt_d,
                    resolved_survey=resolved_survey,
                    pre_unit_resolved=_unit_resolved_shared,
                    unsupported=dose_unsupported,
                )
                att_d_se = analytic["att_d_se"]
                acrt_d_se = analytic["acrt_d_se"]
                overall_att_se = analytic["overall_att_se"]
                overall_acrt_se = analytic["overall_acrt_se"]

                # Survey df for t-distribution inference (unit-level, not panel-level)
                _survey_df = analytic.get("df_survey")
                # Guard: replicate design with undefined df → NaN inference
                if (
                    _survey_df is None
                    and resolved_survey is not None
                    and hasattr(resolved_survey, "uses_replicate_variance")
                    and resolved_survey.uses_replicate_variance
                ):
                    _survey_df = 0

                # (Unit-level survey_metadata is recomputed once for ALL
                # arms before the post_gt split; only the replicate-df
                # propagation below is analytic-arm-specific.)

                # Propagate replicate df override to survey_metadata for display
                # (but not the df=0 sentinel — keep metadata as None for undefined df)
                if _survey_df is not None and _survey_df != 0 and survey_metadata is not None:
                    if survey_metadata.df_survey != _survey_df:
                        survey_metadata.df_survey = _survey_df

                overall_att_t, overall_att_p, overall_att_ci = safe_inference(
                    overall_att, overall_att_se, self.alpha, df=_survey_df
                )
                overall_acrt_t, overall_acrt_p, overall_acrt_ci = safe_inference(
                    overall_acrt, overall_acrt_se, self.alpha, df=_survey_df
                )

                # Per-grid-point inference for dose-response
                for idx in range(n_grid):
                    _, _, ci = safe_inference(
                        agg_att_d[idx], att_d_se[idx], self.alpha, df=_survey_df
                    )
                    att_d_ci_lower[idx] = ci[0]
                    att_d_ci_upper[idx] = ci[1]

                    _, _, ci = safe_inference(
                        agg_acrt_d[idx], acrt_d_se[idx], self.alpha, df=_survey_df
                    )
                    acrt_d_ci_lower[idx] = ci[0]
                    acrt_d_ci_upper[idx] = ci[1]

                # (The analytical event-study inference lives in
                # continuous_did_aggregation._compute_event_study_inference
                # and runs ONLY on the post-fit aggregate('event_study')
                # kit recompute - analytic fits materialize no ES surface.)

            # Inference at the rounding level of the outcome is withheld, on both
            # routes (REGISTRY, "Numerical conventions (all estimators)"). A
            # slope is in outcome units per dose: its cutoff is multiplied by
            # the size of its derivative weights on the basis coefficients.
            screen = _DoseRoundingScreen(y_scale)
            overall_att_se, overall_att_t, overall_att_p, overall_att_ci = screen.scalar(
                "overall", overall_att_se, overall_att_t, overall_att_p, overall_att_ci
            )
            w_cells = np.array([cell_weights.get(gt, 0.0) for gt in post_gt])
            units_d = np.array([post_gt[gt]["_slope_units"][0] for gt in post_gt])
            units_glob = np.array([post_gt[gt]["_slope_units"][1] for gt in post_gt])
            w_cells = w_cells / w_cells.sum()
            # With covariates each curve target has a rounding scale of its own
            # (overall ACRT, ATT(d), ACRT(d)), here relative to the overall one.
            rel = np.ones(1 + 2 * n_grid)
            if cov_cols and y_scale:
                rel = np.nanmax([r["_curve_scales"] for r in post_gt.values()], axis=0) / y_scale
            if np.isfinite(overall_acrt_p) and np.isnan(
                screen.se(
                    [overall_acrt_se],
                    [("overall_acrt", None)],
                    float(w_cells @ units_glob) * rel[0],
                )
            ):
                overall_acrt_se = overall_acrt_t = overall_acrt_p = np.nan
                overall_acrt_ci = (np.nan, np.nan)
            for kind, se_d, lo_d, hi_d, p_d, units in (
                ("att_d", att_d_se, att_d_ci_lower, att_d_ci_upper, att_d_p, rel[1 : 1 + n_grid]),
                (
                    "acrt_d",
                    acrt_d_se,
                    acrt_d_ci_lower,
                    acrt_d_ci_upper,
                    acrt_d_p,
                    (w_cells @ units_d) * rel[1 + n_grid :],
                ),
            ):
                live = np.flatnonzero(~np.isnan(lo_d))
                # A curve is one entry of the warning, not one per grid dose.
                hit = live[np.isnan(_DoseRoundingScreen(y_scale).se(se_d[live], [], units[live]))]
                for arr in (se_d, lo_d, hi_d) + ((p_d,) if p_d is not None else ()):
                    arr[hit] = np.nan
                if len(hit):
                    doses = ", ".join(f"{d:g}" for d in dvals[hit])
                    where = f"dose(s) {doses}" if len(hit) <= 5 else f"{len(hit)} grid doses"
                    screen.withheld.append((kind, where))
            if self.n_bootstrap > 0 and event_study_effects is not None:
                screen.event_rows(event_study_effects, cell_scales)
            screen.warn(
                type(self).__name__, ("overall", "overall_acrt", "att_d", "acrt_d", "event")
            )

        # Storage rule: the legacy field holds a surface IFF the fit carries
        # bootstrap inference. When no post-treatment cells exist the
        # bootstrap never runs (the overall ATT is NaN with a UserWarning),
        # so an analytical surface must never sit on that bootstrapped fit
        # where summary()/to_dataframe()/the DiagnosticReport would read it
        # as the fit's inference. The fail-soft warning fires only when the
        # bootstrap DID run but the surface was dropped.
        if self.n_bootstrap > 0:
            if not _bootstrap_ran:
                event_study_effects = None
            elif _surface_failure is not None:
                warnings.warn(
                    f"{type(self).__name__}: the event-study/group surfaces could not "
                    f"be materialized on this bootstrapped fit ({_surface_failure}); "
                    "the bootstrap covered the overall ATT only, so "
                    "aggregate('event_study') / aggregate('group') are unavailable "
                    "here - re-fit with n_bootstrap=0 for the analytical post-fit "
                    "recompute.",
                    UserWarning,
                    stacklevel=2,
                )

        # Report cells whose control-side variance is not identified, once,
        # listing only cells that carry weight in a returned target: post
        # cells, plus event-study-eligible cells when an event study can be
        # returned (the analytic post-fit recompute, or a bootstrapped fit
        # whose surface survived). With no post cells nothing is withheld (and
        # the fit has already warned).
        if len(post_gt) > 0:
            es_returnable = self.n_bootstrap == 0 or event_study_effects is not None

            def _reported(gt: Tuple) -> bool:
                """Whether the cell enters a target the fit can return."""
                early = self.anticipation > 0 and gt[1] - gt[0] < -self.anticipation
                return gt in post_gt or (es_returnable and not early)

            flagged = []
            for g_c, t_c in sorted(gt_results):
                if not gt_bootstrap_info.get((g_c, t_c), {}).get(
                    "control_variance_unidentified", False
                ):
                    continue
                e_c = t_c - g_c
                es_eligible = es_returnable and not (
                    self.anticipation > 0 and e_c < -self.anticipation
                )
                if (g_c, t_c) in post_gt or es_eligible:
                    flagged.append((_native(g_c), _native(t_c)))
            if flagged:
                warnings.warn(
                    f"{type(self).__name__}: the control-side variance is not "
                    f"identified in (g, t) cell(s) {flagged} - a single "
                    "positive-weight control, a control the covariate regression "
                    "fits exactly, or all controls (or all but a negligible share of "
                    "their weight) in one PSU or replicate cluster. "
                    "Point estimates are "
                    "kept (unless REGISTRY ContinuousDiD Note #17 withholds them); "
                    "standard errors, t-statistics, p-values and confidence "
                    "intervals are NaN for every estimate that depends on these "
                    "cells' control side: the overall ATT and ATT(d) when a "
                    "post-treatment cell is affected, the event-study bins "
                    "containing them, and ACRT where the control side enters it "
                    "when a post-treatment cell is affected (every ACRT target "
                    "without covariates when the spline design is rank-deficient; "
                    "for a discrete treatment, the lowest dose level and the "
                    "overall ACRT).",
                    UserWarning,
                    stacklevel=2,
                )

            # The treated-side analog (Note #15): a whole cohort's treated units in
            # one sampling unit (every target its cells enter), or one discrete
            # dose level's (only the dose-curve targets that load on it, from
            # post cells).
            t_cells = []
            t_levels: Dict[Any, List[float]] = {}
            for g_c, t_c in sorted(gt_results):
                cell_info = gt_bootstrap_info.get((g_c, t_c), {})
                if cell_info.get("treated_variance_unidentified", False):
                    e_c = t_c - g_c
                    es_eligible = es_returnable and not (
                        self.anticipation > 0 and e_c < -self.anticipation
                    )
                    if (g_c, t_c) in post_gt or es_eligible:
                        t_cells.append((_native(g_c), _native(t_c)))
                exp_c = cell_info.get("treated_exposure")
                if (
                    (g_c, t_c) in post_gt
                    and cell_info.get("treated_levels")
                    and exp_c is not None
                    and (exp_c["acrt_glob"] or exp_c["att_d"].any() or exp_c["acrt_d"].any())
                ):
                    t_levels[_native(g_c)] = cell_info["treated_levels"]
            t_parts = []
            if t_cells:
                t_parts.append(
                    f"in (g, t) cell(s) {t_cells} every positive-weight treated unit "
                    "lies in one PSU or replicate cluster, or is a copy of a single unit "
                    "(frequency weights); standard errors, "
                    "t-statistics, p-values and confidence intervals are NaN for "
                    "every estimate these cells enter: the overall ATT, ATT(d), "
                    "ACRT(d) and the overall ACRT when a post-treatment cell is "
                    "affected, and the event-study bins containing them"
                )
            if t_levels:
                where = "; ".join(f"cohort {g_c}: dose {d}" for g_c, d in t_levels.items())
                t_parts.append(
                    "every positive-weight treated unit at a discrete dose level "
                    f"lies in one PSU or replicate cluster ({where}); inference is NaN "
                    "for ATT(d) and ACRT(d) at the doses that depend on that level, "
                    "and for the overall ACRT when it does (a dose level alone does "
                    "not withhold the overall ATT or the event-study bins)"
                )
            m_cells = [
                (_native(gt[0]), _native(gt[1]))
                for gt in sorted(gt_results)
                if gt_bootstrap_info.get(gt, {}).get("treated_mean_unidentified", False)
                and _reported(gt)
            ]
            jack = precomp.get("jackknife") or {}
            # Averages over doses or cohorts that are gone as well (Note #21).
            also = ""
            if jack.get("mix_lost"):
                also += ", for the overall ACRT, which averages the slope over their doses"
            if jack.get("shares_lost"):
                also += (
                    ", for the ATT(d), ACRT(d) and overall ACRT that average cohorts of "
                    "different effects, since no cohort is left"
                )
            if m_cells:
                t_parts.append(
                    f"in (g, t) cell(s) {m_cells} one sampling unit (a single treated unit, "
                    "or a PSU) holds all the treated weight, or all but a negligible share, "
                    "so that nothing is left "
                    "without it; inference is NaN for the overall ATT when a "
                    "post-treatment cell is affected (and for ATT(d) and ACRT(d) where "
                    "they are multiples of it)"
                    f"{also}, and for the event-study bins containing these cells"
                )
            if t_parts:
                warnings.warn(
                    f"{type(self).__name__}: the treated-side variance is not "
                    f"identified: {'; and '.join(t_parts)}. The variance cannot show a "
                    "shock that those units share. Point estimates are kept.",
                    UserWarning,
                    stacklevel=2,
                )

            lost = {}
            for gt, (no_t, no_c) in sorted(jack.get("lost", {}).items()):
                if gt_bootstrap_info[gt]["treated_mean_unidentified"]:
                    no_t = 0  # said above
                if (no_t or no_c) and _reported(gt):
                    lost[_native(gt[0]), _native(gt[1])] = (no_t, no_c)
            if lost:
                where = "; ".join(
                    f"{gt}: "
                    + " and ".join(
                        f"no or negligible {side} weight in {k} replicate(s)"
                        for side, k in zip(("treated", "control"), sides)
                        if k
                    )
                    for gt, sides in lost.items()
                )
                warnings.warn(
                    f"{type(self).__name__}: some replicate weights leave out a whole side of "
                    f"a (g, t) cell ({where}). Such a replicate has no estimate for the cell, "
                    "so inference is NaN for the overall ATT when a post-treatment cell is "
                    f"affected{also}, for the event-study bins containing these cells, and, where "
                    "the controls are left out, for ATT(d) and the ACRT that uses the control "
                    "mean. Point estimates are kept (REGISTRY ContinuousDiD Note #21).",
                    UserWarning,
                    stacklevel=2,
                )

            # Treated units the dose-response regression fits exactly (a cohort's
            # units, doses and weights are the same in all its cells). Their
            # error enters through a plug-in variance (REGISTRY ContinuousDiD
            # Note #14) or, for the dose targets under strata, an FPC, PSUs or
            # replicate weights, the missing design variance (Note #20).
            missing_of = precomp.get("design_missing")
            n_g = len(dvals)
            exact_doses: Dict[Any, List[float]] = {}
            imputed: set = set()
            exempt: set = set()
            exempt_doses: Dict[Any, List[float]] = {}
            lone_overall, lone_event_study = set(), set()
            withheld_by: Dict[Any, set] = {}
            es_only_cells: Dict[Any, List[Tuple[Any, Any]]] = {}
            es_only_doses: Dict[Any, List[float]] = {}
            exact_units: set = set()
            for g_c, t_c in sorted(gt_results):
                cell_info = gt_bootstrap_info.get((g_c, t_c), {})
                lone = cell_info.get("single_treated_unit", False)
                load = cell_info.get("missing_error_load")
                unid = cell_info.get("missing_error_unidentified")
                has_load = load is not None and bool(np.any(load != 0))
                unid_any = unid is not None and bool(unid.any())
                if load is not None and len(load):
                    exact_units.update(int(u) for u in cell_info["missing_error_units"])
                g_n = _native(g_c)
                post = (g_c, t_c) in post_gt
                if post and cell_info.get("exact_fit_doses"):
                    exact_doses[g_n] = cell_info["exact_fit_doses"]
                    if missing_of is not None:
                        pass  # below, per cohort
                    elif has_load:
                        imputed.add(g_n)
                    elif cell_info.get("exact_fit_exempt"):
                        exempt.add(g_n)
                if post and unid_any:
                    names = withheld_by.setdefault(g_n, set())
                    if unid[0]:
                        names.add("the overall ATT")
                    if unid[1]:
                        names.add("the overall ACRT")
                    if unid[2 : 2 + n_g].any():
                        names.add("ATT(d)")
                    if unid[2 + n_g :].any():
                        names.add("ACRT(d)")
                e_c = t_c - g_c
                es_cell = es_returnable and not (self.anticipation > 0 and e_c < -self.anticipation)
                if lone and es_cell and unid_any and unid[0]:
                    withheld_by.setdefault(g_n, set()).add("the event-study bins")
                    if not post:
                        es_only_cells.setdefault(g_n, []).append((g_n, _native(t_c)))
                        if cell_info.get("exact_fit_doses"):
                            es_only_doses.setdefault(g_n, cell_info["exact_fit_doses"])
                lone_ok = (
                    lone
                    and not (unid_any and unid[0])
                    and bool(load is not None and len(load) and np.any(load[:, 0] != 0))
                )
                if lone and post and not lone_ok and cell_info.get("exact_fit_exempt"):
                    exempt.add(g_n)
                if lone_ok and post:
                    lone_overall.add(g_n)
                if lone_ok and es_cell:
                    lone_event_study.add(g_n)
            no_shock: List[Any] = []
            for g_c, missing in (missing_of or {}).items():
                g_n, free = _native(g_c), missing["exempt"]
                exact_units.update(int(u) for u in missing["exact_units"])
                if missing["no_shock"]:
                    no_shock.append(g_n)
                    exact_doses.pop(g_n, None)
                if g_n not in exact_doses:  # none, or a lone unit without a dose fit
                    continue
                if missing["withheld"]:
                    withheld_by.setdefault(g_n, set()).update(
                        ("the overall ACRT", "ATT(d)", "ACRT(d)")
                    )
                elif free.all():
                    exempt.add(g_n)
                elif len(missing["rows"]):
                    imputed.add(g_n)
                if free.any() and not free.all():
                    exempt_doses[g_n] = sorted({float(d) for d in missing["exact_doses"][free]})
            also_control = self.control_group == "not_yet_treated" and any(
                np.isin(info.get("control_indices", ()), list(exact_units)).any()
                for info in gt_bootstrap_info.values()
                if info
            )
            if no_shock:
                warnings.warn(
                    f"{type(self).__name__}: nothing in the data estimates the variance of a "
                    "shock that the units of a sampling unit (a PSU, or units with the same "
                    f"replicate weights) share, for cohort(s) {sorted(no_shock)}. Usually the dose-response "
                    "regression reproduces the average of every such unit, and the controls do "
                    "not vary between them either. The standard errors, p-values and "
                    "confidence intervals of ATT(d), ACRT(d) and the overall ACRT are NaN; this "
                    "does not change the point estimates, the overall ATT or the event study "
                    "(REGISTRY ContinuousDiD Note #20).",
                    UserWarning,
                    stacklevel=2,
                )
            parts = []
            exact_error_assumption = (
                "Bootstrap intervals use a reflected, standardized peer residual plus a normal "
                "term for the error in the peers' mean, rescaled to variance one. Frequency "
                "weights count as observations. Overall and dose targets that combine several "
                "post-treatment cells of that unit, and targets with fewer than 20 suitable "
                "peers, keep the normal draw. With fewer than 500 suitable peers the interval "
                "runs to the outer limits of the ones from peer and from normal draws. Each "
                "event-study bin uses its own cells. Peers must share the unit's error "
                "distribution, and a jump that hardly any of them shows is missed"
                if _bootstrap_ran
                else "Intervals that rest on that unit assume its error is close to normal"
            )
            if exact_doses:
                where = "; ".join(f"cohort {g_c}: dose {d}" for g_c, d in exact_doses.items())
                fits = (
                    f"the dose-response regression fits a treated unit exactly ({where}) - "
                    "the only unit at its discrete dose level, or the only one that "
                    "identifies part of the spline or, with covariates, a covariate's "
                    "slope at its dose - so its residual is zero"
                )
                source = (
                    "pooled from the cell's other treated units or from its controls "
                    "(homoskedastic errors; with several post-treatment periods, a bound "
                    "over them)"
                    if missing_of is None
                    else "pooled from the cohort's treated units, or from them and its controls "
                    "(homoskedastic errors, with a shock shared within a sampling unit)"
                )
                if imputed:
                    assumption = (
                        "Intervals that rest on that unit assume its error is close to normal"
                        if missing_of is not None
                        else exact_error_assumption
                    )
                    text = (
                        f"{fits}. The standard errors add a model-based variance for that "
                        f"unit's error, {source}"
                    )
                    if exempt_doses:
                        where_x = "; ".join(
                            f"cohort {g_c}: dose {d}" for g_c, d in exempt_doses.items()
                        )
                        text += (
                            f", except for the units the survey design gives no sampling "
                            f"variance (a census or certainty stratum, or a singleton "
                            f"stratum the design removes: {where_x}), for "
                            "which nothing is added"
                        )
                    parts.append(f"{text}. {assumption}")
                elif exempt and not withheld_by:
                    parts.append(
                        f"{fits}. The survey design gives that unit's error no sampling "
                        "variance (a census or certainty stratum, or a singleton stratum the "
                        "design removes), so no variance is added"
                    )
                elif not withheld_by:
                    parts.append(
                        f"{fits}. The standard errors of ATT(d) and ACRT(d) at or near "
                        "these doses, and of the overall ACRT, do not include that unit's "
                        "own sampling variance"
                    )
            if lone_overall or lone_event_study:
                targets = []
                if lone_overall:
                    targets.append(f"the overall ATT (cohort(s) {sorted(lone_overall)})")
                if lone_event_study:
                    targets.append(
                        f"the event-study bins they enter (cohort(s) {sorted(lone_event_study)})"
                    )
                parts.append(
                    "cohorts with a single treated unit in total have a zero "
                    "binarized-ATT score; a model-based variance for that unit's error "
                    f"is added to the standard errors of {' and '.join(targets)}. "
                    f"{exact_error_assumption}"
                )
            if also_control and (imputed or lone_overall or lone_event_study):
                parts.append(
                    "under control_group='not_yet_treated' such a unit is also a control "
                    "in earlier cells; the covariance with its control role is not included"
                )
            if withheld_by:

                def _where(g_c: Any) -> str:
                    doses = exact_doses.get(g_c) or es_only_doses.get(g_c)
                    info = [f"dose {doses}"] if doses else []
                    if g_c not in exact_doses and g_c in es_only_cells:
                        info.append(
                            "pre-period cell(s) "
                            + ", ".join(str(c) for c in sorted(es_only_cells[g_c]))
                        )
                    return f"cohort {g_c}" + (f" ({'; '.join(info)})" if info else "")

                where_w = "; ".join(
                    f"{_where(g_c)}: {', '.join(sorted(n))}"
                    for g_c, n in sorted(withheld_by.items())
                )
                between = (
                    f" (and {int(_MIN_BETWEEN_DF)} between sampling units that hold several units)"
                    if missing_of is not None
                    else ""
                )
                parts.append(
                    "for an exactly fitted unit, neither the cell's other treated units nor "
                    f"its controls leave the {int(_MIN_ERROR_DF)} residual degrees of freedom"
                    f"{between} needed to estimate its error variance (with covariates, also residuals above "
                    "the rounding of the outcome), so inference is NaN for the "
                    f"targets it enters, by cohort: {where_w}"
                )
            if parts:
                warnings.warn(
                    f"{type(self).__name__}: {'. In addition, '.join(parts)} "
                    "(REGISTRY ContinuousDiD Notes #14, #20).",
                    UserWarning,
                    stacklevel=2,
                )

        # 6. Assemble results
        dose_response_att = DoseResponseCurve(
            dose_grid=dvals,
            effects=agg_att_d,
            se=att_d_se,
            conf_int_lower=att_d_ci_lower,
            conf_int_upper=att_d_ci_upper,
            target="att",
            p_value=att_d_p,
            n_bootstrap=self.n_bootstrap,
            df_survey=_survey_df,
        )
        dose_response_acrt = DoseResponseCurve(
            dose_grid=dvals,
            effects=agg_acrt_d,
            se=acrt_d_se,
            conf_int_lower=acrt_d_ci_lower,
            conf_int_upper=acrt_d_ci_upper,
            target="acrt",
            p_value=acrt_d_p,
            n_bootstrap=self.n_bootstrap,
            df_survey=_survey_df,
        )

        # Cohorts with no cell in the overall results lose their own curves only.
        other_truncated = {
            gt[0]: r["_unidentified"]["n_doses"]
            for gt, r in gt_results.items()
            if (r.get("_unidentified") or {}).get("truncated") and gt[0] not in truncated_cohorts
        }
        if other_truncated:
            warnings.warn(
                _spline_truncated_message(other_truncated, cells_only=True),
                UserWarning,
                stacklevel=2,
            )

        gap_cells: Dict[Any, List[Dict[str, Any]]] = {}
        for gt, r in gt_results.items():
            if r.get("_covariate_curve") is not None and gt[0] not in curve_gap_cohorts:
                gap_cells.setdefault(gt[0], []).append(r["_covariate_curve"])
        for g_c, cell_gaps in sorted(gap_cells.items()):
            in_any = {
                k: np.any([cell[k] for cell in cell_gaps], axis=0)
                for k in ("att_d", "acrt_d", "acrt_glob", "acrt_glob_inf")
            }
            if not (in_any["att_d"].any() or in_any["acrt_d"].any() or in_any["acrt_glob"]):
                continue
            warnings.warn(
                _covariate_curve_message(
                    {
                        g_c: next(
                            (
                                cell["collinear"]
                                for cell in cell_gaps
                                if cell["collinear"] is not None
                            ),
                            None,
                        )
                    },
                    in_any,
                    dvals,
                    self.treatment_type == "discrete",
                    cells_only=True,
                ),
                UserWarning,
                stacklevel=2,
            )

        # Strip bootstrap internals from gt_results
        clean_gt = {}
        for gt, r in gt_results.items():
            clean_gt[gt] = {k: v for k, v in r.items() if not k.startswith("_")}
            u = r.get("_unidentified")
            if u is not None:
                # A cell's own curve where its doses do not identify the
                # spline (Deviation #16): NaN, not the solver's column choice.
                clean_gt[gt]["att_d"] = np.where(u["att_d"], np.nan, r["att_d"])
                clean_gt[gt]["acrt_d"] = np.where(u["acrt_d"], np.nan, r["acrt_d"])
                if u["acrt_glob"]:
                    clean_gt[gt]["acrt_glob"] = np.nan
            if step_curve:
                clean_gt[gt]["acrt_d"] = np.full_like(
                    np.asarray(clean_gt[gt]["acrt_d"], dtype=float), np.nan
                )
                clean_gt[gt]["acrt_glob"] = np.nan
            gap = r.get("_covariate_curve")
            if gap is not None:
                # Note #19: the treated units do not identify these.
                ce = clean_gt[gt]
                ce["att_d"] = np.where(gap["att_d"], np.nan, ce["att_d"])
                ce["acrt_d"] = np.where(gap["acrt_d"], np.nan, ce["acrt_d"])
                if gap["acrt_glob"]:
                    ce["acrt_glob"] = np.nan
                ce["beta_hat"] = np.full_like(np.asarray(ce["beta_hat"], dtype=float), np.nan)
            cov_cell = r.get("_covariate_cell")
            if cov_cell is not None:
                # Note #17: the controls leave these to the solver's choice.
                est, n_g = cov_cell["est"], len(r["att_d"])
                ce = clean_gt[gt]
                ce["att_glob"] = np.nan if est[0] else ce["att_glob"]
                ce["acrt_glob"] = np.nan if est[1] else ce["acrt_glob"]
                ce["att_d"] = np.where(est[2 : 2 + n_g], np.nan, ce["att_d"])
                ce["acrt_d"] = np.where(est[2 + n_g :], np.nan, ce["acrt_d"])
                ce["beta_hat"] = np.full_like(np.asarray(ce["beta_hat"], dtype=float), np.nan)

        # Unit-count metadata. Under lowest_dose the d_L group is the control /
        # reference (not treated), so report the modelled-treated count (dose>d_L)
        # and the reference-group size; reference_dose carries d_L. On the other
        # paths the counts and reference_dose are unchanged (byte-stable).
        if lowest_dose is not None:
            _ud = treated_unit_doses.to_numpy(dtype=float)
            n_treated_units_out = int(np.sum(_ud - lowest_dose > SATURATED_TOL))
            n_control_units_out = int(np.sum(np.abs(_ud - lowest_dose) <= SATURATED_TOL))
            reference_dose_out: Optional[float] = lowest_dose
        else:
            n_treated_units_out = int((unit_cohort > 0).sum())
            n_control_units_out = n_control
            reference_dose_out = None

        results = ContinuousDiDResults(
            dose_response_att=dose_response_att,
            dose_response_acrt=dose_response_acrt,
            att=overall_att,
            se=overall_att_se,
            t_stat=overall_att_t,
            p_value=overall_att_p,
            conf_int=overall_att_ci,
            overall_acrt=overall_acrt,
            overall_acrt_se=overall_acrt_se,
            overall_acrt_t_stat=overall_acrt_t,
            overall_acrt_p_value=overall_acrt_p,
            overall_acrt_conf_int=overall_acrt_ci,
            group_time_effects=clean_gt,
            dose_grid=dvals,
            groups=treatment_groups,
            time_periods=time_periods,
            n_obs=len(df),
            n_treated_units=n_treated_units_out,
            n_control_units=n_control_units_out,
            reference_dose=reference_dose_out,
            alpha=self.alpha,
            control_group=self.control_group,
            covariates=effective_covariates,
            estimation_method=self.estimation_method,
            pscore_trim=self.pscore_trim,
            epv_threshold=self.epv_threshold,
            pscore_fallback=self.pscore_fallback,
            treatment_type=self.treatment_type,
            degree=self.degree,
            num_knots=self.num_knots if self.treatment_type == "discrete" else num_knots,
            base_period=self.base_period,
            anticipation=self.anticipation,
            n_bootstrap=self.n_bootstrap,
            bootstrap_weights=self.bootstrap_weights,
            seed=self.seed,
            rank_deficient_action=self.rank_deficient_action,
            event_study_effects=event_study_effects,
            survey_metadata=survey_metadata,
            # Per-row ES df provenance (M-092 completion): the only fit-time
            # ES surface is the bootstrapped one, whose percentile inference
            # used no df - always None here; the analytical post-fit
            # recompute threads the kit's survey df onto its own carrier.
            event_study_df=None,
        )
        # Post-fit aggregation kit (row M-025): attached on EVERY fit;
        # scalars-only on bootstrap fits (the ES route relays the fit-time
        # surface there).
        results._aggregation_kit = _build_continuous_aggregation_kit(
            self,
            gt_results=gt_results,
            gt_bootstrap_info=gt_bootstrap_info,
            precomp=precomp,
            resolved_survey=resolved_survey,
            has_post_cells=len(post_gt) > 0,
            survey_df=_survey_df,
            survey_metadata=survey_metadata,
            design_unit_rows=_design_rows,
            cell_scales=cell_scales,
        )
        return results

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _precompute_structures(
        self,
        df: pd.DataFrame,
        outcome: str,
        unit: str,
        time: str,
        first_treat: str,
        dose: str,
        time_periods: List[Any],
        survey_weights: Optional[np.ndarray] = None,
        covariates: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """Pivot to wide format and build lookup structures."""
        all_units = sorted(df[unit].unique())
        unit_to_idx = {u: i for i, u in enumerate(all_units)}
        n_units = len(all_units)
        n_periods = len(time_periods)
        period_to_col = {t: j for j, t in enumerate(time_periods)}

        # Outcome matrix: (n_units, n_periods)
        outcome_matrix = np.full((n_units, n_periods), np.nan)
        for _, row in df.iterrows():
            i = unit_to_idx[row[unit]]
            j = period_to_col[row[time]]
            outcome_matrix[i, j] = row[outcome]

        # Covariate cube: {period -> (n_units, n_cov)} read from the given
        # period (the cell reads its base period). Covariates may be
        # time-varying; the cell uses the base-period slice.
        covariate_by_period = None
        if covariates:
            cov_cube = np.full((n_units, n_periods, len(covariates)), np.nan)
            ui = df[unit].map(unit_to_idx).to_numpy()
            ti = df[time].map(period_to_col).to_numpy()
            cov_cube[ui, ti, :] = df[list(covariates)].to_numpy(dtype=float)
            covariate_by_period = {t: cov_cube[:, period_to_col[t], :] for t in time_periods}

        # Per-unit cohort and dose
        unit_cohorts = np.zeros(n_units, dtype=float)
        dose_vector = np.zeros(n_units, dtype=float)
        unit_first = df.groupby(unit).first()
        for u in all_units:
            i = unit_to_idx[u]
            unit_cohorts[i] = unit_first.loc[u, first_treat]
            dose_vector[i] = unit_first.loc[u, dose]

        # Build unit-to-first-panel-row mapping (for subsetting panel-level
        # arrays): the positional index of each unit's first row in df, aligned
        # to ``all_units`` (== ``unit_to_idx`` order since
        # ``unit_to_idx = {u: i for i, u in enumerate(all_units)}``).
        unit_first_panel_row = build_unit_first_row_index(df[unit].values, all_units)

        # Per-unit survey weights (take first obs per unit from panel data)
        unit_survey_weights = None
        if survey_weights is not None:
            unit_survey_weights = survey_weights[unit_first_panel_row]

        # Cohort masks
        cohort_masks = {}
        unique_cohorts = np.unique(unit_cohorts)
        for c in unique_cohorts:
            cohort_masks[c] = unit_cohorts == c

        never_treated_mask = unit_cohorts == 0

        return {
            "all_units": all_units,
            "unit_to_idx": unit_to_idx,
            "outcome_matrix": outcome_matrix,
            "period_to_col": period_to_col,
            "unit_cohorts": unit_cohorts,
            "dose_vector": dose_vector,
            "cohort_masks": cohort_masks,
            "never_treated_mask": never_treated_mask,
            "time_periods": time_periods,
            "n_units": n_units,
            "unit_survey_weights": unit_survey_weights,
            "unit_first_panel_row": unit_first_panel_row,
            "covariate_by_period": covariate_by_period,
            "covariate_names": list(covariates) if covariates else [],
            # Exact span results by cell content (Note #17): cells that share
            # the base period and both unit sets share one exact elimination.
            "covariate_span_cache": {},
        }

    # ------------------------------------------------------------------
    # Covariate adjustment (conditional parallel trends)
    # ------------------------------------------------------------------

    def _fit_covariate_adjustment(
        self,
        delta_y_treated: np.ndarray,
        delta_y_control: np.ndarray,
        X_treated_raw: np.ndarray,
        X_control_raw: np.ndarray,
        g: Any,
        t: Any,
        covariate_names: Sequence[str] = (),
        is_reference: bool = False,
        span_cache: Optional[Dict[Any, Any]] = None,
    ) -> Optional[Dict[str, Any]]:
        """Covariate-adjusted control counterfactual for one (g,t) cell.

        Returns the per-treated counterfactual ``mu_0_vec`` and the nuisance
        pieces the influence function needs (reg: outcome-regression only; dr:
        + propensity and the DRDID doubly-robust per-unit IF). Missing/non-finite
        covariate values raise ``ValueError`` (fail-closed; ``fit()`` also rejects
        them up front — a per-cell fallback would mix conditional and
        unconditional estimands). Fewer control units than regression parameters
        also raise ``ValueError`` naming the cell. ``reg`` and ``dr`` share the
        same OLS outcome regression on controls; ``dr`` adds a propensity model and a scalar
        augmentation ``eta_cont`` (a level term).

        Treated units outside the exact row space of the controls'
        covariates are returned in ``outside_units`` with the exact loadings
        ``shift_loads`` of their arbitrary counterfactual shifts (REGISTRY
        ContinuousDiD Note #17). Under ``dr``
        such a cell has no overlap: the propensity model is skipped and the
        whole cell is withheld (``whole_cell``). Not checked in the
        universal-base reference cell.
        """
        if np.any(np.isnan(X_treated_raw)) or np.any(np.isnan(X_control_raw)):
            # Defensive: fit() rejects non-finite covariates up front, so this
            # is an internal-invariant guard (no silent per-cell fallback).
            raise ValueError(
                f"Missing covariate values reached cell (g={g}, t={t}). "
                "ContinuousDiD requires complete covariates."
            )

        n_t = len(delta_y_treated)
        n_c = len(delta_y_control)
        # Center covariates at the control mean (as CallawaySantAnna does for
        # the reg projection). With a full-rank control design the intercept
        # absorbs the shift, so estimates and influence functions are
        # unchanged (a rank-deficient control design that treated units
        # reach is withheld, Note #17), but a
        # covariate whose mean is large relative to its spread no longer
        # makes the control design (and the variance inverse built on it) or
        # the propensity design near-collinear with the intercept. Everything
        # below, the dr propensity model included, uses these covariates.
        xbar_c = X_control_raw.mean(axis=0)
        X_treated_c = X_treated_raw - xbar_c
        X_control_c = X_control_raw - xbar_c
        Xt = np.column_stack([np.ones(n_t), X_treated_c])
        Xc = np.column_stack([np.ones(n_c), X_control_c])

        # Outcome regression on controls (OLS) — shared by reg and dr.
        if n_c < Xc.shape[1]:
            raise ValueError(
                f"ContinuousDiD covariate adjustment for cell (g={g}, t={t}): "
                f"{n_c} control units for {Xc.shape[1]} parameters (including the intercept). "
                "Cannot fit the control outcome regression with fewer control units than parameters."
            )
        gamma, _, _ = solve_ols(
            Xc,
            delta_y_control,
            return_vcov=False,
            rank_deficient_action=self.rank_deficient_action,
        )
        # Leverage of each control in the regression actually fitted (the
        # columns solve_ols kept). A control at leverage 1 is fitted exactly:
        # its residual - and so its contribution to the control-side variance -
        # is forced to zero (zero residual df, or a covariate profile only it
        # occupies). Unit-norm columns + QR keep this scale-stable.
        kept_cols = ~np.isnan(gamma)
        Xk = Xc[:, kept_cols]
        col_norm = np.linalg.norm(Xk, axis=0)
        col_norm[col_norm == 0] = 1.0
        q_k, r_k = np.linalg.qr(Xk / col_norm)
        # The unit-norm columns the solve used: the plug-in's control residual
        # pool takes the directions it keeps (gelsd's cutoff), factored only
        # when that pool is needed (Note #14).
        control_design_norm = Xk / col_norm
        max_control_leverage = float(np.max(np.sum(q_k**2, axis=1))) if n_c else 0.0
        # Treated units a dropped direction reaches (Note #17).
        outside = np.zeros(n_t, dtype=bool)
        shift_loads = None
        unid_covariates: List[str] = []
        if self._covariate_guard and not is_reference:
            key = (
                X_treated_raw.shape,
                X_control_raw.shape,
                hashlib.sha256(
                    np.ascontiguousarray(X_treated_raw, dtype=float).tobytes()
                    + np.ascontiguousarray(X_control_raw, dtype=float).tobytes()
                ).digest(),
            )
            if span_cache is not None and key in span_cache:
                found = span_cache[key]
            else:
                found = _exact_outside_span(X_treated_raw, X_control_raw, covariate_names)
                if span_cache is not None:
                    span_cache[key] = found
            if found is not None:
                outside, shift_loads, unid_covariates = found
        # A direction the regression dropped although the data tell its columns
        # apart, here in the solve itself, after a rank check that kept them: estimate and variance would be those of a projection
        # that moves with the data and with the covariates' coding. The whole
        # cell is withheld, reg and dr (Note #17).
        truncated = False
        if self._covariate_guard and not is_reference and n_c:

            def _dropped() -> List[str]:
                drop_key = ("dropped", key, kept_cols.tobytes())
                if span_cache is not None and drop_key in span_cache:
                    return span_cache[drop_key]
                differs = _dropped_column_differs(
                    X_treated_raw, X_control_raw, kept_cols, covariate_names
                )
                if span_cache is not None:
                    span_cache[drop_key] = differs
                return differs

            truncated, involved = _collinear_covariates(r_k, kept_cols, covariate_names, _dropped)
            if truncated:
                unid_covariates = involved
        gamma = np.where(np.isnan(gamma), 0.0, gamma)
        mu_treated = Xt @ gamma
        x_bar_treated = Xt.mean(axis=0)
        exact_att: Optional[float] = None
        if self.estimation_method == "reg" and outside.any():
            # Note #17: only the overall ATT can be kept, where the arbitrary
            # shifts cancel over the treated units. Form it exactly, so that a
            # large shift does not round it, and carry the mean counterfactual.
            exact_att, mu_bar = _exact_mean_contrast(delta_y_treated, X_treated_raw, xbar_c, gamma)
            mu_treated = np.full(n_t, mu_bar)
        or_resid_c = delta_y_control - Xc @ gamma  # per-control OR residual

        # OR-nuisance influence function: IF_gamma[k] = M_c^{-1} X_c[k] resid_c[k],
        # with M_c inverted on the directions the outcome solve kept (its
        # columns and gelsd's cutoff on the unit-norm design), so the variance
        # is that of the regression the point estimate used (issue #1006). The
        # dr score below builds its first-stage terms the same way.
        IF_gamma = _normal_equation_score(Xc, kept_cols, n_c, _SOLVER_COND)
        IF_gamma *= or_resid_c[:, np.newaxis]  # (n_c, p)
        n_total = n_t + n_c

        eta_cont = 0.0
        dr_inf = None
        whole_cell = truncated or bool(self.estimation_method == "dr" and outside.any())
        if whole_cell and self.estimation_method == "dr":
            # No overlap along the unused direction, or a direction the outcome
            # solve truncated: the propensity model is not fitted and every
            # target of the cell is withheld (Note #17).
            # Keep the downstream pieces finite and reg-like (if_eta = 0).
            dty = delta_y_treated - mu_treated
            dr_inf = (
                np.concatenate([(dty - dty.mean()) / n_t, -(IF_gamma @ x_bar_treated) / n_c])
                * n_total
            )
        elif self.estimation_method == "dr":
            D = np.concatenate([np.ones(n_t), np.zeros(n_c)])
            # Unit-RMS columns: the same model, with the columns in comparable
            # units for solve_logit and for the score below.
            X_all_c = np.vstack([X_treated_c, X_control_c])
            peak = np.max(np.abs(X_all_c), axis=0, initial=0.0)
            X_all_c = X_all_c / np.where(peak > 0, peak, 1.0)
            rms = np.sqrt(np.mean(X_all_c**2, axis=0))
            X_all_c = X_all_c / np.where(rms > 0, rms, 1.0)
            try:
                ps_beta, ps = solve_logit(
                    X_all_c,
                    D,
                    rank_deficient_action=self.rank_deficient_action,
                    epv_threshold=self.epv_threshold,
                )
                ps_kept = ~np.isnan(ps_beta)
            except (np.linalg.LinAlgError, ValueError):
                # Fail closed by default; also honor an explicit
                # rank_deficient_action="error" request (mirrors CS).
                if self.pscore_fallback == "error" or self.rank_deficient_action == "error":
                    raise
                warnings.warn(
                    f"Propensity score estimation failed for (g={g}, t={t}); "
                    "falling back to an unconditional propensity for this cell "
                    "(this cell is now reg-like, not doubly-robust). "
                    "Consider estimation_method='reg' to avoid propensity scores.",
                    UserWarning,
                    stacklevel=3,
                )
                ps = np.full(n_total, n_t / n_total)
                ps_kept = np.arange(Xc.shape[1]) == 0  # intercept only
            ps_fit = ps
            n_floor = int(
                np.sum((ps_fit <= _LOGIT_PROB_FLOOR) | (ps_fit >= 1.0 - _LOGIT_PROB_FLOOR))
            )
            if n_floor:
                warnings.warn(
                    f"ContinuousDiD: the propensity model for (g={g}, t={t}) puts "
                    f"{n_floor} of {n_total} units within {_LOGIT_PROB_FLOOR:g} of "
                    "propensity 0 or 1, the solver's numerical floor. The 'dr' "
                    "standard errors linearize that model and may be wrong here. "
                    "Check overlap and extreme covariate values (REGISTRY "
                    "ContinuousDiD Note #5).",
                    UserWarning,
                    stacklevel=3,
                )
            ps = np.clip(ps, self.pscore_trim, 1 - self.pscore_trim)
            odds_c = ps[n_t:] / (1 - ps[n_t:])
            eta_cont = float(np.sum(odds_c * or_resid_c) / np.sum(odds_c))
            dY_all = np.concatenate([delta_y_treated, delta_y_control])
            dr_inf = drdid_panel_inf_func(
                dY_all,
                D,
                np.vstack([Xt, Xc]),
                gamma,
                ps,
                or_kept=kept_cols,
                ps_kept=ps_kept,
                ps_fit=ps_fit,
            )

        return {
            "mu_0_vec": mu_treated + eta_cont,  # per-treated counterfactual
            "exact_att": exact_att,  # overall ATT where the control span is short (Note #17)
            "Xt": Xt,  # (n_t, p) treated covariates incl. intercept
            "IF_gamma": IF_gamma,  # (n_c, p)
            "x_bar_treated": x_bar_treated,  # (p,)
            "dr_inf": dr_inf,  # (n_total,) DRDID att.inf.func, treated-then-control
            "n_total": n_total,
            "max_control_leverage": max_control_leverage,
            # For the exact-fit plug-in variance (Note #14, control fallback).
            "control_leverage": np.sum(q_k**2, axis=1) if n_c else np.zeros(0),
            "control_design_norm": control_design_norm,
            "or_resid_c": or_resid_c,
            # Note #17.
            "outside_units": outside,
            "shift_loads": shift_loads,
            "unid_covariates": unid_covariates,
            "whole_cell": whole_cell,
            "truncated": truncated,
            # The magnitudes of the two fitted counterfactuals' terms.
            "treated_fit_size": np.abs(Xt) @ np.abs(gamma),
            "control_fit_size": np.abs(Xc) @ np.abs(gamma),
        }

    @staticmethod
    def _cached_treated_basis(
        precomp: Dict[str, Any], X_t: np.ndarray
    ) -> Tuple[np.ndarray, Optional[List[str]], Tuple[np.ndarray, np.ndarray]]:
        """``_treated_covariate_basis``, once per set of treated covariate values."""
        cache = precomp["covariate_span_cache"]
        key = ("treated", X_t.shape, hashlib.sha256(X_t.tobytes()).digest())
        if key not in cache:
            cache[key] = _treated_covariate_basis(X_t, precomp["covariate_names"])
        return cache[key]

    @staticmethod
    def _cached_covariate_design(
        precomp: Dict[str, Any],
        Q: np.ndarray,
        C: np.ndarray,
        groups: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """``[Q, Q (x) C]`` and its factorisation, once per cohort and covariate values.

        The columns are solved on their own, common scale. Scaled to unit norm,
        a product that is only rounding (a covariate constant at a dose, at the
        treated mean) would count as a direction like any other. ``groups``:
        the units' dose levels when the doses are discrete.
        """
        cache = precomp["covariate_span_cache"]
        digest = hashlib.sha256(Q.tobytes())
        digest.update(C.tobytes())
        key = ("design", Q.shape, C.shape, digest.digest())
        if key not in cache:
            products = Q[:, :, np.newaxis] * C[:, np.newaxis, :]
            Z = np.hstack([Q, products.reshape(len(Q), -1)])
            cache[key] = (
                Z,
                (
                    _dose_fit_operator(Z, None, normalize=False)
                    if groups is None
                    else _block_fit_operator(Z, groups, Q.shape[1])
                ),
            )
        return cache[key]

    @staticmethod
    def _covariate_identification(
        cov_adj: Dict[str, Any], const: np.ndarray
    ) -> Dict[str, np.ndarray]:
        """Targets of a covariate-adjusted cell the controls do not identify.

        The control regression leaves the treated counterfactual free to move
        by ``L a`` for any ``a`` (``L`` the exact integer loadings of
        ``_exact_outside_span``). The overall ATT's estimate moves with the
        shifts' treated sum, and its per-unit score unless the shift is common
        to every treated unit. Under ``dr`` (no overlap), or where the
        regression itself dropped a direction, both are withheld. The dose
        curve uses the controls only through the overall ATT, so a target
        follows it when ``const``, its loading on a constant, is not zero, and
        is kept otherwise (REGISTRY ContinuousDiD Note #17). Columns as in
        ``_missing_error_terms``; ``est`` marks estimates and ``inf`` adds the
        targets whose influence function moves.
        """
        est = inf = True
        if not cov_adj["whole_cell"]:
            rows = [tuple(int(x) for x in r) for r in cov_adj["shift_loads"]]
            est = any(sum(column) != 0 for column in zip(*rows))
            inf = len(set(rows)) > 1
        return {"est": (const != 0) & est, "inf": (const != 0) & (est or inf)}

    @staticmethod
    def _covariate_curve_gaps(
        curve: Dict[str, Any],
        to_q: np.ndarray,
        Psi_eval: np.ndarray,
        dPsi_eval: np.ndarray,
        dPsi_treated: np.ndarray,
        collinear: Optional[List[str]],
        discrete: bool,
    ) -> Optional[Dict[str, Any]]:
        """Targets of a covariate cell its treated units do not identify, or None.

        ``ATT(d)`` averages over the covariates of all treated units
        (``_covariate_outside_design``). At discrete doses the levels are
        checked and a slope needs both levels it compares: a relative tolerance
        on their difference could hide the part that is not identified.
        ``collinear``: the treated covariates themselves are nearly collinear,
        which withholds the whole curve. REGISTRY ContinuousDiD Note #19.
        """
        n_grid = len(Psi_eval)
        if collinear is not None:
            att_d = acrt_d = np.ones(n_grid, dtype=bool)
            acrt_glob = acrt_glob_inf = True
        elif discrete:
            level = _covariate_outside_design(curve, to_q)
            slope = level | np.r_[False, level[:-1]]
            at = np.argmax(Psi_eval, axis=1)
            att_d, acrt_d = level[at], slope[at]
            acrt_glob = acrt_glob_inf = bool(slope.any())
        else:
            mean = dPsi_treated.mean(axis=0)
            # The dose-mix term of the overall ACRT uses each unit's slope.
            mix = np.unique(dPsi_treated, axis=0) - mean
            flags = _covariate_outside_design(
                curve, np.vstack([Psi_eval, dPsi_eval, mean[np.newaxis, :], mix]) @ to_q
            )
            att_d, acrt_d = flags[:n_grid], flags[n_grid : 2 * n_grid]
            acrt_glob = bool(flags[2 * n_grid])
            acrt_glob_inf = acrt_glob or bool(flags[2 * n_grid + 1 :].any())
        if not (att_d.any() or acrt_d.any() or acrt_glob_inf):
            return None
        return {
            "att_d": att_d,
            "acrt_d": acrt_d,
            "acrt_glob": acrt_glob,
            "acrt_glob_inf": acrt_glob_inf,
            "collinear": collinear,
        }

    def _covariate_cell_influence(
        self,
        cov_adj: Dict[str, Any],
        delta_tilde_y: np.ndarray,
        att_glob: float,
        curve: Dict[str, Any],
        targets: Dict[str, np.ndarray],
        score_resid: np.ndarray,
        unit_slopes: np.ndarray,
        treated_indices: np.ndarray,
        control_indices: np.ndarray,
    ) -> Dict[str, Any]:
        """Per-cell-unit influence functions for the covariate-adjusted estimands.

        Returns arrays aligned to ``cell_indices = [treated_indices,
        control_indices]`` in the 1/n convention (the aggregator scatters them
        with the cell weight and the SE is ``sqrt(sum(IF^2))``).

        A dose target is ``A b + c ATT``: ``b`` from the treated regression
        (``_covariate_dose_fit``) and ``c`` its loading on a constant. A treated
        unit adds its regression score, the target's covariate slopes times
        its covariates (the average over the treated is estimated), and ``c``
        times its part of the overall ATT, less its outcome change's part of
        the treated mean that the regression is centred at. A control enters
        only through ``c ATT``. REGISTRY ContinuousDiD Note #19.
        """
        n_t, n_c = len(treated_indices), len(control_indices)
        if_att_glob = np.concatenate(
            [
                (delta_tilde_y - att_glob) / n_t,
                -(cov_adj["IF_gamma"] @ cov_adj["x_bar_treated"]) / n_c,
            ]
        )
        if self.estimation_method == "dr":
            if_att_glob = cov_adj["dr_inf"] / cov_adj["n_total"]
        op, C = curve["op"], curve["C"]
        rows, const = targets["rows"], targets["const"]
        n_q = rows.shape[1]
        out = np.zeros((n_t + n_c, len(rows)))
        load = op["basis"] @ (op["vs"][:n_q].T @ (rows / op["col_norm"][:n_q]).T)
        out[:n_t] = load * score_resid[:, np.newaxis] + C @ (rows @ curve["slopes"]).T / n_t
        # Only where c is not zero: the overall ATT may be arbitrary (Note #17).
        moved = np.flatnonzero(const)
        level = if_att_glob.copy()
        level[:n_t] -= curve["y"] / n_t
        out[:, moved] += level[:, np.newaxis] * const[moved]
        # The overall ACRT averages the units' slopes, so it also varies with
        # which doses were drawn.
        out[:n_t, 0] += (unit_slopes - unit_slopes.mean()) / n_t
        n_grid = (len(rows) - 1) // 2
        return {
            "cell_indices": np.concatenate([treated_indices, control_indices]),
            "if_att_glob": if_att_glob,
            "if_acrt_glob": out[:, 0],
            "if_att_d": out[:, 1 : 1 + n_grid],
            "if_acrt_d": out[:, 1 + n_grid :],
        }

    def _control_variance_rule(
        self,
        precomp: Dict[str, Any],
        control_indices: np.ndarray,
        w_control: Optional[np.ndarray],
        cov_adj: Optional[Dict[str, Any]],
        is_reference_cell: bool,
        rank_dropped: bool,
        dPsi_eval: np.ndarray,
        const: Optional[np.ndarray] = None,
    ) -> Tuple[bool, Dict[str, Any]]:
        """Flag a cell whose control-side variance is not identified.

        The centered control score is forced to zero - so the analytical IF and
        the multiplier bootstrap carry no control-side variance - when (a) the
        cell has at most one positive-weight control (unconditional) or a
        control the covariate outcome regression fits exactly (leverage 1), or
        (b) every positive-weight control lies in one PSU or, on a
        replicate-weight design, every positive-weight control carries the same
        replicate ratios (each replicate keeps or drops them together, so their
        centered scores cancel in every replicate), or one PSU holds all but a
        rounding share of their weight (Note #21). Cells whose
        positive-weight controls all sit in known-zero-variance strata
        (certainty / census) are exempt, and so is the universal-base
        reference cell (Delta Y is identically 0 there).

        Returns ``(flag, exposure)``. ``exposure`` marks the dose-response
        targets the control side enters (``att_glob`` and the event-study bins
        always do). It is structural, not a numeric tolerance: on the B-spline
        path the control mean moves only the intercept, whose derivative is 0,
        so the ACRT targets are unexposed when the design kept full rank; on
        the saturated path ``bread @ psi_bar = ones(J)`` so only the ACRT rows
        whose derivative row does not sum to zero (the lowest dose level) and
        the overall ACRT are exposed. In a covariate cell the controls enter
        a dose target only through ``const``, its loading on a constant (Note
        #19). See REGISTRY ContinuousDiD Deviation #11.
        """
        n_grid = dPsi_eval.shape[0]
        none_exposed: Dict[str, Any] = {
            "att_d": np.zeros(n_grid, dtype=bool),
            "acrt_d": np.zeros(n_grid, dtype=bool),
            "acrt_glob": False,
        }
        if is_reference_cell:
            return False, none_exposed
        pos = w_control > 0 if w_control is not None else np.ones(len(control_indices), bool)
        ctrl = control_indices[pos]
        if cov_adj is not None:
            flag = cov_adj["max_control_leverage"] >= _EXACT_FIT_LEVERAGE
        else:
            design = precomp.get("control_design")
            flag = len(ctrl) <= 1
            if design is not None:
                flag = flag or _shares_one_sampling_unit(design, ctrl)
                if not flag and not design["weights_only"] and w_control is not None:
                    flag = _rests_on_one_unit(design, ctrl, w_control[pos])
                # The known-zero exemption also clears a single control.
                if len(ctrl) > 0 and bool(np.all(design["known_zero"][ctrl])):
                    flag = False
        if not flag:
            return False, none_exposed
        return True, self._control_exposure(rank_dropped, dPsi_eval, const)

    def _control_exposure(
        self, rank_dropped: bool, dPsi_eval: np.ndarray, const: Optional[np.ndarray] = None
    ) -> Dict[str, Any]:
        """The dose targets a cell's control mean enters (``_control_variance_rule``)."""
        n_grid = dPsi_eval.shape[0]
        if const is not None:
            acrt_d_exp = const[2 + n_grid :] != 0
            acrt_glob_exp = bool(const[1])
        elif rank_dropped:
            acrt_d_exp = np.ones(n_grid, dtype=bool)
            acrt_glob_exp = True
        elif self.treatment_type == "discrete":
            acrt_d_exp = (dPsi_eval @ np.ones(dPsi_eval.shape[1])) != 0
            acrt_glob_exp = True
        else:
            acrt_d_exp = np.zeros(n_grid, dtype=bool)
            acrt_glob_exp = False
        return {
            "att_d": np.ones(n_grid, dtype=bool),
            "acrt_d": acrt_d_exp,
            "acrt_glob": acrt_glob_exp,
        }

    def _clip_default_grid(
        self,
        precomp: Dict[str, Any],
        grid: np.ndarray,
        treatment_groups: List[Any],
        time_periods: List[Any],
        lowest_dose: Optional[float],
    ) -> np.ndarray:
        """Restrict the default dose grid to the cohorts' common dose range.

        The cohorts expected to contribute (a post-treatment period and its
        base period in the panel, and modelled doses) bound the grid; a narrow overlap that holds
        no grid point gets quantiles of the doses inside it, and disjoint
        ranges keep the pooled grid, which the dose-support mask then
        withholds (REGISTRY ContinuousDiD Deviation #16).
        """
        if self.treatment_type == "discrete" or grid.size == 0:
            return grid
        # A cohort without a base period never contributes.
        expected = [
            g
            for g in treatment_groups
            if any(t >= g - self.anticipation for t in time_periods)
            and self._base_period(g, g, time_periods) is not None
        ]
        ranges = _cohort_dose_ranges(precomp, expected, lowest_dose)
        if not ranges:
            return grid
        common = _common_range(ranges)
        if common is None:
            return grid
        lo, hi = common
        w_lo, w_hi = _widened(lo, hi)
        inside = (grid >= w_lo) & (grid <= w_hi)
        if inside.any():
            # Points within rounding of an endpoint are snapped onto it.
            return np.clip(grid[inside], lo, hi)
        # A narrow overlap: quantiles of the positive-weight doses inside it.
        dose = precomp["dose_vector"]
        usw = precomp.get("unit_survey_weights")
        keep = _modelled_dose_mask(dose, lowest_dose) & (dose >= lo) & (dose <= hi)
        keep &= np.isin(precomp["unit_cohorts"], list(ranges))
        if usw is not None:
            keep &= usw > 0
        return np.clip(default_dose_grid(dose[keep]), lo, hi)

    def _dose_support(
        self,
        precomp: Dict[str, Any],
        cell_weights: Dict[Tuple, float],
        dvals: np.ndarray,
        lowest_dose: Optional[float],
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Grid doses outside some contributing cohort's dose range.

        Returns the mask and, for the warning, each offending cohort's range
        with the count and extremes of its out-of-range doses, the common
        range (None when the ranges do not overlap) and the contributing
        cohorts with a single distinct
        dose, whose dose-response slope is not identified (``"single_dose"``,
        cohort -> dose). REGISTRY ContinuousDiD Deviation #16.
        """
        mask = np.zeros(len(dvals), dtype=bool)
        info: Dict[str, Any] = {"cohorts": {}, "common": None, "single_dose": {}}
        contributing = sorted({gt[0] for gt, w in cell_weights.items() if w > 0})
        ranges = _cohort_dose_ranges(precomp, contributing, lowest_dose)
        for g in contributing:
            if g not in ranges:
                # A contributing cohort with no modelled dose has no range to
                # evaluate its curve on: nothing in the grid is supported.
                info["cohorts"][g] = (None, None, len(dvals), None, None)
                mask[:] = True
        if not ranges:
            return mask, info
        for g, (lo, hi) in ranges.items():
            if hi == lo:
                # One dose: the cohort's curve has no slope to identify.
                info["single_dose"][g] = lo
            out = (dvals < lo) | (dvals > hi)
            if out.any():
                out_d = dvals[out]
                info["cohorts"][g] = (lo, hi, int(out.sum()), out_d.min(), out_d.max())
                mask |= out
        info["common"] = _common_range(ranges)
        return mask, info

    def _treated_variance_rule(
        self,
        precomp: Dict[str, Any],
        treated_indices: np.ndarray,
        w_treated: Optional[np.ndarray],
        is_reference_cell: bool,
        Psi: np.ndarray,
        Psi_eval: np.ndarray,
        dPsi_eval: np.ndarray,
        dPsi_treated: np.ndarray,
        dpsi_bar: np.ndarray,
    ) -> Tuple[bool, Optional[Dict[str, Any]], List[int]]:
        """Flag a cell whose treated-side variance is not identified.

        Under a survey design the treated scores are centered within the
        cell's treated units (``att_glob``: ``delta_tilde_y - att``; the dose
        regression: ``Psi_i r_i``, which sums to zero over the treated by the
        normal equations, and on the saturated path within each dose level).
        When every positive-weight treated unit of the cell - or, for a
        discrete treatment, of one dose level - lies in one PSU or carries the
        same replicate ratios, that sampling unit's score total is zero, so a
        shock it shares never reaches the variance. Two or more such units are
        needed: a single unit is the case of Notes #14 (its dose fit) and #21 (its
        mean, ``_rests_on_one_unit``), unless its frequency weight makes it several
        identical PSUs, whose scores are zero as well. Units in
        known-zero-variance strata (certainty / census) are exempt, and so is
        the universal-base reference cell (Delta Y is identically 0). Without a
        survey design every unit is its own PSU and nothing is flagged.

        Returns ``(cohort_flag, exposure, levels)``; ``levels`` lists the
        flagged levels that expose some target. The cohort rule exposes
        every target. The level rule exposes only the targets that load on the
        flagged levels' coefficients: ``ATT(d)`` and ``ACRT(d)`` rows with a
        nonzero entry in those columns (fixed operator rows), and the overall
        ACRT when ``dpsi_bar`` loads on them beyond a rounding residue (it is a
        weighted average of the treated derivative rows and can cancel
        exactly). The overall ATT and the event-study bins keep their SEs under
        the level rule: they average over the whole cell, whose variance is
        identified. See REGISTRY ContinuousDiD Note #15.
        """
        design = precomp.get("control_design")
        if is_reference_cell or design is None or w_treated is None:
            return False, None, []
        pos = w_treated > 0
        treated = treated_indices[pos]
        known_zero = design["known_zero"]
        n_grid = Psi_eval.shape[0]
        copies = design["copies"]
        if len(treated) == 1:
            together = copies is not None and bool(copies[treated[0]] > 1)
        else:
            together = _shares_one_sampling_unit(design, treated)
        if together and not bool(np.all(known_zero[treated])):
            return (
                True,
                {
                    "att": True,
                    "att_d": np.ones(n_grid, dtype=bool),
                    "acrt_d": np.ones(n_grid, dtype=bool),
                    "acrt_glob": True,
                },
                [],
            )
        if self.treatment_type != "discrete":
            return False, None, []
        levels: List[int] = []
        for j in range(Psi.shape[1]):
            at_j = (Psi[:, j] == 1) & pos
            units = treated_indices[at_j]
            if (
                len(units) >= 2
                and not bool(np.all(known_zero[units]))
                and _shares_one_sampling_unit(design, units)
            ):
                levels.append(j)
        if not levels:
            return False, None, []
        abs_mean = np.average(np.abs(dPsi_treated), axis=0, weights=w_treated)
        # Keep only levels that some returned target loads on, so the warning
        # names the levels that withhold something.
        levels = [
            j
            for j in levels
            if np.any(Psi_eval[:, j] != 0)
            or np.any(dPsi_eval[:, j] != 0)
            or abs(dpsi_bar[j]) > 1e-10 * abs_mean[j]
        ]
        if not levels:
            return False, None, []
        return (
            False,
            {
                "att": False,
                "att_d": np.any(Psi_eval[:, levels] != 0, axis=1),
                "acrt_d": np.any(dPsi_eval[:, levels] != 0, axis=1),
                "acrt_glob": bool(np.any(np.abs(dpsi_bar[levels]) > 1e-10 * abs_mean[levels])),
            },
            levels,
        )

    def _pooled_error_sd(
        self, cell: Dict[str, Any], weight_type: Optional[str]
    ) -> Tuple[float, np.ndarray, np.ndarray, Union[float, np.ndarray], np.ndarray, np.ndarray]:
        """Pooled error SD of a cell's outcome changes, or NaN.

        Rule 1: the cell's positive-weight treated units that the dose fit does
        not reproduce exactly; rule
        2: its controls' regression, unless that dropped a direction (Note #17). Each needs ``_MIN_ERROR_DF`` effective
        residual degrees of freedom (``_error_pool``). Used by the plug-in for
        exactly fitted units (Note #14) and the leverage correction (Note #18).
        Also returns the pool's units, their residuals, the square root of
        their pooling weights, their expected weighted residual variance
        factors from ``_error_pool``, and their ``_own_error_share``.
        """
        n_t = len(cell["residuals"])
        w = cell["w_treated"] if cell["w_treated"] is not None else np.ones(n_t)
        op = cell["dose_op"]
        precision = weight_type in ("aweight", "fweight")
        exact, _ = _exact_fit_mask(op["lev"], w, weight_type)
        peers = (w > 0) & ~exact
        if peers.any():
            norm, den, df, factors = _error_pool(
                op["basis"], cell["residuals"], w, w, peers, weight_type
            )
            if _enough_df(df):
                scale = np.sqrt(w[peers]) if precision else 1.0
                sigma = norm / np.sqrt(den)
                return (
                    sigma,
                    cell["treated_indices"][peers],
                    cell["residuals"][peers],
                    scale,
                    factors,
                    _own_error_share(op["basis"], factors, w, w, peers, weight_type),
                )
        n_c = len(cell["delta_y_control"])
        w_c = cell["w_control"] if cell["w_control"] is not None else np.ones(n_c)
        pos_c = w_c > 0
        cov_adj = cell["cov_adj"]
        if cov_adj is not None:
            # The covariate outcome regression is unweighted.
            resid_c = cov_adj["or_resid_c"]
            basis_c = _truncated_svd(cov_adj["control_design_norm"])[0]
            fit_c = np.ones(n_c)
        else:
            resid_c = cell["delta_y_control"] - cell["mu_0"]
            sw_c = np.sqrt(w_c)
            norm_c = float(np.linalg.norm(sw_c))
            basis_c = (sw_c / (norm_c if norm_c > 0 else 1.0))[:, np.newaxis]
            fit_c = w_c
        if pos_c.any() and not (cov_adj is not None and cov_adj["truncated"]):
            norm_c, den_c, df_c, factors = _error_pool(
                basis_c, resid_c, fit_c, w_c, pos_c, weight_type
            )
            if _enough_df(df_c):
                scale = np.sqrt(w_c[pos_c]) if precision else 1.0
                sigma = norm_c / np.sqrt(den_c)
                return (
                    sigma,
                    cell["control_indices"][pos_c],
                    resid_c[pos_c],
                    scale,
                    factors,
                    _own_error_share(basis_c, factors, fit_c, w_c, pos_c, weight_type),
                )
        return float("nan"), np.zeros(0, dtype=int), np.zeros(0), 1.0, np.zeros(0), np.zeros(0)

    def _absorbed_error_load(self, cell: Dict[str, Any], h: np.ndarray) -> Dict[str, np.ndarray]:
        """Loads of the error variance the dose fit absorbs, per treated unit.

        A unit of leverage ``h_i`` leaves a residual that lacks a share ``h_i``
        of its error variance. Per target (columns as in
        ``_missing_error_terms``) the load is ``sqrt(h_i) sigma_i
        loading_i``, with that method's loading and error SD; zero for a unit fitted exactly, which has its own term there. The
        overall ATT does not use the dose fit. Returned as two factors, ``unit``
        and ``target``, whose product has the load's sums of squares and cross
        products over units: ``unit`` is the triangular factor of the units x
        coefficients matrix. REGISTRY ContinuousDiD Note #18.
        """
        kept = cell["kept"]
        targets = np.vstack([cell["dpsi_bar"], cell["Psi_eval"], cell["dPsi_eval"]])[:, kept]
        b = _coef_columns(cell["dose_op"], np.arange(len(h))).T
        size = np.sqrt(np.where(h >= _EXACT_FIT_LEVERAGE, 0.0, h)) * cell["sd"]
        target = np.hstack([np.zeros((targets.shape[1], 1)), targets.T])
        unit = np.asarray(np.linalg.qr(b * size[:, np.newaxis], mode="r"))
        # One sign convention, so that seeded draws do not depend on the LAPACK build.
        unit = unit * np.where(np.diagonal(unit) < 0, -1.0, 1.0)[:, np.newaxis]
        return {"unit": unit, "target": target}

    def _missing_error_terms(
        self,
        precomp: Dict[str, Any],
        cell: Dict[str, Any],
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Plug-in variance for treated units the dose regression fits exactly.

        A treated unit at leverage 1 has a zero residual, so the influence
        function carries none of its error; a cohort's only treated unit also
        has a zero binarized-ATT score. For each such unit ``i`` (positive
        weight) this returns the stored term
        ``a_i = sigma * loading_i`` per target column (overall ATT,
        overall ACRT, ``ATT(d)``, ``ACRT(d)``), where:

        - ``loading_i`` is the exact derivative of each target with respect to
          the unit's outcome change: column ``i`` of the dose solve's map
          ``B`` from the truncated SVD of the column-normalised weighted kept
          columns (``_dose_fit_operator``), through ``Psi_eval``,
          ``dPsi_eval`` and ``dpsi_bar``; and ``w_i / W_T`` (= 1) on the
          binarized ATT for a lone unit;
        - ``sigma^2`` is the weight-type-aware pool of ``_error_pool`` over the
          cell's other positive-weight treated units (rule 1), else over its
          controls - the weighted intercept-only, or the covariate outcome,
          regression (rule 2) - each only when its effective residual df
          reach ``_MIN_ERROR_DF``; the unit's error SD is ``sigma``, or
          ``sigma / sqrt(w_i)`` under precision or frequency weights.

        When neither rule estimates ``sigma`` (rule 3) every dose target of
        the cell (and the binarized ATT for a lone unit) is returned in
        ``unidentified`` and its inference is withheld. Returns ``(units, load, unidentified)``. Empty in the
        universal-base reference cell and under strata, an FPC, PSUs or replicate
        weights: there the dose targets have ``_design_missing_variance`` (Note
        #20), and a single unit's mean has no variance (Note #21).
        REGISTRY ContinuousDiD Note #14.
        """
        Psi_eval, dPsi_eval = cell["Psi_eval"], cell["dPsi_eval"]
        n_cols = 2 + 2 * Psi_eval.shape[0]
        empty = (np.zeros(0, dtype=int), np.zeros((0, n_cols)), np.zeros(n_cols, dtype=bool))
        if cell["is_reference_cell"]:
            return empty
        design = precomp.get("control_design")
        if design is not None and not design["weights_only"]:
            return empty
        treated_indices = cell["treated_indices"]
        n_t = len(treated_indices)
        w = cell["w_treated"] if cell["w_treated"] is not None else np.ones(n_t)
        weight_type = design.get("weight_type") if design is not None else None
        kept = cell["kept"]
        op = cell["dose_op"]
        exact, lone = _exact_fit_mask(op["lev"], w, weight_type)
        in_e = exact
        if not in_e.any():
            return empty

        sigma = cell["sigma"]
        unidentified = np.zeros(n_cols, dtype=bool)
        if not np.isfinite(sigma):
            # Rule 3: no pool estimates the error scale, so the cell's dose
            # targets (every ATT(d), ACRT(d) and overall ACRT) get NaN
            # inference. Deciding which targets an exactly fitted unit moves
            # would need a zero-loading tolerance, and constructed weights and
            # survey designs defeat any such tolerance. The binarized ATT does
            # not use the dose fit: it is withheld only for a lone unit.
            unidentified[0] = lone
            unidentified[1:] = True
            return empty[0], empty[1], unidentified

        # Loadings: the exact derivative of the fitted coefficients with
        # respect to each unit's outcome change, on the directions the solve
        # keeps (B's column i).
        b = _coef_columns(op, np.flatnonzero(in_e)).T  # (|E|, kept)
        n_grid = Psi_eval.shape[0]
        load = np.zeros((int(in_e.sum()), n_cols))
        if lone:
            load[:, 0] = 1.0
        load[:, 1] = b @ cell["dpsi_bar"][kept]
        load[:, 2 : 2 + n_grid] = b @ Psi_eval[:, kept].T
        load[:, 2 + n_grid :] = b @ dPsi_eval[:, kept].T
        # A unit's error SD: sigma under sampling or no weights; sigma / sqrt(w)
        # under precision weights, and per observation of a frequency weight.
        sd = _unit_error_sd(sigma, w, weight_type)[in_e]
        return treated_indices[in_e], load * sd[:, np.newaxis], unidentified

    def _base_period(self, g: Any, t: Any, time_periods: List[Any]) -> Optional[Any]:
        """Observed base period of cell ``(g, t)``, or None if there is none.

        CallawaySantAnna's positional rule (:func:`select_base_period`): the last
        observed period before ``g - anticipation``, and under the varying base
        the last observed period before ``t`` for pre-treatment cells. Unlike
        there, cells inside the anticipation window count as post-treatment
        under the varying base, as they do in the overall ATT here.
        """
        in_window = t >= g - self.anticipation
        return select_base_period(
            "universal" if in_window else self.base_period,
            self.anticipation,
            g,
            t,
            time_periods,
        )

    def _compute_dose_response_gt(
        self,
        precomp: Dict[str, Any],
        g: Any,
        t: Any,
        knots: np.ndarray,
        degree: int,
        dvals: np.ndarray,
        survey_weights: Optional[np.ndarray] = None,
        resolved_survey: Optional["ResolvedSurveyDesign"] = None,
        levels: Optional[np.ndarray] = None,
    ) -> Optional[Dict[str, Any]]:
        """Compute dose-response for a single (g,t) cell.

        When ``self.treatment_type == "discrete"``, ``levels`` holds the global
        distinct dose levels and the B-spline design/derivative trio is swapped
        for the saturated (indicator / finite-difference) trio; every downstream
        quantity is linear in ``beta`` through these matrices, so the influence
        function / bootstrap / covariate / survey machinery is reused unchanged.
        """
        period_to_col = precomp["period_to_col"]
        outcome_matrix = precomp["outcome_matrix"]
        unit_cohorts = precomp["unit_cohorts"]
        dose_vector = precomp["dose_vector"]
        never_treated_mask = precomp["never_treated_mask"]
        time_periods = precomp["time_periods"]
        lowest_dose = precomp.get("lowest_dose")  # d_L reference (Remark 3.1) or None

        base_t = self._base_period(g, t, time_periods)
        if base_t is None:
            return None

        col_t = period_to_col[t]
        col_base = period_to_col[base_t]

        treated_mask = _cohort_treated_mask(precomp, g)
        n_treated = int(np.sum(treated_mask))
        if n_treated == 0:
            return None

        # Control units (fail-closed dispatch so a new control_group value can
        # never silently fall through to a wrong comparison group).
        if self.control_group == "never_treated":
            control_mask = never_treated_mask
        elif self.control_group == "not_yet_treated":
            # Controls must be untreated (and outside their anticipation window)
            # at BOTH dates of the comparison, as in CallawaySantAnna. Under the
            # universal base a pre-period cell's base is later than t, so a
            # threshold on t alone would admit cohorts already treated at the base.
            nyt_threshold = max(t, base_t) + self.anticipation
            control_mask = never_treated_mask | (
                (unit_cohorts > nyt_threshold) & (unit_cohorts != g)
            )
        elif self.control_group == "lowest_dose":
            # Within-cohort lowest-dose group (single-cohort is enforced upstream,
            # so this equals the pooled d_L group). d_L units are themselves
            # treated at dose d_L, so subtracting their ΔY removes ATT(d_L) ->
            # ATT(d)-ATT(d_L).
            control_mask = (unit_cohorts == g) & (
                np.abs(dose_vector - lowest_dose) <= SATURATED_TOL
            )
        else:  # pragma: no cover - guarded by _validate_constrained_params
            raise ValueError(f"Unhandled control_group: {self.control_group!r}")
        n_control = int(np.sum(control_mask))
        if n_control == 0:
            warnings.warn(
                f"No control units for (g={g}, t={t}). Skipping.",
                UserWarning,
                stacklevel=3,
            )
            return None

        # Outcome changes
        delta_y_treated = (
            outcome_matrix[treated_mask, col_t] - outcome_matrix[treated_mask, col_base]
        )
        delta_y_control = (
            outcome_matrix[control_mask, col_t] - outcome_matrix[control_mask, col_base]
        )

        # Subset survey weights to the cell
        w_treated = None
        w_control = None
        if survey_weights is not None:
            w_treated = survey_weights[treated_mask]
            w_control = survey_weights[control_mask]
            # Guard against zero effective mass (e.g., after subpopulation)
            if np.sum(w_treated) <= 0 or np.sum(w_control) <= 0:
                return {
                    "att_glob": np.nan,
                    "acrt_glob": np.nan,
                    "n_treated": 0,
                    "n_control": 0,
                    "att_d": np.full(len(dvals), np.nan),
                    "acrt_d": np.full(len(dvals), np.nan),
                }

        # Control counterfactual.
        #   - No covariates: scalar control mean mu_0 (unconditional PT).
        #   - Covariates (reg/dr): per-treated covariate-adjusted counterfactual
        #     mu_0_vec = X_i'gamma_hat (+ scalar DR augmentation eta_cont for dr),
        #     under conditional PT. `cov_adj` carries the nuisance pieces the
        #     influence function needs. Survey weights are rejected upstream on
        #     the covariate path, so w_control/w_treated are None here.
        covariate_by_period = precomp.get("covariate_by_period")
        cov_adj = None
        if covariate_by_period is not None:
            cov_adj = self._fit_covariate_adjustment(
                delta_y_treated,
                delta_y_control,
                covariate_by_period[base_t][treated_mask],
                covariate_by_period[base_t][control_mask],
                g,
                t,
                covariate_names=precomp.get("covariate_names", []),
                span_cache=precomp.get("covariate_span_cache"),
                is_reference=bool(self.base_period == "universal" and t == base_t),
            )

        if cov_adj is not None:
            mu_0 = float(np.mean(delta_y_control))  # retained for metadata only
            delta_tilde_y = delta_y_treated - cov_adj["mu_0_vec"]
        elif w_control is not None:
            mu_0 = float(np.average(delta_y_control, weights=w_control))
            delta_tilde_y = delta_y_treated - mu_0
        else:
            mu_0 = float(np.mean(delta_y_control))
            delta_tilde_y = delta_y_treated - mu_0

        # Treated doses
        treated_doses = dose_vector[treated_mask]

        # Dose-basis dispatch: swap the B-spline trio (design / evaluation /
        # derivative) for the saturated indicator / finite-difference trio when
        # treatment_type="discrete". Every downstream quantity is linear in beta
        # through these closures, so the IF / bootstrap / covariate / survey
        # machinery is reused unchanged.
        if self.treatment_type == "discrete":

            def _design(z: np.ndarray) -> np.ndarray:
                return saturated_design_matrix(z, levels)

            # Under lowest_dose the omitted reference is d_L (ATT(d_L)=0), so the
            # backward-difference ACRT at the lowest modelled level references d_L
            # (ACRT(d_1)=ATT(d_1)/(d_1-d_L)); base=0.0 otherwise (backward-to-zero).
            _deriv_base = lowest_dose if lowest_dose is not None else 0.0

            def _deriv(z: np.ndarray) -> np.ndarray:
                return saturated_derivative_design_matrix(z, levels, base=_deriv_base)

        else:

            def _design(z: np.ndarray) -> np.ndarray:
                return bspline_design_matrix(z, knots, degree, include_intercept=True)

            def _deriv(z: np.ndarray) -> np.ndarray:
                return bspline_derivative_design_matrix(z, knots, degree, include_intercept=True)

        # Design matrix on treated doses.
        Psi = _design(treated_doses)
        n_basis = Psi.shape[1]

        # Per-cell discrete support (fail-closed). Every dose level must have
        # positive effective treated mass in THIS (g,t) cell. A level absent
        # here, or fully zero-weighted by survey subpopulation weights, yields
        # an all-zero indicator column that solve_ols drops and beta_pred zeroes
        # -> a silent-zero ATT(d_j) that would bias aggregation. The fit-time
        # guards (shared cohort support; global positive weight) do NOT cover a
        # level that is positive globally but empty in this cell (e.g. survey
        # weights zero it out for one cohort while another cohort keeps it).
        if self.treatment_type == "discrete":
            assert levels is not None  # fit() always sets levels on the discrete path
            level_mass = (
                (Psi * w_treated[:, np.newaxis]).sum(axis=0)
                if w_treated is not None
                else Psi.sum(axis=0)
            )
            empty_levels = [float(levels[j]) for j in range(len(levels)) if not level_mass[j] > 0]
            if empty_levels:
                raise ValueError(
                    f"treatment_type='discrete': dose level(s) {empty_levels} have "
                    f"zero effective treated mass in cell (g={g}, t={t}); the saturated "
                    "column is unidentified (a level with no positive survey weight in "
                    "the cell cannot be estimated). Widen the subpopulation or drop the "
                    "level from the dose grid."
                )

        # Check for all-same dose. On the continuous (B-spline) path this
        # collapses the basis so ACRT(d) = 0 everywhere. On the discrete path a
        # single dose level (J=1) is a valid single-dose fit with
        # ACRT(d_1) = ATT(d_1)/d_1 (backward difference to the zero-dose
        # baseline), so the "ACRT will be 0" warning does not apply there.
        if self.treatment_type != "discrete" and np.all(treated_doses == treated_doses[0]):
            warnings.warn(
                f"All treated doses identical in (g={g}, t={t}). The cell's slope is "
                "not identified (its fit sets ACRT(d) to 0); when the cohort "
                "contributes, the aggregate ACRT(d) and overall ACRT are withheld, "
                "and ATT(d) at other doses (REGISTRY ContinuousDiD Deviation #16).",
                UserWarning,
                stacklevel=3,
            )

        # Skip if the basis is under-identified. The B-spline path needs n > K
        # for residual df (skip at n_eff <= n_basis). The saturated path is
        # exactly identified at n_eff == n_basis (== J, one treated unit per
        # level: each beta_j is that unit's value), so it only skips when
        # truly under-identified (n_eff < n_basis) — which cannot arise on an
        # allowed discrete fit (levels derive from the treated units, so
        # n_treated >= J); the point estimate stays valid, with a per-level
        # treated-side variance that is degenerate when a level has n_j = 1.
        # When survey weights are present, use the positive-weight count as the
        # effective sample size — subpopulation() can zero weights, leaving rows
        # present but the weighted regression underidentified.
        n_eff = int(np.count_nonzero(w_treated > 0)) if w_treated is not None else n_treated
        underidentified = n_eff < n_basis if self.treatment_type == "discrete" else n_eff <= n_basis
        if underidentified:
            label = "positive-weight treated units" if w_treated is not None else "treated units"
            warnings.warn(
                f"Not enough {label} ({n_eff}) for {n_basis} basis functions "
                f"in (g={g}, t={t}). Skipping cell.",
                UserWarning,
                stacklevel=3,
            )
            return None

        # OLS or WLS regression
        if w_treated is not None:
            # WLS: apply sqrt(w) transformation
            sqrt_w = np.sqrt(w_treated)
            Psi_w = Psi * sqrt_w[:, np.newaxis]
            delta_tilde_y_w = delta_tilde_y * sqrt_w
            beta_hat, _, _ = solve_ols(
                Psi_w,
                delta_tilde_y_w,
                return_vcov=False,
                rank_deficient_action=self.rank_deficient_action,
            )
        else:
            # With covariates only the kept columns are used from here on, and
            # their choice does not depend on the outcome.
            beta_hat, _, _ = solve_ols(
                Psi,
                delta_tilde_y if cov_adj is None else delta_y_treated,
                return_vcov=False,
                rank_deficient_action=self.rank_deficient_action,
            )

        # solve_ols decides the basis columns (NaN marks a dropped one). The
        # coefficients come from the factorisation that the variance, the
        # leverages and the identification check use too: a second one could
        # fall on the other side of the solver's rank cutoff.
        kept_basis = ~np.isnan(beta_hat)
        dose_op = _dose_fit_operator(Psi[:, kept_basis], w_treated)
        beta_hat[kept_basis] = (
            dose_op["vs"] @ (dose_op["basis"].T @ (dose_op["sw"] * delta_tilde_y))
        ) / dose_op["col_norm"]

        # For prediction: zero out NaN (dropped rank-deficient columns).
        # Zeroing them produces correct predictions: ATT(d) = intercept
        # (constant), ACRT(d) = 0 (derivative of intercept is 0).
        beta_pred = np.where(kept_basis, beta_hat, 0.0)
        residuals = delta_tilde_y - Psi @ beta_pred

        # Evaluate ATT(d) and ACRT(d) at dvals
        Psi_eval = _design(dvals)
        dPsi_eval = _deriv(dvals)

        att_d = Psi_eval @ beta_pred
        acrt_d = dPsi_eval @ beta_pred

        # Summary parameters. With covariates, att_glob = mean_T(delta_tilde_y)
        # (reg: mean_T(dY - X'gamma); dr: additionally minus the augmentation
        # eta_cont, already folded into delta_tilde_y via mu_0_vec).
        if cov_adj is not None:
            att_glob = (
                cov_adj["exact_att"]
                if cov_adj["exact_att"] is not None
                else float(np.mean(delta_tilde_y))
            )
        elif w_treated is not None:
            att_glob = float(np.average(delta_y_treated, weights=w_treated) - mu_0)
        else:
            att_glob = float(np.mean(delta_y_treated) - mu_0)

        # ACRT^{glob}: plug-in average of ACRT(D_i) for treated
        dPsi_treated = _deriv(treated_doses)
        if w_treated is not None:
            acrt_glob = float(np.average(dPsi_treated @ beta_pred, weights=w_treated))
        else:
            acrt_glob = float(np.mean(dPsi_treated @ beta_pred))

        # With covariates (Note #19): the curve from the treated regression with
        # a covariate slope per dose term. ``fit_op`` is the solve the
        # residuals, the leverages and the variance come from, ``fit_rows`` the
        # targets on its coefficients.
        fit_op, fit_kept = dose_op, kept_basis
        fit_rows = {
            "Psi_eval": Psi_eval,
            "dPsi_eval": dPsi_eval,
            "dpsi_bar": np.average(dPsi_treated, axis=0, weights=w_treated),
        }
        curve = targets = covariate_curve = covariate_beyond = const = None
        unit_slopes = np.zeros(0)
        if cov_adj is not None and covariate_by_period is not None:
            X_t = covariate_by_period[base_t][treated_mask]
            C, collinear, terms = self._cached_treated_basis(precomp, X_t)
            groups = None
            Q = dose_op["basis"]
            to_q = _bread_root(dose_op, kept_basis, 1.0)  # Q's coefficients to the basis'
            if self.treatment_type == "discrete":
                groups = np.argmax(Psi, axis=1)
                to_q = np.diag(1.0 / np.sqrt(Psi.sum(axis=0)))
                Q = Psi @ to_q
            design = self._cached_covariate_design(precomp, Q, C, groups)
            curve = _covariate_dose_fit(design, delta_y_treated, C, Q.shape[1], terms, groups)
            fit_op, residuals = curve["op"], curve["residuals"]
            # Each target's loading on a constant, in the order overall ATT,
            # overall ACRT, ATT(d), ACRT(d): only the first discrete slope,
            # measured from zero, is not blind to one.
            unit_const = np.zeros(n_treated)
            const = np.r_[1.0, 0.0, np.ones(len(dvals)), np.zeros(len(dvals))]
            if self.treatment_type == "discrete":
                assert levels is not None
                first = 1.0 / (levels[0] - _deriv_base)
                unit_const = np.where(np.argmax(Psi, axis=1) == 0, first, 0.0)
                const[1] = unit_const.mean()
                const[2 + len(dvals) :][np.argmax(Psi_eval, axis=1) == 0] = first
            rows_q = np.vstack([fit_rows["dpsi_bar"], Psi_eval, dPsi_eval]) @ to_q
            targets = {"rows": rows_q, "const": const[1:]}

            def _plus_level(value: np.ndarray, load: np.ndarray) -> np.ndarray:
                # Added per target, so that a large level rounds no slope.
                value[load != 0] += load[load != 0] * att_glob
                return value

            if curve["refs"] is None:
                theta = _plus_level(rows_q @ curve["b"], const[1:])
                acrt_glob = float(theta[0])
                att_d, acrt_d = theta[1 : 1 + len(dvals)], theta[1 + len(dvals) :]
                unit_slopes = _plus_level(dPsi_treated @ to_q @ curve["b"], unit_const)
                beta_pred = _plus_level(to_q @ curve["b"], to_q @ Q.sum(axis=0))
            else:
                refs = curve["refs"]
                # The mean counterfactual, not through the treated outcomes.
                mean_0 = float(np.mean(cov_adj["mu_0_vec"]))

                def _at_levels(rows: np.ndarray, at: np.ndarray, load: np.ndarray) -> np.ndarray:
                    # Rows of the targets at levels ``at``: the levels enter as
                    # differences from ``at``, so only the doses a target
                    # compares can round it.
                    apart = np.sum(rows * (refs - refs[at][:, np.newaxis]), axis=1)
                    value = apart + rows @ to_q @ curve["b"]
                    value[load != 0] += load[load != 0] * (refs[at[load != 0]] - mean_0)
                    return value

                at_eval = np.argmax(Psi_eval, axis=1)
                att_d = _at_levels(Psi_eval, at_eval, const[2 : 2 + len(dvals)])
                acrt_d = _at_levels(dPsi_eval, at_eval, const[2 + len(dvals) :])
                unit_slopes = _at_levels(dPsi_treated, np.argmax(Psi, axis=1), unit_const)
                acrt_glob = float(np.mean(unit_slopes))
                beta_pred = refs - mean_0 + to_q @ curve["b"]
            beta_hat = np.where(kept_basis, beta_pred, np.nan)
            if t != base_t:
                covariate_curve = self._covariate_curve_gaps(
                    curve,
                    to_q,
                    Psi_eval,
                    dPsi_eval,
                    dPsi_treated,
                    collinear,
                    self.treatment_type == "discrete",
                )
                if self.treatment_type == "discrete" and collinear is None:
                    assert levels is not None
                    beyond = _doses_beyond_covariates(X_t, np.argmax(Psi, axis=1), len(levels))
                    if beyond.any():
                        # A level that is withheld needs no second warning.
                        beyond[_covariate_outside_design(curve, to_q)] = False
                    covariate_beyond = {
                        float(levels[j]): [
                            precomp["covariate_names"][k] for k in np.flatnonzero(beyond[j])
                        ]
                        for j in np.flatnonzero(beyond.any(axis=1))
                    }
            pad = np.zeros((len(rows_q), curve["slopes"].size))
            rows_z = np.hstack([rows_q, pad])
            fit_kept = np.ones(rows_z.shape[1], dtype=bool)
            fit_rows = {
                "Psi_eval": rows_z[1 : 1 + len(dvals)],
                "dPsi_eval": rows_z[1 + len(dvals) :],
                "dpsi_bar": rows_z[0],
            }

        # A treated unit at leverage 1 (the only unit at a discrete dose level, or
        # the only one that identifies part of the spline) has a zero residual, so
        # its own variance is missing from ee_treated; fit() warns. Measured on
        # the directions the dose solve keeps (_dose_fit_operator), which also
        # gives the plug-in loadings. With covariates, also a unit that alone
        # identifies a covariate slope at its dose.
        # Bread of the influence function, on the same directions, normalized
        # by the treated mass its score denominators use.
        bread_root = _bread_root(
            dose_op, kept_basis, float(np.sum(w_treated)) if w_treated is not None else n_treated
        )
        _ctrl_design = precomp.get("control_design")
        _wt = _ctrl_design.get("weight_type") if _ctrl_design is not None else None
        _by_row = _ctrl_design is not None and not _ctrl_design["weights_only"]
        # Note #20 counts a frequency-weighted unit as one residual, not w_i, unless its
        # copies are PSUs.
        _one_residual = _by_row and _ctrl_design is not None and _ctrl_design["copies"] is None
        _fit_wt = "aweight" if _one_residual and _wt == "fweight" else _wt
        _w_t = w_treated if w_treated is not None else np.ones(n_treated)
        _exact, _ = _exact_fit_mask(fit_op["lev"], _w_t, _fit_wt)
        # The warning names the doses fitted exactly (a lone cohort unit is
        # reported separately).
        _per_obs = _observation_leverage(fit_op["lev"], _w_t, _fit_wt)
        _dose_exact = _exact & (_per_obs >= _EXACT_FIT_LEVERAGE)
        exact_fit_doses = sorted({float(d) for d in treated_doses[_dose_exact]})

        covariate_unidentified = None
        if (
            cov_adj is not None
            and const is not None
            and (cov_adj["whole_cell"] or cov_adj["outside_units"].any())
        ):
            covariate_unidentified = self._covariate_identification(cov_adj, const)

        # The magnitude the cell's arithmetic works at, to tell rounding from
        # noise: its positive-weight units' outcomes at the two periods and the
        # terms of the fitted counterfactuals, before they cancel. One value for
        # the cell, since one regression on all its units produces every dose estimate.
        scale_parts = [
            outcome_matrix[np.ix_(idx if w is None else idx[w > 0], [col_base, col_t])]
            for idx, w in (
                (np.flatnonzero(treated_mask), w_treated),
                (np.flatnonzero(control_mask), w_control),
            )
        ]
        if cov_adj is not None:
            scale_parts.append(cov_adj["treated_fit_size"])
        cell_scale = outcome_scale(scale_parts)
        # (None inside rounding_screen_off(), whose callers want the computed value.)
        cutoff_scale = _DoseRoundingScreen(cell_scale).scale
        curve_scales = None
        pool_scales = {True: cutoff_scale, False: cutoff_scale}  # treated pool, control pool
        if curve is not None and targets is not None and cov_adj is not None:
            # A target that uses no control (const 0) is not rounded by the
            # counterfactuals, however large: it has a scale of its own.
            own = outcome_scale([scale_parts[0], curve["size"]])
            level = outcome_scale([cell_scale, curve["size"]])
            curve_scales = np.where(
                targets["const"] != 0,
                np.nan if level is None else level,
                np.nan if own is None else own,
            )
            of_controls = outcome_scale([scale_parts[1], cov_adj["control_fit_size"]])
            pool_scales = {
                True: _DoseRoundingScreen(own).scale,
                False: _DoseRoundingScreen(of_controls).scale,
            }

        # Residuals of the dose fit as the variance uses them: corrected for
        # each unit's leverage (REGISTRY ContinuousDiD Note #18). Under a design
        # with strata, PSUs, a finite-population correction or replicate weights
        # they enter as they are, and the design variance they leave out is added
        # per cohort (_design_missing_variance, Note #20).
        # Only the dose aggregates use either part, and they average post cells;
        # elsewhere the pool serves the units fitted exactly (Note #14).
        score_resid, sigma, absorbed_error = residuals, float("nan"), None
        me_pool = None
        corrected = t >= g - self.anticipation and not _by_row
        if not _by_row and (corrected or _exact.any()):
            sigma, pool_units, pool_resid, pool_scale, pool_factors, share = self._pooled_error_sd(
                {
                    "treated_indices": np.flatnonzero(treated_mask),
                    "control_indices": np.flatnonzero(control_mask),
                    "dose_op": fit_op,
                    "residuals": residuals,
                    "w_treated": w_treated,
                    "w_control": w_control,
                    "delta_y_control": delta_y_control,
                    "mu_0": mu_0,
                    "cov_adj": cov_adj,
                },
                _wt,
            )
            if self.n_bootstrap > 0 and len(pool_units) and _exact.any():
                # Rule 2 residuals are also outcome minus fit. The load already contains the SD.
                with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                    peer = pool_resid * pool_scale / np.sqrt(pool_factors)
                frequencies = None
                if _wt == "fweight":
                    unit_weights = precomp["unit_survey_weights"]
                    assert unit_weights is not None
                    frequencies = unit_weights[pool_units]
                # Residuals that the fit partly determines do not show the errors' shape:
                # two units alone at a dose have opposite ones, however skewed the errors.
                shown = share >= _MIN_SHAPE_SHARE
                count = np.sum(shown if frequencies is None else frequencies[shown])
                rounding = ROUNDING_SE_RTOL * (
                    pool_scales[bool(treated_mask[pool_units[0]])] or 0.0
                )
                if count >= _MIN_ERROR_DF and np.max(np.abs(pool_resid[shown])) > rounding:
                    me_pool = _standardize_error_pool(
                        peer[shown],
                        None if frequencies is None else frequencies[shown],
                    )
            # No term where the pool is only rounding.
            from_treated = bool(len(pool_units) and treated_mask[pool_units[0]])
            has_error = np.max(np.abs(pool_resid), initial=0.0) > ROUNDING_SE_RTOL * (
                pool_scales[from_treated] or 0.0
            )
            if curve is not None and np.isfinite(sigma) and not has_error:
                # Controls at an extreme outcome level say nothing about the
                # treated units' errors: as without a pool (Note #18).
                sigma = 0.0 if from_treated else float("nan")
            pooled = bool(np.isfinite(sigma))
            if corrected:
                score_resid = _leverage_corrected(
                    residuals, _per_obs, pooled, pool_scales[True] or 0.0
                )
            if corrected and pooled and has_error:
                absorbed_error = {
                    **self._absorbed_error_load(
                        {
                            **fit_rows,
                            "kept": fit_kept,
                            "dose_op": fit_op,
                            "sd": _unit_error_sd(sigma, _w_t, _wt),
                        },
                        _per_obs,
                    ),
                    "sigma": sigma,
                    "pool_units": pool_units,
                    "pool_resid": pool_resid if _wt == "fweight" else pool_resid * pool_scale,
                    "pool_count": (
                        precomp["unit_survey_weights"][pool_units] if _wt == "fweight" else None
                    ),
                }

        # ee_treated: per-unit estimating equation vectors (K-vector per unit)
        # For WLS (survey weights), the score is w_i * X_i * u_i to match the
        # weighted bread inv(X'WX / sum(w)).  Without this factor the sandwich
        # is inconsistent.  For OLS (no survey weights), the score is X_i * u_i.
        # u_i is the leverage-corrected residual (Note #18).
        if w_treated is not None:
            ee_treated = Psi * (w_treated * score_resid)[:, np.newaxis]  # (n_treated, K)
        else:
            ee_treated = Psi * score_resid[:, np.newaxis]  # (n_treated, K)

        # ee_control: per-unit deviation from control mean (weighted for WLS)
        if w_control is not None:
            ee_control = w_control * (delta_y_control - mu_0)  # (n_control,)
        else:
            ee_control = delta_y_control - mu_0  # (n_control,)

        # psi_bar: mean basis vector for treated (weighted when survey)
        if w_treated is not None:
            psi_bar = np.average(Psi, axis=0, weights=w_treated)
        else:
            psi_bar = np.mean(Psi, axis=0)  # (K,)

        # Unit indices for bootstrap
        treated_indices = np.where(treated_mask)[0]
        control_indices = np.where(control_mask)[0]

        # dpsi_bar: mean derivative basis vector (weighted when survey)
        if w_treated is not None:
            dpsi_bar = np.average(dPsi_treated, axis=0, weights=w_treated)
        else:
            dpsi_bar = np.mean(dPsi_treated, axis=0)

        # Covariate influence-function arrays (per cell unit, treated-then-control,
        # in the 1/n "sum-of-squares SE" convention): the overall ATT's from the
        # outcome regression, or the DRDID doubly-robust per-unit IF, and the
        # curve's from the treated regression. See REGISTRY.
        cov_if = None
        if cov_adj is not None and curve is not None and targets is not None:
            cov_if = self._covariate_cell_influence(
                cov_adj,
                delta_tilde_y,
                att_glob,
                curve,
                targets,
                score_resid,
                unit_slopes,
                treated_indices,
                control_indices,
            )

        control_variance_unidentified, exposure = self._control_variance_rule(
            precomp,
            control_indices,
            w_control,
            cov_adj,
            t == base_t,
            bread_root.shape[1] < Psi.shape[1],
            dPsi_eval,
            const,
        )

        treated_variance_unidentified, treated_exposure, flagged_levels = (
            self._treated_variance_rule(
                precomp,
                treated_indices,
                w_treated,
                t == base_t,
                Psi,
                Psi_eval,
                dPsi_eval,
                dPsi_treated,
                dpsi_bar,
            )
        )

        me_units, me_load, me_unidentified = self._missing_error_terms(
            precomp,
            {
                "sigma": sigma,
                "is_reference_cell": t == base_t,
                "dose_op": fit_op,
                "kept": fit_kept,
                "treated_indices": treated_indices,
                "w_treated": w_treated,
                **fit_rows,
            },
        )

        # What the missing design variance needs from this cell (Note #20). The
        # residuals as they are: only the final standard errors are screened for
        # rounding, since a large outcome level of one unit is no sign of it here.
        design_fit = None
        if (
            _ctrl_design is not None
            and not _ctrl_design["weights_only"]
            and t >= g - self.anticipation
        ):
            design_fit = {
                "residuals": residuals,
                "control_change": delta_y_control - mu_0,
                # One per cohort: its cells share the units, doses and weights.
                "op": precomp.setdefault("design_ops", {}).setdefault(g, fit_op),
                "targets": np.vstack(
                    [fit_rows["dpsi_bar"], fit_rows["Psi_eval"], fit_rows["dPsi_eval"]]
                )[:, fit_kept],
                "exact": _exact,
                "doses": treated_doses,
            }

        bootstrap_info = {
            "design_fit": design_fit,
            "covariate_unidentified": covariate_unidentified,
            "covariate_es_unidentified": bool(
                covariate_unidentified is not None and covariate_unidentified["inf"][0]
            ),
            "absorbed_error": absorbed_error,
            "missing_error_units": me_units,
            "missing_error_load": me_load,
            "missing_error_unidentified": me_unidentified,
            # Column 0 (the binarized ATT) for the event study, as copies so
            # the pruned post-fit payload holds no view of the full arrays.
            "missing_error_es_units": me_units.copy(),
            "missing_error_es_load": me_load[:, 0].copy(),
            "missing_error_es_unidentified": bool(me_unidentified[0]),
            # Shared by the dose and event-study terms. Only needed during fit.
            "missing_error_pool": me_pool if np.any(me_load != 0) else None,
            "control_variance_unidentified": control_variance_unidentified,
            "exposure": exposure,
            "treated_variance_unidentified": treated_variance_unidentified,
            "treated_exposure": treated_exposure,
            # The mean of the treated units has no variance (Note #21).
            "treated_mean_unidentified": bool(
                _by_row
                and _ctrl_design is not None
                and w_treated is not None
                and t != base_t
                and not treated_variance_unidentified
                and _rests_on_one_unit(
                    _ctrl_design, treated_indices[w_treated > 0], w_treated[w_treated > 0]
                )
            ),
            "control_exposure": self._control_exposure(
                bread_root.shape[1] < Psi.shape[1], dPsi_eval, const
            ),
            "treated_levels": (
                [float(levels[j]) for j in flagged_levels] if levels is not None else []
            ),
            "exact_fit_doses": exact_fit_doses,
            # The design gives no exactly fitted unit any variance (a census or
            # certainty stratum), so nothing is missing.
            "exact_fit_exempt": bool(
                _by_row
                and _ctrl_design is not None
                and _exact.any()
                and not _ctrl_design["root"].moved(treated_indices[_exact]).any()
            ),
            "single_treated_unit": n_eff == 1,
            "bread_root": bread_root,
            "ee_treated": ee_treated,
            "ee_control": ee_control,
            "psi_bar": psi_bar,
            "dpsi_bar": dpsi_bar,
            "beta_hat": beta_hat,
            "beta_pred": beta_pred,
            "treated_indices": treated_indices,
            "control_indices": control_indices,
            "n_treated": n_treated,
            "n_control": n_control,
            "Psi_eval": Psi_eval,
            "dPsi_eval": dPsi_eval,
            "dPsi_treated": dPsi_treated,
            "delta_y_treated": delta_y_treated,
            "delta_y_control": delta_y_control,
            "mu_0": mu_0,
            "att_glob": att_glob,
            "acrt_glob": acrt_glob,
            "cov_if": cov_if,
        }

        # Store survey-weighted masses and per-unit arrays for IF linearization
        if w_treated is not None:
            bootstrap_info["w_treated"] = float(np.sum(w_treated))
            bootstrap_info["w_control"] = float(np.sum(w_control))
            bootstrap_info["w_treated_arr"] = w_treated
            bootstrap_info["w_control_arr"] = w_control

        # Spline targets the cell's positive-weight treated doses do not
        # identify (Deviation #16). The saturated discrete basis identifies
        # every level the cell holds (empty levels raise above).
        unidentified = None
        if self.treatment_type != "discrete":
            pos = w_treated > 0 if w_treated is not None else np.ones(n_treated, dtype=bool)
            sw = np.sqrt(w_treated[pos]) if w_treated is not None else np.ones(int(pos.sum()))
            n_grid = Psi_eval.shape[0]
            # Overall ACRT's influence function has a dose-mix term in each
            # unit's slope dPsi(D_i)' beta about the mean: it needs every
            # centered slope row identified, not only their mean. One
            # factorisation checks all rows.
            all_flags = _outside_row_space(
                Psi[pos] * sw[:, np.newaxis],
                np.vstack(
                    [
                        Psi_eval,
                        dPsi_eval,
                        dpsi_bar[np.newaxis, :],
                        dPsi_treated[pos] - dpsi_bar[np.newaxis, :],
                    ]
                ),
                dose_op["basis"][pos],
                dropped=not kept_basis.all(),
            )
            truncated = False
            lo, hi = float(treated_doses[pos].min()), float(treated_doses[pos].max())
            if dose_op["basis"].shape[1] < Psi.shape[1] and hi > lo:
                # A dropped direction can be tiny in the pooled basis and still
                # carry the cohort's curve: check every target on its own range.
                half = (hi - lo) / 2
                units, unit_slopes = _local_spline(treated_doses[pos], lo, hi, knots, degree)
                with np.errstate(over="ignore", invalid="ignore"):
                    grid, grid_slopes = _local_spline(dvals, lo, hi, knots, degree)
                mean_slope = np.average(unit_slopes, axis=0, weights=sw**2)
                miss = _local_curve_miss(
                    dose_op,
                    kept_basis,
                    np.vstack(
                        [
                            Psi_eval,
                            dPsi_eval * half,
                            dpsi_bar[np.newaxis, :] * half,
                            (dPsi_treated[pos] - dpsi_bar[np.newaxis, :]) * half,
                            Psi[pos],
                        ]
                    ),
                    np.vstack(
                        [
                            grid,
                            grid_slopes,
                            mean_slope[np.newaxis, :],
                            unit_slopes - mean_slope,
                            units,
                        ]
                    ),
                    units,
                )
                all_flags = all_flags | miss[: all_flags.size]
                # Wrong at the cohort's own doses: the solver fitted a
                # lower-order curve, so the whole curve is withheld.
                truncated = bool(miss[all_flags.size :].any())
            flags = all_flags[: 2 * n_grid + 1] | truncated
            mix = all_flags[2 * n_grid + 1 :]
            unidentified = {
                "truncated": truncated,
                "att_d": flags[:n_grid],
                "acrt_d": flags[n_grid : 2 * n_grid],
                "acrt_glob": bool(flags[-1]),
                "acrt_glob_inf": bool(mix.any()),
                "n_doses": int(np.unique(treated_doses[pos]).size),
            }

        return {
            "att_d": att_d,
            "acrt_d": acrt_d,
            "att_glob": att_glob,
            "acrt_glob": acrt_glob,
            "beta_hat": beta_hat,
            "n_treated": n_treated,
            "n_control": n_control,
            "_is_reference_cell": bool(self.base_period == "universal" and t == base_t),
            "_bootstrap_info": bootstrap_info,
            "_unidentified": unidentified,
            "_covariate_curve": covariate_curve,
            "_covariate_beyond": covariate_beyond,
            "_outcome_scale": cell_scale,
            # The same for the overall ACRT, ATT(d) and ACRT(d) with covariates.
            "_curve_scales": curve_scales,
            # The size of a unit of ACRT(d) and of the overall ACRT in outcome
            # units, for the same screen.
            "_slope_units": (
                np.abs(dPsi_eval).sum(axis=1),
                float(np.average(np.abs(dPsi_treated).sum(axis=1), weights=w_treated)),
            ),
            "_covariate_cell": (
                None
                if covariate_unidentified is None or cov_adj is None
                else {
                    "est": covariate_unidentified["est"],
                    "inf": covariate_unidentified["inf"],
                    "covariates": cov_adj["unid_covariates"],
                    "whole_cell": cov_adj["whole_cell"],
                    "truncated": cov_adj["truncated"],
                }
            ),
        }

    # _aggregate_event_study moved verbatim to
    # continuous_did_aggregation._ContinuousDiDAggregationMixin (row M-025);
    # fit-time call sites resolve via the mixin base.

    @staticmethod
    def _cell_influence(info: Dict[str, Any]) -> Dict[str, np.ndarray]:
        """Per-unit influence functions of one (g,t) cell's targets.

        Same keys as ``_covariate_cell_influence``, in the 1/n convention (SE
        ``sqrt(sum(IF^2))``) and carrying the survey weights once.

        Overall ACRT averages ``dPsi(D_i)' beta`` over the cell's treated units,
        so it also varies with which doses were drawn: a treated unit adds
        ``w_i (dPsi(D_i)' beta - ACRT_glob) / sum(w)``.
        """
        if info["cov_if"] is not None:
            return info["cov_if"]
        idx, if_att_glob = _att_glob_influence(info)
        n_t, n_c = info["n_treated"], info["n_control"]
        dose_mix = info["dPsi_treated"] @ info["beta_pred"] - info["acrt_glob"]
        if "w_treated" in info:
            n_t, n_c = info["w_treated"], info["w_control"]
            dose_mix = info["w_treated_arr"] * dose_mix

        # beta moves with the treated scores directly and with the controls
        # through mu_0, which shifts every treated outcome. The ee_* scores
        # already carry the survey weights.
        root = info["bread_root"]
        score = np.vstack(
            [
                info["ee_treated"] @ root / n_t,
                -np.outer(info["ee_control"], info["psi_bar"] @ root) / n_c,
            ]
        )
        if_acrt_glob = score @ (info["dpsi_bar"] @ root)
        if_att_d = score @ (info["Psi_eval"] @ root).T
        if_acrt_d = score @ (info["dPsi_eval"] @ root).T
        # Treated units come first in ``idx``.
        if_acrt_glob[: len(dose_mix)] += dose_mix / n_t
        return {
            "cell_indices": idx,
            "if_att_glob": if_att_glob,
            "if_acrt_glob": if_acrt_glob,
            "if_att_d": if_att_d,
            "if_acrt_d": if_acrt_d,
        }

    @staticmethod
    def _control_loading(info: Dict[str, Any]) -> np.ndarray:
        """Derivative of overall ACRT, ATT(d) and ACRT(d) in a common change of the
        treated outcomes, which is also minus the one in the control mean.

        Exactly 0 where the control mean does not enter (``_control_exposure``): the
        product leaves a rounding residue there.
        """
        root, seen = info["bread_root"], info["control_exposure"]
        rows = np.vstack([info["dpsi_bar"], info["Psi_eval"], info["dPsi_eval"]]) @ root
        mask = np.concatenate([[seen["acrt_glob"]], seen["att_d"], seen["acrt_d"]])
        return np.where(mask, rows @ (info["psi_bar"] @ root), 0.0)

    def _attach_jackknife(
        self,
        precomp: Dict[str, Any],
        gt_results: Dict[Tuple, Dict],
        gt_bootstrap_info: Dict[Tuple, Dict],
        cell_weights: Dict[Tuple, float],
    ) -> None:
        """Store the jackknife of the means and what the dose targets take from it.

        ``value`` holds overall ACRT, ``ATT(d)`` and ``ACRT(d)`` by contributing cohort,
        ``mix`` what overall ACRT needs to average a cohort's slopes again in each sample
        (None where its units share one slope row). ``mix_lost``: some cohort with a dose
        mix has nothing left in some sample. ``shares_lost``: no contributing cohort has.

        ``loading`` holds ``_control_loading`` by cohort. With one dose level per cohort
        and the same loading ``c`` everywhere, a dose target that uses the control mean
        is ``c`` times the overall ATT: ``multiple`` holds ``c`` (NaN for other targets)
        and the target takes the overall ATT's standard error, without Note #20's
        part. If that has none only because a cohort is a single treated unit, the dose
        targets keep Note #20's rules (``multiple`` is None). REGISTRY Note #21.
        """
        unit_w = precomp.get("unit_survey_weights")
        jack = _jackknife_means(
            precomp["control_design"],
            gt_results,
            gt_bootstrap_info,
            cell_weights,
            precomp["unit_cohorts"],
            np.ones(precomp["n_units"]) if unit_w is None else unit_w,
        )
        precomp["jackknife"] = jack
        if jack is None:
            return
        cells = [gt for gt, w in cell_weights.items() if w > 0 and gt_bootstrap_info[gt]]
        loading: Dict[Any, np.ndarray] = {}
        for gt in cells:
            if gt[0] not in loading:
                loading[gt[0]] = self._control_loading(gt_bootstrap_info[gt])
        jack["loading"], jack["multiple"] = loading, None
        self._attach_dose_averages(precomp, gt_results, gt_bootstrap_info, cells)
        infos = [gt_bootstrap_info[gt] for gt in cells]
        one_level = bool(infos) and all(
            info["design_fit"]["op"]["basis"].shape[1] == 1 for info in infos
        )

        def other_cause(gt: Tuple, info: Dict[str, Any]) -> bool:
            """Whether more than a single treated unit withholds the cell's mean."""
            no_treated, no_control = jack["lost"].get(gt, (0, 0))
            lone = info["single_treated_unit"]
            return bool(
                info["control_variance_unidentified"]
                or info["treated_variance_unidentified"]
                or no_control
                or (not lone and (info["treated_mean_unidentified"] or no_treated))
            )

        only_lone = any(
            info["single_treated_unit"] and info["treated_mean_unidentified"] for info in infos
        ) and not any(other_cause(gt, info) for gt, info in zip(cells, infos))
        if one_level and not only_lone:
            stack = np.array(list(loading.values()))
            same = np.ptp(stack, axis=0) <= 1e-12 * np.max(np.abs(stack), axis=0)
            jack["multiple"] = np.where(same & (stack[0] != 0), stack[0], np.nan)
            precomp["design_missing"] = {
                g: {**m, "rows": m["rows"][:0], "withheld": False, "no_shock": False}
                for g, m in precomp["design_missing"].items()
            }

    @staticmethod
    def _attach_dose_averages(
        precomp: Dict[str, Any],
        gt_results: Dict[Tuple, Dict],
        gt_bootstrap_info: Dict[Tuple, Dict],
        cells: List[Tuple],
    ) -> None:
        """The cohort values and dose mixes of ``_attach_jackknife``."""
        jack, root = precomp["jackknife"], precomp["control_design"]["root"]
        own: Dict[Any, List[Tuple]] = {}
        for gt in cells:
            own.setdefault(gt[0], []).append(gt)
        jack["value"], jack["mix"], jack["mix_lost"] = {}, {}, False
        for g, of_g in own.items():
            each = [
                np.concatenate([[r["acrt_glob"]], r["att_d"], r["acrt_d"]])
                for r in (gt_results[gt] for gt in of_g)
            ]
            jack["value"][g] = each[0] + np.mean([v - each[0] for v in each], axis=0)
            # A cohort's cells share its units, doses and weights.
            info = gt_bootstrap_info[of_g[0]]
            slopes, w = info["dPsi_treated"], info["w_treated_arr"]
            rows = slopes[w > 0]
            jack["mix"][g] = None
            if np.all(np.ptp(rows, axis=0) <= 1e-12 * np.max(np.abs(rows))):
                continue
            beta = np.mean([gt_bootstrap_info[gt]["beta_pred"] for gt in of_g], axis=0)
            X = np.zeros((precomp["n_units"], 2))
            X[info["treated_indices"], 0] = w * (slopes @ beta - jack["value"][g][0])
            X[info["treated_indices"], 1] = w
            moved, weight = root.changed_totals(X).T
            jack["mix"][g] = {"moved": moved, "weight": weight, "full_weight": info["w_treated"]}
            if any(
                gt_bootstrap_info[gt]["treated_mean_unidentified"]
                or jack["lost"].get(gt, (0, 0))[0]
                for gt in of_g
            ):
                jack["mix_lost"] = True
        jack["shares_lost"] = False
        if len(own) > 1:
            full = sum(jack["mass"][g] for g in own)
            left = np.sum([jack["changed_mass"][g] for g in own], axis=0)
            kept = 1.0 if jack["kept"] is None else jack["kept"]
            none_left = left <= _SIDE_LOST * kept * full
            jack["shares_lost"] = bool(np.any(none_left & root.counting_rows()))

    def _jackknife_targets(
        self, precomp: Dict[str, Any], cell_weights: Dict[Tuple, float], psi: np.ndarray
    ) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        """Standard errors that replace those of the linear scores ``psi``, per column.

        NaN in the first array keeps the linear one. The other dose targets keep their
        score, in which the linear change of a weighted mean gives way to the exact one:
        of the control mean, where the target uses it; of the cohort shares, with several
        cohorts; and of the treated dose mix, for overall ACRT. The coefficients stay as
        estimated. Note #20's part is added by the caller. The second array marks the
        targets that have no standard error.
        """
        jack = precomp.get("jackknife")
        if jack is None:
            return None
        n_cols = psi.shape[1]
        out, gone = np.full(n_cols, np.nan), np.zeros(n_cols, dtype=bool)
        out[0], gone[0] = jack["overall"], np.isnan(jack["overall"])
        if not jack["loading"]:
            return out, gone
        root = precomp["control_design"]["root"]
        total = sum(cell_weights.values())
        cohorts = list(jack["value"])
        share = {g: sum(w for gt, w in cell_weights.items() if gt[0] == g) / total for g in cohorts}
        # Relative to one cohort, so that equal cohorts give exactly 0.
        level = np.array([jack["value"][g] - jack["value"][cohorts[0]] for g in cohorts])
        controls = np.any([k != 0 for k in jack["loading"].values()], axis=0)
        shares = np.any(level != 0, axis=0)
        mix = np.zeros(n_cols - 1, dtype=bool)
        mix[0] = any(m is not None for m in jack["mix"].values())
        multiple = np.zeros(n_cols - 1, dtype=bool)
        if jack["multiple"] is not None:
            multiple = ~np.isnan(jack["multiple"])
            out[1:][multiple] = np.abs(jack["multiple"][multiple]) * jack["overall"]
            gone[1:][multiple] = gone[0]
        at = np.flatnonzero((controls | shares | mix) & ~multiple)
        if not len(at):
            return out, gone
        cols = 1 + at
        contrast = root.changed_totals(psi[:, cols]) - np.sum(psi[:, cols], axis=0)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            for g, extra in jack["control_excess"].items():
                # Not where the loading is 0: without controls ``extra`` is NaN.
                load = jack["loading"][g][at]
                on = np.flatnonzero(load)
                contrast[:, on] -= share[g] * np.outer(extra, load[on])
            changed = np.column_stack([jack["changed_mass"][g] for g in cohorts])
            changed_share = changed / np.sum(changed, axis=1, keepdims=True)
            if shares.any():
                mass = np.array([jack["mass"][g] for g in cohorts])
                full = mass / np.sum(mass)
                on = np.flatnonzero(shares[at])
                dev = level[:, at[on]]
                mean = full @ dev
                linear = (changed - mass) @ (dev - mean) / np.sum(mass)
                contrast[:, on] += changed_share @ dev - mean - linear
            if mix[0] and not multiple[0]:
                for k, g in enumerate(cohorts):
                    m = jack["mix"][g]
                    if m is None:
                        continue
                    now = changed_share[:, k] if len(cohorts) > 1 else 1.0
                    # A cohort that is gone has no mix and no share.
                    exact = np.where(m["weight"] == 0, 0.0, now * m["moved"] / m["weight"])
                    contrast[:, 0] += exact - share[g] * m["moved"] / m["full_weight"]
            out[cols] = _column_norms(root.contrast_rows(contrast))
        weight = {gt for gt, w in cell_weights.items() if w > 0}
        if any(n_c for gt, (_, n_c) in jack["lost"].items() if gt in weight):
            gone[cols[controls[at]]] = True
        if jack["shares_lost"]:
            gone[cols[shares[at]]] = True
        if jack["mix_lost"]:
            gone[1] = True
        # Never the linear one in place of a value that is out of range.
        gone[cols] |= ~np.isfinite(out[cols])
        return out, gone

    def _aggregate_influence(
        self,
        precomp: Dict[str, Any],
        gt_bootstrap_info: Dict[Tuple, Dict],
        post_gt: Dict[Tuple, Dict],
        cell_weights: Dict[Tuple, float],
        n_grid: int,
        unsupported: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any], np.ndarray, np.ndarray]:
        """Per-unit influence functions of the overall and dose-curve targets.

        The one influence function behind both SE routes: the analytical SE
        takes its variance, the multiplier bootstrap perturbs it. It is the
        cell-weighted sum of the cells' influence functions plus the term for
        the estimated cohort shares (REGISTRY ContinuousDiD Note #12). Columns:
        overall ATT, overall ACRT, ATT(d), ACRT(d). Also returns the targets
        whose inference is withheld, and the exact-fit plug-in term (Note
        #14): ``M`` with one row per unit of ``units`` (every unit with a term
        in any cell, sorted), ``M_ik = sign(sum_c cw_c a_ick) * sum_c cw_c
        |a_ick|`` over the unit's post cells (a bound for any correlation of
        its errors across them). Below those rows ``M`` holds the rows of
        ``_absorbed_error_rows`` (Note #18) or ``_design_missing_variance`` (Note
        #20), cohort by cohort; they belong to no single unit, so ``units`` indexes the first ``len(units)`` rows only.
        """
        withhold = _new_withhold(n_grid)
        if unsupported is not None:
            # Doses outside a contributing cohort's range, and the slope of a
            # single-dose cohort (Deviation #16).
            withhold["att_d"] |= unsupported["att_d"]
            withhold["acrt_d"] |= unsupported["acrt_d"]
            withhold["acrt_glob"] = (
                withhold["acrt_glob"]
                or unsupported["acrt_glob"]
                or unsupported.get("acrt_glob_inf", False)
            )
        contributing = [gt for gt, w in cell_weights.items() if w > 0]
        # A cohort's own value is the equal-weight mean over its post cells.
        cells_of: Dict[Any, List[np.ndarray]] = {}
        for gt in contributing:
            r = post_gt[gt]
            cells_of.setdefault(gt[0], []).append(
                np.concatenate([[r["att_glob"], r["acrt_glob"]], r["att_d"], r["acrt_d"]])
            )
        # Averaged as deviations from one cell, so equal cells give exactly their value.
        theta = {
            g: cells[0] + np.mean([c - cells[0] for c in cells], axis=0)
            for g, cells in cells_of.items()
        }
        units = _missing_error_units(gt_bootstrap_info)
        n_cols = 2 + 2 * n_grid
        if not theta:
            return (
                np.zeros((precomp["n_units"], n_cols)),
                withhold,
                np.zeros((len(units), n_cols)),
                units,
            )
        unit_sw = precomp.get("unit_survey_weights")
        members = {
            gt[0]: _share_members(gt[0], gt_bootstrap_info[gt], precomp["unit_cohorts"], unit_sw)
            for gt in contributing
        }
        psi = _cohort_share_influence(theta, members, precomp["n_units"], unit_sw)
        row_of = {int(u): k for k, u in enumerate(units)}
        signed = np.zeros((len(units), n_cols))
        total = np.zeros((len(units), n_cols))
        for gt in contributing:
            info = gt_bootstrap_info[gt]
            if not info:
                continue
            _accumulate_withhold(withhold, info)
            w, cell = cell_weights[gt], self._cell_influence(info)
            idx = cell["cell_indices"]
            psi[idx, 0] += w * cell["if_att_glob"]
            psi[idx, 1] += w * cell["if_acrt_glob"]
            for start, name in ((2, "if_att_d"), (2 + n_grid, "if_acrt_d")):
                psi[idx, start : start + n_grid] += w * cell[name]
            me_units = info.get("missing_error_units")
            if me_units is not None and len(me_units):
                rows = [row_of[int(u)] for u in me_units]
                signed[rows] += w * info["missing_error_load"]
                total[rows] += w * np.abs(info["missing_error_load"])
            cov_unid = info.get("covariate_unidentified")
            if cov_unid is not None:
                inf_mask = cov_unid["inf"]
                withhold["att"] = withhold["att"] or bool(inf_mask[0])
                withhold["acrt_glob"] = withhold["acrt_glob"] or bool(inf_mask[1])
                withhold["att_d"] |= inf_mask[2 : 2 + n_grid]
                withhold["acrt_d"] |= inf_mask[2 + n_grid :]
            me_unid = info.get("missing_error_unidentified")
            if me_unid is not None and me_unid.any():
                withhold["att"] = withhold["att"] or bool(me_unid[0])
                withhold["acrt_glob"] = withhold["acrt_glob"] or bool(me_unid[1])
                withhold["att_d"] |= me_unid[2 : 2 + n_grid]
                withhold["acrt_d"] |= me_unid[2 + n_grid :]
        jack = precomp.get("jackknife")
        if jack is not None and jack["multiple"] is not None and withhold["att"]:
            # Multiples of the overall ATT have no standard error where it has none.
            of_att = ~np.isnan(jack["multiple"])
            withhold["acrt_glob"] = withhold["acrt_glob"] or bool(of_att[0])
            withhold["att_d"] |= of_att[1 : 1 + n_grid]
            withhold["acrt_d"] |= of_att[1 + n_grid :]
        m_term = np.where(signed < 0, -1.0, 1.0) * total
        # Then the rows of the error variance the fits absorb (Note #18). A
        # unit's cells are all of one cohort, so cohorts add up.
        for g in theta:
            own = [gt for gt in contributing if gt[0] == g and gt_bootstrap_info[gt]]
            absorbed = _absorbed_error_rows(
                [gt_bootstrap_info[gt] for gt in own], [cell_weights[gt] for gt in own]
            )
            if absorbed.size:
                m_term = np.vstack([m_term, absorbed])
            # Under other designs, the design variance they leave out (Note #20).
            missing = precomp.get("design_missing", {}).get(g)
            if missing is not None:
                m_term = np.vstack([m_term, missing["rows"]])
                if missing["withheld"]:
                    withhold["acrt_glob"] = True
                    withhold["att_d"] |= True
                    withhold["acrt_d"] |= True
        return psi, withhold, m_term, units

    def _compute_analytical_se(
        self,
        precomp: Dict[str, Any],
        gt_results: Dict[Tuple, Dict],
        gt_bootstrap_info: Dict[Tuple, Dict],
        post_gt: Dict[Tuple, Dict],
        cell_weights: Dict[Tuple, float],
        knots: np.ndarray,
        degree: int,
        dvals: np.ndarray,
        agg_att_d: np.ndarray,
        agg_acrt_d: np.ndarray,
        resolved_survey: Optional["ResolvedSurveyDesign"] = None,
        pre_unit_resolved: Optional["ResolvedSurveyDesign"] = None,
        unsupported: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Analytical SEs of the aggregate influence functions."""
        n_grid = len(dvals)
        psi, withhold, m_term, _ = self._aggregate_influence(
            precomp,
            gt_bootstrap_info,
            post_gt,
            cell_weights,
            n_grid,
            unsupported,
        )
        # Plug-in variance per target (REGISTRY ContinuousDiD Notes #14, #18, #20).
        m_var = np.sum(m_term**2, axis=0)
        if_att_glob, if_acrt_glob = psi[:, 0], psi[:, 1]
        if_att_d, if_acrt_d = psi[:, 2 : 2 + n_grid], psi[:, 2 + n_grid :]

        # Compute SEs from influence functions
        if resolved_survey is not None:
            # Survey design: design-based variance of the aggregate influence
            # functions. The per-unit IFs already carry the survey weights once
            # (w * resid on the treated side, w * (dY - mu_0) on the control
            # side), so they go to the IF-variance helpers as-is: weighting
            # them again would square the weights.
            #
            # The influence functions are unit-level, so the variance uses the
            # unit-level design fit() built once (``pre_unit_resolved``). It is
            # required: with dropped zero-dose units it is the full design
            # (dropped units appended at zero weight, REGISTRY ContinuousDiD
            # Note #13), which a collapse at unit_first_panel_row cannot rebuild.
            assert pre_unit_resolved is not None
            unit_resolved = pre_unit_resolved

            if unit_resolved.uses_replicate_variance:
                # Replicate-weight variance on the once-weighted IFs
                # (compute_replicate_if_variance reweights by w_r / w).
                from diff_diff.survey import compute_replicate_if_variance

                _rep_n_valid = unit_resolved.n_replicates  # track effective count

                def _rep_se(if_vals, k):
                    nonlocal _rep_n_valid
                    v, nv = compute_replicate_if_variance(if_vals, unit_resolved)
                    # Worst-case valid count over statistics that HAVE a
                    # variance. A statistic with fewer than two valid
                    # replicates has a NaN variance (NaN inference at any df)
                    # and must not change the df of the other statistics.
                    if nv >= 2:
                        _rep_n_valid = min(_rep_n_valid, nv)
                    return float(np.sqrt(max(v, 0.0) + m_var[k])) if np.isfinite(v) else np.nan

                # Statistics withheld for an unidentified control-side
                # variance are not computed, so they cannot lower the
                # replicate df of the statistics that keep inference.
                overall_att_se = np.nan if withhold["att"] else _rep_se(if_att_glob, 0)
                overall_acrt_se = np.nan if withhold["acrt_glob"] else _rep_se(if_acrt_glob, 1)
                att_d_se = np.zeros(n_grid)
                acrt_d_se = np.zeros(n_grid)
                for d_idx in range(n_grid):
                    att_d_se[d_idx] = (
                        np.nan
                        if withhold["att_d"][d_idx]
                        else _rep_se(if_att_d[:, d_idx], 2 + d_idx)
                    )
                    acrt_d_se[d_idx] = (
                        np.nan
                        if withhold["acrt_d"][d_idx]
                        else _rep_se(if_acrt_d[:, d_idx], 2 + n_grid + d_idx)
                    )
            else:
                # Taylor linearization: stratified-PSU variance of the IFs.
                def _tsl_se(if_vals):
                    # Zero influence for any dropped units appended to the
                    # design (domain estimation; no-op otherwise).
                    v = compute_survey_if_variance(
                        _pad_to_design(if_vals, unit_resolved), unit_resolved
                    )
                    return float(np.sqrt(max(v, 0.0))) if np.isfinite(v) else np.nan

                def _tsl_se_m(if_vals, k):
                    return float(np.sqrt(_tsl_se(if_vals) ** 2 + m_var[k]))

                overall_att_se = _tsl_se_m(if_att_glob, 0)
                overall_acrt_se = _tsl_se_m(if_acrt_glob, 1)
                att_d_se = np.array([_tsl_se_m(if_att_d[:, j], 2 + j) for j in range(n_grid)])
                acrt_d_se = np.array(
                    [_tsl_se_m(if_acrt_d[:, j], 2 + n_grid + j) for j in range(n_grid)]
                )
        else:
            # SE = sqrt(sum(IF_i^2)), matching CallawaySantAnna's convention
            # (per-unit IFs already contain 1/n_t, 1/n_c scaling), plus the
            # plug-in variance.
            overall_att_se = float(np.sqrt(np.sum(if_att_glob**2) + m_var[0]))
            overall_acrt_se = float(np.sqrt(np.sum(if_acrt_glob**2) + m_var[1]))

            att_d_se = np.sqrt(np.sum(if_att_d**2, axis=0) + m_var[2 : 2 + n_grid])
            acrt_d_se = np.sqrt(np.sum(if_acrt_d**2, axis=0) + m_var[2 + n_grid :])

        # Withhold inference the cells' control side makes unidentified
        # (REGISTRY ContinuousDiD Deviation #11); safe_inference downstream
        # turns the NaN SE into NaN t / p / CI.
        if withhold["att"]:
            overall_att_se = np.nan
        if withhold["acrt_glob"]:
            overall_acrt_se = np.nan
        att_d_se = np.where(withhold["att_d"], np.nan, att_d_se)
        acrt_d_se = np.where(withhold["acrt_d"], np.nan, acrt_d_se)

        # The jackknife in place of the linear variance (Note #21). A NaN above stays:
        # the design identifies no variance, or the inference is withheld.
        replaced = self._jackknife_targets(precomp, cell_weights, psi)
        if replaced is not None:
            linear = np.concatenate([[overall_att_se, overall_acrt_se], att_d_se, acrt_d_se])
            by_jackknife = np.sqrt(replaced[0] ** 2 + m_var)
            use = np.isfinite(linear) & np.isfinite(replaced[0])
            se = np.where(replaced[1], np.nan, np.where(use, by_jackknife, linear))
            overall_att_se, overall_acrt_se = float(se[0]), float(se[1])
            att_d_se, acrt_d_se = se[2 : 2 + n_grid], se[2 + n_grid :]

        # Return unit-level survey df and resolved design for metadata recomputation
        # Dropped replicates can only LOWER the design df, never replace it
        # (survey.reduced_replicate_df): an undefined design df stays None
        # (mapped to the NaN-inference sentinel by the caller).
        if (
            resolved_survey is not None
            and hasattr(resolved_survey, "uses_replicate_variance")
            and resolved_survey.uses_replicate_variance
        ):
            from diff_diff.survey import reduced_replicate_df

            unit_df_survey = unit_resolved.df_survey
            if _rep_n_valid < unit_resolved.n_replicates:
                _reduced_df = reduced_replicate_df(unit_df_survey, _rep_n_valid)
                if _reduced_df is not None:
                    unit_df_survey = _reduced_df
        else:
            unit_df_survey = unit_resolved.df_survey if resolved_survey is not None else None

        return {
            "overall_att_se": overall_att_se,
            "overall_acrt_se": overall_acrt_se,
            "att_d_se": att_d_se,
            "acrt_d_se": acrt_d_se,
            "df_survey": unit_df_survey,
            "unit_resolved": unit_resolved if resolved_survey is not None else None,
        }

    def _run_bootstrap(
        self,
        precomp: Dict[str, Any],
        gt_results: Dict[Tuple, Dict],
        gt_bootstrap_info: Dict[Tuple, Dict],
        post_gt: Dict[Tuple, Dict],
        cell_weights: Dict[Tuple, float],
        knots: np.ndarray,
        degree: int,
        dvals: np.ndarray,
        original_att: float,
        original_acrt: float,
        original_att_d: np.ndarray,
        original_acrt_d: np.ndarray,
        event_study_effects: Optional[Dict[int, Dict]],
        resolved_survey: Optional["ResolvedSurveyDesign"] = None,
        pre_unit_resolved: Optional["ResolvedSurveyDesign"] = None,
        unsupported: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Run multiplier bootstrap inference."""
        if self.n_bootstrap < 50:
            warnings.warn(
                f"n_bootstrap={self.n_bootstrap} is low. Consider n_bootstrap >= 199 "
                "for reliable inference.",
                UserWarning,
                stacklevel=3,
            )

        # Reject replicate-weight designs for bootstrap — replicate variance
        # is an analytical alternative to bootstrap, not compatible with it
        if (
            resolved_survey is not None
            and hasattr(resolved_survey, "uses_replicate_variance")
            and resolved_survey.uses_replicate_variance
        ):
            raise NotImplementedError(
                "ContinuousDiD bootstrap (n_bootstrap > 0) is not supported "
                "with replicate-weight survey designs. Replicate weights provide "
                "analytical variance; use n_bootstrap=0 instead."
            )

        rng = np.random.default_rng(self.seed)
        n_units = precomp["n_units"]
        n_grid = len(dvals)

        # Build unit-level ResolvedSurveyDesign for survey-aware bootstrap
        unit_resolved = None
        if resolved_survey is not None:
            # The fit-level unit design is required: with dropped zero-dose
            # units it is the full design (dropped units appended at zero
            # weight after the retained units, so PSU ids below are indexed by
            # retained-unit position), which a collapse at
            # unit_first_panel_row cannot rebuild.
            assert pre_unit_resolved is not None
            unit_resolved = pre_unit_resolved

        # Generate bootstrap weights: centered PSU-level ones under every survey
        # design, as in its analytical variance (with weights only each unit is
        # its own PSU), raw unit-level ones otherwise.
        if unit_resolved is not None:
            from diff_diff.bootstrap_utils import (
                generate_survey_multiplier_weights_batch,
            )

            psu_weights, psu_ids = generate_survey_multiplier_weights_batch(
                self.n_bootstrap, unit_resolved, self.bootstrap_weights, rng
            )
            # Build unit -> PSU column map
            if unit_resolved.psu is not None:
                psu_id_to_col = {int(p): c for c, p in enumerate(psu_ids)}
                unit_to_psu_col = np.array(
                    [psu_id_to_col[int(unit_resolved.psu[i])] for i in range(n_units)]
                )
                all_weights = psu_weights[:, unit_to_psu_col]
            else:
                all_weights = psu_weights[:, :n_units]  # a view: one column per unit
        else:
            all_weights = generate_bootstrap_weights_batch(
                self.n_bootstrap, n_units, self.bootstrap_weights, rng
            )

        # Perturb the same influence functions the analytical SEs use. The event
        # study is a separate product, so the overall and dose draws are
        # bit-identical with and without it.
        psi, withhold, m_term, me_units = self._aggregate_influence(
            precomp,
            gt_bootstrap_info,
            post_gt,
            cell_weights,
            n_grid,
            unsupported,
        )
        # Reserve the existing normal streams for the exact units (Note #14)
        # and the other plug-in rows (Notes #18 and #20).
        me_col = {int(u): k for k, u in enumerate(me_units)}
        # Two draws, so that the overall ATT and the event study keep theirs.
        z_me = (
            np.hstack(
                [
                    rng.standard_normal((self.n_bootstrap, k))
                    for k in (len(me_units), len(m_term) - len(me_units))
                    if k
                ]
            )
            if len(m_term)
            else None
        )
        # Append the peer-mean stream after all existing draws and reuse it in each bin.
        mean_noise = None
        if any(i.get("missing_error_pool") is not None for i in gt_bootstrap_info.values()):
            mean_noise = rng.standard_normal((self.n_bootstrap, len(me_units)))
        z_overall = z_me
        peer_targets = np.zeros(2 + 2 * n_grid, dtype=bool)
        outer_targets = np.zeros(2 + 2 * n_grid, dtype=bool)  # few peers: both kinds of draws
        if z_me is not None and mean_noise is not None:
            # A unit with several post-treatment cells keeps its normal draw: the plug-in
            # variance is then a bound, and a skewed draw of that size would move the interval.
            post = [gt[0] for gt, weight in cell_weights.items() if weight > 0]
            columns: Dict[Tuple, List[int]] = {}
            for gt, weight in cell_weights.items():
                info = gt_bootstrap_info[gt]
                if weight > 0 and post.count(gt[0]) == 1 and info.get("missing_error_pool"):
                    columns[gt] = [
                        me_col[int(u)]
                        for u, load in zip(info["missing_error_units"], info["missing_error_load"])
                        if np.any(load != 0)
                    ]
            if columns:
                z_overall = z_me.copy()
            for gt, cols in columns.items():
                assert z_overall is not None
                raw = z_me[:, cols]
                pool = gt_bootstrap_info[gt]["missing_error_pool"]
                mapped = _resample_exact_errors(raw, pool, mean_noise[:, cols])
                if mapped is not raw:
                    z_overall[:, cols] = mapped
                    reached = np.any(m_term[cols] != 0, axis=0)
                    peer_targets |= reached
                    if _few_peers(pool):
                        outer_targets |= reached
        # Jackknife standard errors (Note #21): the multipliers give a score its linear
        # variance exactly, so scaling its draws gives them the jackknife's. Where the
        # linear variance is only rounding, one normal column stands in, drawn after
        # everything else.
        design = precomp.get("control_design")
        spare: List[np.ndarray] = []

        def rescaled(score_draws: np.ndarray, score: np.ndarray, sd: np.ndarray) -> np.ndarray:
            assert design is not None
            linear = _column_norms(design["root"].rows(np.arange(len(score)), score))
            empty = linear <= 1e-8 * sd
            if np.any(empty & (sd > 0)) and not spare:
                spare.append(rng.standard_normal((self.n_bootstrap, 1)))
            with np.errstate(divide="ignore", invalid="ignore"):
                scale = np.where(np.isfinite(sd) & ~empty, sd / linear, 1.0)
            out = score_draws * scale
            fill = np.flatnonzero(empty & (sd > 0))
            if len(fill):
                out[:, fill] = spare[0] * sd[fill]
            return out

        replaced = self._jackknife_targets(precomp, cell_weights, psi)
        if replaced is not None:
            gone = replaced[1]
            withhold["att"] = withhold["att"] or bool(gone[0])
            withhold["acrt_glob"] = withhold["acrt_glob"] or bool(gone[1])
            withhold["att_d"] = withhold["att_d"] | gone[2 : 2 + n_grid]
            withhold["acrt_d"] = withhold["acrt_d"] | gone[2 + n_grid :]
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            draws = all_weights @ psi
            if replaced is not None:
                draws = rescaled(draws, psi, replaced[0])
            normal_draws = None
            if z_me is not None and outer_targets.any():
                normal_draws = draws + z_me @ m_term
            if z_overall is not None:
                draws = draws + z_overall @ m_term
        boot_att_glob = original_att + draws[:, 0]
        boot_acrt_glob = original_acrt + draws[:, 1]
        boot_att_d = original_att_d + draws[:, 2 : 2 + n_grid]
        boot_acrt_d = original_acrt_d + draws[:, 2 + n_grid :]

        # Reference-only rows keep their initial NaN inference. A reference
        # sharing a bin with an estimated cell still enters its influence.
        es_cells = {
            (g, t - g): (g, t)
            for (g, t), r in gt_results.items()
            if not r.get("_is_reference_cell", False)
        }
        estimated_periods = {e for _, e in es_cells}
        es_keys = sorted(estimated_periods.intersection(event_study_effects or {}))
        boot_es: Dict[int, np.ndarray] = {}
        boot_es_normal: Dict[int, np.ndarray] = {}
        es_withheld: set = set()
        es_peer: set = set()
        for e in es_keys:
            influence = _event_study_influence(
                e,
                gt_results,
                gt_bootstrap_info,
                precomp["unit_cohorts"],
                precomp.get("unit_survey_weights"),
            )
            if influence is None:  # no mass: the effect is NaN, so is its inference
                boot_es[e] = np.full(self.n_bootstrap, np.nan)
                continue
            psi_e, withheld, m_bin, units_bin = influence
            if withheld:
                es_withheld.add(e)
            assert event_study_effects is not None
            with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                draws_e = all_weights @ psi_e
                if replaced is not None:
                    sd_e = np.array([precomp["jackknife"]["event_study"][e]])
                    draws_e = rescaled(draws_e[:, np.newaxis], psi_e[:, np.newaxis], sd_e)[:, 0]
                boot_es[e] = event_study_effects[e]["effect"] + draws_e
                if z_me is not None and len(units_bin):
                    cols = [me_col[int(u)] for u in units_bin]
                    z_bin = z_me[:, cols]
                    few = False
                    for k in np.flatnonzero(m_bin):
                        g = precomp["unit_cohorts"][units_bin[k]]
                        pool = gt_bootstrap_info[es_cells[g, e]].get("missing_error_pool")
                        if pool is None or mean_noise is None:
                            continue
                        raw = z_bin[:, k]
                        mapped_bin = _resample_exact_errors(raw, pool, mean_noise[:, cols[k]])
                        if mapped_bin is not raw:
                            es_peer.add(e)
                            few = few or _few_peers(pool)
                        z_bin[:, k] = mapped_bin
                    if few:
                        boot_es_normal[e] = boot_es[e] + z_me[:, cols] @ m_bin
                    boot_es[e] = boot_es[e] + z_bin @ m_bin

        # Compute statistics
        result: Dict[str, Any] = {}

        def bootstrap_stats(
            effect: float,
            samples: np.ndarray,
            context: str,
            uses_peers: bool,
            normal: Optional[np.ndarray],
        ) -> Tuple[float, Tuple[float, float], float]:
            """Statistics of the draws; with ``normal``, the outer limits of both kinds."""
            stats = []
            for dist in (samples,) if normal is None else (samples, normal):
                se, ci, p = compute_effect_bootstrap_stats(
                    effect, dist, alpha=self.alpha, context=context
                )
                tails = (p, p)
                if uses_peers and np.isfinite(p):
                    # Infinite: on its side of zero whatever the units of the outcome.
                    tails = (
                        compute_bootstrap_pvalue(np.inf, dist[np.isfinite(dist)]),
                        compute_bootstrap_pvalue(-np.inf, dist[np.isfinite(dist)]),
                    )
                stats.append((se, *ci, *tails))
            # Each tail is the larger one, so that the p-value agrees with the outer limits.
            # The last standard error is that of the normal draws, where there are any.
            by_kind = np.array(stats)
            ci = (float(by_kind[:, 1].min()), float(by_kind[:, 2].max()))
            p = float(by_kind[:, 3:].max(axis=0).min())
            return stats[-1][0], ci, p

        def normal_samples(effect: float, column: int) -> Optional[np.ndarray]:
            if normal_draws is None or not outer_targets[column]:
                return None
            return effect + normal_draws[:, column]

        # Per-grid-point
        att_d_se = np.full(n_grid, np.nan)
        att_d_ci_lower = np.full(n_grid, np.nan)
        att_d_ci_upper = np.full(n_grid, np.nan)
        acrt_d_se = np.full(n_grid, np.nan)
        acrt_d_ci_lower = np.full(n_grid, np.nan)
        acrt_d_ci_upper = np.full(n_grid, np.nan)

        att_d_p = np.full(n_grid, np.nan)
        acrt_d_p = np.full(n_grid, np.nan)

        for idx in range(n_grid):
            se, ci, p = bootstrap_stats(
                original_att_d[idx],
                boot_att_d[:, idx],
                f"ATT(d) at grid point {idx}",
                peer_targets[2 + idx],
                normal_samples(original_att_d[idx], 2 + idx),
            )
            att_d_se[idx] = se
            att_d_ci_lower[idx] = ci[0]
            att_d_ci_upper[idx] = ci[1]
            att_d_p[idx] = p

            se, ci, p = bootstrap_stats(
                original_acrt_d[idx],
                boot_acrt_d[:, idx],
                f"ACRT(d) at grid point {idx}",
                peer_targets[2 + n_grid + idx],
                normal_samples(original_acrt_d[idx], 2 + n_grid + idx),
            )
            acrt_d_se[idx] = se
            acrt_d_ci_lower[idx] = ci[0]
            acrt_d_ci_upper[idx] = ci[1]
            acrt_d_p[idx] = p

        result["att_d_se"] = att_d_se
        result["att_d_ci_lower"] = att_d_ci_lower
        result["att_d_ci_upper"] = att_d_ci_upper
        result["acrt_d_se"] = acrt_d_se
        result["acrt_d_ci_lower"] = acrt_d_ci_lower
        result["acrt_d_ci_upper"] = acrt_d_ci_upper
        result["att_d_p"] = att_d_p
        result["acrt_d_p"] = acrt_d_p

        # Overall
        se, ci, p = bootstrap_stats(
            original_att,
            boot_att_glob,
            "overall ATT_loc",
            peer_targets[0],
            normal_samples(original_att, 0),
        )
        result["overall_att_se"] = se
        result["overall_att_ci"] = ci
        result["overall_att_p"] = p

        se, ci, p = bootstrap_stats(
            original_acrt,
            boot_acrt_glob,
            "overall ACRT_glob",
            peer_targets[1],
            normal_samples(original_acrt, 1),
        )
        result["overall_acrt_se"] = se
        result["overall_acrt_ci"] = ci
        result["overall_acrt_p"] = p

        # Event study SEs
        if event_study_effects is not None:
            es_se = {}
            es_ci = {}
            es_p = {}
            for e in es_keys:
                se_e, ci_e, p_e = bootstrap_stats(
                    event_study_effects[e]["effect"],
                    boot_es[e],
                    f"event study e={e}",
                    e in es_peer,
                    boot_es_normal.get(e),
                )
                es_se[e] = se_e
                es_ci[e] = ci_e
                es_p[e] = p_e
            for e in es_withheld:
                es_se[e], es_ci[e], es_p[e] = np.nan, (np.nan, np.nan), np.nan
            result["es_se"] = es_se
            result["es_ci"] = es_ci
            result["es_p"] = es_p

        # Withhold inference the cells' control side makes unidentified
        # (REGISTRY ContinuousDiD Deviation #11). The draws are untouched, so
        # the RNG stream - and every other statistic - is unchanged.
        nan_ci = (np.nan, np.nan)
        if withhold["att"]:
            result["overall_att_se"], result["overall_att_ci"] = np.nan, nan_ci
            result["overall_att_p"] = np.nan
        if withhold["acrt_glob"]:
            result["overall_acrt_se"], result["overall_acrt_ci"] = np.nan, nan_ci
            result["overall_acrt_p"] = np.nan
        for name, mask in (("att_d", withhold["att_d"]), ("acrt_d", withhold["acrt_d"])):
            for key in ("se", "ci_lower", "ci_upper", "p"):
                result[f"{name}_{key}"] = np.where(mask, np.nan, result[f"{name}_{key}"])

        return result
