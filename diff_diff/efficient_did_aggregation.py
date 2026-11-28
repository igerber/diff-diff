"""
Aggregation mixin for the EfficientDiD estimator (Chen, Sant'Anna & Xie 2025).

Extracted from ``diff_diff/efficient_did.py`` with the M-023 post-fit
``aggregate()`` migration so the aggregation methods are importable by BOTH
the estimator (``efficient_did.py``) and the results module
(``efficient_did_results.py``) without an import cycle — ``efficient_did.py``
imports ``efficient_did_results.py``, so the results module can never import
the estimator.  This mirrors the CallawaySantAnna layout
(``staggered_aggregation.py``).

Contents:

- ``_cluster_aggregate`` / ``_compute_se_from_eif`` — module-level variance
  helpers (moved verbatim; ``efficient_did.py`` re-imports both).
- ``_EfficientAggregationMixin`` — the six estimator methods that compute
  the overall / event-study / group aggregations from the per-(g,t) EIF
  dict plus O(n_units) bookkeeping.  ``EfficientDiD`` inherits it for the
  fit-time OVERALL aggregation (since 4.0 the fit materializes no event-study
  or group surface), and ``EfficientDiDResults._aggregate_compute`` runs the
  same methods post-fit on a throwaway ``_EDiDKitAggregator`` host built
  from the retained :class:`~diff_diff.aggregation.AggregationKit` — which
  is what keeps ``aggregate()`` off an ``_estimator_ref``.

The numerical content of every function in this module is byte-identical to
its pre-extraction form, with the exceptions recorded in the M-023 ledger
notes: ``_aggregate_by_group`` records a per-row ``df_used`` key (the
``self._survey_df`` value at that row's ``safe_inference`` call) so the
post-fit group relay can publish exact per-row df provenance;
``_aggregate_event_study`` counts DISTINCT cohorts in ``n_groups`` (identity
on integer panels) and warns once when fractional horizons are truncation-
bucketed (see the EfficientDiD REGISTRY truncation Note).
"""

import itertools
import warnings
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

import numpy as np

from diff_diff.utils import (
    event_time_bucket,
    exact_label,
    label_minus,
    safe_inference,
    se_is_roundoff,
)

if TYPE_CHECKING:
    from diff_diff.survey import ResolvedSurveyDesign


def _cluster_aggregate(
    eif_mat: np.ndarray,
    cluster_indices: np.ndarray,
    n_clusters: int,
) -> np.ndarray:
    """Sum EIF values within clusters and center.

    Parameters
    ----------
    eif_mat : ndarray, shape (n_units,) or (n_units, k)
        EIF values — 1-D for a single estimand, 2-D for multiple.
    cluster_indices : ndarray, shape (n_units,)
        Integer cluster assignment per unit.
    n_clusters : int
        Number of unique clusters.

    Returns
    -------
    ndarray, shape (n_clusters,) or (n_clusters, k)
        Centered cluster-level sums.
    """
    if eif_mat.ndim == 1:
        sums = np.bincount(cluster_indices, weights=eif_mat, minlength=n_clusters).astype(float)
    else:
        sums = np.column_stack(
            [
                np.bincount(cluster_indices, weights=eif_mat[:, j], minlength=n_clusters)
                for j in range(eif_mat.shape[1])
            ]
        ).astype(float)
    return sums - sums.mean(axis=0)


def _compute_se_from_eif(
    eif: np.ndarray,
    n_units: int,
    cluster_indices: Optional[np.ndarray] = None,
    n_clusters: Optional[int] = None,
) -> float:
    """SE from EIF values, optionally with cluster-robust correction.

    Without clusters: ``sqrt(mean(EIF^2) / n)``.
    With clusters: Liang-Zeger sandwich — aggregate EIF within clusters,
    center, and apply G/(G-1) small-sample correction.
    """
    if cluster_indices is not None and n_clusters is not None:
        centered = _cluster_aggregate(eif, cluster_indices, n_clusters)
        correction = n_clusters / (n_clusters - 1) if n_clusters > 1 else 1.0
        var = correction * np.sum(centered**2) / (n_units**2)
        return float(np.sqrt(max(var, 0.0)))
    return float(np.sqrt(np.mean(eif**2) / n_units))


def overall_att_cells(
    group_time_effects: Dict[Tuple[Any, Any], Dict[str, Any]], anticipation: int
) -> List[Tuple[Any, Any]]:
    """The group-time cells that enter the overall ATT: post-anticipation
    (``t >= g - anticipation``, compared exactly) with a finite effect.

    The single definition: the overall aggregate uses it, and a fit records its
    result in the aggregation kit, so that anything derived from the overall
    ATT afterwards (``aggregate("total")``) counts the cells that estimate was
    actually built from instead of re-deriving the set.
    """
    return [
        (g, t)
        for (g, t) in group_time_effects
        if exact_label(t) >= label_minus(g, anticipation)
        and np.isfinite(group_time_effects[(g, t)]["effect"])
    ]


#: Cap on the cohorts whose cut-off is varied when recovering a saved result's
#: cell set (3 alternatives per cohort).
_RECOVERY_MAX_COHORTS = 8


def recover_overall_att_cells(
    group_time_effects: Dict[Tuple[Any, Any], Dict[str, Any]],
    cohort_fractions: Dict[Any, float],
    anticipation: int,
    stored_att: float,
) -> List[Tuple[Any, Any]]:
    """The cells a stored overall ATT was built from, for a kit with no record.

    Results saved before fits recorded ``overall_cells`` selected the
    post-anticipation cells with native label arithmetic. Its verdict on a
    period sitting at, or within rounding of, a cohort's cut-off
    ``g - anticipation`` depended on the label dtypes and on NumPy's promotion
    rules of the day, so no rule re-run today is guaranteed to pick the set the
    stored ATT averaged. The stored ATT itself is the evidence: it is the
    cohort-share-weighted mean of the selected cells' effects. A candidate set
    is accepted only if it reproduces that number.

    1. The exact selection (``overall_att_cells``) is tried first. If it
       reproduces the stored ATT it is the answer, and it is what a refit would
       select. Every result with ordinary labels ends here.
    2. Otherwise rounding moved some cohort's cut-off. A selection is a
       threshold in ``t`` per cohort, so the candidates are the exact selection
       with each cohort's cut-off moved by at most one period either way. If
       the matching candidates agree on the number of treated observations,
       that is the answer.
    3. If nothing matches, or the matches disagree, the set cannot be
       established and a ``ValueError`` asks for a refit.
    """
    cells = [
        gt for gt in group_time_effects if np.isfinite(float(group_time_effects[gt]["effect"]))
    ]

    def _att(chosen: List[Tuple[Any, Any]]) -> float:
        if not chosen:
            return float("nan")
        pg = np.array([float(cohort_fractions.get(g, 0.0)) for g, _ in chosen])
        if pg.sum() <= 0:
            return float("nan")
        eff = np.array([float(group_time_effects[gt]["effect"]) for gt in chosen])
        return float(np.sum(pg * eff) / pg.sum())

    scale = max([abs(float(group_time_effects[gt]["effect"])) for gt in cells] + [1e-300])

    def _reproduces(chosen: List[Tuple[Any, Any]]) -> bool:
        value = _att(chosen)
        if not np.isfinite(value) or not np.isfinite(stored_att):
            return bool(np.isnan(value) and np.isnan(stored_att))
        return abs(value - stored_att) <= 1e-9 * scale

    exact = overall_att_cells(group_time_effects, anticipation)
    if _reproduces(exact):
        return exact

    refit = ValueError(
        "Cannot establish which group-time cells the stored overall ATT of this saved "
        "result was built from: it was selected with the label arithmetic of an "
        "earlier release, and no selection that can be reconstructed reproduces it. "
        "aggregate('total') needs the count of those cells; refit the model to obtain it."
    )
    by_cohort: Dict[Any, List[Tuple[Any, Any]]] = {}
    for g, t in cells:
        by_cohort.setdefault(g, []).append((g, t))
    cohorts = list(by_cohort)
    if len(cohorts) > _RECOVERY_MAX_COHORTS:
        raise refit
    exact_set = set(exact)
    options: List[List[List[Tuple[Any, Any]]]] = []
    for g in cohorts:
        ordered = sorted(by_cohort[g], key=lambda gt: exact_label(gt[1]))
        kept = [gt for gt in ordered if gt in exact_set]
        dropped = [gt for gt in ordered if gt not in exact_set]
        alternatives = [kept]
        if dropped:
            alternatives.append([dropped[-1]] + kept)  # cut-off one period earlier
        if kept:
            alternatives.append(kept[1:])  # cut-off one period later
        options.append(alternatives)

    masses: Dict[float, List[Tuple[Any, Any]]] = {}
    for combo in itertools.product(*options):
        chosen = [gt for part in combo for gt in part]
        if _reproduces(chosen):
            mass = float(sum(float(group_time_effects[gt]["n_treated"]) for gt in chosen))
            masses.setdefault(mass, chosen)
    if len(masses) != 1:
        raise refit
    return next(iter(masses.values()))


class _EfficientAggregationMixin:
    """EIF-based aggregation methods shared by the fit (overall) and post-fit paths.

    Not intended for standalone use.  A host class must expose exactly the
    six attributes declared below — this is the ``_EDiDKitAggregator``
    contract (``efficient_did_results.py``): the post-fit path constructs a
    fresh throwaway host per ``aggregate()`` call, so the ONE mutation these
    methods perform (``_note_replicate_n_valid`` lowers ``self._survey_df``
    when a replicate-variance call drops replicates) lands on the
    throwaway, never on the retained kit — preserving the aggregate()
    immutability contract.

    That mutation is a monotone ``min`` and fires only on a strict reduction
    from at least two valid replicates (``survey.reduced_replicate_df``): the
    working df is never raised above the design df it was seeded from, an
    undefined design df stays the ``0`` sentinel, and a statistic with fewer
    than two valid replicates (NaN variance, NaN inference at any df) leaves
    the df of every other statistic untouched. On the influence-function path
    the design df never exceeds ``n_valid - 1`` for a finite EIF (QR rank <=
    number of nonzero replicate columns), so in practice the working df stays
    the design df.
    """

    # Typed host-attribute contract (mypy attr-defined; the
    # staggered_aggregation.py precedent).  Values are read-only here
    # except _survey_df (see class docstring).
    alpha: float
    anticipation: int
    _survey_df: Optional[float]
    _unit_resolved_survey: Optional["ResolvedSurveyDesign"]
    _unit_level_weights: Optional[np.ndarray]
    #: Magnitude of the outcomes (``utils.outcome_scale``); None on a kit saved
    #: before the roundoff guard existed, which then behaves as it did.
    _score_scale: Optional[float]
    #: Statistics whose standard error was residue, for one consolidated warning.
    _roundoff_notes: List[str]

    def _gate_se(self, se: float, n_units: int, what: str) -> float:
        """A standard error that is floating-point residue becomes exactly 0.

        ``safe_inference`` then returns NaN for the t-statistic, p-value and
        confidence interval together. The test is on the reported standard
        error (``utils.se_is_roundoff``), so it holds for every variance engine
        this class dispatches to. ``what`` names the statistic for the
        consolidated warning (``_roundoff_notes``, read by the host).
        """
        scale = getattr(self, "_score_scale", None)
        if scale is None or not se_is_roundoff(se, scale, n_units):
            return se
        notes = getattr(self, "_roundoff_notes", None)
        if notes is not None:
            notes.append(what)
        return 0.0

    # -- Survey SE helpers ----------------------------------------------------

    def _note_replicate_n_valid(self, n_valid: int) -> None:
        """Lower the working df for a replicate-variance call that dropped replicates.

        The base is the CURRENT working df, which was seeded from the unit-level
        design df and is only ever lowered here - equivalent to capping the
        design df, without re-reading ``df_survey`` (a QR on every access).
        See the class docstring for the contract.
        """
        resolved = self._unit_resolved_survey
        if resolved is None or n_valid >= resolved.n_replicates:
            return
        from diff_diff.survey import reduced_replicate_df

        reduced = reduced_replicate_df(self._survey_df, n_valid)
        if reduced is not None:
            self._survey_df = reduced

    def _compute_survey_eif_se(self, eif_vals: np.ndarray) -> float:
        """Compute SE from EIF scores using Taylor Series Linearization.

        Uses the pre-built unit-level ``_unit_resolved_survey`` constructed
        once in ``fit()`` (or carried by the post-fit aggregation kit),
        ensuring consistent unit-level arrays and avoiding repeated
        subsetting of panel-level survey data.
        """
        # Built once in fit() before any call lands here (see docstring).
        assert self._unit_resolved_survey is not None
        if self._unit_resolved_survey.uses_replicate_variance:
            from diff_diff.survey import compute_replicate_if_variance

            # Score-scale IFs to match TSL bread: psi = w * eif / sum(w)
            w = self._unit_resolved_survey.weights
            psi_scaled = w * eif_vals / w.sum()
            variance, n_valid = compute_replicate_if_variance(
                psi_scaled, self._unit_resolved_survey
            )
            self._note_replicate_n_valid(n_valid)
            return float(np.sqrt(max(variance, 0.0))) if np.isfinite(variance) else np.nan

        from diff_diff.survey import compute_survey_vcov

        X_ones = np.ones((len(eif_vals), 1))
        vcov = compute_survey_vcov(X_ones, eif_vals, self._unit_resolved_survey)
        return float(np.sqrt(np.abs(vcov[0, 0])))

    def _eif_se(
        self,
        eif_vals: np.ndarray,
        n_units: int,
        cluster_indices: Optional[np.ndarray] = None,
        n_clusters: Optional[int] = None,
    ) -> float:
        """Compute SE from aggregated EIF scores.

        Dispatches to survey TSL when ``_unit_resolved_survey`` is set
        (during fit, or via the post-fit kit), otherwise uses
        cluster-robust or standard formula.
        """
        if self._unit_resolved_survey is not None:
            return self._compute_survey_eif_se(eif_vals)
        return _compute_se_from_eif(eif_vals, n_units, cluster_indices, n_clusters)

    # -- Aggregation helpers --------------------------------------------------

    def _compute_wif_contribution(
        self,
        keepers: List[Tuple],
        effects: np.ndarray,
        unit_cohorts: np.ndarray,
        cohort_fractions: Dict[float, float],
        n_units: int,
        unit_weights: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Compute weight influence function correction (O(1) scale, matching EIF).

        This accounts for uncertainty in cohort-size aggregation weights.
        Matches R's ``did`` package WIF formula (staggered_aggregation.py:282-309),
        adapted to EDiD's EIF scale.

        Parameters
        ----------
        keepers : list of (g, t) tuples
            Post-treatment group-time pairs included in aggregation.
        effects : ndarray, shape (n_keepers,)
            ATT estimates for each keeper.
        unit_cohorts : ndarray, shape (n_units,)
            Cohort assignment for each unit (0 = never-treated).
        cohort_fractions : dict
            ``{cohort: n_cohort / n}`` for each cohort.
        n_units : int
            Total number of units.
        unit_weights : ndarray, shape (n_units,), optional
            Survey weights at the unit level.  When provided, uses the
            survey-weighted WIF formula: IF_i(p_g) = (w_i * 1{G_i=g} - pg_k).

        Returns
        -------
        ndarray, shape (n_units,)
            WIF contribution at O(1) scale, additive with ``agg_eif``.
        """
        groups_for_keepers = np.array([g for (g, t) in keepers])
        pg_keepers = np.array([cohort_fractions.get(g, 0.0) for g, t in keepers])
        sum_pg = pg_keepers.sum()
        if sum_pg == 0:
            return np.zeros(n_units)

        indicator = (unit_cohorts[:, None] == groups_for_keepers[None, :]).astype(float)

        if unit_weights is not None:
            # Survey-weighted WIF (matches staggered_aggregation.py:392-401):
            # IF_i(p_g) = (w_i * 1{G_i=g} - pg_k), NOT (1{G_i=g} - pg_k)
            weighted_indicator = indicator * unit_weights[:, None]
            indicator_diff = weighted_indicator - pg_keepers
            indicator_sum = np.sum(indicator_diff, axis=1)
        else:
            indicator_diff = indicator - pg_keepers
            indicator_sum = np.sum(indicator_diff, axis=1)

        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            if1 = indicator_diff / sum_pg
            if2 = np.outer(indicator_sum, pg_keepers) / sum_pg**2
            wif_matrix = if1 - if2
            wif_contrib = wif_matrix @ effects
        return wif_contrib  # O(1) scale, same as agg_eif

    def _aggregate_overall(
        self,
        group_time_effects: Dict[Tuple[Any, Any], Dict[str, Any]],
        eif_by_gt: Dict[Tuple[Any, Any], np.ndarray],
        n_units: int,
        cohort_fractions: Dict[float, float],
        unit_cohorts: np.ndarray,
        cluster_indices: Optional[np.ndarray] = None,
        n_clusters: Optional[int] = None,
        keepers: Optional[List[Tuple[Any, Any]]] = None,
    ) -> Tuple[float, float]:
        """Compute overall ATT with WIF-adjusted SE.

        ``keepers`` are the cells to aggregate (``overall_att_cells``); a caller
        that already selected them (the fit, which also records them in the
        aggregation kit) passes them in, otherwise they are selected here.

        Parameters
        ----------
        group_time_effects : dict
            Group-time ATT estimates.
        eif_by_gt : dict
            Per-unit EIF values for each (g, t).
        n_units : int
            Total number of units.
        cohort_fractions : dict
            Cohort size fractions.
        unit_cohorts : ndarray, shape (n_units,)
            Cohort assignment for each unit.
        """
        # Filter to post-treatment effects
        if keepers is None:
            keepers = overall_att_cells(group_time_effects, self.anticipation)
        if not keepers:
            return np.nan, np.nan

        # Cohort-size weights
        pg = np.array([cohort_fractions.get(g, 0.0) for (g, _) in keepers])
        total_pg = pg.sum()
        if total_pg == 0:
            return np.nan, np.nan
        w = pg / total_pg

        effects = np.array([group_time_effects[gt]["effect"] for gt in keepers])
        overall_att = float(np.sum(w * effects))

        # Aggregate EIF
        agg_eif = np.zeros(n_units)
        for k, gt in enumerate(keepers):
            agg_eif += w[k] * eif_by_gt[gt]

        # WIF correction: accounts for uncertainty in cohort-size weights
        wif = self._compute_wif_contribution(
            keepers,
            effects,
            unit_cohorts,
            cohort_fractions,
            n_units,
            unit_weights=self._unit_level_weights,
        )
        # Compute SE: survey path uses score-level psi to avoid double-weighting
        # (compute_survey_vcov applies w_i internally, which would double-weight
        # the survey-weighted WIF term). Dispatch replicate vs TSL.
        if self._unit_resolved_survey is not None:
            uw = self._unit_level_weights
            # Set together with _unit_resolved_survey in fit().
            assert uw is not None
            total_w = float(np.sum(uw))
            psi_total = uw * agg_eif / total_w + wif / total_w

            if (
                hasattr(self._unit_resolved_survey, "uses_replicate_variance")
                and self._unit_resolved_survey.uses_replicate_variance
            ):
                from diff_diff.survey import compute_replicate_if_variance

                variance, n_valid = compute_replicate_if_variance(
                    psi_total, self._unit_resolved_survey
                )
                self._note_replicate_n_valid(n_valid)
            else:
                from diff_diff.survey import compute_survey_if_variance

                variance = compute_survey_if_variance(psi_total, self._unit_resolved_survey)
            se = float(np.sqrt(max(variance, 0.0))) if np.isfinite(variance) else np.nan
        else:
            agg_eif_total = agg_eif + wif
            se = self._eif_se(agg_eif_total, n_units, cluster_indices, n_clusters)

        return overall_att, self._gate_se(se, n_units, "the overall ATT")

    def _aggregate_event_study(
        self,
        group_time_effects: Dict[Tuple[Any, Any], Dict[str, Any]],
        eif_by_gt: Dict[Tuple[Any, Any], np.ndarray],
        n_units: int,
        cohort_fractions: Dict[float, float],
        treatment_groups: List[Any],
        time_periods: List[Any],
        balance_e: Optional[int] = None,
        unit_cohorts: Optional[np.ndarray] = None,
        cluster_indices: Optional[np.ndarray] = None,
        n_clusters: Optional[int] = None,
    ) -> Dict[int, Dict[str, Any]]:
        """Aggregate ATT(g,t) by relative time ``e = int(t - g)``.

        On integer-period panels the ``int()`` is the identity. Fractional-
        period panels are truncation-bucketed toward zero (a documented
        deviation from the exact-relative-time equation — see the
        EfficientDiD REGISTRY truncation Note) and emit a ``UserWarning``.

        Parameters
        ----------
        group_time_effects : dict
            Group-time ATT estimates.
        eif_by_gt : dict
            Per-unit EIF values for each (g, t).
        n_units : int
            Total number of units.
        cohort_fractions : dict
            Cohort size fractions.
        treatment_groups : list
            Treatment cohort identifiers.
        time_periods : list
            All time periods.
        balance_e : int, optional
            Balance event study at this relative period.
        unit_cohorts : ndarray, optional
            Cohort assignment for each unit (for WIF correction).
        """
        # Organize by relative time. Fractional horizons truncation-bucket
        # (int() toward zero) — a lossy, documented convention that must not
        # stay invisible to the user (no-silent-failures).
        _has_fractional = False
        effects_by_e: Dict[int, List[Tuple[Tuple[Any, Any], float, float]]] = {}
        for (g, t), data in group_time_effects.items():
            if not np.isfinite(data["effect"]):
                continue
            e, fractional = event_time_bucket(t, g)
            if fractional:
                _has_fractional = True
            if e not in effects_by_e:
                effects_by_e[e] = []
            effects_by_e[e].append(((g, t), data["effect"], cohort_fractions.get(g, 0.0)))
        if _has_fractional:
            warnings.warn(
                "Fractional relative times detected: event-study horizons are "
                "bucketed by int(t - g) (truncation toward zero), pooling "
                "fractional horizons into integer buckets. See the "
                "EfficientDiD REGISTRY truncation Note.",
                UserWarning,
                stacklevel=2,
            )

        # Balance if requested
        if balance_e is not None:
            groups_at_e = {gt[0] for gt, _, _ in effects_by_e.get(balance_e, [])}
            balanced: Dict[int, List[Tuple[Tuple[Any, Any], float, float]]] = {}
            for (g, t), data in group_time_effects.items():
                if not np.isfinite(data["effect"]):
                    continue
                if g in groups_at_e:
                    e = event_time_bucket(t, g)[0]
                    if e not in balanced:
                        balanced[e] = []
                    balanced[e].append(((g, t), data["effect"], cohort_fractions.get(g, 0.0)))
            effects_by_e = balanced

        if balance_e is not None and not effects_by_e:
            warnings.warn(
                f"balance_e={balance_e}: no cohort has a finite effect at the "
                "anchor horizon. Event study will be empty.",
                UserWarning,
                stacklevel=2,
            )

        result: Dict[int, Dict[str, Any]] = {}
        for e, elist in sorted(effects_by_e.items()):
            gt_pairs = [x[0] for x in elist]
            effs = np.array([x[1] for x in elist])
            pgs = np.array([x[2] for x in elist])
            total_pg = pgs.sum()
            w = pgs / total_pg if total_pg > 0 else np.ones(len(pgs)) / len(pgs)

            agg_eff = float(np.sum(w * effs))

            # Aggregate EIF
            agg_eif = np.zeros(n_units)
            for k, gt in enumerate(gt_pairs):
                agg_eif += w[k] * eif_by_gt[gt]

            # WIF correction for event-study aggregation
            wif_e = np.zeros(n_units)
            if unit_cohorts is not None:
                es_keepers = [(g, t) for (g, t) in gt_pairs]
                es_effects = effs
                wif_e = self._compute_wif_contribution(
                    es_keepers,
                    es_effects,
                    unit_cohorts,
                    cohort_fractions,
                    n_units,
                    unit_weights=self._unit_level_weights,
                )

            if self._unit_resolved_survey is not None:
                uw = self._unit_level_weights
                # Set together with _unit_resolved_survey in fit().
                assert uw is not None
                total_w = float(np.sum(uw))
                psi_total = uw * agg_eif / total_w + wif_e / total_w

                if (
                    hasattr(self._unit_resolved_survey, "uses_replicate_variance")
                    and self._unit_resolved_survey.uses_replicate_variance
                ):
                    from diff_diff.survey import compute_replicate_if_variance

                    variance, n_valid = compute_replicate_if_variance(
                        psi_total, self._unit_resolved_survey
                    )
                    self._note_replicate_n_valid(n_valid)
                else:
                    from diff_diff.survey import compute_survey_if_variance

                    variance = compute_survey_if_variance(psi_total, self._unit_resolved_survey)
                agg_se = float(np.sqrt(max(variance, 0.0))) if np.isfinite(variance) else np.nan
            else:
                agg_eif = agg_eif + wif_e
                agg_se = self._eif_se(agg_eif, n_units, cluster_indices, n_clusters)
            agg_se = self._gate_se(agg_se, n_units, "an event-study horizon")

            t_stat, p_val, ci = safe_inference(
                agg_eff, agg_se, alpha=self.alpha, df=self._survey_df
            )
            result[e] = {
                "effect": agg_eff,
                "se": agg_se,
                "t_stat": t_stat,
                "p_value": p_val,
                "conf_int": ci,
                # DISTINCT cohorts in the bucket (the cohort-count n column): identity
                # with len(elist) on integer panels (one cell per cohort per
                # bucket); on fractional panels truncation-bucketing pools
                # multiple cells per cohort and a raw cell count would
                # over-count. Weights above remain per-cell (cell-mass within
                # the bucket — see the REGISTRY truncation Note).
                "n_groups": len({gt[0] for gt in gt_pairs}),
            }

        return result

    def _aggregate_by_group(
        self,
        group_time_effects: Dict[Tuple[Any, Any], Dict[str, Any]],
        eif_by_gt: Dict[Tuple[Any, Any], np.ndarray],
        n_units: int,
        cohort_fractions: Dict[float, float],
        treatment_groups: List[Any],
        unit_cohorts: Optional[np.ndarray] = None,
        cluster_indices: Optional[np.ndarray] = None,
        n_clusters: Optional[int] = None,
    ) -> Dict[Any, Dict[str, Any]]:
        """Aggregate ATT(g,t) by treatment cohort.

        Parameters
        ----------
        group_time_effects : dict
            Group-time ATT estimates.
        eif_by_gt : dict
            Per-unit EIF values for each (g, t).
        n_units : int
            Total number of units.
        cohort_fractions : dict
            Cohort size fractions.
        treatment_groups : list
            Treatment cohort identifiers.
        unit_cohorts : ndarray, optional
            Cohort assignment for each unit (unused — group aggregation
            uses equal weights, not cohort-size weights).

        Notes
        -----
        Each row dict records ``df_used`` — the ``self._survey_df`` value at
        that row's ``safe_inference`` call (M-023: exact per-row df
        provenance for the post-fit group relay).  In every constructible
        fit all rows share one value (replicate tightening completes during
        the per-cell estimation loop), but capture-at-use is exact by
        construction and robust to any future path that could diverge.
        The key is additive to the public row-dict schema.
        """
        result: Dict[Any, Dict[str, Any]] = {}
        for g in treatment_groups:
            g_gts = [
                (gg, t)
                for (gg, t) in group_time_effects
                if gg == g
                and exact_label(t) >= label_minus(g, self.anticipation)
                and np.isfinite(group_time_effects[(gg, t)]["effect"])
            ]
            if not g_gts:
                continue

            effs = np.array([group_time_effects[gt]["effect"] for gt in g_gts])
            w = np.ones(len(effs)) / len(effs)
            agg_eff = float(np.sum(w * effs))

            agg_eif = np.zeros(n_units)
            for k, gt in enumerate(g_gts):
                agg_eif += w[k] * eif_by_gt[gt]
            agg_se = self._eif_se(agg_eif, n_units, cluster_indices, n_clusters)
            agg_se = self._gate_se(agg_se, n_units, "a group effect")

            df_used = self._survey_df
            t_stat, p_val, ci = safe_inference(agg_eff, agg_se, alpha=self.alpha, df=df_used)
            result[g] = {
                "effect": agg_eff,
                "se": agg_se,
                "t_stat": t_stat,
                "p_value": p_val,
                "conf_int": ci,
                "n_periods": len(g_gts),
                "df_used": df_used,
            }

        return result
