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


def _exact_integer_bits(label: Any) -> Optional[int]:
    """How many bits of integer magnitude the label's own type holds exactly, or
    ``None`` for a type this module does not reason about."""
    if isinstance(label, (bool, np.bool_)):
        return None
    if isinstance(label, np.floating):
        return int(np.finfo(type(label)).nmant) + 1
    if isinstance(label, float):
        return 53
    if isinstance(label, np.integer):
        info = np.iinfo(type(label))
        return int(info.bits) - (1 if info.min < 0 else 0)
    if isinstance(label, int):
        return 10**6  # Python integers do not overflow
    return None


def _survives_in(label: Any, float_type: Any) -> bool:
    """Whether ``label`` keeps its exact value when converted to ``float_type``."""
    try:
        with np.errstate(over="ignore", invalid="ignore"):
            converted = float_type(label)
    except (OverflowError, TypeError, ValueError):
        return False
    if not np.isfinite(float(converted)):
        return False
    if isinstance(label, (int, np.integer)):
        return int(converted) == int(label)
    return float(converted) == float(label)


def _narrowest_float_type(labels: List[Any]) -> Any:
    """The floating type with the fewest mantissa bits among ``labels`` (a
    Python ``float`` counts as ``float64``), or ``None`` without any float."""
    narrowest = None
    for label in labels:
        if isinstance(label, np.floating):
            candidate: Any = type(label)
        elif isinstance(label, float):
            candidate = np.float64
        else:
            continue
        if narrowest is None or np.finfo(candidate).nmant < np.finfo(narrowest).nmant:
            narrowest = candidate
    return narrowest


def _narrowest_float_bits(labels: List[Any]) -> int:
    """Bits of integer magnitude the narrowest floating type among ``labels``
    holds exactly; 53 without any float."""
    narrowest = _narrowest_float_type(labels)
    return 53 if narrowest is None else int(np.finfo(narrowest).nmant) + 1


def native_selection_was_exact(cells: List[Tuple[Any, Any]], anticipation: int) -> bool:
    """Whether ``t >= g - anticipation``, evaluated natively on these labels, is
    certain to have given the exact answer under any NumPy.

    A sufficient condition, deliberately not an emulation of historical NumPy
    arithmetic (whose scalar promotion rules changed between NumPy 1 and 2 and
    differ by type). Native evaluation can go wrong in two ways, and both are
    ruled out:

    - **a label is converted to another label's type and changes.** When two
      scalars meet, either may be converted to the other's type: NumPy 2 turns
      a Python number into the NumPy scalar's type (a Python ``float`` next to
      a ``float32`` is rounded to ``float32``), and an integer that meets a
      float becomes a float. So every label has to keep its exact value in the
      narrowest floating type found among the labels (a Python ``float`` counts
      as ``float64``), and integer labels have to stay below ``2**53``;
    - **the subtraction rounds, overflows or wraps.** With ``anticipation ==
      0`` nothing is subtracted. Otherwise every label has to be integral with
      ``|label| + anticipation + 1`` below ``2**53``, below what its own type
      holds exactly and below what the narrowest floating type holds exactly
      (``2**11`` for ``float16``, ``2**24`` for ``float32``), and an unsigned
      cohort not below ``anticipation``.
    """
    narrowest = _narrowest_float_type([label for cell in cells for label in cell])
    float_bits = 53 if narrowest is None else int(np.finfo(narrowest).nmant) + 1

    for g, t in cells:
        for label, is_cohort in ((g, True), (t, False)):
            bits = _exact_integer_bits(label)
            if bits is None or not np.isfinite(float(label)):
                return False
            if narrowest is not None and not _survives_in(label, narrowest):
                return False
            is_integer_type = isinstance(label, (int, np.integer))
            if is_integer_type and abs(int(label)) >= 2**53:
                return False
            if anticipation == 0:
                continue
            if not (is_integer_type or float(label).is_integer()):
                return False
            value = int(label)
            if abs(value) + anticipation + 1 >= 2 ** min(bits, float_bits, 53):
                return False
            if is_cohort and isinstance(label, np.unsignedinteger) and value < anticipation:
                return False
    return True


def native_differences_were_exact(cells: List[Tuple[Any, Any]]) -> bool:
    """Whether ``int(t - g)``, evaluated natively on these labels, is certain
    to have given the exact relative-time bucket under any NumPy.

    The companion of ``native_selection_was_exact`` for the event-study
    horizons, and a sufficient condition in the same spirit. On top of every
    label keeping its value in the narrowest floating type present, the
    difference itself must not round, overflow or wrap:

    - both labels integral (a rounded difference of fractional labels can land
      on an integer the exact difference lies just short of, which moves the
      cell one horizon);
    - ``|t| + |g| + 1`` below ``2**53``, below what either label's own type
      holds exactly and below what the narrowest floating type holds exactly;
    - no unsigned label in a cell with ``t < g``, where the difference wraps.
    """
    if not native_selection_was_exact(cells, 0):
        return False
    float_bits = _narrowest_float_bits([label for cell in cells for label in cell])
    for g, t in cells:
        bits = 53
        for label in (g, t):
            if not (isinstance(label, (int, np.integer)) or float(label).is_integer()):
                return False
            label_bits = _exact_integer_bits(label)
            assert label_bits is not None  # native_selection_was_exact checked
            bits = min(bits, label_bits)
        if abs(int(g)) + abs(int(t)) + 1 >= 2 ** min(bits, float_bits):
            return False
        unsigned = isinstance(g, np.unsignedinteger) or isinstance(t, np.unsignedinteger)
        if unsigned and int(t) < int(g):
            return False
    return True


def require_reproducible_saved_labels(
    group_time_effects: Dict[Tuple[Any, Any], Dict[str, Any]],
    anticipation: int,
    level: str,
    *,
    cells: Optional[List[Tuple[Any, Any]]] = None,
) -> None:
    """Refuse a post-fit aggregation that could not reproduce the saved fit.

    For a kit with no ``overall_cells`` record, that is, a result saved before
    label arithmetic was made exact. Every stored estimate of such a result
    (the overall ATT, the group and event-study effects) was built with native
    label arithmetic: ``t >= g - anticipation`` chose the post-treatment cells
    and ``int(t - g)`` the event-study horizon. Post-fit aggregation now makes
    both decisions exactly. When the native arithmetic was certainly exact
    (``native_selection_was_exact``, and for horizons
    ``native_differences_were_exact``) the two agree and nothing changes;
    integer period and cohort labels of ordinary size, which almost every
    panel has, are in this case.

    For other labels (fractional ones with anticipation, or fractional ones at
    all for the event study; labels of mixed precision that do not all fit the
    narrowest floating type among them; labels near the limits of their dtype)
    the historical verdict on a cell depended on the label types and on the
    NumPy that ran the fit. It is not reconstructed: an aggregate recomputed
    under the exact rule could be built from other cells than the estimates
    stored beside it (``aggregate("simple")`` relaying an ATT of 2 next to a
    group effect of 3 for the same single cohort, in a probe). A ``ValueError``
    asks for a refit instead. This is the one gate for every level that reads
    labels: ``"total"``, ``"group"`` and ``"event_study"``, analytical or
    bootstrap replay.
    """
    if cells is None:
        cells = list(group_time_effects)
    exact = native_selection_was_exact(cells, anticipation)
    if exact and level == "event_study":
        exact = native_differences_were_exact(cells)
    if exact:
        return
    raise ValueError(
        f"aggregate({level!r}) has to decide, from the period and cohort labels, "
        "which group-time cells enter each estimate. This result was saved by an "
        "earlier release, which made those decisions with native label arithmetic "
        "and did not record them. For its labels (fractional labels, labels of "
        "mixed precision such as a Python float next to float32 labels, or labels "
        "near the limits of their dtype) that arithmetic depended on the NumPy "
        "version, so the cells behind the saved estimates cannot be identified "
        f"with certainty. Refit the model to obtain the {level} aggregation."
    )


def recover_overall_att_cells(
    group_time_effects: Dict[Tuple[Any, Any], Dict[str, Any]], anticipation: int
) -> List[Tuple[Any, Any]]:
    """The cells a stored overall ATT was built from, for a kit with no record.

    Results saved before fits recorded ``overall_cells`` selected the
    post-anticipation cells with native label arithmetic. When that arithmetic
    was certainly exact the stored ATT was built from exactly the cells the
    exact rule selects, and those are returned; otherwise a ``ValueError`` asks
    for a refit (``require_reproducible_saved_labels``, which holds the rule
    and its reasons).
    """
    cells = [
        gt for gt in group_time_effects if np.isfinite(float(group_time_effects[gt]["effect"]))
    ]
    require_reproducible_saved_labels(group_time_effects, anticipation, "total", cells=cells)
    return overall_att_cells(group_time_effects, anticipation)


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
