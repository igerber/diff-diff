"""
Aggregation mixin for the EfficientDiD estimator (Chen, Sant'Anna & Xie 2025).

The aggregation methods live in this module so they are importable by BOTH
the estimator (``efficient_did.py``) and the results module
(``efficient_did_results.py``) without an import cycle — ``efficient_did.py``
imports ``efficient_did_results.py``, so the results module can never import
the estimator.  This mirrors the CallawaySantAnna layout
(``staggered_aggregation.py``).

Contents:

- ``_cluster_aggregate`` / ``_compute_se_from_eif`` — module-level variance
  helpers (``efficient_did.py`` re-imports both).
- ``_EfficientAggregationMixin`` — the six estimator methods that compute
  the overall / event-study / group aggregations from the per-(g,t) EIF
  dict plus O(n_units) bookkeeping.  ``EfficientDiD`` inherits it for the
  fit-time OVERALL aggregation (the fit materializes no event-study or group
  surface), and ``EfficientDiDResults._aggregate_compute`` runs the
  same methods post-fit on a throwaway ``_EDiDKitAggregator`` host built
  from the retained :class:`~diff_diff.aggregation.AggregationKit` — which
  is what keeps ``aggregate()`` off an ``_estimator_ref``.

Two bookkeeping details: ``_aggregate_by_group`` records a per-row
``df_used`` key (the df of that row's ``safe_inference`` call), as the
event study does, so the post-fit group relay can publish exact
per-row df provenance;
``_aggregate_event_study`` counts DISTINCT cohorts in ``n_groups`` (identity
on integer panels) and warns once when fractional horizons are truncation-
bucketed (see the truncation Note in the Methodology Registry,
*EfficientDiD* section).
"""

import dataclasses
import warnings
from typing import TYPE_CHECKING, Any, Dict, Iterable, List, Optional, Set, Tuple

import numpy as np
import pandas as pd

from diff_diff._lone_clusters import LoneSide, LoneSides, sampling_levels, warn_lone_sides
from diff_diff.aggregation import balanced_cohorts
from diff_diff.efficient_did_weights import enumerate_valid_triples
from diff_diff.utils import safe_inference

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


def _label(value: Any) -> str:
    """A cohort or period as text: whole numbers in full (20200104, not 2.02001e+07)."""
    return str(int(value)) if float(value).is_integer() else str(float(value))


class LoneEstimates:
    """The estimates of a fit whose treated or comparison side is one cluster or unit.

    REGISTRY.md, "Numerical conventions (all estimators)", Note "one cluster or unit on a
    side". The panel is balanced, so units decide, not rows. The treated side of an estimate
    is all units of its cohorts. Its comparison side is the never-treated units and, under
    PT-All, also every cohort that gives a baseline (:func:`enumerate_valid_triples`), each
    on its own: the sample variance of one unit is zero, so the efficient weights load on it.
    """

    def __init__(
        self,
        unit_cohorts: np.ndarray,
        treatment_groups: List[Any],
        time_periods: List[Any],
        pt_assumption: str,
        anticipation: int,
        cluster_name: Optional[str] = None,
        cluster_indices: Optional[np.ndarray] = None,
        unit_weights: Optional[np.ndarray] = None,
        design: Optional["ResolvedSurveyDesign"] = None,
    ) -> None:
        self._cohorts = unit_cohorts
        self._base = -1 - anticipation if pt_assumption == "post" else None
        units = np.arange(len(unit_cohorts))
        # One unit in every cluster: the units say it all
        by_cluster = cluster_indices is not None and len(np.unique(cluster_indices)) < len(units)
        self._sides = LoneSides(
            unit_cohorts > 0,
            sampling_levels(
                unit=(None, units),
                cluster=(str(cluster_name), cluster_indices) if by_cluster else None,
                psu=None if design is None else design.psu,
                survey=design is not None,
            ),
            weights=unit_weights,
            design=design,
        )
        self._everywhere = np.ones(len(units), dtype=bool)
        #: The comparison side, if it is lone. It is the same for every estimate.
        self.comparison = self._side("comparison", [0])
        #: The comparison cohorts that are one cluster or unit
        self.comparison_cohorts: List[Any] = []
        if self.comparison is None and pt_assumption == "all":
            pairs = enumerate_valid_triples(
                treatment_groups[0],
                treatment_groups,
                time_periods,
                time_periods[0],
                "all",
                anticipation,
            )
            used = {g for g, _ in pairs if np.isfinite(g)}
            found = {g: self._side("comparison", [g]) for g in sorted(used)}
            alone = {g: side for g, side in found.items() if side is not None}
            if alone:
                self.comparison_cohorts = list(alone)
                names = ", ".join(_label(g) for g in self.comparison_cohorts[:5])
                if len(alone) > 5:
                    names += f" and {len(alone) - 5} more"
                self.comparison = dataclasses.replace(
                    next(iter(alone.values())), part=f"comparison cohort (cohort {names})"
                )
        self.withheld: Dict[Tuple[str, Any], LoneSide] = {}
        #: Those that had a standard error; another warning has named the others
        self.told: Dict[Tuple[str, Any], LoneSide] = {}

    def _side(self, side: str, cohorts: Iterable[Any]) -> Optional[LoneSide]:
        rows = np.isin(self._cohorts, list(cohorts))
        self._sides.check_side("it", side, rows, self._everywhere)
        return self._sides.withheld.pop("it", None)

    def treated(self, cohorts: Iterable[Any]) -> Optional[LoneSide]:
        """The treated side that these cohorts form together, if it is lone."""
        return self._side("treated", cohorts)

    def is_reference(self, g: Any, t: Any) -> bool:
        """A cell of PT-Post at its own baseline: zero by construction, not an estimate."""
        return self._base is not None and t == g + self._base

    def check(self, kind: str, key: Any, cells: Iterable[Tuple[Any, Any]]) -> None:
        """Record the estimate ("overall", "cell", "event" or "group") that averages ``cells``."""
        cohorts = {g for g, t in cells if not self.is_reference(g, t)}
        side = (self.treated(cohorts) or self.comparison) if cohorts else None
        if side is not None:
            self.withheld[(kind, key)] = side

    def withhold(self, kind: str, rows: Dict[Any, Dict[str, Any]]) -> None:
        """Set the inference of the recorded rows of this kind to NaN."""
        for (of_kind, key), side in self.withheld.items():
            if of_kind == kind:
                if np.isfinite(rows[key]["se"]):
                    self.told[(kind, key)] = side
                rows[key].update(se=np.nan, t_stat=np.nan, p_value=np.nan, conf_int=(np.nan,) * 2)
                if "df_used" in rows[key]:
                    rows[key]["df_used"] = None

    def warn(self) -> None:
        """One warning for the estimates that lost their inference."""
        names = {"overall": "the overall ATT", "event": "event time", "group": "cohort"}
        advice, side = None, self.comparison
        if side is not None and self.comparison_cohorts and side in self.told.values():
            advice = (
                " The efficient weights of pt_assumption='all' use every cohort with an untreated "
                "period after the first as a comparison for all estimates. pt_assumption='post' "
                "compares with the never-treated units only (control_group='last_cohort': together "
                "with the last cohort); there an "
                f"estimate whose treated side is a single {side.level} still has no "
                "inference."
            )
        warn_lone_sides(
            "EfficientDiD",
            self.told,
            {
                (kind, key): (
                    f"ATT(g={_label(key[0])}, t={_label(key[1])})"
                    if kind == "cell"
                    else names[kind] if key is None else f"{names[kind]} {_label(key)}"
                )
                for kind, key in self.told
            },
            advice,
        )


def sampling_blocks(
    n_units: int,
    cluster_indices: Optional[np.ndarray],
    design: Optional["ResolvedSurveyDesign"],
) -> Tuple[np.ndarray, Optional[Tuple[np.ndarray, np.ndarray]]]:
    """Per unit, a code for what is sampled as a whole: its PSU, its cluster or the unit.
    With replicate weights also the stratum of each unit as far as they name it
    (:func:`_replicate_strata`), and whether any replicate moves the unit.

    Replicate weights do not name the PSUs, but the units of a PSU (or of a group of PSUs
    that is always dropped together) have the same factor in every replicate. Units that
    no replicate moves add no variance and stay on their own.

    Under frequency weights without a PSU, a unit stands for ``design.psu_copies`` blocks.
    """
    units = np.arange(n_units)
    if design is None:
        return (units if cluster_indices is None else np.asarray(cluster_indices)), None
    if design.uses_replicate_variance:
        from diff_diff.chaisemartin_dhaultfoeuille import _replicate_group_psus

        if design.replicate_method == "Fay":
            codes = _fay_psus(design)
        else:
            rows = np.flatnonzero(design.weights > 0)
            codes = _replicate_group_psus(design, rows, units, design.weights, n_units)
        blocks = np.unique(np.where(codes >= 0, codes, n_units + units), return_inverse=True)[1]
        return blocks, (_replicate_strata(design), codes >= 0)
    if design.psu is None:
        return units, None
    strata = np.zeros(n_units) if design.strata is None else design.strata
    layout = pd.DataFrame({"stratum": strata, "psu": design.psu})
    return layout.groupby(["stratum", "psu"], sort=False).ngroup().to_numpy(), None


def _replicate_ratios(design: "ResolvedSurveyDesign") -> Tuple[np.ndarray, np.ndarray]:
    """Per unit and replicate the factor on the full weight, as in the replicate variance (0
    without a full weight), and which replicates have any weight: the others have no term."""
    from diff_diff.survey import _replicate_scale_of_weights

    assert design.replicate_weights is not None
    full = design.weights[:, None] if design.combined_weights else 1.0
    replicates = design.replicate_weights / _replicate_scale_of_weights(design)
    counted = design.weights[:, None] > 0
    ratios = np.divide(replicates, full, out=np.zeros(replicates.shape), where=counted)
    return ratios, np.asarray((design.replicate_weights > 0).any(axis=0))


def _fay_psus(design: "ResolvedSurveyDesign") -> np.ndarray:
    """Fay: a code per PSU, and -1 for units that no replicate moves.

    With rho near 1 all factors are near 1, so this compares the perturbations, which are -1
    or +1 as for BRR up to a shift of the whole replicate.
    """
    from diff_diff.chaisemartin_dhaultfoeuille import _replicate_units

    codes = np.full(len(design.weights), -1, dtype=np.int64)
    rows = np.flatnonzero(design.weights > 0)
    ratios, filled = _replicate_ratios(design)
    moves = (ratios[np.ix_(rows, np.flatnonzero(filled))] - 1.0) / (1.0 - design.fay_rho)
    if not moves.size:
        return codes
    # Units are compared within a replicate and relative to their values: start each at 1
    shifted = np.zeros((len(codes), moves.shape[1]))
    shifted[rows] = 1.0 + moves - moves.min(axis=0)
    compared = dataclasses.replace(
        design, replicate_weights=shifted, n_replicates=moves.shape[1], combined_weights=False
    )
    unit = _replicate_units(compared, rows, np.arange(len(rows)), design.weights[rows])[0]
    codes[rows] = np.where(np.ptp(moves, axis=1) > 2e-3, unit, -1)
    return codes


def _replicate_strata(design: "ResolvedSurveyDesign") -> np.ndarray:
    """The stratum of each unit. JKn: that of the replicate that leaves the unit out (the
    lowest factor; if none is below 1, the one that changes it the most). Other methods name
    no strata."""
    if design.replicate_method != "JKn":
        return np.zeros(len(design.weights), dtype=np.int64)
    assert design.replicate_strata is not None
    from diff_diff.survey import _contributing_replicates

    factor, filled = _replicate_ratios(design)
    factor[:, ~(filled & _contributing_replicates(design))] = 1.0  # no term in the variance
    lowest = factor.argmin(axis=1)
    left_out = factor[np.arange(len(factor)), lowest] < 1.0 - 1e-3
    column = np.where(left_out, lowest, np.abs(factor - 1.0).argmax(axis=1))
    return np.asarray(np.unique(design.replicate_strata, return_inverse=True)[1][column])


@dataclasses.dataclass(frozen=True)
class EstimatedWeights:
    """The cells whose efficient weights are estimated, and the t reference they need.

    A cell with one moment has weight 1 and keeps the inference of the design. See
    REGISTRY.md, EfficientDiD, Note "standard errors with estimated weights".
    """

    #: Cells (g, t) with two or more moments
    cells: Set[Tuple[Any, Any]]
    #: Cohort of each unit (0 = comparison group) and its block (:func:`sampling_blocks`)
    cohorts: np.ndarray
    blocks: np.ndarray
    #: The unit-level survey design, if any
    design: Optional["ResolvedSurveyDesign"] = None
    #: Replicate weights: stratum of each unit, and whether a replicate moves it
    replicates: Optional[Tuple[np.ndarray, np.ndarray]] = None

    @property
    def copies(self) -> Optional[np.ndarray]:
        """Blocks that each unit stands for (frequency weights without a PSU), or None."""
        return None if self.design is None else self.design.psu_copies

    def df(
        self, psi: np.ndarray, cells: Iterable[Tuple[Any, Any]], design_df: Optional[float]
    ) -> Optional[float]:
        """Welch-Satterthwaite degrees of freedom of an estimate that averages ``cells``.

        ``(sum_a v_a)**2 / sum_a (v_a**2 / (J_a - 1))``: cohort *a* has ``J_a`` blocks and
        the share ``v_a`` of the variance of ``psi`` (the influence values) in the design.
        At most the same over the strata (without strata: the number of blocks less one),
        because a block can contain several cohorts, and the df of the design.
        """
        if design_df == 0 or self.cells.isdisjoint(cells):
            return design_df
        cohort = np.unique(self.cohorts, return_inverse=True)[1]
        block = np.unique(self.blocks, return_inverse=True)[1]
        used = np.zeros((block.max() + 1, cohort.max() + 1))
        np.add.at(used, (block, cohort), psi != 0)
        first = np.unique(block, return_index=True)[1]
        # A unit with several copies is that many blocks, each with an equal part of its total
        copies = np.ones(len(first)) if self.copies is None else self.copies[first]
        if self.replicates is not None:
            stratum, moved = (x[first] for x in self.replicates)
            used[~moved] = 0
            of_cohort, of_stratum = self._replicate_shares(psi, cohort)
        else:
            stratum, scale, parts = self._taylor_shares(psi, cohort, block, first, copies)
            used[scale <= 0] = 0
            of_cohort, of_stratum = parts.sum(axis=0), np.bincount(stratum, parts.sum(axis=1))

        def satterthwaite(variances: np.ndarray, counts: np.ndarray) -> float:
            shares = np.maximum(variances, 0.0) / np.maximum(variances, 0.0).sum()
            return 1.0 / float(np.sum(shares**2 / np.maximum(counts - 1, 1)))

        if not (np.isfinite(of_cohort).all() and of_cohort.sum() > 0):
            return design_df  # no standard error either
        counts = np.bincount(stratum, copies * used.any(axis=1), minlength=len(of_stratum))
        by_cohort = satterthwaite(of_cohort, copies @ (used > 0))
        by_stratum = satterthwaite(of_stratum, counts)
        return min(by_cohort, by_stratum, np.inf if design_df is None else design_df)

    def _taylor_shares(
        self,
        psi: np.ndarray,
        cohort: np.ndarray,
        block: np.ndarray,
        first: np.ndarray,
        copies: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Per block its stratum, the scale of its square, and its part of the variance by cohort."""
        design = self.design
        totals = np.zeros((len(first), cohort.max() + 1))
        np.add.at(totals, (block, cohort), psi)
        strata = np.zeros(len(psi)) if design is None or design.strata is None else design.strata
        stratum = np.unique(strata, return_inverse=True)[1][first]
        totals /= np.maximum(copies, 1.0)[:, None]
        size = np.bincount(stratum, copies)[stratum]
        scale = size / np.maximum(size - 1.0, 1.0)
        if design is not None and design.fpc is not None:
            scale *= np.where(size > 1, 1.0 - size / design.fpc[first], 1.0)
        if design is not None and design.lonely_psu != "adjust":
            scale[size == 1] = 0.0
        sums = pd.DataFrame(totals * copies[:, None]).groupby(stratum).transform("sum").to_numpy()
        grand = copies @ totals / copies.sum()
        totals -= np.where((size > 1)[:, None], sums / np.maximum(size, 1.0)[:, None], grand)
        return stratum, scale, (copies * scale * totals.sum(axis=1))[:, None] * totals

    def _replicate_shares(
        self, psi: np.ndarray, cohort: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """The variance by cohort and by stratum, up to a common factor, from the terms of
        ``compute_replicate_if_variance``: ``scale_r * (deviation of replicate r)**2``."""
        from diff_diff.survey import _replicate_center, _replicate_term_factors

        design = self.design
        assert design is not None
        by_cohort = np.zeros((len(psi), cohort.max() + 1))
        by_cohort[np.arange(len(psi)), cohort] = psi / (np.abs(psi).max() or 1.0)
        ratios, filled = _replicate_ratios(design)
        estimates = ratios.T[filled] @ by_cohort
        center = _replicate_center(estimates, design, filled, by_cohort.sum(axis=0))
        deviations = estimates - center
        scale = np.ones(len(deviations))
        for factor in _replicate_term_factors(design, filled, design.n_replicates):
            scale = scale * (factor / (np.max(factor, initial=0.0) or 1.0))
        terms = (scale * deviations.sum(axis=1))[:, None] * deviations
        strata = np.zeros(len(terms), dtype=np.int64)
        if design.replicate_method == "JKn":
            assert design.replicate_strata is not None
            strata = np.unique(design.replicate_strata, return_inverse=True)[1][filled]
        return terms.sum(axis=0), np.bincount(strata, terms.sum(axis=1))


class _EfficientAggregationMixin:
    """EIF-based aggregation methods shared by the fit (overall) and post-fit paths.

    Not intended for standalone use.  A host class must expose exactly the
    attributes declared below — this is the ``_EDiDKitAggregator``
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
    #: None under PT-Post and for results saved before the weights counted as estimated
    _estimated_weights: Optional[EstimatedWeights] = None

    def _reference_df(self, psi: np.ndarray, cells: Iterable[Tuple[Any, Any]]) -> Optional[float]:
        """The df of the t reference for an estimate with influence values ``psi`` (None: normal)."""
        if self._estimated_weights is None:
            return self._survey_df
        return self._estimated_weights.df(psi, cells, self._survey_df)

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
        """Design-based SE of ``sum(w * eif) / sum(w)`` (Taylor linearization or replicates).

        Every weight type weights the EIF once, as the overall and event-study
        aggregates and the bootstrap do.

        Uses the pre-built unit-level ``_unit_resolved_survey`` constructed
        once in ``fit()`` (or carried by the post-fit aggregation kit),
        ensuring consistent unit-level arrays and avoiding repeated
        subsetting of panel-level survey data.
        """
        # Built once in fit() before any call lands here (see docstring).
        assert self._unit_resolved_survey is not None
        w = self._unit_resolved_survey.weights
        psi_scaled = w * eif_vals / w.sum()
        if self._unit_resolved_survey.uses_replicate_variance:
            from diff_diff.survey import compute_replicate_if_variance

            variance, n_valid = compute_replicate_if_variance(
                psi_scaled, self._unit_resolved_survey
            )
            self._note_replicate_n_valid(n_valid)
        else:
            from diff_diff.survey import compute_survey_if_variance

            variance = compute_survey_if_variance(psi_scaled, self._unit_resolved_survey)
        return float(np.sqrt(max(variance, 0.0))) if np.isfinite(variance) else np.nan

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

    @staticmethod
    def _compute_wif_contribution(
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
            survey-weighted share: IF_i(p_g) = w_i * 1{G_i=g} - pg.

        Returns
        -------
        ndarray, shape (n_units,)
            WIF contribution at O(1) scale, additive with ``agg_eif``. Exactly
            zero when a single cohort contributes.
        """
        groups = np.array([g for (g, t) in keepers])
        pg = np.array([cohort_fractions.get(g, 0.0) for (g, t) in keepers])
        wif = np.zeros(n_units)
        # One contributing cohort has share 1, whatever its size: exactly zero.
        if len(np.unique(groups[pg > 0])) < 2:
            return wif
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            # d(aggregate)/d(p_g) = (sum over the cells of g of (effect - aggregate)) / sum(pg).
            # The derivatives times the shares sum to zero, so centring drops out.
            # Relative to the effect of the largest cohort, equal effects give exactly zero.
            relative = effects - effects[np.argmax(pg)]
            deviations = (relative - pg @ relative / pg.sum()) / pg.sum()
            for g in np.unique(groups):
                wif[unit_cohorts == g] = deviations[groups == g].sum()
            return wif if unit_weights is None else wif * unit_weights

    def _aggregate_overall(
        self,
        group_time_effects: Dict[Tuple[Any, Any], Dict[str, Any]],
        eif_by_gt: Dict[Tuple[Any, Any], np.ndarray],
        n_units: int,
        cohort_fractions: Dict[float, float],
        unit_cohorts: np.ndarray,
        cluster_indices: Optional[np.ndarray] = None,
        n_clusters: Optional[int] = None,
    ) -> Tuple[float, float, Optional[float]]:
        """Compute overall ATT with WIF-adjusted SE, and the df of its t reference.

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
        keepers = [
            (g, t)
            for (g, t) in group_time_effects
            if t >= g - self.anticipation and np.isfinite(group_time_effects[(g, t)]["effect"])
        ]
        if not keepers:
            return np.nan, np.nan, self._survey_df

        # Cohort-size weights
        pg = np.array([cohort_fractions.get(g, 0.0) for (g, _) in keepers])
        total_pg = pg.sum()
        if total_pg == 0:
            return np.nan, np.nan, self._survey_df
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
            psi_total = agg_eif + wif
            se = self._eif_se(psi_total, n_units, cluster_indices, n_clusters)

        return overall_att, se, self._reference_df(psi_total, keepers)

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
        lone: Optional[LoneEstimates] = None,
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
        lone : LoneEstimates, optional
            Records the rows that rest on one cluster or unit; the caller withholds them.
        """
        # Organize by relative time. Fractional horizons truncation-bucket
        # (int() toward zero) — a lossy, documented convention that must not
        # stay invisible to the user (no-silent-failures).
        _has_fractional = False
        effects_by_e: Dict[int, List[Tuple[Tuple[Any, Any], float, float]]] = {}
        for (g, t), data in group_time_effects.items():
            if not np.isfinite(data["effect"]):
                continue
            raw_e = t - g
            e = int(raw_e)
            if raw_e != e:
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
            groups_at_e = balanced_cohorts(
                {gt: data["effect"] for gt, data in group_time_effects.items()},
                balance_e,
                time_periods,
                truncate=True,
            )
            balanced: Dict[int, List[Tuple[Tuple[Any, Any], float, float]]] = {}
            for (g, t), data in group_time_effects.items():
                if not np.isfinite(data["effect"]):
                    continue
                if g in groups_at_e:
                    e = int(t - g)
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
            if lone is not None:
                lone.check("event", e, gt_pairs)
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
                psi_total = agg_eif + wif_e
                agg_se = self._eif_se(psi_total, n_units, cluster_indices, n_clusters)

            df_used = self._reference_df(psi_total, gt_pairs)
            t_stat, p_val, ci = safe_inference(agg_eff, agg_se, alpha=self.alpha, df=df_used)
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
                "df_used": df_used,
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
        lone: Optional[LoneEstimates] = None,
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
        lone : LoneEstimates, optional
            Records the rows that rest on one cluster or unit; the caller withholds them.

        Notes
        -----
        Each row dict records ``df_used`` — the df of that row's
        ``safe_inference`` call (M-023: exact per-row df provenance for the
        post-fit group relay).  With estimated weights it differs between the
        rows (:class:`EstimatedWeights`).
        """
        result: Dict[Any, Dict[str, Any]] = {}
        for g in treatment_groups:
            g_gts = [
                (gg, t)
                for (gg, t) in group_time_effects
                if gg == g
                and t >= g - self.anticipation
                and np.isfinite(group_time_effects[(gg, t)]["effect"])
            ]
            if not g_gts:
                continue
            if lone is not None:
                lone.check("group", g, g_gts)

            effs = np.array([group_time_effects[gt]["effect"] for gt in g_gts])
            w = np.ones(len(effs)) / len(effs)
            agg_eff = float(np.sum(w * effs))

            agg_eif = np.zeros(n_units)
            for k, gt in enumerate(g_gts):
                agg_eif += w[k] * eif_by_gt[gt]
            agg_se = self._eif_se(agg_eif, n_units, cluster_indices, n_clusters)

            uw = self._unit_level_weights
            df_used = self._reference_df(agg_eif if uw is None else uw * agg_eif, g_gts)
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
