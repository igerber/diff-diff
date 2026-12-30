"""
de Chaisemartin-D'Haultfoeuille (dCDH) estimator for reversible-treatment DiD.

The dCDH estimator is the most general DiD estimator in the diff-diff library
for **non-absorbing (reversible) treatments** — treatment can switch on AND off
over time, switcher vs non-switcher comparisons are its primitive object, and it
allows dynamic (carryover) effects with explicit joiner/leaver (``DID_+`` /
``DID_-``) decomposition. ``LPDiD`` (``non_absorbing="first_entry"`` /
``"effect_stabilization"``) and ``TROP`` (``non_absorbing=True``, under a
no-dynamic-effects assumption) also accept non-absorbing treatment under stronger
assumptions. The remaining staggered estimators in the library
(``CallawaySantAnna``, ``SunAbraham``, ``ImputationDiD``, ``TwoStageDiD``,
``EfficientDiD``, ``WooldridgeDiD``) assume treatment is absorbing.

The default fit (``L_max=None``) computes the contemporaneous-switch
``DID_M`` of the AER 2020 paper. ``L_max`` adds the dynamic ``DID_l``
event study of the companion paper and ``covariates`` the covariate
adjustment, on the *same* class. Options that are not supported raise
``NotImplementedError``.

``DID_M`` averages over every switch in the panel and compares each
with groups whose treatment stays the same between the two periods, so
it assumes past treatment has no lasting effect. Switches in a period
without such controls count as zero (with a warning), which pulls
``DID_M`` toward zero, away from the average over the other switches.
``L_max >= 1`` avoids both: ``DID_l`` follows each group from its first
switch and compares it with groups that have the same first-period
treatment and have not switched yet, and leaves out switchers that have
no such control.

References
----------
- de Chaisemartin, C. & D'Haultfoeuille, X. (2020). Two-Way Fixed Effects
  Estimators with Heterogeneous Treatment Effects. *American Economic
  Review*, 110(9), 2964-2996.
- de Chaisemartin, C. & D'Haultfoeuille, X. (2022, revised July 2023).
  Difference-in-Differences Estimators of Intertemporal Treatment Effects.
  NBER Working Paper 29873. Web Appendix Section 3.7.3 contains the
  cohort-recentered plug-in variance formula implemented here.
"""

import warnings
from dataclasses import dataclass, field
from typing import Any, Dict, List, NamedTuple, Optional, Sequence, Set, Tuple, Union

import numpy as np
import pandas as pd
from scipy import sparse, stats

from diff_diff import _input_boundary
from diff_diff._base import BaseEstimator
from diff_diff._working_names import _unused_name, _unused_names
from diff_diff.chaisemartin_dhaultfoeuille_bootstrap import (
    _DELTA_CANCEL_RTOL,
    _DELTA_CANCEL_WARNING,
    ChaisemartinDHaultfoeuilleBootstrapMixin,
    _delta_horizon_ses_all_zero,
    _delta_spread_cancels,
)
from diff_diff.chaisemartin_dhaultfoeuille_results import (
    ChaisemartinDHaultfoeuilleResults,
    DCDHBootstrapResults,
)
from diff_diff.linalg import solve_ols
from diff_diff.utils import (
    ClusterArg,
    _covariate_matrix,
    _covariate_values,
    is_ordered_categorical,
    safe_inference,
    sorted_periods,
    validate_cluster,
    validate_n_bootstrap,
    without_unordered_categories,
)

__all__ = [
    "ChaisemartinDHaultfoeuille",
    "twowayfeweights",
    "TWFEWeightsResult",
]


# =============================================================================
# Public dataclass for the standalone TWFE diagnostic helper
# =============================================================================


class TWFEWeightsResult:
    """
    Lightweight container for the standalone ``twowayfeweights`` helper.

    Returned by :func:`twowayfeweights`. Mirrors the per-cell decomposition
    information that the dCDH estimator stores on its results object when
    ``twfe_diagnostic=True``, but available as a standalone function for
    users who only want the diagnostic without fitting the full estimator.

    ``weights`` holds the group and time columns plus a ``weight`` column;
    when the group or time column is itself named ``weight``, the weight
    column takes the first free name formed by appending ``_``.
    """

    __slots__ = ("weights", "fraction_negative", "sigma_fe", "beta_fe")

    def __init__(
        self,
        weights: pd.DataFrame,
        fraction_negative: float,
        sigma_fe: float,
        beta_fe: float,
    ) -> None:
        self.weights = weights
        self.fraction_negative = fraction_negative
        self.sigma_fe = sigma_fe
        self.beta_fe = beta_fe

    def __repr__(self) -> str:
        return (
            f"TWFEWeightsResult(beta_fe={self.beta_fe:.4f}, "
            f"fraction_negative={self.fraction_negative:.4f}, "
            f"sigma_fe={self.sigma_fe:.4f}, n_cells={len(self.weights)})"
        )


# =============================================================================
# Shared validation + cell aggregation helper
# =============================================================================


_CELL_NAME_BASES = ("y_gt", "d_gt", "n_gt", "w_gt", "d_min", "d_max", "_wy_sum")


def _cell_names(taken: Any) -> Dict[str, str]:
    """Column names of the aggregated ``(g, t)`` cell frame, keyed by readable name.

    Each name (``y_gt``, ``d_gt``, ``n_gt``, ``w_gt``, plus the transient
    ``d_min`` / ``d_max`` / ``_wy_sum``) is the readable one unless ``taken``
    (the group and time columns, and every column later merged into the cell
    frame such as covariates) already uses it; then it takes a free name.
    """
    return dict(zip(_CELL_NAME_BASES, _unused_names(_CELL_NAME_BASES, taken)))


def _validate_and_aggregate_to_cells(
    data: pd.DataFrame,
    outcome: str,
    group: str,
    time: str,
    treatment: str,
    weights: Optional[np.ndarray] = None,
    cell_names: Optional[Dict[str, str]] = None,
) -> pd.DataFrame:
    """
    Validate input data and aggregate to ``(g, t)`` cells per the dCDH contract.

    Used by both :meth:`ChaisemartinDHaultfoeuille.fit` and
    :func:`twowayfeweights` so the validation rules and aggregation
    behavior are identical across the two public entry points.

    The contract (matching ``REGISTRY.md`` ``## ChaisemartinDHaultfoeuille``):

    1. **Required columns** ``outcome``, ``group``, ``time``, ``treatment``
       must all be present in ``data`` (raises ``ValueError`` listing
       any missing).
    2. **Treatment** must coerce to numeric and contain no ``NaN``
       (raises ``ValueError`` — silent dropping would change cell counts
       without informing the user).
    3. **Outcome** must coerce to numeric and contain no ``NaN`` (same
       reasoning).
    4. **Treatment** must be numeric. Both binary ``{0, 1}`` and
       non-binary (ordinal or continuous) treatment are supported.
       Non-binary treatment requires ``L_max >= 1`` in ``fit()`` because
       the per-period DID path uses binary joiner/leaver categorization.
    5. **Cell aggregation** via ``groupby([group, time]).agg(...)``
       producing ``y_gt`` (cell mean of ``outcome``), ``d_gt`` (cell
       mean of ``treatment``), and ``n_gt`` (count of original
       observations in the cell).
    6. **Within-cell-varying treatment** (any cell where ``d_min !=
       d_max``) raises ``ValueError``. Treatment must be constant
       within each ``(group, time)`` cell; fuzzy DiD is deferred to a
       separate dCdH 2018 paper. Pre-aggregate your data to constant
       cell-level treatment before calling ``fit()`` or
       ``twowayfeweights()``.

    When ``weights`` is provided (survey pweights), cell means use weighted
    averages: ``y_gt = sum(w_i * y_i) / sum(w_i)``.  An additional column
    ``w_gt`` (total weight per cell) is included in the output for downstream
    IF expansion.

    Returns the aggregated cell DataFrame with columns
    ``[group, time, y_gt, d_gt, n_gt]`` (plus ``w_gt`` when weighted),
    sorted by ``[group, time]`` with a fresh index. The cell columns take
    the names in ``cell_names`` (see :func:`_cell_names`; default: names
    free against ``group`` and ``time``), so a user column named like one
    of them never collides.

    Raises
    ------
    ValueError
        On missing columns; NaN values in any of the ``group``, ``time``,
        ``treatment``, or ``outcome`` columns (``group`` and ``time`` are
        rejected pre-``groupby`` because ``groupby`` silently drops NaN
        keys, which would change the estimation sample without warning);
        non-numeric treatment / outcome that cannot be coerced via
        ``pd.to_numeric``; or within-cell-varying treatment (any
        ``(group, time)`` cell where ``d_min != d_max``, since fuzzy DiD
        is out of scope and deferred to a separate dCdH 2018 paper).
        Integer-coded non-binary treatment (the ``by_path`` /
        ``paths_of_interest`` requirement) is enforced separately at
        ``fit()`` time, not here at aggregation time — this helper
        accepts continuous ``d_gt`` cell means and lets ``fit()`` decide
        whether the integer-only contract applies.

        Under the survey-weighted path (``weights`` is not ``None``),
        zero-weight rows are pre-filtered before any NaN / coercion /
        within-cell validation per the ``SurveyDesign.subpopulation()``
        out-of-sample contract — invalid values in zero-weight rows
        therefore do NOT raise (an infinite outcome is still refused at fit
        entry, input contract IC-03). NaN / coercion / within-cell checks
        still apply to all positive-weight rows.
    """
    # 1. Required columns
    missing = [c for c in (outcome, group, time, treatment) if c not in data.columns]
    if missing:
        raise ValueError(
            f"ChaisemartinDHaultfoeuille / twowayfeweights: column(s) {missing!r} "
            f"not found in data. Required columns: outcome, group, time, treatment."
        )

    df = data.copy()
    cn = cell_names if cell_names is not None else _cell_names([group, time])

    # 1a. SurveyDesign.subpopulation() contract: zero-weight rows are
    # out-of-sample. Pre-filter them *before* any NaN/coercion validation
    # so that invalid values in excluded rows do not abort the fit.
    if weights is not None:
        weights_arr = np.asarray(weights, dtype=np.float64)
        pos_mask = weights_arr > 0
        if not pos_mask.all():
            df = df.loc[pos_mask].reset_index(drop=True)
            weights = weights_arr[pos_mask]

    # 1b. Group and time NaN checks (before groupby, which silently drops NaN keys)
    n_nan_group = int(df[group].isna().sum())
    if n_nan_group > 0:
        raise ValueError(
            f"Group column {group!r} contains {n_nan_group} NaN value(s). "
            "groupby silently drops NaN keys, which would change the "
            "estimation sample without warning. Drop or impute NaN group "
            "values before calling fit() or twowayfeweights()."
        )
    n_nan_time = int(df[time].isna().sum())
    if n_nan_time > 0:
        raise ValueError(
            f"Time column {time!r} contains {n_nan_time} NaN value(s). "
            "groupby silently drops NaN keys, which would change the "
            "estimation sample without warning. Drop or impute NaN time "
            "values before calling fit() or twowayfeweights()."
        )

    # 1c. The cells are sorted by this column: only an ordered categorical states an order.
    df = without_unordered_categories(df, time)

    # 2. Treatment numeric coercion + NaN check
    try:
        df[treatment] = pd.to_numeric(df[treatment])
    except (ValueError, TypeError) as exc:
        raise ValueError(
            f"Could not coerce treatment column {treatment!r} to numeric: {exc}"
        ) from exc
    n_nan_treat = int(df[treatment].isna().sum())
    if n_nan_treat > 0:
        raise ValueError(
            f"Treatment column {treatment!r} contains {n_nan_treat} NaN value(s). "
            "ChaisemartinDHaultfoeuille requires non-missing treatment indicators "
            "on every observation; impute or drop NaN treatment rows before fitting "
            "so the dropped count is explicit."
        )

    # 3. Outcome numeric coercion + NaN check
    try:
        df[outcome] = pd.to_numeric(df[outcome])
    except (ValueError, TypeError) as exc:
        raise ValueError(f"Could not coerce outcome column {outcome!r} to numeric: {exc}") from exc
    n_nan_outcome = int(df[outcome].isna().sum())
    if n_nan_outcome > 0:
        raise ValueError(
            f"Outcome column {outcome!r} contains {n_nan_outcome} NaN value(s). "
            "Drop or impute missing outcomes before calling fit() so the "
            "exclusion is explicit (silently averaging over present values "
            "would distort per-cell means)."
        )

    # 4. Treatment must be numeric (binary or non-binary both accepted)
    # No longer enforces {0, 1} - non-binary and continuous treatment supported.

    # 5. Cell aggregation (compute min/max for within-cell check)
    if weights is not None:
        # Survey-weighted cell aggregation (zero-weight rows already
        # filtered upstream at step 1a).
        # y_gt = sum(w_i * y_i) / sum(w_i) within each (g, t) cell.
        # Treatment is constant within cells (checked below), so the cell
        # minimum is the exact value; a mean can differ in the last bits
        # and make an unchanged dose look like a switch.
        w_col, wy_col = _unused_names(["_w_", "_wy_"], df)
        df[w_col] = weights
        df[wy_col] = weights * df[outcome].values
        g_obj = df.groupby([group, time], as_index=False, observed=True)
        cell = g_obj.agg(
            **{
                cn["_wy_sum"]: (wy_col, "sum"),
                cn["w_gt"]: (w_col, "sum"),
                cn["d_gt"]: (treatment, "min"),
                cn["d_min"]: (treatment, "min"),
                cn["d_max"]: (treatment, "max"),
                cn["n_gt"]: (treatment, "count"),
            }
        )
        cell[cn["y_gt"]] = cell[cn["_wy_sum"]] / cell[cn["w_gt"]]
        cell = cell.drop(columns=[cn["_wy_sum"]])
        # Zero-weight cells: drop entirely so downstream validators
        # (ragged-panel, baseline requirement) don't see them.
        zero_w_mask = cell[cn["w_gt"]] <= 0
        if zero_w_mask.any():
            cell = cell[~zero_w_mask].reset_index(drop=True)
        df.drop(columns=[w_col, wy_col], inplace=True)
    else:
        cell = df.groupby([group, time], as_index=False, observed=True).agg(
            **{
                cn["y_gt"]: (outcome, "mean"),
                cn["d_gt"]: (treatment, "min"),
                cn["d_min"]: (treatment, "min"),
                cn["d_max"]: (treatment, "max"),
                cn["n_gt"]: (treatment, "count"),
            }
        )

    # 6. Within-cell-varying treatment rejection.
    # All observations in a cell must have the same treatment value
    # (for both binary and non-binary treatment). Detect by checking
    # that cell min equals cell max.
    cell[cn["d_gt"]] = cell[cn["d_gt"]].astype(float)
    non_constant_mask = cell[cn["d_min"]] != cell[cn["d_max"]]
    if non_constant_mask.any():
        n_non_constant = int(non_constant_mask.sum())
        example_cells = cell.loc[
            non_constant_mask, [group, time, cn["d_gt"], cn["d_min"], cn["d_max"]]
        ].head(5)
        raise ValueError(
            f"Within-cell-varying treatment detected in {n_non_constant} "
            f"(group, time) cell(s). dCDH requires treatment to be "
            f"constant within each (group, time) cell. Cells where "
            f"d_min != d_max indicate that some units have different "
            f"treatment values. Pre-aggregate your data to constant "
            f"cell-level treatment before calling fit() or "
            f"twowayfeweights(). Fuzzy DiD is not supported. Affected cells "
            f"(first 5):\n{example_cells}"
        )
    # Drop the min/max columns; keep d_gt as float (no int cast - supports
    # ordinal and continuous treatment). w_gt retained when weighted.
    drop_cols = [cn["d_min"], cn["d_max"]]
    cell = cell.drop(columns=drop_cols)

    # Sort to ensure deterministic order in downstream operations
    cell = cell.sort_values([group, time]).reset_index(drop=True)
    return cell


def _cell_periods(column: pd.Series) -> List[Any]:
    """The periods of a cell table in calendar order, as Python scalars."""
    if is_ordered_categorical(column):
        return sorted_periods(column)
    return sorted(column.unique().tolist())


def _validate_paths_of_interest(
    paths_of_interest: Any,
) -> List[Tuple[int, ...]]:
    """Validate and canonicalize ``paths_of_interest`` to ``List[Tuple[int, ...]]``.

    Rejects non-sequence inputs, empty lists, non-tuple/list path entries,
    empty path entries, non-int elements (including ``bool`` and
    ``np.bool_``), and entries with mixed lengths. Numpy integer types
    (``np.integer``) are accepted and canonicalized to Python ``int``
    so the resulting tuples are usable as dict keys interchangeably with
    paths emitted by ``_enumerate_treatment_paths`` (which casts via
    ``int(round(float(v)))``).
    """
    if not isinstance(paths_of_interest, (list, tuple)):
        raise ValueError(
            f"paths_of_interest must be a list/tuple of int tuples, "
            f"got {type(paths_of_interest).__name__}."
        )
    if len(paths_of_interest) == 0:
        raise ValueError("paths_of_interest must be non-empty.")
    canonical: List[Tuple[int, ...]] = []
    for i, p in enumerate(paths_of_interest):
        if not isinstance(p, (list, tuple)):
            raise ValueError(
                f"paths_of_interest[{i}] must be a tuple/list of ints, " f"got {type(p).__name__}."
            )
        if len(p) == 0:
            raise ValueError(f"paths_of_interest[{i}] must be non-empty.")
        canonical_path: List[int] = []
        for j, v in enumerate(p):
            if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer)):
                raise ValueError(
                    f"paths_of_interest[{i}][{j}] must be an int, got "
                    f"{v!r} of type {type(v).__name__}."
                )
            canonical_path.append(int(v))
        canonical.append(tuple(canonical_path))
    lens = {len(p) for p in canonical}
    if len(lens) > 1:
        raise ValueError(
            f"paths_of_interest entries must all have the same length "
            f"(L_max+1); got mixed lengths {sorted(lens)}."
        )
    return canonical


# =============================================================================
# Main estimator class
# =============================================================================


def _zero_weight_rows(data: Any, survey_design: Any) -> Optional[np.ndarray]:
    """Rows a survey design gives zero weight (out of sample), or ``None``.

    The cast matches the survey resolver's (``SurveyDesign.resolve``), and the rule
    is the complement of the validator's keep rule (``weights > 0``). Anything the
    resolver would refuse gives ``None``, so the resolver still reports it.
    """
    column = getattr(survey_design, "weights", None)
    if column is None or not isinstance(data, pd.DataFrame):
        return None
    try:
        if column not in data.columns:
            return None
        weights = data[column].values.astype(np.float64)
    except (TypeError, ValueError):
        return None
    out_of_sample = ~(weights > 0)
    return out_of_sample if out_of_sample.any() else None


class ChaisemartinDHaultfoeuille(ChaisemartinDHaultfoeuilleBootstrapMixin, BaseEstimator):
    """
    de Chaisemartin-D'Haultfoeuille (dCDH) estimator.

    The most general library estimator for **reversible (non-absorbing)
    treatments** - treatment may switch on AND off over time, with explicit
    joiner/leaver (``DID_+`` / ``DID_-``) decomposition (``LPDiD`` and ``TROP``
    also support non-absorbing treatment under stronger assumptions; see their
    ``non_absorbing`` parameters). Computes the contemporaneous-switch DiD ``DID_M`` from the
    AER 2020 paper plus the full multi-horizon event study ``DID_l`` of the
    dynamic companion paper (NBER WP 29873) for ``l = 1..L_max`` via the
    ``L_max`` parameter on :meth:`fit`.

    ``DID_M`` averages over every switch in the panel and compares each
    with groups whose treatment stays the same between the two periods, so
    it assumes past treatment has no lasting effect. Switches in a period
    without such controls count as zero (with a warning), which pulls
    ``DID_M`` toward zero, away from the average over the other switches.
    ``L_max >= 1`` avoids both: ``DID_l`` follows each group from its first
    switch and compares it with groups that have the same first-period
    treatment and have not switched yet, and leaves out switchers that have
    no such control.

    Supported:

    - Headline ``DID_M`` plus multi-horizon ``DID_l`` event study
    - Joiners-only ``DID_+`` and leavers-only ``DID_-`` decompositions
    - Single-lag placebo ``DID_M^pl`` and dynamic placebos ``DID^{pl}_l``
      (computed automatically by default; gate via ``placebo=False``)
    - Analytical SE via the cohort-recentered plug-in formula from Web
      Appendix Section 3.7.3; multiplier bootstrap clustered at the group
      level by default via ``n_bootstrap``; under ``survey_design`` with
      strictly-coarser PSUs the bootstrap automatically upgrades to
      PSU-level Hall-Mammen wild clustering (see REGISTRY.md
      ``ChaisemartinDHaultfoeuille`` Note on survey + bootstrap)
    - Normalized estimator ``DID^n_l``, cost-benefit aggregate ``delta``,
      and simultaneous confidence bands (sup-t; Bonferroni with
      ``survey_design``)
    - Residualization-style covariate adjustment (``DID^X``) via
      ``covariates=``, group-specific linear trends (``DID^{fd}``) via
      ``trends_linear=True``, state-set-specific trends via
      ``trends_nonparam=``, heterogeneity testing, non-binary treatment,
      HonestDiD sensitivity integration on placebos via ``honest_did=True``
    - Per-path event-study disaggregation via ``by_path=k`` (top-k most
      common observed treatment paths within the window
      ``[F_g-1, F_g-1+L_max]``; supports binary or integer-coded discrete treatment) or via
      ``paths_of_interest=[(...), ...]`` for an explicit user-specified
      path subset (Python-only API; mutex with ``by_path=k``)
    - Survey support via ``survey_design=``: pweight with strata/PSU/FPC
      via Taylor Series Linearization (analytical) or replicate-weight
      variance (BRR/Fay/JK1/JKn/SDR)
    - TWFE decomposition diagnostic from Theorem 1 of AER 2020

    Aggregation is a post-fit step: ``results.aggregate('event_study')`` /
    ``results.aggregate('simple')``; ``fit()`` takes no aggregation
    keyword.

    Parameters
    ----------
    alpha : float, default=0.05
        Significance level for confidence intervals.
    cluster : str, None or False, optional, default=None
        ``None`` (the default) and ``False`` (an accepted explicit
        no-op - the variance is group-level by construction) both select the
        default path. User-specified clustering via this kwarg is not
        supported — a column name raises ``NotImplementedError`` at
        construction time (and the same gate fires from ``set_params``);
        other values raise the shared ``ValueError`` (labels must be ``str``).
        The effective clustering depends on how you call ``fit()``:

        - **Default (no survey_design)**: clustered at the group level
          via the cohort-recentered influence-function plug-in
          (analytical SEs) and the multiplier bootstrap.
        - **Under ``survey_design`` with auto-inject or explicit
          ``psu=group``**: PSU coincides with the group and the
          group-level and PSU-level paths are bit-identical.
        - **Under ``survey_design`` with strictly-coarser PSUs**: the
          multiplier bootstrap automatically upgrades to PSU-level
          Hall-Mammen wild clustering.

        So dCDH does NOT always cluster at the group level — see
        REGISTRY.md ``ChaisemartinDHaultfoeuille`` Notes on cluster
        contract and survey + bootstrap for the full matrix. Custom
        user-specified clustering at a coarser or finer level than the
        group is not supported.
    n_bootstrap : int, default=0
        Number of multiplier-bootstrap iterations. ``0`` (default) uses
        only the analytical SE. Set to ``999`` or higher for stable
        bootstrap inference.
    bootstrap_weights : str, default="rademacher"
        Type of multiplier-bootstrap weights: ``"rademacher"``,
        ``"mammen"``, or ``"webb"``. Ignored unless ``n_bootstrap > 0``.
    seed : int, optional
        Random seed for the multiplier bootstrap.
    placebo : bool, default=True
        If ``True`` (default), automatically compute the single-lag
        placebo ``DID_M^pl`` (AER 2020 placebo specification) on the same data.
        Set to ``False`` to skip the placebo computation for speed; the
        results object will still expose ``placebo_*`` fields, but with
        NaN values and ``placebo_available=False``.
    twfe_diagnostic : bool, default=True
        If ``True`` (default), compute the TWFE decomposition diagnostic
        from Theorem 1 of AER 2020: per-``(g, t)`` weights, fraction of
        treated cells with negative weights, and ``sigma_fe`` (the
        smallest cell-effect standard deviation that could flip the sign
        of the plain TWFE coefficient). The diagnostic answers "what
        would the plain TWFE estimator say on the data you passed in?",
        so it runs on the **FULL pre-filter cell sample** (the same
        input as the standalone :func:`twowayfeweights` function), NOT
        on the post-filter estimation sample used by ``DID_M``. When
        groups leave that sample (interior period gaps, or a covariate
        adjustment that cannot be estimated for their first-period
        treatment), the fitted ``results.twfe_*`` values describe a
        LARGER sample (pre-filter) than ``results.att`` and a
        ``UserWarning`` is emitted to make the divergence explicit.
        ``drop_larger_lower`` never causes this: it only acts on
        non-binary treatment, for which the diagnostic is skipped. See REGISTRY.md
        ``ChaisemartinDHaultfoeuille`` ``Note (TWFE diagnostic sample
        contract)`` for the full rationale.
    drop_larger_lower : bool, default=True
        If ``True`` (default), drops a group's periods from the point
        where its treatment has been both strictly above and strictly
        below its first-period value, as R ``DIDmultiplegtDYN`` does by
        default. From then on the group's effect would mix periods with
        more and with less treatment. Its earlier periods stay in the
        sample. Binary treatment can never do this, so on-off groups
        (``0 -> 1 -> 0``) are kept however often they switch; with
        non-binary treatment ``1 -> 2 -> 0`` loses its last period, and
        ``0 -> 2 -> 1`` loses nothing. A warning reports what was dropped
        (``results.n_groups_dropped_crossers`` counts the groups).
        ``False`` keeps those periods, with a warning when there are any;
        estimates for such groups can then differ from R's, which gives
        them a sign by average treatment instead of by first switch.

        A period dropped for every group no longer counts toward the
        largest ``L_max`` the panel supports. Python's other sample rules
        (such as dropping groups with interior period gaps) apply either
        way.
    by_path : int, optional, default=None
        If set to a positive integer ``k``, disaggregate the per-horizon
        event study by the observed treatment trajectory in the window
        ``[F_g - 1, F_g, ..., F_g - 1 + L_max]``, reporting ATT + SE +
        inference for the ``k`` most common observed paths (ties broken
        lexicographically on the path tuple). If ``k`` exceeds the number
        of observed paths, all paths are returned and a ``UserWarning``
        is emitted. ``None`` (the default) disables the disaggregation.

        Requires ``L_max >= 1`` (the path window depends on ``L_max``).
        A path with a period that ``drop_larger_lower`` removes is left
        out, and so are groups without an observed comparison group at
        some horizon of the path, as in R. Compatible with non-binary integer-coded
        treatment (D in Z); path tuples become integer-state tuples
        like ``(0, 2, 2, 2)``. D values must be integer-valued
        (``D == round(D)``); a ``ValueError`` is raised at fit-time on
        continuous D. Compatible with ``survey_design`` for analytical
        Binder TSL SE and replicate-weight bootstrap; per-path SE
        routes through the cell-period allocator, with non-path
        switcher-side contributions skipped (control contributions
        remain unchanged, matching the joiners/leavers IF convention).
        ``n_bootstrap > 0`` (multiplier bootstrap) under
        ``survey_design`` is not yet supported and raises
        ``NotImplementedError``. Top-k path ranking under
        ``survey_design`` remains group-cardinality-based (unweighted),
        not population-weight-based — survey weights do not affect
        which paths are selected as "top-k".

        Compatible with ``heterogeneity="<col>"`` — per-path
        heterogeneity coefficient is computed by re-running the
        Lemma 7 regression on each path-restricted switcher
        subsample. Cohort dummies absorb baseline (no R-divergence
        warning needed). Surfaces on
        ``results.path_heterogeneity_effects`` keyed
        ``{path: {l: {beta, se, t_stat, p_value, conf_int, n_obs}}}``
        and on ``to_dataframe(level="by_path")`` via ``het_*``
        columns. Mirrors R ``did_multiplegt_dyn(..., by_path,
        predict_het)`` per-by_level. Composes with ``survey_design``
        (analytical Binder TSL + replicate-weight) via the existing
        cell-period IF allocator path. Incompatible with
        ``design2`` and ``honest_did`` (each combination raises
        ``NotImplementedError`` in the current release).

        Mutually exclusive with ``paths_of_interest`` — use
        ``by_path=k`` for top-k automatic ranking by frequency, or
        ``paths_of_interest=[(...), ...]`` for an explicit user-
        specified path list. Setting both raises ``ValueError``.

        Compatible with ``controls`` (DID^X residualization) -- the
        per-baseline OLS residualization runs once on first-differenced
        ``Y`` BEFORE path enumeration, so per-path point estimates,
        bootstrap SE, per-path placebos, and per-path sup-t bands all
        consume the residualized ``Y_mat`` automatically (Frisch-
        Waugh-Lovell). Per-period effects remain unadjusted, consistent
        with the existing ``controls`` + per-period DID contract.

        **Deviation from R on multi-baseline switcher panels:** R
        ``did_multiplegt_dyn(..., by_path, controls)`` re-runs the
        per-baseline residualization on each path's restricted
        subsample (path's switchers + same-baseline not-yet-treated
        controls), so its residualization coefficients vary per path
        when switchers have different baseline values. Our global-
        residualization architecture coincides with R on single-
        baseline panels (every switcher shares the same ``D_{g,1}``)
        and per-path point estimates match exactly on the one-
        observation-per-``(g, t)`` regime (except with
        ``trends_linear``, where R's by_path leaves the first period
        out of the first stage); on multi-observation-per-
        cell panels the existing DID^X cell-weighting deviation from
        R applies (see the DID^X covariate adjustment Note in
        the Methodology Registry, *ChaisemartinDHaultfoeuille* section; independent of ``by_path``). On multi-baseline switcher panels, point estimates can
        diverge — a ``UserWarning`` is emitted at fit-time when this
        configuration is detected. SE inherits the cross-path cohort-
        sharing deviation from R documented for ``path_effects``.

        Compatible with ``trends_linear`` (DID^{fd} group-specific
        linear trends) -- first-differencing replaces ``Y`` with
        ``Z = Y_t - Y_{t-1}`` once globally before path enumeration,
        so per-path raw second-differences DID^{fd}_{path, l} surface
        on ``path_effects[path]["horizons"][l]`` automatically. Per-path
        cumulated level effects ``delta_{path, l} = sum_{l'=1..l}
        DID^{fd}_{path, l'}`` are surfaced on the new
        ``results.path_cumulated_event_study[path][l]`` field
        (mirroring the global ``linear_trends_effects`` cumulation;
        inner dict keyed by horizon directly, no ``"horizons"`` wrapper).
        Its SE comes from the summed scores of the path's horizons, as
        for the global ``linear_trends_effects``. Path
        enumeration runs on the post-first-differenced ``N_mat_fd``:
        switchers with ``F_g==2`` fail the window-eligibility check
        and are dropped from path enumeration entirely, so a path
        whose switchers all have ``F_g < 3`` is silently absent from
        ``path_effects`` (the existing global ``F_g < 3`` warning
        still fires). Per-path R parity matches R
        ``did_multiplegt_dyn(..., by_path, trends_lin)`` on per-path
        cumulated point estimates under single-baseline panels with
        sufficient pre-window depth (``F_g >= 4`` for every selected-
        path switcher). R re-runs the per-path full pipeline on each
        path's restricted subsample; same multi-baseline divergence
        pattern as ``controls`` (a ``UserWarning`` fires when switcher
        baselines take multiple values). **F_g=3 boundary-case
        divergence:** `F_g=3` switchers have only 1 valid pre-window
        Z value after first-differencing and the ``time==1`` filter,
        which causes Python's global-then-disaggregate architecture
        to diverge from R's per-path full-pipeline call (30%+ on
        point estimates observed empirically). A separate
        ``UserWarning`` fires at fit-time when the panel includes any
        `F_g=3` switchers and `by_path + trends_linear` is set, so
        practitioners hitting this boundary regime see the divergence
        flag explicitly. **Placebo under trends_linear returns RAW
        per-horizon values, not cumulated** -- there is no per-path
        placebo cumulation surface (verified empirically against R
        via the existing ``joiners_only_trends_lin`` parity scenario).

        Compatible with ``trends_nonparam`` (state-set trends) -- the
        set membership column is validated and stored once globally
        (time-invariance, NaN rejection, partition coarseness checks
        unchanged); per-path analytical SE, bootstrap SE, per-path
        placebos, and per-path sup-t bands all inherit the
        set-restricted control pool automatically through the
        ``set_ids`` parameter threaded through the per-path IF
        helpers. Per-path R parity matches R
        ``did_multiplegt_dyn(..., by_path, trends_nonparam)`` on
        per-path point estimates under single-baseline panels.

        Compatible with ``n_bootstrap > 0`` -- the top-k paths are
        enumerated once on the observed data (paths held fixed across
        bootstrap draws, matching R ``did_multiplegt_dyn(..., by_path,
        bootstrap=B)``) and bootstrap SE / percentile CI / percentile
        p-value are written to ``path_effects[path]["horizons"][l]``
        in place of the analytical fields. See REGISTRY.md for the
        full bootstrap contract.

        Compatible with ``placebo=True`` -- when both are active,
        per-path backward-horizon placebos ``DID^{pl}_{path, l}`` for
        ``l = 1..L_max`` are surfaced on
        ``results.path_placebo_event_study[path][-l]`` (negative-int
        keys mirroring ``placebo_event_study``). The same per-path SE
        convention is applied backward (joiners/leavers IF precedent;
        cohort-recentered plug-in with path-specific divisor); the
        cross-path cohort-sharing deviation from R is inherited from
        the analytical event-study path.

        With ``n_bootstrap > 0``, per-path joint sup-t simultaneous
        confidence bands are also computed across horizons
        ``1..L_max`` within each path. A path-specific critical value
        ``c_p`` (constructed from a fresh shared-weights multiplier-
        bootstrap draw per path) is surfaced at top level as
        ``results.path_sup_t_bands[path] = {"crit_value", "alpha",
        "n_bootstrap", "method", "n_valid_horizons"}``, applied
        per-horizon as ``cband_conf_int`` on
        ``path_effects[path]["horizons"][l]``, and rendered as
        ``cband_lower`` / ``cband_upper`` columns on
        ``results.to_dataframe(level="by_path")`` (mirroring the
        OVERALL ``level="event_study"`` schema). Bands cover joint
        inference WITHIN a single path across horizons; they do NOT
        provide simultaneous coverage across paths. Python-only
        library extension; R ``did_multiplegt_dyn`` provides no joint
        bands at any surface. See the ``by_path`` per-path joint sup-t
        bands Note in the Methodology Registry, *ChaisemartinDHaultfoeuille* section.

        SE convention: per-path IF parallels the joiners / leavers
        construction — the switcher-side contribution is zeroed for
        groups not in the selected path, and the cohort structure and
        control pool are unchanged. Plug-in SE uses the path-specific
        divisor ``N_l_path`` (count of path switchers eligible at horizon
        ``l``), matching how ``joiners_se`` / ``leavers_se`` use their
        respective counts as divisors. See REGISTRY.md
        ``ChaisemartinDHaultfoeuille`` ``Note`` on ``by_path`` for the
        full contract.

        Results are exposed on ``results.path_effects`` as a dict keyed
        by the path tuple, with nested ``"horizons"`` dicts per
        horizon ``l``. Also available via
        ``results.to_dataframe(level="by_path")``.
    paths_of_interest : list of tuple of int, optional, default=None
        Explicit user-specified treatment paths to disaggregate by, as
        an alternative to ``by_path=k``'s top-k automatic ranking.
        Each path tuple must have length ``L_max + 1`` and represents
        the treatment trajectory in the window
        ``[F_g - 1, F_g, ..., F_g - 1 + L_max]``, e.g.
        ``[(0, 1, 1, 1), (0, 1, 0, 0)]`` for two paths under
        ``L_max=3``. Mutually exclusive with ``by_path``; setting both
        raises ``ValueError``.

        Validation:

        - Each path element must be an ``int`` (``bool`` and
          ``np.bool_`` rejected; ``np.integer`` accepted and
          canonicalized to Python ``int``).
        - All paths must have the same length (uniformity validated
          at ``__init__``; length match against ``L_max + 1``
          validated at fit-time).
        - Empty list raises ``ValueError``.
        - Duplicate paths are deduplicated with a ``UserWarning``.
        - A path with zero observed groups in the panel that have
          comparison groups at every horizon emits a ``UserWarning``
          and is omitted from ``path_effects``.

        Compatible with non-binary integer treatment (paths can
        contain integer states like ``(0, 2, 2)``).

        Compatible with all downstream surfaces inherited by
        ``by_path``: bootstrap, per-path placebos, per-path joint
        sup-t bands, ``controls``, ``trends_linear``,
        ``trends_nonparam``, ``survey_design`` (analytical Binder
        TSL + replicate-weight; multiplier bootstrap under survey
        remains gated, same as ``by_path=k``), and ``heterogeneity``
        (per-path heterogeneity coefficient surfaces on
        ``results.path_heterogeneity_effects``). Mechanical
        extension to path enumeration; no methodology change.

        **Order semantics**: paths appear in
        ``results.path_effects`` in the user-specified order, modulo
        deduplication and unobserved-path filtering.

        **Python-only API extension; no R equivalent.** R's
        ``did_multiplegt_dyn(..., by_path=k)`` only accepts a positive
        int (top-k) or ``-1`` (all paths); there is no list-based
        path selection in R.

        Results expose the same surfaces as ``by_path``:
        ``results.path_effects`` (dict keyed by path tuple),
        ``results.path_placebo_event_study``,
        ``results.path_sup_t_bands``,
        ``results.path_cumulated_event_study`` (under
        ``trends_linear``), and the ``level="by_path"`` DataFrame.
    rank_deficient_action : str, default="warn"
        Action when an auxiliary regression cannot identify a coefficient:
        ``"warn"``, ``"error"``, or ``"silent"``. Applies to the TWFE
        decomposition diagnostic (``twfe_diagnostic=True``), the first
        stage of ``covariates`` (collinear covariates) and a
        ``heterogeneity`` covariate that does not vary within cohorts.
        Results left out because of it (a baseline whose effects need the
        coefficient) are always warned about.

    Attributes
    ----------
    results_ : ChaisemartinDHaultfoeuilleResults
        Estimation results after calling :meth:`fit`.
    is_fitted_ : bool
        Whether the model has been fitted.

    Notes
    -----
    For each dynamic horizon ``DID_l`` of a fit without covariates, trends
    or a survey design, Theorem 1 of the dynamic companion paper
    (Assumptions 3, 4 and 8-10, with the number of switchers at the horizon
    growing) gives an analytical CI whose coverage is asymptotically at
    least nominal. It is exact only if, given the treatment paths, all
    groups of a variance cohort also have the same expected score, which
    groups on different paths need not have. CIs from the covariate,
    trend and survey extensions are not covered by that statement. The ``DID_M`` CI applies the dynamic paper's plug-in
    variance at the first horizon, a library extension: the 2020 paper's
    own plug-in variance and its coverage result (Theorem S6) are for a
    different estimator of the variance (see the coverage Note in the
    Methodology Registry). Neither statement covers the ``L_max >= 2``
    headline ``delta``: its SE comes from one combined influence function
    over the horizons (so it carries their covariance), a library
    extension checked by Monte Carlo. On survey designs that place one
    group's rows in different PSUs (or give them different replicate-weight
    ratios) that SE omits covariance carried through the shared baseline
    period and can be too small; the fit warns.

    Examples
    --------
    Basic single-switch panel:

    >>> from diff_diff import ChaisemartinDHaultfoeuille
    >>> from diff_diff.prep_dgp import generate_reversible_did_data
    >>> data = generate_reversible_did_data(n_groups=80, n_periods=6, seed=42)
    >>> est = ChaisemartinDHaultfoeuille()
    >>> results = est.fit(
    ...     data, outcome="outcome", unit="group",
    ...     time="period", treatment="treatment",
    ... )
    >>> abs(results.att - 2.0) < 1.0  # close to the true effect
    True
    """

    def __init__(
        self,
        alpha: float = 0.05,
        cluster: ClusterArg = None,
        n_bootstrap: int = 0,
        bootstrap_weights: str = "rademacher",
        seed: Optional[int] = None,
        placebo: bool = True,
        twfe_diagnostic: bool = True,
        drop_larger_lower: bool = True,
        by_path: Optional[int] = None,
        paths_of_interest: Optional[Sequence[Sequence[int]]] = None,
        rank_deficient_action: str = "warn",
    ) -> None:
        # Parameter validation
        if rank_deficient_action not in ("warn", "error", "silent"):
            raise ValueError(
                f"rank_deficient_action must be 'warn', 'error', or 'silent', "
                f"got '{rank_deficient_action}'"
            )
        if bootstrap_weights not in ("rademacher", "mammen", "webb"):
            raise ValueError(
                f"bootstrap_weights must be 'rademacher', 'mammen', or 'webb', "
                f"got '{bootstrap_weights}'"
            )
        if not 0.0 < alpha < 1.0:
            raise ValueError(f"alpha must be in (0, 1), got {alpha}")
        # Shared type guard (rejects bool/float, floor stays 0).
        validate_n_bootstrap(n_bootstrap)
        if by_path is not None:
            if isinstance(by_path, bool) or not isinstance(by_path, int):
                raise ValueError(
                    f"by_path must be None or a positive int, got "
                    f"{by_path!r} of type {type(by_path).__name__}."
                )
            if by_path <= 0:
                raise ValueError(
                    f"by_path must be a positive int (top-k most common paths), "
                    f"got {by_path}. Use by_path=None to disable, or "
                    f"paths_of_interest for explicit path selection."
                )
        if paths_of_interest is not None:
            paths_of_interest = _validate_paths_of_interest(paths_of_interest)
        if by_path is not None and paths_of_interest is not None:
            raise ValueError(
                "by_path and paths_of_interest are mutually exclusive. "
                "Use by_path=k for top-k automatic ranking, OR "
                "paths_of_interest=[(...), ...] for explicit user-"
                "specified paths. Set one and leave the other as None."
            )
        # Shared cluster contract first ([M-155]): True / non-str labels raise the
        # shared ValueError; False is an accepted explicit no-op ([M-080] category
        # b: the variance is unit-level by construction); a column name is
        # the unsupported custom clustering below.
        cluster = validate_cluster(cluster)
        if cluster is not None and cluster is not False:
            raise NotImplementedError(
                f"cluster={cluster!r}: user-specified clustering is not "
                f"supported in ChaisemartinDHaultfoeuille. dCDH clusters at "
                f"the group level by default via the cohort-recentered "
                f"influence-function plug-in (analytical SEs) and the "
                f"multiplier bootstrap. Under survey_design with strictly-"
                f"coarser PSUs, bootstrap clustering automatically upgrades "
                f"to PSU-level Hall-Mammen wild. To use the default path, "
                f"pass cluster=None (the default) or cluster=False (an accepted "
                f"no-op: the variance is unit-level by construction). "
                f"See REGISTRY.md ChaisemartinDHaultfoeuille section "
                f"for the full contract."
            )

        self.alpha = alpha
        self.cluster = cluster
        self.n_bootstrap = n_bootstrap
        self.bootstrap_weights = bootstrap_weights
        self.seed = seed
        self.placebo = placebo
        self.twfe_diagnostic = twfe_diagnostic
        self.drop_larger_lower = drop_larger_lower
        self.by_path = by_path
        self.paths_of_interest = paths_of_interest
        self.rank_deficient_action = rank_deficient_action

        self.is_fitted_ = False
        self.results_: Optional[ChaisemartinDHaultfoeuilleResults] = None

    # ------------------------------------------------------------------
    # sklearn-style parameter introspection
    # ------------------------------------------------------------------

    # get_params/set_params come from BaseEstimator.

    def _validate_invariants(self) -> None:
        """Run the post-mutation validation rules. Mirrors `__init__`."""
        # Re-run __init__ validation rules so the post-set state is valid.
        if self.rank_deficient_action not in ("warn", "error", "silent"):
            raise ValueError(
                f"rank_deficient_action must be 'warn', 'error', or 'silent', "
                f"got '{self.rank_deficient_action}'"
            )
        if self.bootstrap_weights not in ("rademacher", "mammen", "webb"):
            raise ValueError(
                f"bootstrap_weights must be 'rademacher', 'mammen', or 'webb', "
                f"got '{self.bootstrap_weights}'"
            )
        if not 0.0 < self.alpha < 1.0:
            raise ValueError(f"alpha must be in (0, 1), got {self.alpha}")
        # Shared type guard (kept aligned with __init__ so the two sites
        # cannot drift).
        validate_n_bootstrap(self.n_bootstrap)
        if self.by_path is not None:
            if isinstance(self.by_path, bool) or not isinstance(self.by_path, int):
                raise ValueError(
                    f"by_path must be None or a positive int, got "
                    f"{self.by_path!r} of type {type(self.by_path).__name__}."
                )
            if self.by_path <= 0:
                raise ValueError(
                    f"by_path must be a positive int (top-k most common paths), "
                    f"got {self.by_path}. Use by_path=None to disable, or "
                    f"paths_of_interest for explicit path selection."
                )
        if self.paths_of_interest is not None:
            self.paths_of_interest = _validate_paths_of_interest(self.paths_of_interest)
        if self.by_path is not None and self.paths_of_interest is not None:
            raise ValueError(
                "by_path and paths_of_interest are mutually exclusive. "
                "Use by_path=k for top-k automatic ranking, OR "
                "paths_of_interest=[(...), ...] for explicit user-"
                "specified paths. Set one and leave the other as None."
            )
        validate_cluster(self.cluster)
        if self.cluster is not None and self.cluster is not False:
            raise NotImplementedError(
                f"cluster={self.cluster!r}: user-specified clustering is "
                f"not supported in ChaisemartinDHaultfoeuille. dCDH clusters "
                f"at the group level by default; under survey_design with "
                f"strictly-coarser PSUs the bootstrap automatically upgrades "
                f"to PSU-level Hall-Mammen wild clustering. Pass cluster=None "
                f"(the default) or cluster=False (accepted no-op) to use this "
                f"path. See REGISTRY.md "
                f"ChaisemartinDHaultfoeuille section for the full contract."
            )

    # ------------------------------------------------------------------
    # fit
    # ------------------------------------------------------------------

    def fit(
        self,
        data: pd.DataFrame,
        outcome: str,
        unit: str,
        time: str,
        treatment: str,
        # ---------- forward-compat parameters ----------
        L_max: Optional[int] = None,
        covariates: Optional[List[str]] = None,
        trends_linear: Optional[bool] = None,
        trends_nonparam: Optional[Any] = None,
        honest_did: bool = False,
        # ---------- Phase 3 extensions ----------
        heterogeneity: Optional[str] = None,
        design2: bool = False,
        # ---------- deferred (separate effort) ----------
        survey_design: Any = None,
    ) -> ChaisemartinDHaultfoeuilleResults:
        """
        Fit the dCDH estimator on individual-level panel data.

        Parameters
        ----------
        data : pd.DataFrame
            Individual-level panel. Must contain columns for ``outcome``,
            ``unit``, ``time``, and ``treatment``. The estimator
            internally aggregates to ``(unit, time)`` cells.
        outcome : str
            Outcome variable column name.
        unit : str
            Unit identifier column name (the R ``DIDmultiplegt`` "group").
            Treatment must be constant within each ``(unit, time)`` cell;
            ``ValueError`` is raised when treatment values differ within a
            cell after grouping (a fuzzy design, which is not supported).
            Rows with zero survey weight are excluded before this check.
            A constant non-binary dose (e.g. ``0.5``) is allowed; see
            ``treatment``.
        time : str
            Time period column name. Must be sortable. Periods are ordered by
            value; an ordered categorical states the order itself.
        treatment : str
            Per-observation treatment column. Must be numeric and constant
            within each ``(unit, time)`` cell. Both binary ``{0, 1}`` and
            non-binary (ordinal or continuous) treatment are supported.
            Non-binary treatment requires ``L_max >= 1``.
        L_max : int, optional
            Maximum event-study horizon. When set, computes ``DID_l``
            for ``l = 1, ..., L_max`` using the per-group building block
            from Equation 3 of the dynamic companion paper. When
            ``None`` (default), only the ``l = 1`` contemporaneous-
            switch estimator ``DID_M`` is computed.
            ``DID_M`` assumes past treatment has no lasting effect, see
            the class docstring.
            Must be a positive integer not exceeding the number of
            post-baseline periods in the panel. A period that
            ``drop_larger_lower`` removes for every group does not count.
        covariates : list of str, optional
            Column names for covariate adjustment via residualization-style
            ``DID^X`` (Web Appendix Section 1.2). Requires ``L_max >= 1``.
            One ``theta_hat`` per baseline treatment value, estimated by
            OLS on not-yet-treated observations, with the trends that
            ``trends_linear`` / ``trends_nonparam`` allow for. A baseline
            whose effects depend on a coefficient that these observations
            do not identify is excluded with a warning (``ValueError``
            when none is left). A difference below about 1e-6 of the
            covariate's variation, or below the rounding error of its
            stored values, counts as zero in this check, so an effect that
            rests on one is still reported (see the DID^X Note of the
            Methodology Registry). NOT doubly-robust.
        trends_linear : bool, optional
            If ``True``, estimate group-specific linear trends via
            ``DID^{fd}`` (Web Appendix Section 1.3, Lemma 6). Requires
            ``L_max >= 1`` and at least 3 time periods. A value other
            than a (NumPy) bool or ``None`` raises ``ValueError``.
        trends_nonparam : str, optional
            Column name for state-set membership. Restricts the control
            pool to groups in the same set (Web Appendix Section 1.4).
            Requires ``L_max >= 1`` and time-invariant values per group.
            The variance cohorts then include the set, with a small-sample
            factor for the number of groups (in survey fits, the factor of
            every fit, see ``survey_design``); a group whose cohort has no
            other group in its set, or lies in one PSU there, is centered on
            that cohort's mean over all sets (see the state-set variance Note
            of the Methodology Registry). This rule is the library's, not the
            paper's.
            ``DID_M``, ``DID_+`` and ``DID_-`` (with this option, on
            ``bootstrap_results`` and in ``per_period_effects``) ignore the
            sets: different set trends can bias them, and their intervals do
            not account for it. Use the event study (``DID_1`` and later
            horizons) instead.
        honest_did : bool, default=False
            Run HonestDiD sensitivity analysis (Rambachan & Roth 2023) on
            the placebo + event study surface. Requires ``L_max >= 1``.
            Default: relative magnitudes (DeltaRM, Mbar=1.0), targeting
            the equal-weight average over all post-treatment horizons
            (``l_vec=None``). Results stored on
            ``results.honest_did_results``; ``None`` with a warning if
            the solver fails. For custom parameters (e.g., targeting
            the on-impact effect only via ``l_vec``), call
            ``compute_honest_did(results, ...)`` post-hoc instead.
        heterogeneity : str, optional
            Column name for a time-invariant covariate to test for
            heterogeneous effects (Web Appendix Section 1.5, Lemma 7).
            Per-horizon OLS regressions are computed for forward
            horizons (1..L_max), and ALSO for backward (placebo)
            horizons (-1..-L_max) when ``placebo=True`` is set
            (per-path placebo heterogeneity matches R
            ``did_multiplegt_dyn(by_path, predict_het, placebo)``).
            Joint Wald F-test across rows is NOT computed
            (per-horizon inference only). Only differences between
            switchers of the same cohort (first-period treatment, date
            and direction of the first switch) identify the coefficient;
            it is NaN, with a warning, where there are none, and its
            inference is NaN, with a warning, where one switcher alone
            identifies it (no other group differs from its cohort), or under
            ``survey_design`` the switchers of one PSU (with replicate
            weights, those with the same replicate factors).
            Switchers
            without an observed comparison group at the horizon (for a
            placebo lag, at the mirrored horizon) are left out, as in R.
            Cannot be combined with
            ``covariates``, ``trends_linear``, or ``trends_nonparam``.
            Requires ``L_max >= 1``. Under ``by_path`` /
            ``paths_of_interest``, per-path heterogeneity coefficients
            also surface on ``results.path_heterogeneity_effects`` and
            on ``to_dataframe(level="by_path")`` via ``het_*`` columns
            (positive AND negative-horizon rows populated when
            ``placebo=True``). Under ``survey_design``, backward-
            horizon (placebo) heterogeneity is NOT computed (the pre-
            period Binder TSL cell allocator is not derived); a
            ``UserWarning`` fires at fit-time
            and forward-horizon heterogeneity continues to compute
            normally.
        design2 : bool, default=False
            If ``True``, identify and report switch-in/switch-out
            (Design-2) groups: those with exactly two treatment changes,
            up then down. Convenience wrapper (descriptive summary, not
            full paper re-estimation). Reads each group's whole treatment
            path, so ``drop_larger_lower`` does not affect it.
        survey_design : SurveyDesign, optional
            Survey design specification for design-based inference.
            Supports ``weight_type='pweight'`` with two variance paths:
            (1) Taylor Series Linearization using strata / PSU / FPC
            (analytical) via the **cell-period IF allocator** that
            attributes per-``(g, t)``-cell mass and aggregates through
            Binder (1983), and (2) replicate-weight variance using
            BRR / Fay / JK1 / JKn / SDR methods (analytical, closed-
            form). Survey weights produce weighted cell means for the
            point estimate. Under a survey design without an explicit
            ``psu``, ``fit()`` auto-injects ``psu=<group_col>`` as a
            safe default (the group is the effective sampling unit).
            On every route, bootstrap included, the variance of each effect
            is corrected for the cohort means estimated from few PSUs, and
            p-values and intervals use the t distribution with the
            Satterthwaite degrees of freedom of that effect. When more than
            20% of its variance comes from cohorts that lie in a single PSU,
            its standard error and inference are NaN, with a warning.
            **Strata and PSU may vary across cells of a group** but
            must be constant within each ``(g, t)`` cell (trivially
            true in one-obs-per-cell panels; enforced otherwise with
            ``ValueError``). Three supported combinations under the
            auto-injected ``psu=<group_col>``:
            (1) strata constant within group (any ``nest`` flag works);
            (2) strata vary within group **and** ``nest=True`` — the
            resolver re-labels the synthesized ``psu`` uniquely within
            strata; (3) strata vary within group **and** ``nest=False``
            — rejected up front with a targeted ``ValueError``; pass
            ``SurveyDesign(..., nest=True)`` or an explicit
            ``psu=<col>`` with globally-unique labels instead. When ``n_bootstrap > 0`` and a survey
            design is supplied, the multiplier bootstrap operates at
            the PSU level (Hall-Mammen wild PSU bootstrap) — under the
            default auto-inject this collapses to a group-level
            clustered bootstrap. Under within-group-varying PSU the
            bootstrap uses a cell-level wild PSU allocator — a group
            contributing cells to multiple PSUs receives independent
            multiplier draws per PSU (see the Survey + bootstrap
            contract Note in REGISTRY.md). **Scope note (terminal
            missingness under any cell-period-allocator path):** on
            panels where a terminally-missing group is in a cohort
            whose other groups still contribute at the missing
            period, every survey variance path that uses the cell-
            period allocator raises a targeted ``ValueError``:
            Binder TSL with within-group-varying PSU, Rao-Wu
            replicate-weight ATT (which always uses the cell
            allocator), and the cell-level wild PSU bootstrap.
            Cohort-recentering leaks centered IF mass onto cells
            with no positive-weight obs, which the cell-period
            allocator cannot allocate to any observation or PSU.
            Pre-process the panel (drop late-exit groups or trim to
            a balanced sub-panel), or — for Binder TSL only — use
            an explicit ``psu=<group_col>`` so the analytical path
            routes through the legacy group-level allocator.
            Replicate ATT and within-group-varying-PSU bootstrap
            have no such allocator fallback. Periods removed by
            ``drop_larger_lower`` do not raise: their rows are still in
            the data, and the allocator places the recentered mass on
            them. **Replicate weights with ``n_bootstrap > 0``
            raises ``NotImplementedError``** (replicate variance is
            closed-form; bootstrap would double-count variance). See
            REGISTRY.md ``ChaisemartinDHaultfoeuille`` Notes for the
            full contract.

        Returns
        -------
        ChaisemartinDHaultfoeuilleResults

        Raises
        ------
        ValueError
            If required columns are missing, treatment is not binary, or
            the panel has too few groups / periods.
        NotImplementedError
            If any forward-compat parameter is set to a non-default
            value, with a clear pointer to the relevant ROADMAP phase.
        """
        # Body-local names (the paper's "group"/"controls" vocabulary); the
        # public parameters are unit/covariates.
        group = unit
        controls = covariates
        # Fit-time re-check of the shared cluster contract ([M-155]; the
        # custom-clustering NotImplementedError lives in __init__).
        validate_cluster(self.cluster)
        # ------------------------------------------------------------------
        # Step 1: Column validation
        # ------------------------------------------------------------------
        # Input contract (docs/input-contract.md): one shared entry check.
        # A zero-weight row is out of sample under SurveyDesign.subpopulation(), so
        # a missing outcome there is not refused (an infinite one still is).
        data = _input_boundary.check_inputs(
            data,
            owner=type(self).__name__,
            outcome=outcome,
            out_of_sample=_zero_weight_rows(data, survey_design),
            key_columns=(group, time),
            unit=group,
            covariates=covariates,
        )

        required_cols = [outcome, group, time, treatment]
        missing = [c for c in required_cols if c not in data.columns]
        if missing:
            raise ValueError(f"Missing columns: {missing}")

        # ------------------------------------------------------------------
        # Step 2: Forward-compat gates
        # ------------------------------------------------------------------
        # Aggregation is a post-fit step (results.aggregate('event_study') /
        # results.aggregate('simple')); fit() takes no aggregation keyword.
        if trends_linear is not None and not isinstance(trends_linear, (bool, np.bool_)):
            raise ValueError(f"trends_linear must be True, False or None; got {trends_linear!r}.")
        _is_trends_linear = bool(trends_linear)
        _check_forward_compat_gates(
            L_max=L_max,
            controls=controls,
            trends_linear=trends_linear,
            trends_nonparam=trends_nonparam,
            honest_did=honest_did,
        )

        # ------------------------------------------------------------------
        # Step 3: Survey resolution
        # ------------------------------------------------------------------
        from diff_diff.survey import _resolve_survey_for_fit

        resolved_survey, survey_weights, _, survey_metadata = _resolve_survey_for_fit(
            survey_design, data, "analytical"
        )

        # dCDH contract: the group is the effective sampling unit for
        # the TSL IF expansion psi_i = U[g] * (w_i / W_g). When the user
        # passed a SurveyDesign without an explicit PSU,
        # compute_survey_if_variance() would fall back to per-observation
        # PSUs — which contradicts the per-group structure the IF
        # expansion assumes and inflates df_survey. Auto-inject
        # `psu=<group>` and re-resolve so downstream variance, df_survey,
        # and HonestDiD critical values match the documented contract.
        # Strata / FPC / weight_type / nest are preserved.
        # Skipped for replicate-weight designs — they're rejected below.
        if (
            resolved_survey is not None
            and resolved_survey.psu is None
            and (
                resolved_survey.replicate_weights is None
                or resolved_survey.replicate_weights.shape[1] == 0
            )
        ):
            # Pre-auto-inject contract check: the auto-inject path
            # synthesizes ``psu=<group>`` and preserves the user's
            # ``nest`` flag. Under ``nest=False`` (the default), the
            # survey resolver requires globally-unique PSU labels when
            # strata are present; if strata varies within group, the
            # synthesized PSU column reuses group labels across strata
            # and trips the cross-stratum PSU uniqueness check at
            # resolution time. Under ``nest=True`` the resolver
            # re-labels ``(stratum, psu)`` uniquely within strata
            # (``diff_diff/survey.py:299-302``), so varying strata is
            # fine — let the auto-inject proceed. Only the
            # ``nest=False`` + varying-strata + omitted-psu triple
            # warrants an up-front targeted error.
            if resolved_survey.strata is not None and not getattr(survey_design, "nest", False):
                _strata_varies_pre, _ = _strata_psu_vary_within_group(
                    resolved_survey,
                    data,
                    group,
                    survey_weights,
                )
                if _strata_varies_pre:
                    raise ValueError(
                        "ChaisemartinDHaultfoeuille survey support: "
                        "strata that vary across cells of the same "
                        "group require either an explicit "
                        "`psu=<col>` (any column whose labels are "
                        "globally unique within strata) or the "
                        "original `SurveyDesign(..., nest=True)` "
                        "flag so the auto-injected `psu=<group>` is "
                        "re-labeled uniquely within strata by the "
                        "resolver. The default `nest=False` auto-"
                        "inject path reuses group labels across "
                        "strata and trips the cross-stratum PSU "
                        "uniqueness check in survey resolution. "
                        "Either (a) set strata constant within each "
                        "group, (b) pass `SurveyDesign(..., "
                        "nest=True)`, or (c) pass an explicit "
                        "`psu=<col>` with globally-unique labels."
                    )

            from diff_diff.survey import SurveyDesign as _SurveyDesign

            # Build a synthesized PSU column on a private copy of data
            # so the caller's DataFrame is untouched. Valid group values
            # flow through as their own PSU label; NaN/invalid group
            # values on zero-weight rows (SurveyDesign.subpopulation()
            # excluded rows) are replaced with a single shared dummy
            # label so the PSU resolver accepts them. Zero-weight rows
            # contribute psi_i = 0 to the variance; keeping them in the
            # resolved design preserves the full-design df_survey
            # contract (n_psu / n_strata reflect the full sample, not
            # the positive-weight subset).
            psu_col_name = _unused_name("__dcdh_eff_psu__", data)
            synth_data = data.copy()
            synth_psu = synth_data[group].copy()
            try:
                invalid_mask = synth_psu.isna().to_numpy()
            except (AttributeError, TypeError):
                invalid_mask = np.zeros(len(synth_psu), dtype=bool)
            if invalid_mask.any():
                synth_psu = synth_psu.astype(object)
                synth_psu.loc[invalid_mask] = "__dcdh_excluded_null_psu__"
            synth_data[psu_col_name] = synth_psu

            eff_design = _SurveyDesign(
                weights=survey_design.weights,
                strata=survey_design.strata,
                psu=psu_col_name,
                fpc=getattr(survey_design, "fpc", None),
                weight_type=getattr(survey_design, "weight_type", "pweight"),
                nest=getattr(survey_design, "nest", False),
                lonely_psu=getattr(survey_design, "lonely_psu", "remove"),
            )
            resolved_survey, survey_weights, _, survey_metadata = _resolve_survey_for_fit(
                eff_design, synth_data, "analytical"
            )

        if resolved_survey is not None:
            if resolved_survey.weight_type != "pweight":
                raise ValueError(
                    f"ChaisemartinDHaultfoeuille survey support requires "
                    f"weight_type='pweight', got '{resolved_survey.weight_type}'. "
                    f"The survey IF variance math assumes probability weights."
                )
            # Replicate-weight designs (BRR/Fay/JK1/JKn/SDR) are supported
            # for analytical variance via compute_replicate_if_variance()
            # at each IF site (see _survey_se_from_group_if). The combination
            # of replicate weights and n_bootstrap > 0 is rejected inside
            # the bootstrap entry block (replicate variance is closed-form;
            # bootstrap would double-count variance). Matches library
            # precedent: efficient_did.py:989, staggered.py:1869,
            # two_stage.py:251-253.

            # Cell-period IF allocator contract: strata and PSU must be
            # constant within each (g, t) cell, a strict relaxation of
            # the previous within-group constancy rule. Both the
            # analytical TSL path and the PSU-level wild bootstrap now
            # honor within-group-varying PSU via the cell-period
            # allocator (the bootstrap dispatcher routes PSU-within-
            # group-constant regimes through the legacy group-level
            # path for bit-identity with prior releases).
            _validate_cell_constant_strata_psu(
                resolved_survey,
                data,
                group,
                time,
                survey_weights,
            )

        # ------------------------------------------------------------------
        # by_path / paths_of_interest preconditions and Phase 3
        # compatibility gates
        # ------------------------------------------------------------------
        if self.by_path is not None or self.paths_of_interest is not None:
            if L_max is None:
                raise ValueError(
                    "by_path / paths_of_interest requires L_max >= 1. "
                    "The path window spans [F_g - 1, F_g - 1 + L_max] "
                    "and therefore depends on the event-study horizon. "
                    "Set L_max when calling fit()."
                )
            if self.paths_of_interest is not None:
                expected_len = L_max + 1
                for p in self.paths_of_interest:
                    if len(p) != expected_len:
                        raise ValueError(
                            f"paths_of_interest entries must have "
                            f"length L_max+1={expected_len} (window "
                            f"[F_g-1, ..., F_g-1+L_max]); got path "
                            f"{p!r} of length {len(p)}."
                        )
            if design2:
                raise NotImplementedError(
                    "by_path / paths_of_interest combined with design2 " "is not supported."
                )
            if honest_did:
                raise NotImplementedError(
                    "by_path / paths_of_interest combined with honest_did "
                    "(HonestDiD sensitivity analysis) is not supported."
                )
            if survey_design is not None and self.n_bootstrap > 0:
                raise NotImplementedError(
                    "by_path / paths_of_interest combined with both "
                    "survey_design and n_bootstrap>0 (multiplier "
                    "bootstrap) is not yet supported (the survey-aware "
                    "perturbation pivot for path-restricted IFs has "
                    "not been derived). Use n_bootstrap=0 for "
                    "analytical Binder TSL SE under survey_design, or "
                    "use replicate weights "
                    "(SurveyDesign(..., replicate_weights=...)) for "
                    "design-based bootstrap variance."
                )

        # ------------------------------------------------------------------
        # Step 4-5: Validate input + aggregate to (g, t) cells via the
        # shared helper used by both fit() and twowayfeweights(). The
        # helper enforces NaN/binary/within-cell-rounding rules from
        # REGISTRY.md and returns a sorted cell DataFrame with columns
        # [group, time, y_gt, d_gt, n_gt].
        # ------------------------------------------------------------------
        # Cell columns take names free against the group/time keys and the
        # covariates (whose cell means join the cell frame in Step 4b).
        cn = _cell_names([group, time, *(controls or [])])
        cell = _validate_and_aggregate_to_cells(
            data=data,
            outcome=outcome,
            group=group,
            time=time,
            treatment=treatment,
            weights=survey_weights,
            cell_names=cn,
        )

        # Retain observation-level survey info for IF expansion (Step 3
        # of survey integration: group-level IF → observation-level psi).
        # `time_ids` is per-row; `periods` (the sorted column index used
        # by the pivoted U_per_period matrices) is populated below once
        # it's known. Together they enable cell-level IF expansion
        # psi_i = U[g_i, t_i] * (w_i / W_{g_i, t_i}) under the cell-
        # period allocator (REGISTRY.md survey IF expansion contract).
        _obs_survey_info = None
        if resolved_survey is not None:
            _obs_survey_info = {
                "group_ids": data[group].values,
                # to_numpy keeps the time zone of aware dates; .values drops it.
                "time_ids": data[time].to_numpy(),
                "weights": survey_weights,
                "resolved": resolved_survey,
                "periods": None,
            }

        # Replicate-weight variance tracker: each _compute_se call under
        # a replicate design returns n_valid (number of replicate columns
        # that produced a finite estimate). The effective df_survey is
        # min(design df, min(n_valid) - 1) across all IF sites - the
        # library-wide cap (`survey.cap_replicate_df`), applied here as ONE
        # global minimum (see `_effective_df_survey`). Under TSL (analytical),
        # _compute_se returns None for n_valid and df_survey falls through
        # to resolved_survey.df_survey (= n_psu - n_strata).
        _replicate_n_valid_list: List[int] = []

        # ------------------------------------------------------------------
        # Step 4b: Covariate aggregation (DID^X, Web Appendix Section 1.2)
        # ------------------------------------------------------------------
        if controls is not None:
            if not controls:
                raise ValueError(
                    "covariates must be a non-empty list of column names, "
                    "got an empty list. Pass covariates=None to disable "
                    "covariate adjustment."
                )
            if L_max is None:
                raise ValueError(
                    "Covariate adjustment (DID^X) requires L_max >= 1. The "
                    "per-period DID path does not support covariate "
                    "residualization. Set L_max to use the per-group "
                    "DID_{g,l} path with covariate adjustment."
                )
            missing_controls = [c for c in controls if c not in data.columns]
            if missing_controls:
                raise ValueError(
                    f"Covariate column(s) {missing_controls!r} not found in "
                    f"data. Available columns: {list(data.columns)}"
                )
            # SurveyDesign.subpopulation() contract: zero-weight rows are
            # out-of-sample. Scope BOTH validation and aggregation to the
            # positive-weight subset so excluded rows with missing/invalid
            # covariates do not abort the fit and cell aggregation aligns
            # with the effective sample used by _validate_and_aggregate_to_cells.
            if survey_weights is not None:
                pos_mask_ctrl = np.asarray(survey_weights) > 0
                data_eff = data.loc[pos_mask_ctrl]
                survey_weights_eff = np.asarray(survey_weights)[pos_mask_ctrl]
            else:
                data_eff = data
                survey_weights_eff = None
            data_controls = data_eff[controls].copy()
            for c in controls:
                # Counted before the conversion to numbers, which reads a
                # missing datetime (NaT) as a finite integer.
                n_nan = int(data_controls[c].isna().sum())
                try:
                    data_controls[c] = pd.to_numeric(data_controls[c])
                except (ValueError, TypeError) as exc:
                    raise ValueError(
                        f"Could not coerce control column {c!r} to numeric: {exc}"
                    ) from exc
                # The values the cell means read: NumPy storage (complex
                # included) as stored, any other storage as float64. NaN is
                # counted there too, since an Arrow column can hold NaN as a
                # value that pandas does not count as missing.
                ctrl_vals = data_controls[c].to_numpy()
                if ctrl_vals.dtype.kind not in "biufc":
                    converted = _covariate_values(data_controls[c])
                    ctrl_vals = (
                        converted
                        if converted is not None
                        else data_controls[c].to_numpy(dtype=np.float64)
                    )
                n_nan = max(n_nan, int(np.isnan(ctrl_vals).sum()))
                if n_nan > 0:
                    raise ValueError(
                        f"Control column {c!r} contains {n_nan} NaN value(s). "
                        "Drop or impute missing covariates before fitting."
                    )
                n_inf = int(np.isinf(ctrl_vals).sum())
                if n_inf > 0:
                    raise ValueError(
                        f"Control column {c!r} contains {n_inf} Inf value(s). "
                        "Remove or replace non-finite covariates before fitting."
                    )
            # Aggregate covariates to cell means (same groupby as treatment/outcome).
            # Build x_agg_input from the same effective-sample frame so rows
            # align with data_controls.
            x_agg_input = data_eff[[group, time]].copy()
            # The cell means live in working columns: a control can also be the
            # group or time column, and its float64 values must not replace the
            # merge key (float64 merges labels above 2**53).
            x_cols = _unused_names([f"_x_{c}" for c in controls], [*cell.columns, *controls])
            # float64 whatever each control's storage (bool next to float,
            # nullable or Arrow-backed columns), so the cell means below are numeric.
            x_agg_input[x_cols] = _covariate_matrix(data_controls[controls])
            if survey_weights_eff is not None:
                # Survey-weighted covariate cell means: sum(w*x)/sum(w)
                xw_col, *wx_cols = _unused_names(
                    ["_w_"] + [f"_wx_{c}" for c in controls], x_agg_input
                )
                x_agg_input[xw_col] = survey_weights_eff
                for xc, wc in zip(x_cols, wx_cols):
                    x_agg_input[wc] = survey_weights_eff * x_agg_input[xc].values
                g_agg = x_agg_input.groupby([group, time], as_index=False, observed=True).agg(
                    {**{wc: "sum" for wc in wx_cols}, xw_col: "sum"}
                )
                for xc, wc in zip(x_cols, wx_cols):
                    w_safe = g_agg[xw_col].replace(0, 1)
                    g_agg[xc] = g_agg[wc] / w_safe
                x_cell_agg = g_agg[[group, time] + x_cols]
            else:
                x_cell_agg = x_agg_input.groupby([group, time], as_index=False, observed=True)[
                    x_cols
                ].mean()
            cell = cell.merge(x_cell_agg, on=[group, time], how="left")

        # ------------------------------------------------------------------
        # Step 5a: Compute the TWFE diagnostic on the FULL pre-filter cell
        #          dataset, so the diagnostic reflects the data the user
        #          actually passed in. This MUST run BEFORE Step 5b (the
        #          ragged-panel filter) so that the fitted diagnostic and
        #          the standalone twowayfeweights() function produce
        #          identical results on ragged panels — both operate on
        #          the same _validate_and_aggregate_to_cells() output.
        # ------------------------------------------------------------------
        twfe_diagnostic_payload = None
        # TWFE diagnostic assumes binary treatment (d_arr == 1 for
        # treated mask). Skip for non-binary data with a warning.
        is_binary_pre = set(cell[cn["d_gt"]].unique()).issubset({0.0, 1.0, 0, 1})
        if self.twfe_diagnostic and not is_binary_pre:
            warnings.warn(
                "TWFE diagnostic (twfe_diagnostic=True) is not supported for "
                "non-binary treatment. The diagnostic assumes binary {0, 1} "
                "treatment. Skipping TWFE diagnostic for this fit.",
                UserWarning,
                stacklevel=2,
            )
        elif self.twfe_diagnostic:
            try:
                twfe_diagnostic_payload = _compute_twfe_diagnostic(
                    cell=cell,
                    group_col=group,
                    time_col=time,
                    rank_deficient_action=self.rank_deficient_action,
                    cell_names=cn,
                )
            except Exception as exc:  # noqa: BLE001
                # Honor rank_deficient_action="error": if the user
                # explicitly requested strict failure on rank-deficient
                # designs, re-raise instead of downgrading to a warning.
                # Only genuinely non-fatal failures (e.g., numerical
                # issues unrelated to rank deficiency) should be
                # swallowed as warnings.
                if self.rank_deficient_action == "error" and isinstance(exc, ValueError):
                    raise
                warnings.warn(
                    f"TWFE decomposition diagnostic failed: {exc}. "
                    "Skipping diagnostic; main estimation continues.",
                    UserWarning,
                    stacklevel=2,
                )
                twfe_diagnostic_payload = None

        # ------------------------------------------------------------------
        # Step 5b: Ragged panel validation
        #
        # The cohort/variance path treats D_{g,1} as the canonical
        # baseline and walks adjacent observed periods to detect first
        # switches. Ragged panels with missing baseline rows or interior
        # gaps would either crash the cohort enumeration (NaN -> int
        # cast) or silently misclassify cohorts. Two-tier handling:
        #
        # (a) Reject groups missing the FIRST GLOBAL period (the
        #     baseline) with a clear ValueError listing offenders.
        # (b) Drop groups with INTERIOR GAPS (missing intermediate
        #     periods between their first and last observed period)
        #     with an explicit UserWarning.
        # ------------------------------------------------------------------
        all_periods_pre_drop = _cell_periods(cell[time])
        if len(all_periods_pre_drop) < 2:
            raise ValueError(
                f"ChaisemartinDHaultfoeuille requires at least 2 distinct time "
                f"periods in the panel, got {len(all_periods_pre_drop)}."
            )
        first_global_period = all_periods_pre_drop[0]

        # (a) Reject groups missing the first global period
        groups_with_baseline = set(cell.loc[cell[time] == first_global_period, group].tolist())
        all_groups_pre_validation = set(cell[group].unique().tolist())
        groups_missing_baseline = sorted(all_groups_pre_validation - groups_with_baseline)
        if groups_missing_baseline:
            raise ValueError(
                f"ChaisemartinDHaultfoeuille requires every group to have an "
                f"observation at the first global period "
                f"(period={first_global_period!r}). "
                f"{len(groups_missing_baseline)} group(s) are missing this baseline. "
                f"Examples: {groups_missing_baseline[:5]}"
                + (
                    f" (and {len(groups_missing_baseline) - 5} more)"
                    if len(groups_missing_baseline) > 5
                    else ""
                )
                + ". Drop these groups or back-fill the baseline before fitting "
                "so the exclusion is explicit."
            )

        # (b) Drop groups with interior gaps
        period_index = {p: i for i, p in enumerate(all_periods_pre_drop)}
        groups_with_interior_gaps: List[Any] = []
        for g_id, sub in cell.groupby(group, observed=True):
            g_periods = [period_index[p] for p in sub[time].tolist()]
            expected_count = max(g_periods) - min(g_periods) + 1
            if len(g_periods) != expected_count:
                groups_with_interior_gaps.append(g_id)
        n_groups_dropped_interior_gap = len(groups_with_interior_gaps)
        if groups_with_interior_gaps:
            warnings.warn(
                f"Dropping {len(groups_with_interior_gaps)} group(s) with interior "
                f"period gaps (missing observations between their first and last "
                f"observed period). Examples: {groups_with_interior_gaps[:5]}"
                + (
                    f" (and {len(groups_with_interior_gaps) - 5} more)"
                    if len(groups_with_interior_gaps) > 5
                    else ""
                )
                + ". dCDH requires consecutive observed periods for the "
                "cohort/variance path; back-fill or interpolate the missing "
                "periods if you want these groups in the estimation.",
                UserWarning,
                stacklevel=2,
            )
            cell = cell[~cell[group].isin(groups_with_interior_gaps)].reset_index(drop=True)
            if cell.empty:
                raise ValueError(
                    "After dropping groups with interior period gaps, no groups "
                    "remain. Provide a balanced panel or back-fill missing periods."
                )

        all_periods_pre_drop = _cell_periods(cell[time])
        if len(all_periods_pre_drop) < 2:
            raise ValueError(
                f"ChaisemartinDHaultfoeuille requires at least 2 periods, "
                f"got {len(all_periods_pre_drop)}"
            )

        # ------------------------------------------------------------------
        # Step 6: Drop the periods after a group's treatment has been both
        # above and below its first-period value, per drop_larger_lower.
        # Design-2 membership depends on the whole treatment path, so it
        # reads the cells as they are before this step.
        # ------------------------------------------------------------------
        cell_full_path = cell
        n_groups_dropped_crossers = 0
        if self.drop_larger_lower:
            cell, n_groups_dropped_crossers = _drop_crossing_cells(
                cell=cell, group_col=group, d_col=cn["d_gt"]
            )
        else:
            crossing_kept = cell.loc[_crossed_baseline_mask(cell, group, cn["d_gt"]), group]
            if len(crossing_kept) > 0:
                crossing_ids = crossing_kept.unique().tolist()
                warnings.warn(
                    f"drop_larger_lower=False keeps {len(crossing_ids)} group(s) "
                    f"whose treatment goes both above and below its first-period "
                    f"value ({len(crossing_kept)} group-period(s)). Assumption 5 "
                    f"fails for them, so DID_l mixes periods with more and with "
                    f"less treatment than the first period. Examples: "
                    f"{crossing_ids[:5]}"
                    + (f" (and {len(crossing_ids) - 5} more)" if len(crossing_ids) > 5 else "")
                    + ". The default (drop_larger_lower=True) drops those periods.",
                    UserWarning,
                    stacklevel=2,
                )

        if cell.empty or cell[group].nunique() == 0:
            raise ValueError(
                "No groups remain in the estimation sample. The dataset "
                "cannot support dCDH estimation. "
                "Check the input panel for diversity in treatment patterns."
            )

        # Determine the post-filter group set, period set, and per-group state
        all_groups = sorted(cell[group].unique().tolist())
        all_periods = _cell_periods(cell[time])
        n_obs_post = int(cell[cn["n_gt"]].sum())

        # ------------------------------------------------------------------
        # L_max validation (Phase 2): must be a positive integer not
        # exceeding the number of post-baseline periods. Validated here
        # (after period detection) rather than in _check_forward_compat_gates
        # (which runs before data is processed).
        # ------------------------------------------------------------------
        if L_max is not None:
            if not isinstance(L_max, int) or L_max < 1:
                raise ValueError(f"L_max must be a positive integer or None, got {L_max!r}.")
            _check_l_max_fits_panel(L_max, all_periods)

        if honest_did and L_max is None:
            raise ValueError(
                "honest_did=True requires L_max >= 1 for multi-horizon placebos. "
                "Set L_max to compute DID^{pl}_l placebos that HonestDiD uses as "
                "pre-period coefficients."
            )
        if honest_did and not self.placebo:
            raise ValueError(
                "honest_did=True requires placebo computation. The estimator was "
                "constructed with placebo=False. Use "
                "ChaisemartinDHaultfoeuille(placebo=True) (the default)."
            )

        # Pivot to (group x time) matrices for vectorized computations
        d_pivot = cell.pivot(index=group, columns=time, values=cn["d_gt"]).reindex(
            index=all_groups, columns=all_periods
        )
        y_pivot = cell.pivot(index=group, columns=time, values=cn["y_gt"]).reindex(
            index=all_groups, columns=all_periods
        )
        n_pivot = (
            cell.pivot(index=group, columns=time, values=cn["n_gt"])
            .reindex(index=all_groups, columns=all_periods)
            .fillna(0)
            .astype(int)
        )
        D_mat = d_pivot.to_numpy()
        Y_mat = y_pivot.to_numpy()
        N_mat = n_pivot.to_numpy()
        # Finalize survey obs-info with the pivot's column index so that
        # cell-level IF expansion can map per-row time values to matrix
        # column indices in _survey_se_from_group_if.
        if _obs_survey_info is not None:
            _obs_survey_info["periods"] = pd.Index(all_periods).to_numpy()

        # ------------------------------------------------------------------
        # Step 7a: Requirements of the trend options, which the covariate
        # first stage (Step 7b) and the control pools use. trends_nonparam
        # restricts each switcher's controls to groups in the same state set.
        # ------------------------------------------------------------------
        if _is_trends_linear:
            if L_max is None:
                raise ValueError(
                    "Group-specific linear trends (DID^{fd}) requires "
                    "L_max >= 1. Set L_max to use the per-group "
                    "DID_{g,l} path with trend adjustment."
                )
            if len(all_periods) < 3:
                raise ValueError(
                    "Group-specific linear trends (DID^{fd}) requires "
                    "at least 3 time periods (F_g >= 3 in the paper). "
                    f"Got {len(all_periods)} period(s)."
                )
        set_ids_arr: Optional[np.ndarray] = None
        if trends_nonparam is not None:
            set_ids_arr = _state_set_ids(
                data, group, trends_nonparam, L_max, survey_weights, all_groups
            )

        # ------------------------------------------------------------------
        # Step 7b: Covariate residualization (DID^X)
        #
        # When controls are specified, residualize Y_mat by partialling
        # out covariate effects per baseline treatment group. This
        # transforms Y_mat so the per-group multi-horizon DID path
        # (event_study_effects, overall_att, joiners/leavers, by_path
        # surfaces, placebos, sup-t bands) automatically produces
        # covariate-adjusted estimates. The per-period DID path
        # (per_period_effects) intentionally remains on raw outcomes —
        # it uses binary joiner/leaver categorization and is not part
        # of the DID^X contract per REGISTRY.md "Note (Phase 3 DID^X
        # covariate adjustment)". See Web Appendix Section 1.2.
        # ------------------------------------------------------------------
        covariate_diagnostics: Optional[Dict[str, Any]] = None
        n_groups_dropped_failed_strata = 0
        _switch_metadata_computed = False

        if controls is not None:
            # Pivot covariates to (n_groups, n_periods, n_covariates)
            X_pivots = []
            for xc in x_cols:
                x_piv = cell.pivot(index=group, columns=time, values=xc).reindex(
                    index=all_groups, columns=all_periods
                )
                X_pivots.append(x_piv.to_numpy())
            X_cell = np.stack(X_pivots, axis=2)

            # Need switch metadata for residualization (baselines, F_g)
            baselines, first_switch_idx_arr, switch_direction_arr, T_g_arr = (
                _compute_group_switch_metadata(D_mat, N_mat)
            )
            _switch_metadata_computed = True

            Y_mat_residualized, covariate_diagnostics, _failed_baselines = (
                _compute_covariate_residualization(
                    Y_mat=Y_mat,
                    X_cell=X_cell,
                    N_mat=N_mat,
                    baselines=baselines,
                    first_switch_idx=first_switch_idx_arr,
                    switch_direction=switch_direction_arr,
                    T_g=T_g_arr,
                    L_max=L_max,
                    names=controls,
                    set_ids=set_ids_arr,
                    trends_linear=_is_trends_linear,
                    rank_deficient_action=self.rank_deficient_action,
                )
            )
            if _failed_baselines:
                # Covariate adjustment is impossible for these groups, so
                # they leave the sample: every step below sees a panel
                # without them. Their rows stay in a survey design with
                # zero scores, like those of groups dropped in Step 5b.
                keep_g = ~np.isin(baselines, sorted(_failed_baselines))
                n_groups_dropped_failed_strata = int((~keep_g).sum())
                if not keep_g.any():
                    raise ValueError(
                        "The covariate first stage cannot be estimated for any "
                        "baseline treatment value (failed: "
                        f"{sorted(_failed_baselines)}): each has too few "
                        "observations before its groups first switch, or effects "
                        "that depend on a covariate coefficient these "
                        "observations do not identify (the warnings say which). "
                        "Use fewer covariates or add groups."
                    )
                all_groups = [g for g, keep in zip(all_groups, keep_g) if keep]
                keep_t = (N_mat[keep_g] > 0).any(axis=0)
                all_periods = [t for t, keep in zip(all_periods, keep_t) if keep]
                if L_max is not None:
                    _check_l_max_fits_panel(L_max, all_periods)
                cell = cell[cell[group].isin(all_groups)].reset_index(drop=True)
                n_obs_post = int(cell[cn["n_gt"]].sum())
                y_pivot = y_pivot.loc[all_groups, all_periods]
                kept = np.ix_(keep_g, keep_t)
                D_mat, Y_mat, N_mat = D_mat[kept], Y_mat[kept], N_mat[kept]
                Y_mat_residualized = Y_mat_residualized[kept]
                baselines = baselines[keep_g]
                first_switch_idx_arr = first_switch_idx_arr[keep_g]
                switch_direction_arr = switch_direction_arr[keep_g]
                T_g_arr = T_g_arr[keep_g]
                if set_ids_arr is not None:
                    set_ids_arr = set_ids_arr[keep_g]
                if _obs_survey_info is not None:
                    _obs_survey_info["periods"] = pd.Index(all_periods).to_numpy()

            # by_path + controls residualization-sample deviation from R.
            # R's `did_multiplegt_dyn(..., by_path, controls)` calls
            # `did_multiplegt_main()` once per path with `df_main` filtered
            # to: rows of the path's switchers OR rows where
            # `yet_to_switch=1 AND baseline matches the path's baseline`
            # (R/R/did_multiplegt_dyn.R lines 401-405). Inside the per-path
            # `did_multiplegt_main()` call, the per-baseline first-stage
            # residualization regression uses `(g, t)` cells where g's
            # treatment hasn't changed yet at t. Critically, R's path-
            # restricted subset INCLUDES the pre-switch rows of OTHER-path
            # switchers via the `yet_to_switch=1 AND baseline matches`
            # clause, so the first-stage SAMPLE that R uses for path B
            # equals: pre-switch rows of all switchers with matching
            # baseline + all rows of never-switchers with matching
            # baseline. This is BIT-IDENTICAL to the first-stage sample
            # we use under our global residualization — first-stage
            # coefficients (and therefore residualized outcomes) coincide,
            # and per-path point estimates match R exactly **under single-
            # baseline switcher panels** (every switcher has the same
            # `D_{g,1}`, regardless of how `F_g` varies across paths or
            # within a path). Empirical confirmation: the
            # `multi_path_reversible_by_path_controls` R-parity scenario
            # has 4 paths with switcher `F_g` values spanning [0..6] under
            # `D_{g,1}=0` for every switcher, and Python matches R to
            # rtol ~1e-11 across all `(path, horizon)` cells.
            #
            # On MULTI-baseline switcher panels the per-baseline regression
            # coefficients diverge per path under R (R's per-path subset
            # for path B drops switchers whose baseline differs from B's
            # baseline), so point estimates can diverge between Python and
            # R — warn the user explicitly. The check filters to switcher
            # groups only (never-switchers do not contribute to "switcher
            # baseline" multiplicity even if they appear at multiple
            # `D_{g,1}` values across the never-treated / always-treated
            # control mix). SE inheritance (cross-path cohort-sharing) is
            # documented separately in REGISTRY.md.
            if self.by_path is not None or self.paths_of_interest is not None:
                _switcher_mask = first_switch_idx_arr >= 0
                if _switcher_mask.any():
                    _switcher_baselines = baselines[_switcher_mask]
                    if np.unique(_switcher_baselines).size > 1:
                        warnings.warn(
                            "by_path / paths_of_interest + controls: "
                            "switcher baselines D_{g,1} take multiple values "
                            "in this panel. Python residualizes once on the "
                            "full panel before path enumeration; R "
                            "`did_multiplegt_dyn(..., by_path, controls)` "
                            "re-runs residualization per path on the "
                            "path-restricted subsample, so per-path point "
                            "estimates can diverge between Python and R on "
                            "this panel. See the Methodology Registry, "
                            "ChaisemartinDHaultfoeuille section, per-path "
                            "covariate residualization, for the full "
                            "deviation contract.",
                            UserWarning,
                            stacklevel=2,
                        )

            # Keep raw Y_mat for the per-period DID path (which does not
            # support covariate residualization - it uses binary joiner/leaver
            # categorization). The residualized matrix is used only by the
            # per-group multi-horizon path (L_max >= 1).
            Y_mat_raw = Y_mat
            Y_mat = Y_mat_residualized
            warnings.warn(
                "ChaisemartinDHaultfoeuille with covariates: the standard errors "
                "(analytical and bootstrap) treat the estimated covariate "
                "coefficients of the residualization step as known and omit "
                "their estimation uncertainty, so the covariate-adjusted "
                "confidence intervals can be too narrow (95% intervals covered "
                "0.68-0.71 in a simulation with covariates that shift after "
                "adoption). See the Methodology Registry, "
                "ChaisemartinDHaultfoeuille section, DID^X Note.",
                UserWarning,
                stacklevel=2,
            )

        # ------------------------------------------------------------------
        # Step 7b-ii: TWFE diagnostic sample-contract notice
        #
        # The fitted twfe_* values (if the diagnostic succeeded in
        # Step 5a) were computed on the FULL pre-filter cell sample,
        # matching the standalone twowayfeweights() output. Groups with
        # interior gaps (Step 5b) and groups whose covariate first stage
        # failed (Step 7b) have left the estimation sample since then, so
        # the diagnostic and the dCDH estimate describe DIFFERENT samples.
        # drop_larger_lower never causes this: it only removes periods
        # under non-binary treatment, for which the diagnostic is skipped.
        #
        # The notice fires even if _compute_twfe_diagnostic itself failed
        # and twfe_diagnostic_payload is None; "(if the diagnostic
        # succeeded)" keeps the text accurate in both cases.
        # ------------------------------------------------------------------
        n_groups_left_sample = n_groups_dropped_interior_gap + n_groups_dropped_failed_strata
        if self.twfe_diagnostic and is_binary_pre and n_groups_left_sample > 0:
            warnings.warn(
                f"TWFE diagnostic sample-contract notice: the dCDH point "
                f"estimate, results.units, and inference fields use a "
                f"POST-FILTER sample without "
                f"{n_groups_dropped_interior_gap} interior-gap group(s) "
                f"and {n_groups_dropped_failed_strata} group(s) whose "
                f"covariate adjustment could not be estimated. The fitted "
                f"results.twfe_* values (if "
                f"the diagnostic succeeded) were computed on the FULL "
                f"pre-filter cell sample, so they describe a LARGER "
                f"sample (pre-filter) than att. The standalone "
                f"twowayfeweights() function also uses the pre-filter "
                f"sample. This is the documented contract - see the "
                f"Methodology Registry, ChaisemartinDHaultfoeuille `Note (TWFE "
                f"diagnostic sample contract)`, for the rationale. To "
                f"reproduce the dCDH estimation sample for an external "
                f"TWFE comparison, pre-process your data to drop the "
                f"{n_groups_left_sample} "
                f"flagged groups before re-fitting.",
                UserWarning,
                stacklevel=2,
            )

        # ------------------------------------------------------------------
        # Step 7b-iii: Singleton-baseline identification (footnote 15 of dynamic paper)
        # ------------------------------------------------------------------
        # The singleton-baseline filter identifies groups whose baseline
        # treatment value D_{g,1} is unique in the panel. Per footnote 15
        # of the dynamic paper, these have no baseline-matched cohort peer
        # and contribute zero variance under the cohort framework.
        #
        # IMPORTANT: under Python's documented period-based stable-control
        # interpretation, a singleton-baseline group can STILL be a valid
        # stable_0 / stable_1 control for the point estimate, even though
        # it has no cohort peer. The filter is therefore applied at the
        # variance stage only — the cell DataFrame retains these groups
        # so they can serve as stable controls.
        # Use the validated first global period as the canonical baseline.
        # Step 5b guarantees every group has an observation at this period,
        # so we can read it directly without a groupby.first() that could
        # otherwise return a later observed period for late-entry groups.
        bl_col = _unused_name("_baseline", [group])
        baselines_per_group = cell.loc[
            cell[time] == first_global_period, [group, cn["d_gt"]]
        ].rename(columns={cn["d_gt"]: bl_col})
        baseline_counts = baselines_per_group[bl_col].value_counts()
        singleton_baseline_values = baseline_counts[baseline_counts < 2].index.tolist()
        singleton_baseline_groups: List[Any] = (
            baselines_per_group.loc[
                baselines_per_group[bl_col].isin(singleton_baseline_values), group
            ].tolist()
            if singleton_baseline_values
            else []
        )
        n_groups_dropped_singleton_baseline = len(singleton_baseline_groups)
        if n_groups_dropped_singleton_baseline > 0:
            warnings.warn(
                f"Singleton-baseline filter (footnote 15 of dynamic paper): "
                f"{n_groups_dropped_singleton_baseline} group(s) excluded from "
                f"the cohort-recentered VARIANCE computation only — they remain "
                f"in the point-estimate sample as period-based stable controls. "
                f"Examples: {singleton_baseline_groups[:5]}"
                + (
                    f" (and {n_groups_dropped_singleton_baseline - 5} more)"
                    if n_groups_dropped_singleton_baseline > 5
                    else ""
                ),
                UserWarning,
                stacklevel=2,
            )

        # ------------------------------------------------------------------
        # Step 7c: First-differencing for linear trends (DID^{fd})
        #
        # When trends_linear=True, replace Y_mat with Z_mat (first-
        # differenced outcomes) so that DID_{g,l}(Z) = DID^{fd}_{g,l}.
        # N_mat is also adjusted: N_mat_fd marks which Z values are valid.
        # IMPORTANT: _compute_group_switch_metadata uses the ORIGINAL
        # N_mat (treatment path metadata), not N_mat_fd.
        # ------------------------------------------------------------------
        linear_trends_effects: Optional[Dict[int, Dict[str, Any]]] = None
        # N_mat_orig preserves observation counts for switch-metadata and
        # cohort-identification code that must NOT see the first-differenced
        # N_mat_fd. When trends_linear=False, N_mat_orig == N_mat.
        N_mat_orig = N_mat

        if _is_trends_linear:
            # Compute switch metadata on original N_mat if not done yet
            if not _switch_metadata_computed:
                baselines, first_switch_idx_arr, switch_direction_arr, T_g_arr = (
                    _compute_group_switch_metadata(D_mat, N_mat)
                )
                _switch_metadata_computed = True
            # Count and warn about excluded groups (F_g < 3 -> f_g < 2)
            n_excluded_fd = int(((first_switch_idx_arr >= 0) & (first_switch_idx_arr < 2)).sum())
            if n_excluded_fd > 0:
                warnings.warn(
                    f"DID^{{fd}} (trends_linear=True): {n_excluded_fd} "
                    f"switching group(s) have F_g < 3 (fewer than 2 "
                    f"pre-switch periods) and are excluded from the "
                    f"trend-adjusted estimation.",
                    UserWarning,
                    stacklevel=2,
                )
            # Multi-baseline switcher panel detection (`by_path + trends_linear`):
            # mirror the analogous warning fired by `by_path + controls` at
            # `:1565-1584`. Python first-differences once globally before
            # path enumeration; R `did_multiplegt_dyn(..., by_path, trends_lin)`
            # re-runs the full pipeline (including first-differencing) per
            # path's restricted subsample. On single-baseline switcher
            # panels the two architectures coincide; on multi-baseline
            # switcher panels (some switchers have `D_{g,1}=0`, others
            # `D_{g,1}=1`) per-path point estimates can diverge — warn the
            # user explicitly so they don't silently consume estimates
            # that disagree with R. The check filters to switcher groups
            # only (never-switchers / always-treated controls don't
            # contribute to switcher baseline multiplicity).
            if self.by_path is not None or self.paths_of_interest is not None:
                _switcher_mask_tl = first_switch_idx_arr >= 0
                if _switcher_mask_tl.any():
                    _switcher_baselines_tl = baselines[_switcher_mask_tl]
                    if np.unique(_switcher_baselines_tl).size > 1:
                        warnings.warn(
                            "by_path / paths_of_interest + trends_linear: "
                            "switcher baselines D_{g,1} take multiple values "
                            "in this panel. Python first-differences once on "
                            "the full panel before path enumeration; R "
                            "`did_multiplegt_dyn(..., by_path, trends_lin)` "
                            "re-runs the full pipeline (including "
                            "first-differencing) on each path's restricted "
                            "subsample, so per-path point estimates can "
                            "diverge between Python and R on this panel. "
                            "See the Methodology Registry, "
                            "ChaisemartinDHaultfoeuille section, per-path "
                            "linear-trends DID^{fd}, for the full "
                            "deviation contract.",
                            UserWarning,
                            stacklevel=2,
                        )
                # F_g=3 boundary-case divergence (`by_path + trends_linear`).
                # `F_g=3` switchers have exactly 2 pre-switch periods,
                # which after trends_linear's first-difference and
                # `time != 1` filter leaves only 1 valid pre-window Z
                # value. R re-runs the full pipeline on each path's
                # restricted subsample (path's switchers + same-baseline
                # yet-to-treat controls), and this single-pre-period
                # regime triggers different control-eligibility
                # treatment in R's per-path call than Python's global-
                # then-disaggregate architecture. Empirically observed
                # 30-165% rel diff on path 1 of the parity fixture's
                # earlier `F_g=3` variant; the shipped parity scenario
                # uses `F_g >= 4` exclusively. Fire a targeted warning
                # whenever the panel contains any `F_g=3` switchers AND
                # `by_path` is requested, so practitioners hitting this
                # boundary regime see the divergence flag explicitly.
                _f_g_three_count = int((first_switch_idx_arr == 2).sum())
                if _f_g_three_count > 0:
                    warnings.warn(
                        f"by_path / paths_of_interest + trends_linear: "
                        f"{_f_g_three_count} switching group(s) have "
                        f"F_g=3 (exactly 2 "
                        f"pre-switch periods). After first-differencing "
                        f"and the time==1 filter, these groups have "
                        f"only 1 valid pre-window Z value, which "
                        f"triggers a documented boundary-case "
                        f"divergence between Python's global-then-"
                        f"disaggregate architecture and R's per-path "
                        f"full-pipeline call. Per-path point estimates "
                        f"on paths whose switchers include F_g=3 can "
                        f"diverge from `did_multiplegt_dyn(..., "
                        f"by_path, trends_lin)` by 30%+ on point "
                        f"estimates. See the Methodology Registry, "
                        f"ChaisemartinDHaultfoeuille section, per-path "
                        f"linear-trends DID^{{fd}}, for the full "
                        f"deviation contract.",
                        UserWarning,
                        stacklevel=2,
                    )
            N_mat_orig = N_mat.copy()
            Y_mat, N_mat = _compute_first_differenced_matrix(Y_mat, N_mat)

        # ------------------------------------------------------------------
        # Step 8-9: Switching-cell counts and per-period DIDs (Theorem 3)
        #          with explicit A11 zero-retention pseudocode
        # ------------------------------------------------------------------
        (
            per_period_effects,
            a11_warnings,
            did_plus_t_arr,
            did_minus_t_arr,
            n_10_t_arr,
            n_01_t_arr,
            n_00_t_arr,
            n_11_t_arr,
            a11_plus_zeroed_arr,
            a11_minus_zeroed_arr,
        ) = _compute_per_period_dids(
            D_mat=D_mat,
            # Use raw (unadjusted) outcomes for per-period DID. Covariate
            # residualization applies only to the per-group multi-horizon
            # path (L_max >= 1). The per-period path uses binary
            # joiner/leaver categorization and is not part of the DID^X
            # contract (Web Appendix Section 1.2).
            # Use raw outcomes for per-period DID when controls or
            # trends_linear is active (both transform Y_mat).
            Y_mat=(
                Y_mat_raw
                if controls is not None
                else (y_pivot.to_numpy() if _is_trends_linear else Y_mat)
            ),
            N_mat=N_mat_orig,
            periods=all_periods,
        )
        if a11_warnings:
            warnings.warn(
                f"Assumption 11 (existence of stable controls) violated in "
                f"{len(a11_warnings)} period(s); the affected DID_+/DID_- values "
                f"are zeroed but their switcher counts are retained in the N_S "
                f"denominator (matching paper convention). Affected: "
                f"{', '.join(a11_warnings[:3])}"
                + (f" (and {len(a11_warnings) - 3} more)" if len(a11_warnings) > 3 else "")
                + (
                    ". These zeros pull DID_M toward zero, away from the average "
                    "over the other switches. L_max >= 1 instead compares each group with groups that have not switched yet."
                    if L_max is None
                    else ". With L_max set, att and event_study_effects do not use "
                    "these zeros. They affect per_period_effects and, with "
                    "n_bootstrap > 0, the DID_M, joiners and leavers entries of "
                    "bootstrap_results."
                ),
                UserWarning,
                stacklevel=2,
            )

        # ------------------------------------------------------------------
        # Step 10: Aggregate DID_M = sum_t (n_10_t * did_plus_t + n_01_t * did_minus_t) / N_S
        # ------------------------------------------------------------------
        N_S = int(n_10_t_arr.sum() + n_01_t_arr.sum())
        # For non-binary treatment, the per-period DID path may find N_S=0
        # because it uses binary joiner/leaver categorization. When L_max
        # is set, the multi-horizon path (which handles non-binary correctly
        # via per-group DID_{g,l}) will compute the effects. Only raise if
        # L_max is also None (i.e., no fallback path).
        is_binary = set(np.unique(D_mat[~np.isnan(D_mat)])).issubset({0.0, 1.0})
        if not is_binary and L_max is None:
            raise ValueError(
                "Non-binary treatment requires L_max >= 1. The per-period DID "
                "path uses binary joiner/leaver categorization; set L_max to "
                "use the per-group DID_{g,l} building block which handles "
                "non-binary treatment."
            )
        if (self.by_path is not None or self.paths_of_interest is not None) and not is_binary:
            finite_D = D_mat[~np.isnan(D_mat)]
            if finite_D.size > 0 and not np.all(finite_D == np.round(finite_D)):
                bad_examples = np.unique(finite_D[finite_D != np.round(finite_D)])[:3]
                raise ValueError(
                    f"by_path / paths_of_interest with non-binary "
                    f"treatment requires integer-coded treatment values "
                    f"(D in Z). Found non-integer values: "
                    f"{bad_examples.tolist()!r}. Round/discretize D "
                    f"before fitting, or set by_path=None and "
                    f"paths_of_interest=None with continuous treatment."
                )
        if N_S == 0 and (L_max is None or is_binary):
            raise ValueError(
                "No switching cells found in the data after filtering: every "
                "group has constant treatment for the entire panel. dCDH "
                "requires at least one (g, t) cell where the group's treatment "
                "differs from the previous period."
            )
        if N_S > 0:
            overall_att = float((n_10_t_arr @ did_plus_t_arr + n_01_t_arr @ did_minus_t_arr) / N_S)
        else:
            # Non-binary treatment with L_max: per-period DID is not
            # applicable. The multi-horizon path will provide overall_att
            # via the cost-benefit delta.
            overall_att = float("nan")

        # ------------------------------------------------------------------
        # Step 11: Joiners and leavers views
        # ------------------------------------------------------------------
        joiner_total = int(n_10_t_arr.sum())
        leaver_total = int(n_01_t_arr.sum())
        joiners_available = joiner_total > 0
        leavers_available = leaver_total > 0
        if joiners_available:
            joiners_att = float((n_10_t_arr @ did_plus_t_arr) / joiner_total)
        else:
            joiners_att = float("nan")
        if leavers_available:
            leavers_att = float((n_01_t_arr @ did_minus_t_arr) / leaver_total)
        else:
            leavers_att = float("nan")

        # Joiner / leaver sample-size metadata.
        # n_*_cells: total switching cells across all periods (sum of per-period
        #            cell counts; each (g, t) joiner/leaver cell counted once).
        # n_*_obs:   actual observation count (sum of n_gt over the same cells),
        #            which differs from cells when individual-level inputs have
        #            multiple original observations per (g, t).
        n_joiner_cells = int(n_10_t_arr.sum())
        n_leaver_cells = int(n_01_t_arr.sum())
        n_joiner_obs = 0
        n_leaver_obs = 0
        for t_idx in range(1, len(all_periods)):
            d_curr = D_mat[:, t_idx]
            d_prev = D_mat[:, t_idx - 1]
            n_curr = N_mat[:, t_idx]
            n_prev = N_mat[:, t_idx - 1]
            present = (n_curr > 0) & (n_prev > 0)
            joiner_mask_t = (d_prev == 0) & (d_curr == 1) & present
            leaver_mask_t = (d_prev == 1) & (d_curr == 0) & present
            n_joiner_obs += int(n_curr[joiner_mask_t].sum())
            n_leaver_obs += int(n_curr[leaver_mask_t].sum())

        # ------------------------------------------------------------------
        # Step 12: Placebo (DID_M^pl)
        # ------------------------------------------------------------------
        placebo_available = False
        placebo_effect = float("nan")
        if self.placebo:
            if len(all_periods) < 3:
                warnings.warn(
                    f"Placebo DID_M^pl requires at least 3 time "
                    f"periods; the post-filter panel has only {len(all_periods)}. "
                    "Skipping the placebo computation. Pass placebo=False to "
                    "suppress this warning, or use a panel with T >= 3.",
                    UserWarning,
                    stacklevel=2,
                )
            else:
                placebo_payload = _compute_placebo(
                    D_mat=D_mat, Y_mat=Y_mat, N_mat=N_mat, periods=all_periods
                )
                if placebo_payload is None:
                    warnings.warn(
                        "Placebo DID_M^pl could not be computed: no qualifying "
                        "switching cells with the required 3-period stable "
                        "history exist after filtering. The placebo fields on "
                        "the results object are NaN with placebo_available=False.",
                        UserWarning,
                        stacklevel=2,
                    )
                else:
                    placebo_effect, placebo_available, placebo_a11_warnings = placebo_payload
                    # Surface placebo A11 violations via a consolidated warning
                    # mirroring the main DID path's contract. The affected
                    # per-period placebo contributions are zeroed in the
                    # numerator with their switcher counts retained in the
                    # placebo N_S^pl denominator (placebo zero-retention).
                    if placebo_a11_warnings:
                        warnings.warn(
                            f"Placebo (DID_M^pl) Assumption 11 violations in "
                            f"{len(placebo_a11_warnings)} period(s); the affected "
                            f"placebo contributions are zeroed but their switcher "
                            f"counts are retained in the placebo N_S denominator "
                            f"(matching placebo paper convention). Affected: "
                            + ", ".join(placebo_a11_warnings[:3])
                            + (
                                f" (and {len(placebo_a11_warnings) - 3} more)"
                                if len(placebo_a11_warnings) > 3
                                else ""
                            ),
                            UserWarning,
                            stacklevel=2,
                        )

        # ------------------------------------------------------------------
        # Step 12b: Per-group switch metadata (shared by Phase 1 IF and
        #           Phase 2 multi-horizon). May already be computed by
        #           Step 7b (covariate residualization).
        # ------------------------------------------------------------------
        if not _switch_metadata_computed:
            baselines, first_switch_idx_arr, switch_direction_arr, T_g_arr = (
                _compute_group_switch_metadata(D_mat, N_mat_orig)
            )

        # ------------------------------------------------------------------
        # Step 12c: Multi-horizon per-group computation (L_max >= 1)
        # ------------------------------------------------------------------
        multi_horizon_dids: Optional[Dict[int, Dict[str, Any]]] = None
        multi_horizon_if: Optional[Dict[int, Tuple[np.ndarray, np.ndarray]]] = None
        multi_horizon_se: Optional[Dict[int, float]] = None
        multi_horizon_inference: Optional[Dict[int, Dict[str, Any]]] = None
        # Cohort-recentered per-group horizon IFs (keyed by horizon),
        # reused by the cost-benefit delta SE.
        _mh_centered_cache: Dict[int, np.ndarray] = {}
        # Cumulated effects of trends_linear: SEs, and whether the components
        # cancel, per horizon and per path; the centered scores for the
        # bootstrap; and the effects withheld because their components cancel.
        _cumulated_se: Dict[int, float] = {}
        _cumulated_cancels: Dict[int, bool] = {}
        # Components of a cumulated effect over its switchers, where these are
        # not all switchers of the component's horizon.
        _cumulated_parts: Dict[int, Dict[int, Dict[str, Any]]] = {}
        _path_cumulated_se: Dict[Tuple[int, ...], Dict[int, float]] = {}
        _path_cumulated_cancels: Dict[Tuple[int, ...], Dict[int, bool]] = {}
        _cancelled: List[str] = []
        _cumulated_boot_inputs: Dict[int, Tuple[np.ndarray, int, float, Optional[np.ndarray]]] = {}
        # Share of each reported effect's variance that cohort recentering
        # erases (groups alone in their cohort); read by the warning emitted
        # once the final standard errors are known.
        _erased_spec: Optional[_ErasedShareSpec] = None
        _did_m_erased_shares: Dict[str, float] = {}

        # All groups except singleton-baseline ones (footnote 15 of the
        # dynamic paper), which have no cohort peer.
        eligible_mask_var = ~pd.Index(all_groups).isin(singleton_baseline_groups)
        _cohorts = _variance_cohorts(
            baselines,
            first_switch_idx_arr,
            switch_direction_arr,
            eligible_mask_var,
            set_ids_arr,
        )
        # Factors, degrees of freedom and withheld inference of survey fits.
        _survey_effects = _SurveyEffects.from_design(
            _obs_survey_info,
            all_groups,
            all_periods,
            eligible_mask_var,
            bootstrap=self.n_bootstrap > 0,
        )
        # DID_M and its joiner and leaver parts ignore the state sets.
        _cohorts_did_m = _cohorts.without_sets()

        _cb_pre: Optional[Dict[str, Any]] = None

        if L_max is not None and L_max >= 1:
            multi_horizon_dids = _compute_multi_horizon_dids(
                D_mat=D_mat,
                Y_mat=Y_mat,
                N_mat=N_mat,
                baselines=baselines,
                first_switch_idx=first_switch_idx_arr,
                switch_direction=switch_direction_arr,
                T_g=T_g_arr,
                L_max=L_max,
                set_ids=set_ids_arr,
                cohorts=_cohorts if _survey_effects is None else None,
            )
            # Surface A11 warnings from multi-horizon computation
            mh_a11 = multi_horizon_dids.pop("_a11_warnings", None)  # type: ignore[call-overload]  # sentinel str key in int-keyed dict
            if mh_a11:
                warnings.warn(
                    f"Multi-horizon control-availability violations in "
                    f"{len(mh_a11)} (group, horizon) pair(s): affected "
                    f"groups are excluded from N_l (no observed baseline-"
                    f"matched controls at the outcome period). Examples: "
                    + ", ".join(mh_a11[:3])
                    + (f" (and {len(mh_a11) - 3} more)" if len(mh_a11) > 3 else ""),
                    UserWarning,
                    stacklevel=2,
                )

            # Guard: if no eligible switchers at horizon 1 (e.g., all
            # groups have constant treatment), raise ValueError.
            if 1 in multi_horizon_dids and multi_horizon_dids[1]["N_l"] == 0:
                raise ValueError(
                    "No switching groups found at horizon 1 after filtering. "
                    "dCDH requires at least one group whose treatment changes "
                    "from the baseline period, and another group with the same "
                    "first-period treatment that has not switched yet."
                )

            # Per-horizon analytical SE via cohort recentering.
            # Cost-benefit delta (only meaningful when L_max >= 2; not
            # reported under trends_linear). Computed before the IF pass,
            # which accumulates delta's erased-variance share over the
            # positive-weight horizons; its warnings are emitted below.
            if L_max >= 2 and not _is_trends_linear:
                _cb_pre = _compute_cost_benefit_delta(
                    multi_horizon_dids=multi_horizon_dids,
                    D_mat=D_mat,
                    baselines=baselines,
                    first_switch_idx=first_switch_idx_arr,
                    switch_direction=switch_direction_arr,
                    L_max=L_max,
                )
            _erased_spec = _ErasedShareSpec(
                erased=_cohorts.erased,
                shares=_survey_effects is None,
                # Level cell sizes (before any first-differencing).
                inv_n=_inverse_cell_size(N_mat_orig),
                differenced=_is_trends_linear,
                delta_horizons=(
                    {l_w for l_w, w in _cb_pre["weights"].items() if w > 0}
                    if _cb_pre is not None
                    else set()
                ),
                # Only when some group's rows differ in design; otherwise
                # no contrast's endpoints can.
                track_delta_pairs=_obs_survey_info is not None
                and _cb_pre is not None
                and any(w > 0 for w in _cb_pre["weights"].values())
                and _survey_design_splits_groups(
                    _obs_survey_info["resolved"],
                    _obs_survey_info["group_ids"],
                    _obs_survey_info["weights"],
                ),
            )

            _coef: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
            multi_horizon_if = _compute_per_group_if_multi_horizon(
                D_mat=D_mat,
                Y_mat=Y_mat,
                N_mat=N_mat,
                baselines=baselines,
                first_switch_idx=first_switch_idx_arr,
                switch_direction=switch_direction_arr,
                T_g=T_g_arr,
                L_max=L_max,
                set_ids=set_ids_arr,
                compute_per_period=_obs_survey_info is not None,
                erased_share_spec=_erased_spec,
                coef_out=None if _survey_effects is None else _coef,
            )
            # Lift eligible_groups_var once for downstream by_path /
            # paths_of_interest call sites; mirrors the inline
            # `_elig_groups_l` construction at the global per-horizon
            # path so both surfaces share the same variance-eligibility
            # ordering. Used to align per-group IF entries with the
            # cell-period allocator's `eligible_groups` argument.
            eligible_groups_var: List[Any] = [
                all_groups[g] for g in range(len(all_groups)) if eligible_mask_var[g]
            ]

            if _is_trends_linear:
                assert multi_horizon_if is not None
                # The cumulated effect at horizon l averages over the switchers
                # of l, so each of its components is scored over them.
                _masks = {k: multi_horizon_dids[k]["eligible_mask"] for k in range(1, L_max + 1)}
                for l_h in range(1, L_max + 1):
                    if multi_horizon_dids[l_h]["N_l"] == 0:
                        continue
                    _scores_l: Dict[int, Any] = multi_horizon_if
                    _coef_l = _coef
                    if any((_masks[k] != _masks[l_h]).any() for k in range(1, l_h)):
                        _coef_l = {}
                        _scores_l = _compute_per_group_if_multi_horizon(
                            D_mat=D_mat,
                            Y_mat=Y_mat,
                            N_mat=N_mat,
                            baselines=baselines,
                            first_switch_idx=first_switch_idx_arr,
                            switch_direction=switch_direction_arr,
                            T_g=T_g_arr,
                            L_max=l_h,
                            set_ids=set_ids_arr,
                            compute_per_period=_obs_survey_info is not None,
                            switcher_subset_mask=_masks[l_h],
                            coef_out=None if _survey_effects is None else _coef_l,
                        )
                    _n_l = multi_horizon_dids[l_h]["N_l"]
                    _shared = (
                        _cohorts,
                        _survey_effects,
                        _obs_survey_info,
                        eligible_groups_var,
                    )
                    _cumulated_se[l_h], _cumulated_cancels[l_h], _u_cum, _u_pp_cum = (
                        _cumulated_effect_se(
                            _cumulated_name(l_h),
                            range(1, l_h + 1),
                            _scores_l,
                            _coef_l,
                            _n_l,
                            *_shared,
                            _replicate_n_valid_list,
                        )
                    )
                    _cumulated_parts[l_h] = {
                        k: {
                            "effect": float(_scores_l[k][0].sum() / _n_l),
                            "se": _cumulated_effect_se(
                                _part_name(k, l_h), [k], _scores_l, _coef_l, _n_l, *_shared, None
                            )[0],
                        }
                        for k in range(1, l_h)
                        if (_masks[k] != _masks[l_h]).any()
                    }
                    if self.n_bootstrap > 0:
                        _cumulated_boot_inputs[l_h] = (_u_cum, _n_l, 0.0, _u_pp_cum)

            multi_horizon_se = {}
            multi_horizon_inference = {}
            # Cache the cohort-recentered per-cell IF tensors built
            # inside this loop so the bootstrap block below can reuse
            # them without recomputing cohort-recentering. Keyed by
            # horizon; value shape (n_eligible_var, n_periods). Populated
            # only when a survey design is active (else the per-period
            # tensor is None and the bootstrap has no cell-level path
            # to take).
            _mh_pp_cache: Dict[int, np.ndarray] = {}
            # multi_horizon_if is computed unconditionally in this branch.
            assert multi_horizon_if is not None
            # Compute inference for ALL horizons 1..L_max (including l=1)
            # so the event_study_effects dict uses a consistent estimand
            # (per-group DID_{g,l}) across all horizons.
            for l_h in range(1, L_max + 1):
                U_l, U_pp_l = multi_horizon_if[l_h]
                # Use the full variance-eligible group set (singleton-
                # baseline exclusion only). Do NOT intersect with
                # did_eligible — never-switchers and later-switching
                # controls can have non-zero IF mass via their control
                # roles, and dropping them understates the SE.
                U_l_elig = U_l[eligible_mask_var]
                _cohorts_l = _cohorts
                if _survey_effects is not None:
                    _cohorts_l = _survey_effects.cohorts(
                        l_h,
                        _coef.pop(l_h),
                        _cohorts,
                        _is_trends_linear,
                        keep=l_h in _erased_spec.delta_horizons,
                    )
                    _erased_spec.cohorts[l_h] = _cohorts_l
                _cohorts_l = _cohorts_l.select(eligible_mask_var)
                U_centered_l = _cohort_recenter(U_l_elig, _cohorts_l)
                _mh_centered_cache[l_h] = U_centered_l
                # Only build the cell-level attribution when the IF
                # helper actually produced a per-period tensor (i.e.,
                # a survey design is present). Otherwise the plug-in
                # path consumes U_centered_l only.
                if U_pp_l is not None:
                    U_centered_pp_l: Optional[np.ndarray] = _cohort_recenter_per_period(
                        U_pp_l[eligible_mask_var], _cohorts_l
                    )
                    _mh_pp_cache[l_h] = U_centered_pp_l
                else:
                    U_centered_pp_l = None
                N_l_h = multi_horizon_dids[l_h]["N_l"]
                _elig_groups_l = [
                    all_groups[g] for g in range(len(all_groups)) if eligible_mask_var[g]
                ]
                se_l, n_valid_l = _compute_se(
                    U_centered=U_centered_l,
                    divisor=N_l_h,
                    obs_survey_info=_obs_survey_info,
                    eligible_groups=_elig_groups_l,
                    U_centered_per_period=U_centered_pp_l,
                )
                if n_valid_l is not None:
                    _replicate_n_valid_list.append(n_valid_l)
                multi_horizon_se[l_h] = se_l

                did_l_val = multi_horizon_dids[l_h]["did_l"]
                _df_s = _effective_df_survey(resolved_survey, _replicate_n_valid_list)
                t_l, p_l, ci_l = safe_inference(
                    did_l_val, se_l, alpha=self.alpha, df=_inference_df(_df_s, resolved_survey)
                )
                multi_horizon_inference[l_h] = {
                    "effect": did_l_val,
                    "se": se_l,
                    "t_stat": t_l,
                    "p_value": p_l,
                    "conf_int": ci_l,
                    "n_obs": N_l_h,
                }

            # Emit <50% switcher warning for far horizons
            if multi_horizon_dids.get(1, {}).get("N_l", 0) > 0:
                N_1_ref = multi_horizon_dids[1]["N_l"]
                thin_horizons = [
                    l_h
                    for l_h in range(2, L_max + 1)
                    if multi_horizon_dids[l_h]["N_l"] < 0.5 * N_1_ref
                    and multi_horizon_dids[l_h]["N_l"] > 0
                ]
                if thin_horizons:
                    warnings.warn(
                        f"Fewer than 50% of l=1 switchers contribute at "
                        f"horizon(s) {thin_horizons}. Far-horizon estimates "
                        f"may be noisy. The paper recommends not reporting "
                        f"horizons where fewer than ~50% of switchers "
                        f"contribute (Favara-Imbs application, footnote 14).",
                        UserWarning,
                        stacklevel=2,
                    )

        # by_path disaggregation by observed treatment trajectory
        path_effects: Optional[Dict[Tuple[int, ...], Dict[str, Any]]] = None
        path_placebos: Optional[Dict[Tuple[int, ...], Dict[int, Dict[str, Any]]]] = None
        path_cumulated_event_study: Optional[Dict[Tuple[int, ...], Dict[int, Dict[str, Any]]]] = (
            None
        )
        if (
            (self.by_path is not None or self.paths_of_interest is not None)
            and L_max is not None
            and L_max >= 1
            and multi_horizon_dids is not None
        ):
            _df_s_bp = _effective_df_survey(resolved_survey, _replicate_n_valid_list)
            path_effects = _compute_path_effects(
                D_mat=D_mat,
                Y_mat=Y_mat,
                N_mat=N_mat,
                baselines=baselines,
                first_switch_idx=first_switch_idx_arr,
                switch_direction=switch_direction_arr,
                T_g=T_g_arr,
                L_max=L_max,
                by_path=self.by_path,
                paths_of_interest=self.paths_of_interest,
                cohorts=_cohorts,
                multi_horizon_dids=multi_horizon_dids,
                all_groups=all_groups,
                alpha=self.alpha,
                df_inference=_inference_df(_df_s_bp, resolved_survey),
                set_ids=set_ids_arr,
                obs_survey_info=_obs_survey_info,
                eligible_groups=eligible_groups_var,
                replicate_n_valid_list=_replicate_n_valid_list,
                survey_effects=_survey_effects,
                differenced=_is_trends_linear,
                drop_larger_lower=self.drop_larger_lower,
                cumulated_out=(
                    (_path_cumulated_se, _path_cumulated_cancels) if _is_trends_linear else None
                ),
            )
            # NOTE: per-path cumulated layer is computed AFTER the
            # bootstrap propagation block below (search for
            # `path_cumulated_event_study =`). Its SEs are those of the
            # summed scores (_path_cumulated_se, which the bootstrap
            # replaces); the final per-horizon SEs only decide whether
            # they are reported. This
            # mirrors the global `linear_trends_effects` cumulation
            # which also runs after the event_study bootstrap propagation.

        # Phase 2: placebos, normalized effects, cost-benefit delta
        multi_horizon_placebos: Optional[Dict[int, Dict[str, Any]]] = None
        placebo_horizon_if: Optional[Dict[int, Tuple[np.ndarray, np.ndarray]]] = None
        placebo_horizon_se: Optional[Dict[int, float]] = None
        placebo_horizon_inference: Optional[Dict[int, Dict[str, Any]]] = None
        normalized_effects_dict: Optional[Dict[int, Dict[str, Any]]] = None
        cost_benefit_result: Optional[Dict[str, Any]] = None
        cost_benefit_se_analytical = float("nan")
        _delta_split = False

        if L_max is not None and L_max >= 1 and multi_horizon_dids is not None:
            # Dynamic placebos DID^{pl}_l
            if self.placebo:
                multi_horizon_placebos = _compute_multi_horizon_placebos(
                    D_mat=D_mat,
                    Y_mat=Y_mat,
                    N_mat=N_mat,
                    baselines=baselines,
                    first_switch_idx=first_switch_idx_arr,
                    switch_direction=switch_direction_arr,
                    T_g=T_g_arr,
                    L_max=L_max,
                    set_ids=set_ids_arr,
                    cohorts=_cohorts if _survey_effects is None else None,
                )
                # Surface placebo A11 warnings
                pl_a11 = multi_horizon_placebos.pop("_a11_warnings", None)  # type: ignore[call-overload]  # sentinel str key in int-keyed dict
                if pl_a11:
                    warnings.warn(
                        f"Multi-horizon placebo control-availability "
                        f"violations in {len(pl_a11)} (group, lag) pair(s): "
                        f"affected groups are excluded from N^{{pl}}_l "
                        f"(no observed controls). Examples: "
                        + ", ".join(pl_a11[:3])
                        + (f" (and {len(pl_a11) - 3} more)" if len(pl_a11) > 3 else ""),
                        UserWarning,
                        stacklevel=2,
                    )

            # Placebo IF computation + analytical SE
            if multi_horizon_placebos is not None:
                _coef_pl: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
                placebo_horizon_if = _compute_per_group_if_placebo_horizon(
                    D_mat=D_mat,
                    Y_mat=Y_mat,
                    N_mat=N_mat,
                    baselines=baselines,
                    first_switch_idx=first_switch_idx_arr,
                    switch_direction=switch_direction_arr,
                    T_g=T_g_arr,
                    L_max=L_max,
                    compute_per_period=_obs_survey_info is not None,
                    set_ids=set_ids_arr,
                    coef_out=None if _survey_effects is None else _coef_pl,
                )
                # Per-placebo-horizon analytical SE via cohort recentering
                # (same pattern as positive-horizon SE at Step 12c).
                placebo_horizon_se = {}
                placebo_horizon_inference = {}
                # placebo_horizon_if is computed unconditionally in this branch.
                assert placebo_horizon_if is not None
                # Cache per-placebo-horizon cohort-recentered per-cell
                # IF tensors for the bootstrap block below (same
                # pattern as _mh_pp_cache for positive horizons).
                _pl_pp_cache: Dict[int, np.ndarray] = {}
                _pl_centered_cache: Dict[int, np.ndarray] = {}
                for lag_l in range(1, L_max + 1):
                    pl_data = multi_horizon_placebos.get(lag_l)
                    if pl_data is None or pl_data["N_pl_l"] == 0:
                        placebo_horizon_se[lag_l] = float("nan")
                        continue
                    U_pl, U_pp_pl = placebo_horizon_if[lag_l]
                    U_pl_elig = U_pl[eligible_mask_var]
                    _cohorts_l = _cohorts
                    if _survey_effects is not None:
                        _cohorts_l = _survey_effects.cohorts(
                            -lag_l, _coef_pl.pop(lag_l), _cohorts, _is_trends_linear
                        )
                    _cohorts_l = _cohorts_l.select(eligible_mask_var)
                    U_centered_pl_l = _cohort_recenter(U_pl_elig, _cohorts_l)
                    _pl_centered_cache[lag_l] = U_centered_pl_l
                    if U_pp_pl is not None:
                        U_centered_pp_pl_l: Optional[np.ndarray] = _cohort_recenter_per_period(
                            U_pp_pl[eligible_mask_var], _cohorts_l
                        )
                        _pl_pp_cache[lag_l] = U_centered_pp_pl_l
                    else:
                        U_centered_pp_pl_l = None
                    _elig_groups_pl = [
                        all_groups[g] for g in range(len(all_groups)) if eligible_mask_var[g]
                    ]
                    se_pl_l, n_valid_pl_l = _compute_se(
                        U_centered=U_centered_pl_l,
                        divisor=pl_data["N_pl_l"],
                        obs_survey_info=_obs_survey_info,
                        eligible_groups=_elig_groups_pl,
                        U_centered_per_period=U_centered_pp_pl_l,
                    )
                    if n_valid_pl_l is not None:
                        _replicate_n_valid_list.append(n_valid_pl_l)
                    placebo_horizon_se[lag_l] = se_pl_l
                    pl_val = pl_data["placebo_l"]
                    _df_s = _effective_df_survey(resolved_survey, _replicate_n_valid_list)
                    t_pl_l, p_pl_l, ci_pl_l = safe_inference(
                        pl_val,
                        se_pl_l,
                        alpha=self.alpha,
                        df=_inference_df(_df_s, resolved_survey),
                    )
                    placebo_horizon_inference[lag_l] = {
                        "effect": pl_val,
                        "se": se_pl_l,
                        "t_stat": t_pl_l,
                        "p_value": p_pl_l,
                        "conf_int": ci_pl_l,
                        "n_obs": pl_data["N_pl_l"],
                    }

            # Per-path backward-horizon placebos under by_path. Sibling
            # of the per-path event-study computation above; keyed by
            # path tuple -> negative-int lag (-l for lag l) to match
            # `placebo_event_study`'s convention. Inherits the cross-
            # path cohort-sharing SE deviation from R documented for
            # `path_effects` (full-panel cohort-centered plug-in vs
            # R's per-path re-run).
            if (
                (self.by_path is not None or self.paths_of_interest is not None)
                and self.placebo
                and multi_horizon_placebos is not None
            ):
                _df_s_bp_pl = _effective_df_survey(resolved_survey, _replicate_n_valid_list)
                path_placebos = _compute_path_placebos(
                    D_mat=D_mat,
                    Y_mat=Y_mat,
                    N_mat=N_mat,
                    baselines=baselines,
                    first_switch_idx=first_switch_idx_arr,
                    switch_direction=switch_direction_arr,
                    T_g=T_g_arr,
                    L_max=L_max,
                    by_path=self.by_path,
                    paths_of_interest=self.paths_of_interest,
                    cohorts=_cohorts,
                    multi_horizon_placebos=multi_horizon_placebos,
                    alpha=self.alpha,
                    df_inference=_inference_df(_df_s_bp_pl, resolved_survey),
                    set_ids=set_ids_arr,
                    obs_survey_info=_obs_survey_info,
                    eligible_groups=eligible_groups_var,
                    replicate_n_valid_list=_replicate_n_valid_list,
                    survey_effects=_survey_effects,
                    differenced=_is_trends_linear,
                )

            # Per-path inference for replicate-weight designs is
            # recomputed in the final block below (alongside
            # global event-study / placebo / heterogeneity surfaces),
            # so it reflects the FINAL `_replicate_n_valid_list` after
            # heterogeneity / overall / joiners / leavers IF sites
            # have appended their own `n_valid` values. Computing it
            # here would only see per-path appends and miss any later
            # df shrinkage from those subsequent IF sites.

            # Normalized effects DID^n_l (suppressed under trends_linear
            # because event_study_effects holds second-differences DID^{fd}_l,
            # not level effects - normalizing second-differences is wrong)
            if not _is_trends_linear:
                normalized_effects_dict = _compute_normalized_effects(
                    multi_horizon_dids=multi_horizon_dids,
                    D_mat=D_mat,
                    baselines=baselines,
                    first_switch_idx=first_switch_idx_arr,
                    L_max=L_max,
                )

            # Cost-benefit delta (only meaningful when L_max >= 2), computed
            # before the IF pass above. Under trends_linear the fit reports
            # no delta (cumulated effects are on linear_trends_effects), so
            # neither it nor its warnings are computed.
            if _cb_pre is not None:
                cost_benefit_result = _cb_pre
                _cb_leavers = bool(cost_benefit_result.get("has_leavers", False))
                _cb_crossing = bool(cost_benefit_result.get("has_baseline_crossing", False))
                if _cb_leavers or _cb_crossing:
                    _a7_parts = []
                    if _cb_leavers:
                        _a7_parts.append(
                            "leavers present. The cost-benefit delta pools "
                            "joiners and leavers with direction-signed treatment "
                            "increments; the paper recommends analyzing each "
                            "direction separately, available as delta_joiners and "
                            "delta_leavers on results.cost_benefit_delta"
                        )
                    if _cb_crossing:
                        _a7_parts.append(
                            "some switchers' treatment crosses back past their "
                            "baseline (a negative signed increment). Splitting by "
                            "switch direction does not restore Assumption 7 for "
                            "these paths, and delta is then a pooled signed ratio "
                            "rather than the paper's cost-benefit parameter"
                        )
                    _a7_msg = "Assumption 7 (D_{g,t} >= D_{g,1}) is violated: " + "; ".join(
                        _a7_parts
                    )
                    if not cost_benefit_result.get("total_dose", 0.0) > 0:
                        _a7_msg += (
                            ". The pooled sum of signed treatment increments is "
                            "not positive, so the cost-benefit delta headline is NaN"
                        )
                    warnings.warn(_a7_msg + ".", UserWarning, stacklevel=2)

                if not _is_trends_linear:
                    _cb_se, _cb_n_valid = _cost_benefit_delta_se(
                        delta=float(cost_benefit_result["delta"]),
                        weights=cost_benefit_result.get("weights", {}),
                        multi_horizon_dids=multi_horizon_dids,
                        centered=_mh_centered_cache,
                        centered_pp=_mh_pp_cache,
                        horizon_se=multi_horizon_se or {},
                        obs_survey_info=_obs_survey_info,
                        eligible_groups=eligible_groups_var,
                        # Bootstrap fits report the bootstrap's delta and
                        # warn from there; one warning per fit.
                        warn_on_cancel=self.n_bootstrap == 0,
                    )
                    cost_benefit_se_analytical = _cb_se
                    if _survey_effects is not None:
                        # Every positive weight is N_l over the same total.
                        _survey_effects.combine(
                            "delta",
                            [l_w for l_w, w in cost_benefit_result["weights"].items() if w > 0],
                        )
                    if _cb_n_valid is not None:
                        _replicate_n_valid_list.append(_cb_n_valid)
                    if (
                        _obs_survey_info is not None
                        and np.isfinite(cost_benefit_result["delta"])
                        and _delta_endpoints_differ(
                            _erased_spec,
                            _obs_survey_info["resolved"],
                            _obs_survey_info["group_ids"],
                            _obs_survey_info["time_ids"],
                            _obs_survey_info["weights"],
                            all_groups,
                            all_periods,
                        )
                    ):
                        _delta_split = True

        # ------------------------------------------------------------------
        # Step 13-16: Cohort identification, influence-function vectors,
        #             cohort-recentered plug-in variance
        # ------------------------------------------------------------------
        (
            U_centered_overall,
            n_groups_for_overall_var,
            n_cohorts,
            n_groups_dropped_never_switching,
            U_centered_joiners,
            U_centered_leavers,
            _eligible_group_ids,
            U_centered_pp_overall,
            U_centered_pp_joiners,
            U_centered_pp_leavers,
        ) = _compute_cohort_recentered_inputs(
            D_mat=D_mat,
            # Phase 1 IF uses per-period structure: use raw outcomes
            # when controls or trends_linear transform Y_mat.
            Y_mat=(
                Y_mat_raw
                if controls is not None
                else (y_pivot.to_numpy() if _is_trends_linear else Y_mat)
            ),
            N_mat=N_mat_orig,
            n_10_t_arr=n_10_t_arr,
            n_00_t_arr=n_00_t_arr,
            n_01_t_arr=n_01_t_arr,
            n_11_t_arr=n_11_t_arr,
            a11_plus_zeroed_arr=a11_plus_zeroed_arr,
            a11_minus_zeroed_arr=a11_minus_zeroed_arr,
            all_groups=all_groups,
            switch_direction=switch_direction_arr,
            cohorts=_cohorts_did_m,
            compute_per_period=_obs_survey_info is not None,
            # With L_max, DID_M and its parts are reported only on
            # ``bootstrap_results``.
            erased_share_out=(
                _did_m_erased_shares
                if _survey_effects is None and (L_max is None or self.n_bootstrap > 0)
                else None
            ),
            survey_effects=_survey_effects,
        )

        # Analytical SE for DID_M (survey-aware when survey_design provided)
        overall_se, n_valid_overall = _compute_se(
            U_centered=U_centered_overall,
            divisor=N_S,
            obs_survey_info=_obs_survey_info,
            eligible_groups=_eligible_group_ids,
            U_centered_per_period=U_centered_pp_overall,
        )
        if n_valid_overall is not None:
            _replicate_n_valid_list.append(n_valid_overall)
        # Detect the degenerate-cohort case: every variance-eligible group
        # forms its own (D_{g,1}, F_g, S_g) cohort, so the centered
        # influence function is identically zero and `_plugin_se` returns
        # NaN. Surface this as a UserWarning so users see the variance is
        # unidentified rather than silently mistaking NaN for "missing
        # data" or 0.0 for infinite precision. The bootstrap path inherits
        # the same degeneracy on this panel because it multiplies the
        # same all-zero centered IF by random weights.
        # Only when the centered scores themselves are zero: a NaN SE from
        # another cause (e.g. a survey design whose strata were all removed)
        # is explained by that path's own warning.
        if (
            np.isnan(overall_se)
            and n_groups_for_overall_var > 0
            and N_S > 0
            and (
                not np.any(U_centered_pp_overall)
                if _dcdh_uses_cell_allocator(
                    U_centered_pp_overall, _eligible_group_ids, _obs_survey_info
                )
                else not np.any(U_centered_overall)
            )
        ):
            if n_cohorts >= n_groups_for_overall_var:
                _cause = (
                    f"every variance-eligible group forms its own "
                    f"{_cohorts_did_m.label} cohort "
                    f"({n_groups_for_overall_var} groups across {n_cohorts} "
                    f"cohorts), so the centered influence function vector is "
                    f"identically zero"
                )
                _remedy = (
                    " To get a non-degenerate analytical SE, include more "
                    "groups so cohorts have peers (real-world panels "
                    "typically have G >> K)."
                )
            else:
                _cause = (
                    f"the groups' influence function values are identical "
                    f"within each {_cohorts_did_m.label} cohort "
                    f"({n_groups_for_overall_var} groups across {n_cohorts} "
                    f"cohorts), so the centered influence function vector is "
                    f"zero (no variation left to estimate the variance from)"
                )
                _remedy = ""
            warnings.warn(
                f"Cohort-recentered analytical variance is unidentified: "
                f"{_cause}. The DID_M point estimate is still "
                f"valid; SE / t_stat / p_value / conf_int are NaN-"
                f"consistent.{_remedy} The bootstrap path "
                f"inherits the same degeneracy on this data.",
                UserWarning,
                stacklevel=2,
            )
        _df_survey = _effective_df_survey(resolved_survey, _replicate_n_valid_list)
        overall_t, overall_p, overall_ci = safe_inference(
            overall_att,
            overall_se,
            alpha=self.alpha,
            df=_inference_df(_df_survey, resolved_survey),
        )

        # Joiners SE (uses joiner-only centered IF; conservative bound)
        if joiners_available:
            joiners_se, n_valid_joiners = _compute_se(
                U_centered=U_centered_joiners,
                divisor=joiner_total,
                obs_survey_info=_obs_survey_info,
                eligible_groups=_eligible_group_ids,
                U_centered_per_period=U_centered_pp_joiners,
            )
            if n_valid_joiners is not None:
                _replicate_n_valid_list.append(n_valid_joiners)
            _df_survey = _effective_df_survey(resolved_survey, _replicate_n_valid_list)
            joiners_t, joiners_p, joiners_ci = safe_inference(
                joiners_att,
                joiners_se,
                alpha=self.alpha,
                df=_inference_df(_df_survey, resolved_survey),
            )
        else:
            joiners_se, joiners_t, joiners_p, joiners_ci = (
                float("nan"),
                float("nan"),
                float("nan"),
                (float("nan"), float("nan")),
            )

        # Leavers SE
        if leavers_available:
            leavers_se, n_valid_leavers = _compute_se(
                U_centered=U_centered_leavers,
                divisor=leaver_total,
                obs_survey_info=_obs_survey_info,
                eligible_groups=_eligible_group_ids,
                U_centered_per_period=U_centered_pp_leavers,
            )
            if n_valid_leavers is not None:
                _replicate_n_valid_list.append(n_valid_leavers)
            _df_survey = _effective_df_survey(resolved_survey, _replicate_n_valid_list)
            leavers_t, leavers_p, leavers_ci = safe_inference(
                leavers_att,
                leavers_se,
                alpha=self.alpha,
                df=_inference_df(_df_survey, resolved_survey),
            )
        else:
            leavers_se, leavers_t, leavers_p, leavers_ci = (
                float("nan"),
                float("nan"),
                float("nan"),
                (float("nan"), float("nan")),
            )

        # Phase 1 per-period placebo (L_max=None): SE is NaN because the
        # per-period DID_M^pl aggregation path does not have an IF
        # derivation. Multi-horizon placebos (L_max >= 1) use the per-group
        # placebo IF computed above and have valid SE.
        placebo_se = float("nan")
        placebo_t = float("nan")
        placebo_p = float("nan")
        placebo_ci: Tuple[float, float] = (float("nan"), float("nan"))
        if placebo_available and L_max is None:
            warnings.warn(
                "Single-period placebo SE (L_max=None) is NaN. The "
                "per-period DID_M^pl aggregation path does not have an "
                "influence-function derivation. Use L_max >= 1 for "
                "multi-horizon placebos with valid SE. The placebo "
                "point estimate (results.placebo_effect) is still "
                "meaningful.",
                UserWarning,
                stacklevel=2,
            )

        # ------------------------------------------------------------------
        # Step 18: Build per-period decomposition with explicit n_*_t fields
        # ------------------------------------------------------------------
        n_treated_obs_post = int(N_mat[D_mat == 1].sum())

        # ------------------------------------------------------------------
        # Step 19: Bootstrap if requested
        # ------------------------------------------------------------------
        bootstrap_results: Optional[DCDHBootstrapResults] = None
        if self.n_bootstrap > 0:
            if resolved_survey is not None:
                # Replicate-weight designs have their own closed-form
                # variance (Rao-Wu / BRR / Fay / JK1 / JKn / SDR via
                # compute_replicate_if_variance). Combining replicate
                # variance with a multiplier bootstrap would double-count
                # variance. Match library precedent:
                # efficient_did.py:989, staggered.py:1869,
                # two_stage.py:251-253.
                if (
                    resolved_survey.replicate_weights is not None
                    and resolved_survey.replicate_weights.shape[1] > 0
                ):
                    raise NotImplementedError(
                        "dCDH survey support rejects the combination of "
                        "replicate weights and n_bootstrap > 0. Replicate-"
                        "weight variance is closed-form "
                        "(compute_replicate_if_variance); use n_bootstrap=0. "
                        "For a bootstrap-based SE, use a strata/PSU design "
                        "instead of replicate weights."
                    )

                # The multiplier bootstrap draws plain PSU / group weights:
                # the design's finite-population correction does not enter
                # (tracked in TODO.md). Say so rather than report bootstrap
                # inference that silently differs from the analytical route.
                if getattr(resolved_survey, "fpc", None) is not None:
                    warnings.warn(
                        "ChaisemartinDHaultfoeuille's multiplier bootstrap does "
                        "not apply the survey design's finite-population "
                        "correction (fpc): with n_bootstrap > 0 the bootstrap "
                        "SEs, p-values and confidence intervals ignore it, so "
                        "they are too wide when a material share of PSUs is "
                        "sampled (a census still shows positive bootstrap "
                        "variance). The analytical route (n_bootstrap=0) "
                        "applies the correction.",
                        UserWarning,
                        stacklevel=2,
                    )

                # Warning fires only when PSU is **strictly coarser
                # than group** on an otherwise within-group-constant
                # design (multiple eligible groups share a PSU label
                # but no group spans more than one PSU). Two regimes
                # are explicitly excluded:
                # - PSU=group (auto-inject default): identity-map
                #   fast path — no warning needed.
                # - Within-group-varying PSU: the cell-level
                #   allocator honors the per-cell PSU structure;
                #   "n_psu < n_groups" is expected whenever cells
                #   of a group share a PSU with cells of another
                #   group, which does not indicate coarser-than-group
                #   clustering in the Hall-Mammen sense.
                # Count unique PSUs across ALL positive-weight obs of
                # eligible groups AND detect within-group-varying
                # PSU; suppress the warning in that regime.
                psu_arr_warn = getattr(resolved_survey, "psu", None)
                if psu_arr_warn is None or _obs_survey_info is None:
                    # No PSU info — can't compare to group count.
                    n_psu_eff_warn, n_groups_eff_warn = -1, -1
                    psu_varies_within_warn = False
                else:
                    obs_gids_warn = np.asarray(_obs_survey_info["group_ids"])
                    obs_ws_warn = np.asarray(_obs_survey_info["weights"], dtype=np.float64)
                    pos_mask_warn = obs_ws_warn > 0
                    psu_codes_warn = np.asarray(psu_arr_warn)
                    eligible_gid_set = set(_eligible_group_ids)
                    elig_obs_mask_warn = pos_mask_warn & np.array(
                        [g in eligible_gid_set for g in obs_gids_warn],
                        dtype=bool,
                    )
                    if elig_obs_mask_warn.any():
                        elig_psu_labels_arr = psu_codes_warn[elig_obs_mask_warn]
                        n_psu_eff_warn = int(len(np.unique(elig_psu_labels_arr)))
                        n_groups_eff_warn = len(_eligible_group_ids)
                        # Detect within-group-varying PSU on the
                        # eligible subset so we can suppress the
                        # "strictly coarser PSU" warning there.
                        psu_varies_within_warn = bool(
                            pd.DataFrame(
                                {
                                    "g": obs_gids_warn[elig_obs_mask_warn],
                                    "p": elig_psu_labels_arr,
                                }
                            )
                            .groupby("g")["p"]
                            .nunique()
                            .gt(1)
                            .any()
                        )
                    else:
                        n_psu_eff_warn, n_groups_eff_warn = -1, -1
                        psu_varies_within_warn = False
                if 0 <= n_psu_eff_warn < n_groups_eff_warn and not psu_varies_within_warn:
                    warnings.warn(
                        f"Bootstrap with survey_design uses Hall-Mammen "
                        f"wild multiplier weights at the PSU level "
                        f"(n_psu={n_psu_eff_warn} PSUs across "
                        f"n_groups={n_groups_eff_warn} groups). For "
                        f"designs with substantially unequal PSU sizes, "
                        f"the wild bootstrap may under-cover relative to "
                        f"analytical TSL inference; consider "
                        f"n_bootstrap=0 for the TSL variance. If n_psu "
                        f"is close to n_groups, lonely-PSU removal "
                        f"(lonely_psu='remove') may be collapsing "
                        f"singletons.",
                        UserWarning,
                        stacklevel=2,
                    )
            joiners_inputs = (
                (U_centered_joiners, joiner_total, joiners_att, U_centered_pp_joiners)
                if joiners_available
                else None
            )
            leavers_inputs = (
                (U_centered_leavers, leaver_total, leavers_att, U_centered_pp_leavers)
                if leavers_available
                else None
            )
            # Phase 1 placebo bootstrap: the Phase 1 per-period placebo
            # DID_M^pl still uses NaN SE (no IF derivation for the
            # per-period aggregation). The multi-horizon placebo bootstrap
            # below handles Phase 2+ placebos when placebo_horizon_if is
            # available.
            placebo_inputs = None

            # Phase 2: build placebo-horizon bootstrap inputs from the
            # cohort-centered placebo IF vectors.
            pl_boot_inputs = None
            if (
                placebo_horizon_if is not None
                and multi_horizon_placebos is not None
                and L_max is not None
                and L_max >= 1
            ):
                pl_boot_inputs = {}
                for lag_l in range(1, L_max + 1):
                    pl_data = multi_horizon_placebos.get(lag_l)
                    if pl_data is None or pl_data["N_pl_l"] == 0:
                        continue
                    pl_boot_inputs[lag_l] = (
                        _pl_centered_cache[lag_l],
                        pl_data["N_pl_l"],
                        pl_data["placebo_l"],
                        _pl_pp_cache.get(lag_l),
                    )

            # Phase 2: build multi-horizon bootstrap inputs from the
            # cohort-centered IF vectors computed in Step 12c.
            mh_boot_inputs = None
            if (
                multi_horizon_if is not None
                and multi_horizon_dids is not None
                and multi_horizon_se is not None
                and L_max is not None
                and L_max >= 1
            ):
                mh_boot_inputs = {}
                # Include ALL horizons 1..L_max so the sup-t critical
                # value is calibrated over the same set that receives
                # cband_conf_int. For l=1, use the per-group IF (not
                # the Phase 1 per-period IF) so the bootstrap matches
                # the event_study_effects[1] estimand.
                for l_h in range(1, L_max + 1):
                    h_data = multi_horizon_dids.get(l_h)
                    if h_data is None or h_data["N_l"] == 0:
                        continue
                    mh_boot_inputs[l_h] = (
                        _mh_centered_cache[l_h],
                        h_data["N_l"],
                        h_data["did_l"],
                        _mh_pp_cache.get(l_h),
                    )

            # Under a survey design with PSU information, build both
            # (a) a group-level `group_id_to_psu_code` dict (one PSU
            # code per eligible group) and (b) a per-cell PSU tensor
            # `psu_codes_per_cell` of shape (n_eligible, n_periods).
            # The bootstrap mixin's dispatcher inspects (b) to decide
            # whether PSU is within-group-constant: when constant, it
            # runs the legacy group-level bootstrap via (a) for
            # bit-identity with pre-release behavior; when varying,
            # it switches to the cell-level wild PSU bootstrap that
            # draws one multiplier per (g, t)'s PSU. Under auto-inject
            # `psu=group` each group has a unique PSU code and every
            # cell of a group shares it — the dispatcher routes to
            # the legacy path and the identity-map fast path
            # reproduces the pre-PSU behavior bit-for-bit. See
            # REGISTRY.md ChaisemartinDHaultfoeuille Survey +
            # bootstrap contract Note.
            group_id_to_psu_code_bootstrap: Optional[Dict[Any, int]] = None
            eligible_group_ids_bootstrap: Optional[np.ndarray] = None
            psu_codes_per_cell_bootstrap: Optional[np.ndarray] = None
            if (
                resolved_survey is not None
                and getattr(resolved_survey, "psu", None) is not None
                and _obs_survey_info is not None
            ):
                obs_psu_codes = np.asarray(resolved_survey.psu)
                obs_gids_boot = np.asarray(_obs_survey_info["group_ids"])
                obs_tids_boot = np.asarray(_obs_survey_info["time_ids"])
                obs_weights_boot = np.asarray(_obs_survey_info["weights"], dtype=np.float64)
                pos_mask_boot = obs_weights_boot > 0
                n_elig_boot = len(_eligible_group_ids)
                n_per_boot = len(all_periods)
                # Not a dict lookup: before numpy 2.2, a datetime64 value and
                # the equal pandas Timestamp hash differently.
                g_idx_arr = pd.Index(_eligible_group_ids).get_indexer(obs_gids_boot)
                t_idx_arr = pd.Index(all_periods).get_indexer(obs_tids_boot)
                # Factor PSU labels to dense int codes over the
                # **eligible-subset** positive-weight observations only
                # (not the full positive-weight population). Restricting
                # to eligible obs ensures the resulting dense codes
                # range ONLY over PSUs actually used by variance-
                # eligible groups, so downstream n_psu = max(code) + 1
                # is exact: no gaps from singleton-baseline-excluded
                # groups that would silently trigger the identity
                # fast path in `_generate_psu_or_group_weights`.
                elig_obs_mask = pos_mask_boot & (g_idx_arr >= 0) & (t_idx_arr >= 0)
                elig_psu_labels = obs_psu_codes[elig_obs_mask]
                dense_per_row: Optional[np.ndarray] = None
                if elig_psu_labels.size > 0:
                    _, elig_dense_codes = np.unique(
                        elig_psu_labels,
                        return_inverse=True,
                    )
                    elig_dense_codes = np.asarray(elig_dense_codes, dtype=np.int64)
                    dense_per_row = np.full(
                        len(obs_psu_codes),
                        -1,
                        dtype=np.int64,
                    )
                    dense_per_row[elig_obs_mask] = elig_dense_codes

                # Per-cell PSU tensor: (n_eligible, n_periods), -1 sentinel
                # for ineligible / zero-weight cells. Populated
                # unconditionally when `dense_per_row` exists — a row
                # that ends up all-sentinel (eligible group with no
                # positive-weight obs) is masked out at unroll time,
                # not by discarding the entire tensor. See also the
                # dispatcher's `_psu_varies_within_group` helper which
                # ignores sentinel entries row-wise.
                if dense_per_row is not None:
                    psu_codes_per_cell = np.full(
                        (n_elig_boot, n_per_boot),
                        -1,
                        dtype=np.int64,
                    )
                    psu_codes_per_cell[
                        g_idx_arr[elig_obs_mask],
                        t_idx_arr[elig_obs_mask],
                    ] = dense_per_row[elig_obs_mask]
                    psu_codes_per_cell_bootstrap = psu_codes_per_cell

                    # Group-level dict: one PSU code per eligible
                    # group. For rows that are all-sentinel (eligible
                    # group has no positive-weight obs), assign code
                    # `0` as a harmless placeholder — the group's IF
                    # mass is zero, so the bootstrap multiplier it
                    # receives is irrelevant on either the legacy or
                    # the cell-level path. Always populate the dict
                    # so the legacy group-level path keeps clustering
                    # correctly when psu_varies=False even if some
                    # eligible groups happen to have no positive-
                    # weight obs.
                    group_psu_labels: List[int] = []
                    for i in range(n_elig_boot):
                        row = psu_codes_per_cell[i]
                        valid = row[row >= 0]
                        if valid.size == 0:
                            group_psu_labels.append(0)
                        else:
                            group_psu_labels.append(int(valid[0]))
                    group_id_to_psu_code_bootstrap = {
                        gid: code for gid, code in zip(_eligible_group_ids, group_psu_labels)
                    }
                    # Object dtype keeps wide integer labels exact.
                    eligible_group_ids_bootstrap = pd.Index(
                        _eligible_group_ids, dtype=object
                    ).to_numpy()

            # Collect per-(path, horizon) bootstrap inputs when by_path is
            # active. Uses the sibling helper to walk the same enumeration
            # / per-path IF / cohort-recentering pipeline that
            # `_compute_path_effects` uses (kept separate per the review
            # architectural preference — see `_collect_path_bootstrap_inputs`).
            path_bootstrap_inputs = None
            if (
                (self.by_path is not None or self.paths_of_interest is not None)
                and L_max is not None
                and L_max >= 1
                and multi_horizon_dids is not None
                and path_effects is not None
                and len(path_effects) > 0
            ):
                path_bootstrap_inputs = _collect_path_bootstrap_inputs(
                    D_mat=D_mat,
                    Y_mat=Y_mat,
                    N_mat=N_mat,
                    baselines=baselines,
                    first_switch_idx=first_switch_idx_arr,
                    switch_direction=switch_direction_arr,
                    T_g=T_g_arr,
                    L_max=L_max,
                    by_path=self.by_path,
                    paths_of_interest=self.paths_of_interest,
                    cohorts=_cohorts,
                    multi_horizon_dids=multi_horizon_dids,
                    path_effects=path_effects,
                    set_ids=set_ids_arr,
                )

            # Sibling collector for per-path backward placebos. Mirrors
            # the path_bootstrap_inputs gating: only invoke when by_path
            # + placebo are both active, multi_horizon_placebos is
            # populated, and analytical path_placebos returned a non-
            # empty dict.
            path_placebo_bootstrap_inputs = None
            if (
                (self.by_path is not None or self.paths_of_interest is not None)
                and self.placebo
                and L_max is not None
                and L_max >= 1
                and multi_horizon_placebos is not None
                and path_placebos is not None
                and len(path_placebos) > 0
            ):
                path_placebo_bootstrap_inputs = _collect_path_placebo_bootstrap_inputs(
                    D_mat=D_mat,
                    Y_mat=Y_mat,
                    N_mat=N_mat,
                    baselines=baselines,
                    first_switch_idx=first_switch_idx_arr,
                    switch_direction=switch_direction_arr,
                    T_g=T_g_arr,
                    L_max=L_max,
                    by_path=self.by_path,
                    paths_of_interest=self.paths_of_interest,
                    cohorts=_cohorts,
                    multi_horizon_placebos=multi_horizon_placebos,
                    path_placebos=path_placebos,
                    set_ids=set_ids_arr,
                )

            br = self._compute_dcdh_bootstrap(
                n_groups_for_overall=n_groups_for_overall_var,
                u_centered_overall=U_centered_overall,
                divisor_overall=N_S,
                original_overall=overall_att,
                joiners_inputs=joiners_inputs,
                leavers_inputs=leavers_inputs,
                placebo_inputs=placebo_inputs,
                multi_horizon_inputs=mh_boot_inputs,
                cumulated_inputs=_cumulated_boot_inputs,
                cumulate_paths=_is_trends_linear,
                placebo_horizon_inputs=pl_boot_inputs,
                path_bootstrap_inputs=path_bootstrap_inputs,
                path_placebo_bootstrap_inputs=path_placebo_bootstrap_inputs,
                group_id_to_psu_code=group_id_to_psu_code_bootstrap,
                eligible_group_ids=eligible_group_ids_bootstrap,
                u_per_period_overall=U_centered_pp_overall,
                psu_codes_per_cell=psu_codes_per_cell_bootstrap,
                cost_benefit_inputs=(
                    (
                        dict(cost_benefit_result.get("weights", {})),
                        float(cost_benefit_result["delta"]),
                    )
                    if cost_benefit_result is not None
                    and not _is_trends_linear
                    and L_max is not None
                    and L_max >= 2
                    else None
                ),
            )
            bootstrap_results = br
            _cumulated_se = br.cumulated_ses or {}
            _path_cumulated_se = br.path_cumulated_ses or {}

            # Replace the analytical SE with the bootstrap SE for the
            # targets that have valid bootstrap output, AND propagate
            # the bootstrap percentile p-value and CI directly to the
            # top-level fields. The t-stat is computed from the SE via
            # safe_inference()[0] so the project anti-pattern rule
            # (never compute t_stat = effect / se inline) stays
            # satisfied — bootstrap does not define an alternative
            # t-stat semantic for percentile bootstrap, so the
            # SE-based t-stat is the natural choice.
            #
            # Library precedent: imputation.py:790-805,
            # two_stage.py:778-787, and efficient_did.py:1009-1013 all
            # propagate bootstrap p/CI to the public surface while
            # keeping a SE-derived t-stat. Round 10 brings dCDH in line
            # with that pattern (the prior code silently recomputed
            # normal-theory p/CI from the bootstrap SE, which made the
            # public inference surface a hybrid).
            #
            # See REGISTRY.md ChaisemartinDHaultfoeuille `Note
            # (bootstrap inference surface)` and the regression test
            # ``test_bootstrap_p_value_and_ci_propagated_to_top_level``.
            # Bootstrap contract: once the caller opts into n_bootstrap > 0,
            # bootstrap SE / percentile CI / percentile p-value replace the
            # analytical values. When the bootstrap SE comes back non-finite
            # (e.g., n_bootstrap too small, degenerate bootstrap distribution,
            # zero-IF target), the full inference tuple goes to NaN rather
            # than silently falling back to analytical — mixing bootstrap-
            # contract and analytical-contract semantics within one result
            # object would be a public-surface inconsistency. Same treatment
            # applies to the event_study_effects propagation below and the
            # path_effects propagation further down.
            # ``br.overall_*`` describes delta (not DID_M) when
            # ``overall_target == "delta"``; the delta headline is applied
            # further below, so only a DID_M bootstrap feeds overall_* here.
            if br.overall_target == "DID_M":
                if np.isfinite(br.overall_se):
                    overall_se = br.overall_se
                    overall_p = br.overall_p_value if br.overall_p_value is not None else np.nan
                    overall_ci = br.overall_ci if br.overall_ci is not None else (np.nan, np.nan)
                    overall_t = safe_inference(
                        overall_att,
                        overall_se,
                        alpha=self.alpha,
                        df=_inference_df(_df_survey, resolved_survey),
                    )[0]
                else:
                    overall_se = np.nan
                    overall_p = np.nan
                    overall_ci = (np.nan, np.nan)
                    overall_t = np.nan
            if joiners_available:
                if br.joiners_se is not None and np.isfinite(br.joiners_se):
                    joiners_se = br.joiners_se
                    joiners_p = br.joiners_p_value if br.joiners_p_value is not None else np.nan
                    joiners_ci = br.joiners_ci if br.joiners_ci is not None else (np.nan, np.nan)
                    joiners_t = safe_inference(
                        joiners_att,
                        joiners_se,
                        alpha=self.alpha,
                        df=_inference_df(_df_survey, resolved_survey),
                    )[0]
                else:
                    joiners_se = np.nan
                    joiners_p = np.nan
                    joiners_ci = (np.nan, np.nan)
                    joiners_t = np.nan
            if leavers_available:
                if br.leavers_se is not None and np.isfinite(br.leavers_se):
                    leavers_se = br.leavers_se
                    leavers_p = br.leavers_p_value if br.leavers_p_value is not None else np.nan
                    leavers_ci = br.leavers_ci if br.leavers_ci is not None else (np.nan, np.nan)
                    leavers_t = safe_inference(
                        leavers_att,
                        leavers_se,
                        alpha=self.alpha,
                        df=_inference_df(_df_survey, resolved_survey),
                    )[0]
                else:
                    leavers_se = np.nan
                    leavers_p = np.nan
                    leavers_ci = (np.nan, np.nan)
                    leavers_t = np.nan

        # ------------------------------------------------------------------
        # Step 20: Build the results dataclass
        # ------------------------------------------------------------------
        _did_m_att = overall_att
        # event_study_effects: when L_max is None, l=1 mirrors Phase 1
        # DID_M (per-period path). When L_max >= 1, ALL horizons including
        # l=1 use the per-group DID_{g,l} path for a consistent estimand.
        if multi_horizon_inference is not None and 1 in multi_horizon_inference:
            # Per-group mode: use per-group path for all horizons.
            # When L_max >= 1, the per-group DID_{g,1} is the correct
            # estimand for overall_att (not the binary-only per-period
            # DID_M). This handles both pure non-binary (N_S=0) and
            # mixed binary/non-binary panels (N_S > 0 but incomplete).
            l1_inf = multi_horizon_inference[1]
            overall_att = l1_inf["effect"]
            overall_se = l1_inf["se"]
            overall_t = l1_inf["t_stat"]
            overall_p = l1_inf["p_value"]
            overall_ci = l1_inf["conf_int"]
            event_study_effects: Dict[int, Dict[str, Any]] = dict(multi_horizon_inference)
        else:
            # Phase 1 mode (L_max=None): l=1 from per-period path
            event_study_effects = {
                1: {
                    "effect": overall_att,
                    "se": overall_se,
                    "t_stat": overall_t,
                    "p_value": overall_p,
                    "conf_int": overall_ci,
                    "n_obs": N_S,
                }
            }

        # Phase 2: propagate bootstrap results to event_study_effects.
        # Same bootstrap-contract rule as the overall/joiners/leavers block
        # above and the path_effects block below: non-finite bootstrap SE
        # writes NaN to the full inference tuple rather than falling back
        # to analytical.
        if bootstrap_results is not None and bootstrap_results.event_study_ses:
            for l_h in bootstrap_results.event_study_ses:
                if l_h in event_study_effects:
                    bs_se = bootstrap_results.event_study_ses.get(l_h)
                    bs_ci = (
                        bootstrap_results.event_study_cis.get(l_h)
                        if bootstrap_results.event_study_cis
                        else None
                    )
                    bs_p = (
                        bootstrap_results.event_study_p_values.get(l_h)
                        if bootstrap_results.event_study_p_values
                        else None
                    )
                    eff = event_study_effects[l_h]["effect"]
                    if bs_se is not None and np.isfinite(bs_se):
                        event_study_effects[l_h]["se"] = bs_se
                        event_study_effects[l_h]["p_value"] = bs_p if bs_p is not None else np.nan
                        event_study_effects[l_h]["conf_int"] = (
                            bs_ci if bs_ci is not None else (np.nan, np.nan)
                        )
                        event_study_effects[l_h]["t_stat"] = safe_inference(
                            eff, bs_se, alpha=self.alpha, df=None
                        )[0]
                    else:
                        event_study_effects[l_h]["se"] = np.nan
                        event_study_effects[l_h]["p_value"] = np.nan
                        event_study_effects[l_h]["conf_int"] = (np.nan, np.nan)
                        event_study_effects[l_h]["t_stat"] = np.nan

            # Add sup-t bands to event_study_effects entries
            if bootstrap_results.cband_crit_value is not None:
                crit = bootstrap_results.cband_crit_value
                for l_h in event_study_effects:
                    se = event_study_effects[l_h]["se"]
                    eff = event_study_effects[l_h]["effect"]
                    if np.isfinite(se) and se > 0:
                        event_study_effects[l_h]["cband_conf_int"] = (
                            eff - crit * se,
                            eff + crit * se,
                        )

        # Phase 3: propagate bootstrap results to path_effects (by_path).
        # Mirrors the event_study propagation above: replace the analytical
        # SE / p-value / CI with the bootstrap percentile statistics
        # (Round-10 library convention — `br.path_p_values` and
        # `br.path_cis` are already percentile-based via
        # `compute_effect_bootstrap_stats`), and re-derive the t-stat
        # from the bootstrap SE via `safe_inference` per the anti-pattern
        # rule. Point estimates (`effect`, `n_obs`, `n_groups`,
        # `frequency_rank`) are unchanged from the analytical path.
        if (
            bootstrap_results is not None
            and bootstrap_results.path_ses
            and path_effects is not None
        ):
            for path_key, horizon_ses in bootstrap_results.path_ses.items():
                if path_key not in path_effects:
                    continue
                for l_h, bs_se in horizon_ses.items():
                    if l_h not in path_effects[path_key]["horizons"]:
                        continue
                    bs_ci = (
                        bootstrap_results.path_cis.get(path_key, {}).get(l_h)
                        if bootstrap_results.path_cis
                        else None
                    )
                    bs_p = (
                        bootstrap_results.path_p_values.get(path_key, {}).get(l_h)
                        if bootstrap_results.path_p_values
                        else None
                    )
                    # Bootstrap replaces analytical inference for
                    # this (path, horizon) regardless of outcome. If
                    # the bootstrap SE is non-finite (e.g., n_bootstrap
                    # too small, degenerate bootstrap distribution, or
                    # zero-IF path inherited from the analytical
                    # degenerate-cohort branch), the full inference
                    # tuple goes to NaN — we must NOT fall back to
                    # analytical inference here, since the caller
                    # explicitly chose the bootstrap path by setting
                    # n_bootstrap > 0. Falling back would silently mix
                    # bootstrap-contract semantics with analytical-
                    # contract semantics within the same result
                    # object.
                    eff_p = path_effects[path_key]["horizons"][l_h]["effect"]
                    if bs_se is not None and np.isfinite(bs_se):
                        path_effects[path_key]["horizons"][l_h]["se"] = bs_se
                        path_effects[path_key]["horizons"][l_h]["p_value"] = (
                            bs_p if bs_p is not None else np.nan
                        )
                        path_effects[path_key]["horizons"][l_h]["conf_int"] = (
                            bs_ci if bs_ci is not None else (np.nan, np.nan)
                        )
                        path_effects[path_key]["horizons"][l_h]["t_stat"] = safe_inference(
                            eff_p, bs_se, alpha=self.alpha, df=None
                        )[0]
                    else:
                        path_effects[path_key]["horizons"][l_h]["se"] = np.nan
                        path_effects[path_key]["horizons"][l_h]["p_value"] = np.nan
                        path_effects[path_key]["horizons"][l_h]["conf_int"] = (
                            np.nan,
                            np.nan,
                        )
                        path_effects[path_key]["horizons"][l_h]["t_stat"] = np.nan

        # Per-path cumulated layer (under trends_linear). Computed AFTER
        # the bootstrap propagation block above so that it uses the
        # bootstrap SEs when there are any. Mirrors the global
        # `linear_trends_effects` placement at `:3405-3454` which also
        # runs after the event_study bootstrap propagation. Honors the
        # library-wide NaN-on-invalid bootstrap contract: any non-finite
        # component SE yields a NaN
        # cumulated SE / t / p / CI, regardless of whether the source
        # was an analytical singularity or a non-finite bootstrap draw.
        if (
            (self.by_path is not None or self.paths_of_interest is not None)
            and _is_trends_linear
            and L_max is not None
            and L_max >= 1
            and multi_horizon_dids is not None
            and path_effects is not None
            and len(path_effects) > 0
        ):
            _df_s_bp_cum = _effective_df_survey(resolved_survey, _replicate_n_valid_list)
            path_cumulated_event_study = _compute_path_cumulated_event_study(
                D_mat=D_mat,
                N_mat=N_mat,
                baselines=baselines,
                first_switch_idx=first_switch_idx_arr,
                switch_direction=switch_direction_arr,
                L_max=L_max,
                by_path=self.by_path,
                paths_of_interest=self.paths_of_interest,
                multi_horizon_dids=multi_horizon_dids,
                path_effects=path_effects,
                cumulated_se=_path_cumulated_se,
                cumulated_cancels=_path_cumulated_cancels,
                cancelled=_cancelled,
                alpha=self.alpha,
                df_inference=_inference_df(_df_s_bp_cum, resolved_survey),
                set_ids=set_ids_arr,
            )

        # Phase 3: propagate bootstrap results to per-path placebos
        # (by_path + placebo). Sibling of the path_effects propagation
        # block above. Library-wide NaN-on-invalid bootstrap contract:
        # non-finite bootstrap SE writes NaN to the full inference
        # tuple rather than falling back to the analytical SE -- the
        # caller opted into bootstrap by setting n_bootstrap > 0, and
        # mixing analytical + bootstrap semantics inside one result
        # object is a public-surface inconsistency.
        if (
            bootstrap_results is not None
            and bootstrap_results.path_placebo_ses
            and path_placebos is not None
        ):
            for path_key, lag_ses in bootstrap_results.path_placebo_ses.items():
                if path_key not in path_placebos:
                    continue
                for lag_l, bs_se_pl in lag_ses.items():
                    neg_key = -lag_l
                    if neg_key not in path_placebos[path_key]:
                        continue
                    bs_ci_pl = (
                        bootstrap_results.path_placebo_cis.get(path_key, {}).get(lag_l)
                        if bootstrap_results.path_placebo_cis
                        else None
                    )
                    bs_p_pl = (
                        bootstrap_results.path_placebo_p_values.get(path_key, {}).get(lag_l)
                        if bootstrap_results.path_placebo_p_values
                        else None
                    )
                    eff_pl = path_placebos[path_key][neg_key]["effect"]
                    if bs_se_pl is not None and np.isfinite(bs_se_pl):
                        path_placebos[path_key][neg_key]["se"] = bs_se_pl
                        path_placebos[path_key][neg_key]["p_value"] = (
                            bs_p_pl if bs_p_pl is not None else np.nan
                        )
                        path_placebos[path_key][neg_key]["conf_int"] = (
                            bs_ci_pl if bs_ci_pl is not None else (np.nan, np.nan)
                        )
                        path_placebos[path_key][neg_key]["t_stat"] = safe_inference(
                            eff_pl, bs_se_pl, alpha=self.alpha, df=None
                        )[0]
                    else:
                        path_placebos[path_key][neg_key]["se"] = np.nan
                        path_placebos[path_key][neg_key]["p_value"] = np.nan
                        path_placebos[path_key][neg_key]["conf_int"] = (np.nan, np.nan)
                        path_placebos[path_key][neg_key]["t_stat"] = np.nan

        # Phase 3: propagate per-path sup-t critical values to per-
        # horizon `cband_conf_int` entries on path_effects (by_path +
        # n_bootstrap > 0). Sibling of the OVERALL event-study cband
        # propagation at `:2865-2875`. For each path with a finite
        # crit, write `cband_conf_int = (eff - c_p*se, eff + c_p*se)`
        # into each horizon's dict whose bootstrap-replaced SE is
        # finite > 0. Mirror the OVERALL absent-key pattern: non-finite
        # SE horizons simply don't get the `cband_conf_int` key.
        if (
            bootstrap_results is not None
            and bootstrap_results.path_cband_crit_values is not None
            and path_effects is not None
        ):
            for path_key, crit in bootstrap_results.path_cband_crit_values.items():
                if path_key not in path_effects:
                    continue
                if not np.isfinite(crit):
                    continue
                for l_h, h_dict in path_effects[path_key]["horizons"].items():
                    se = h_dict.get("se", np.nan)
                    eff = h_dict.get("effect", np.nan)
                    if np.isfinite(se) and se > 0:
                        h_dict["cband_conf_int"] = (
                            eff - crit * se,
                            eff + crit * se,
                        )

        # When L_max >= 1 and the per-group path is active, sync
        # overall_* from event_study_effects[1] AFTER bootstrap propagation
        # so that bootstrap SE/p/CI flow to the top-level surface.
        if L_max is not None and L_max >= 1 and 1 in event_study_effects:
            es1 = event_study_effects[1]
            overall_att = es1["effect"]
            overall_se = es1["se"]
            overall_t = es1["t_stat"]
            overall_p = es1["p_value"]
            overall_ci = es1["conf_int"]
            # Sync nested bootstrap_results.overall_* to DID_1 only when
            # L_max == 1. When L_max >= 2 the bootstrap already set them
            # to the cost-benefit delta (overall_target == "delta"), or
            # left them on DID_M under trends_linear.
            if (
                L_max == 1
                and bootstrap_results is not None
                and bootstrap_results.event_study_ses
                and 1 in bootstrap_results.event_study_ses
            ):
                bootstrap_results.overall_se = bootstrap_results.event_study_ses[1]
                bootstrap_results.overall_ci = (
                    bootstrap_results.event_study_cis[1]
                    if bootstrap_results.event_study_cis and 1 in bootstrap_results.event_study_cis
                    else (np.nan, np.nan)
                )
                # Clear the DID_M distribution - it doesn't match the
                # DID_1 summary statistics. The per-horizon bootstrap
                # stats are accessible via event_study_ses/cis/p_values.
                bootstrap_results.bootstrap_distribution = None
                bootstrap_results.overall_target = "DID_1"
                bootstrap_results.overall_p_value = (
                    bootstrap_results.event_study_p_values[1]
                    if bootstrap_results.event_study_p_values
                    and 1 in bootstrap_results.event_study_p_values
                    else np.nan
                )

        # Phase 2: override overall_att with cost-benefit delta when L_max > 1
        effective_overall_att = overall_att
        effective_overall_se = overall_se
        effective_overall_t = overall_t
        effective_overall_p = overall_p
        effective_overall_ci = overall_ci
        if cost_benefit_result is not None and L_max is not None and L_max >= 2:
            delta_val = cost_benefit_result["delta"]
            if not np.isfinite(delta_val):
                # Delta is non-estimable (e.g., no eligible switchers at
                # any horizon). Set all overall_* to NaN rather than
                # silently falling back to the Phase 1 DID_M values,
                # since the results surface labels them as delta.
                effective_overall_att = float("nan")
                effective_overall_se = float("nan")
                effective_overall_t = float("nan")
                effective_overall_p = float("nan")
                effective_overall_ci = (float("nan"), float("nan"))
            else:
                effective_overall_att = delta_val
                if bootstrap_results is not None and bootstrap_results.overall_target == "delta":
                    # Bootstrap contract: bootstrap SE with percentile CI and
                    # p-value; SE-derived t. A non-finite bootstrap SE NaNs
                    # the whole tuple (no fallback to analytical).
                    b_se = bootstrap_results.overall_se
                    if np.isfinite(b_se):
                        effective_overall_se = float(b_se)
                        effective_overall_p = bootstrap_results.overall_p_value
                        effective_overall_ci = bootstrap_results.overall_ci
                        effective_overall_t = safe_inference(
                            delta_val, effective_overall_se, alpha=self.alpha, df=None
                        )[0]
                    else:
                        effective_overall_se = float("nan")
                        effective_overall_t = float("nan")
                        effective_overall_p = float("nan")
                        effective_overall_ci = (float("nan"), float("nan"))
                else:
                    # Analytical: one combined score over the horizons
                    # (cross-horizon covariance included), computed after
                    # the delta itself; NaN when any positive-weight
                    # horizon's SE is NaN (no partial aggregation).
                    delta_se = cost_benefit_se_analytical
                    effective_overall_se = delta_se
                    effective_overall_t, effective_overall_p, effective_overall_ci = safe_inference(
                        delta_val,
                        delta_se,
                        alpha=self.alpha,
                        df=_inference_df(_df_survey, resolved_survey),
                    )

        # Phase 2: build placebo_event_study with negative keys.
        # Use analytical SE from placebo IF (computed above), with
        # bootstrap override when available.
        placebo_event_study_dict: Optional[Dict[int, Dict[str, Any]]] = None
        if multi_horizon_placebos is not None:
            placebo_event_study_dict = {}
            for lag_l, pl_data in multi_horizon_placebos.items():
                if pl_data["N_pl_l"] > 0:
                    # Pull analytical SE from placebo IF computation
                    if placebo_horizon_inference is not None and lag_l in placebo_horizon_inference:
                        inf = placebo_horizon_inference[lag_l]
                        placebo_event_study_dict[-lag_l] = {
                            "effect": inf["effect"],
                            "se": inf["se"],
                            "t_stat": inf["t_stat"],
                            "p_value": inf["p_value"],
                            "conf_int": inf["conf_int"],
                            "n_obs": inf["n_obs"],
                        }
                    else:
                        # Fallback: NaN SE (Phase 1 path or missing IF)
                        pl_se = float("nan")
                        pl_t, pl_p, pl_ci = safe_inference(
                            pl_data["placebo_l"],
                            pl_se,
                            alpha=self.alpha,
                            df=_inference_df(_df_survey, resolved_survey),
                        )
                        placebo_event_study_dict[-lag_l] = {
                            "effect": pl_data["placebo_l"],
                            "se": pl_se,
                            "t_stat": pl_t,
                            "p_value": pl_p,
                            "conf_int": pl_ci,
                            "n_obs": pl_data["N_pl_l"],
                        }
                else:
                    placebo_event_study_dict[-lag_l] = {
                        "effect": float("nan"),
                        "se": float("nan"),
                        "t_stat": float("nan"),
                        "p_value": float("nan"),
                        "conf_int": (float("nan"), float("nan")),
                        "n_obs": 0,
                    }

        # Propagate bootstrap results to placebo_event_study (must run
        # after placebo_event_study_dict is assembled above).
        if (
            bootstrap_results is not None
            and bootstrap_results.placebo_horizon_ses
            and placebo_event_study_dict is not None
        ):
            for lag_l in bootstrap_results.placebo_horizon_ses:
                neg_key = -lag_l
                if neg_key in placebo_event_study_dict:
                    bs_se = bootstrap_results.placebo_horizon_ses.get(lag_l)
                    bs_ci = (
                        bootstrap_results.placebo_horizon_cis.get(lag_l)
                        if bootstrap_results.placebo_horizon_cis
                        else None
                    )
                    bs_p = (
                        bootstrap_results.placebo_horizon_p_values.get(lag_l)
                        if bootstrap_results.placebo_horizon_p_values
                        else None
                    )
                    # Same bootstrap-contract rule as overall / joiners /
                    # leavers / event_study_effects / path_effects above:
                    # once the caller opts into n_bootstrap > 0, the
                    # bootstrap output replaces analytical inference on
                    # this surface regardless of outcome. Non-finite
                    # bootstrap SE writes NaN to the full inference tuple
                    # rather than silently leaving analytical values in
                    # place — that would mix bootstrap-contract and
                    # analytical-contract semantics in the same rendered
                    # output (dynamic placebo rows appear in
                    # `results.to_dataframe(level="event_study")` alongside
                    # positive-horizon entries).
                    eff = placebo_event_study_dict[neg_key]["effect"]
                    if bs_se is not None and np.isfinite(bs_se):
                        placebo_event_study_dict[neg_key]["se"] = bs_se
                        placebo_event_study_dict[neg_key]["p_value"] = (
                            bs_p if bs_p is not None else np.nan
                        )
                        placebo_event_study_dict[neg_key]["conf_int"] = (
                            bs_ci if bs_ci is not None else (np.nan, np.nan)
                        )
                        placebo_event_study_dict[neg_key]["t_stat"] = safe_inference(
                            eff,
                            bs_se,
                            alpha=self.alpha,
                            df=_inference_df(_df_survey, resolved_survey),
                        )[0]
                    else:
                        placebo_event_study_dict[neg_key]["se"] = np.nan
                        placebo_event_study_dict[neg_key]["p_value"] = np.nan
                        placebo_event_study_dict[neg_key]["conf_int"] = (
                            np.nan,
                            np.nan,
                        )
                        placebo_event_study_dict[neg_key]["t_stat"] = np.nan

        # Phase 2: build normalized_effects with SE
        normalized_effects_out: Optional[Dict[int, Dict[str, Any]]] = None
        if normalized_effects_dict is not None and multi_horizon_se is not None:
            normalized_effects_out = {}
            for l_h, n_data in normalized_effects_dict.items():
                denom = n_data["denominator"]
                eff = n_data["effect"]
                # SE via delta method: SE(DID^n_l) = SE(DID_l) / delta^D_l
                scalable = np.isfinite(denom) and denom > 0
                if bootstrap_results is not None:
                    # Dividing by a constant rescales the bootstrap draws, so
                    # the row keeps the t and p of its DID_l.
                    row_l = (event_study_effects or {}).get(l_h, {}) if scalable else {}
                    denom_l = denom if scalable else np.nan
                    se_norm = row_l.get("se", np.nan) / denom_l
                    t_n, p_n = row_l.get("t_stat", np.nan), row_l.get("p_value", np.nan)
                    low, high = row_l.get("conf_int", (np.nan, np.nan))
                    ci_n = (low / denom_l, high / denom_l)
                    if not (np.isfinite([eff, se_norm, *ci_n]).all() and se_norm > 0):
                        se_norm = t_n = p_n = np.nan
                        ci_n = (np.nan, np.nan)
                else:
                    se_did_l = multi_horizon_se.get(l_h, float("nan"))
                    se_norm = se_did_l / denom if scalable else float("nan")
                    t_n, p_n, ci_n = safe_inference(
                        eff,
                        se_norm,
                        alpha=self.alpha,
                        df=_inference_df(_df_survey, resolved_survey),
                    )
                normalized_effects_out[l_h] = {
                    "effect": eff,
                    "se": se_norm,
                    "t_stat": t_n,
                    "p_value": p_n,
                    "conf_int": ci_n,
                    "denominator": denom,
                }

        # ------------------------------------------------------------------
        # DID^{fd} cumulation: recover level effects from second-differences
        #
        # DID^{fd}_l identifies delta_{g,l} - delta_{g,l-1} (Lemma 6).
        # Cumulate per-group: for each group eligible at horizon l,
        # sum DID^{fd}_{g,l'} for l'=1..l, then average over that
        # eligible set. This matches R's did_multiplegt_dyn which
        # cumulates per-group then aggregates (NOT sum-of-aggregates,
        # which mixes different eligible populations).
        # ------------------------------------------------------------------
        if _is_trends_linear and multi_horizon_dids is not None:
            cumulated = {}
            n_groups_total = D_mat.shape[0]
            # Accumulate per-group running sum of DID^{fd}_{g,l'}
            running_per_group = np.zeros(n_groups_total)
            for l_h in range(1, (L_max or 0) + 1):
                if l_h not in multi_horizon_dids:
                    continue
                mh = multi_horizon_dids[l_h]
                did_g_l = mh["did_g_l"]  # (n_groups,) per-group DID
                eligible = mh["eligible_mask"]  # (n_groups,) bool
                N_l = mh["N_l"]
                if N_l == 0:
                    continue
                # Add this horizon's per-group DID to running sum
                # (NaN for ineligible groups; use 0 for accumulation)
                increment = np.where(np.isfinite(did_g_l), did_g_l, 0.0)
                running_per_group += increment
                # Average the cumulated sum over groups eligible at THIS horizon
                # Weight by S_g (switch direction) and divide by N_l
                S_arr = switch_direction_arr.astype(float)
                cum_effect = float(np.sum(S_arr[eligible] * running_per_group[eligible]) / N_l)
                # SE of the summed score (``_cumulated_effect_se``).
                cum_se = _reported_cumulated_se(
                    l_h,
                    _cumulated_se,
                    _cumulated_cancels,
                    {**(event_study_effects or {}), **_cumulated_parts[l_h]},
                    None,
                    _cancelled,
                )
                cum_t, cum_p, cum_ci = safe_inference(
                    cum_effect,
                    cum_se,
                    alpha=self.alpha,
                    df=_inference_df(_df_survey, resolved_survey),
                )
                cumulated[l_h] = {
                    "effect": cum_effect,
                    "se": cum_se,
                    "t_stat": cum_t,
                    "p_value": cum_p,
                    "conf_int": cum_ci,
                }
            linear_trends_effects = cumulated if cumulated else None

        if _cancelled:
            warnings.warn(
                f"The components of {', '.join(_cancelled)} cancel up to rounding, so "
                f"the variance is not identified on this sample: the standard error, "
                f"t-statistic, p-value and confidence interval are NaN. The estimates "
                f"and the per-horizon results are reported as computed.",
                UserWarning,
                stacklevel=2,
            )

        # When trends_linear=True and L_max>=2, suppress cost_benefit_delta
        # and NaN out the overall_* surface. R's did_multiplegt_dyn with
        # trends_lin=TRUE does not compute an aggregate "average total
        # effect" - users should access cumulated level effects via
        # results.linear_trends_effects[l] instead.
        if _is_trends_linear and L_max is not None and L_max >= 2:
            cost_benefit_result = None
            effective_overall_att = float("nan")
            effective_overall_se = float("nan")
            effective_overall_t = float("nan")
            effective_overall_p = float("nan")
            effective_overall_ci = (float("nan"), float("nan"))

        # ------------------------------------------------------------------
        # Heterogeneity testing (Web Appendix Section 1.5, Lemma 7)
        # ------------------------------------------------------------------
        heterogeneity_effects: Optional[Dict[int, Dict[str, Any]]] = None
        _het_unidentified: List[str] = []
        _het_saturated: List[str] = []
        if heterogeneity is not None:
            if L_max is None:
                raise ValueError(
                    "heterogeneity testing requires L_max >= 1. Set L_max "
                    "to use the per-group DID_{g,l} path."
                )
            het_col = str(heterogeneity)
            if het_col not in data.columns:
                raise ValueError(f"heterogeneity column {het_col!r} not found in data.")
            # R's predict_het disallows controls; our partial implementation
            # follows this restriction to avoid inconsistent behavior.
            if controls is not None:
                raise ValueError(
                    "heterogeneity cannot be combined with covariates. "
                    "R's did_multiplegt_dyn disallows predict_het with "
                    "controls; remove one of the two options."
                )
            if _is_trends_linear:
                raise ValueError(
                    "heterogeneity cannot be combined with trends_linear. "
                    "The heterogeneity test operates on level outcome "
                    "changes but trends_linear uses second-differenced "
                    "outcomes; the results would be inconsistent."
                )
            if trends_nonparam is not None:
                raise ValueError(
                    "heterogeneity cannot be combined with trends_nonparam. "
                    "The heterogeneity test does not thread state-set "
                    "control-pool restrictions; the results would be "
                    "inconsistent with the fitted estimator."
                )
            # Extract per-group covariate (must be time-invariant).
            # SurveyDesign.subpopulation() contract: scope time-invariance
            # check to positive-weight rows so excluded obs with NaN/varying
            # het values do not abort the fit.
            if survey_weights is not None:
                pos_mask_het = np.asarray(survey_weights) > 0
                data_het = data.loc[pos_mask_het]
            else:
                data_het = data
            het_per_group = data_het.groupby(group)[het_col].nunique()
            het_varying = het_per_group[het_per_group > 1]
            if len(het_varying) > 0:
                raise ValueError(
                    f"heterogeneity column {het_col!r} must be "
                    f"time-invariant within each group. "
                    f"{len(het_varying)} group(s) have varying values."
                )
            het_map = data_het.groupby(group)[het_col].first()
            X_het = np.array([float(het_map.loc[g]) for g in all_groups])
            # Use original Y_mat (not first-differenced) for heterogeneity
            # test, since it operates on level differences Y[out] - Y[ref].
            # When trends_linear, the DID^{fd} second-differences are in
            # event_study_effects but the het test uses level outcomes.
            Y_het = Y_mat if not _is_trends_linear else y_pivot.to_numpy()
            N_het = N_mat_orig
            # Survey + placebo + heterogeneity: backward-horizon
            # (placebo) predict_het is deferred under survey designs
            # because the Binder TSL cell-period allocator's REGISTRY
            # justification is tied to post-period attribution
            # (pre-period cell allocator derivation gap). Compute
            # forward-horizon heterogeneity only and warn so the user
            # knows backward-horizon results are NOT silently produced.
            _het_placebo = L_max if self.placebo else 0
            if _het_placebo > 0 and _obs_survey_info is not None:
                warnings.warn(
                    "survey_design + heterogeneity + placebo=True: "
                    "backward-horizon (placebo) predict_het is not yet "
                    "supported under survey designs (pre-period cell "
                    "allocator is not derived - see the Methodology Registry "
                    "ChaisemartinDHaultfoeuille placebo predict_het "
                    "Note). Forward-horizon predict_het is computed "
                    "normally. Drop placebo, drop heterogeneity, or "
                    "drop survey_design to silence this warning.",
                    UserWarning,
                    stacklevel=2,
                )
                _het_placebo = 0
            heterogeneity_effects = _compute_heterogeneity_test(
                Y_mat=Y_het,
                N_mat=N_het,
                baselines=baselines,
                first_switch_idx=first_switch_idx_arr,
                switch_direction=switch_direction_arr,
                X_het=X_het,
                L_max=L_max,
                placebo=_het_placebo,
                alpha=self.alpha,
                rank_deficient_action=self.rank_deficient_action,
                group_ids_order=pd.Index(all_groups).to_numpy(),
                obs_survey_info=_obs_survey_info,
                replicate_n_valid_list=_replicate_n_valid_list,
                unidentified=_het_unidentified,
                saturated=_het_saturated,
            )

        # Per-path heterogeneity (mirrors R `did_multiplegt_dyn(...,
        # by_path, predict_het)` per-by_level dispatch). Empty-state
        # contract: None when not requested (no `heterogeneity` kwarg
        # or no `by_path`/`paths_of_interest` selector); `{}` when
        # requested but no path is observed (mirrors `path_effects`).
        path_heterogeneity_effects: Optional[Dict[Tuple[int, ...], Dict[int, Dict[str, Any]]]] = (
            None
        )
        if heterogeneity is not None and (
            self.by_path is not None or self.paths_of_interest is not None
        ):
            # Per-path placebo predict_het under survey: same gating
            # rationale as the global call above. The global call's
            # warning already fired (heterogeneity is computed at both
            # surfaces in the same fit() flow), so per-path skips
            # silently — no duplicate warning. Forward-horizon per-path
            # predict_het + survey continues to work via the existing
            # _compute_path_heterogeneity_test → _compute_heterogeneity_test
            # forward path.
            _path_het_placebo = L_max if (self.placebo and L_max is not None) else 0
            if _path_het_placebo > 0 and _obs_survey_info is not None:
                _path_het_placebo = 0
            path_heterogeneity_effects = _compute_path_heterogeneity_test(
                Y_mat=Y_het,
                N_mat=N_het,
                baselines=baselines,
                first_switch_idx=first_switch_idx_arr,
                switch_direction=switch_direction_arr,
                X_het=X_het,
                L_max=L_max,
                by_path=self.by_path,
                paths_of_interest=self.paths_of_interest,
                D_mat=D_mat,
                placebo=_path_het_placebo,
                alpha=self.alpha,
                rank_deficient_action=self.rank_deficient_action,
                group_ids_order=pd.Index(all_groups).to_numpy(),
                obs_survey_info=_obs_survey_info,
                replicate_n_valid_list=_replicate_n_valid_list,
                unidentified=_het_unidentified,
                saturated=_het_saturated,
            )

        twfe_weights_df = None
        twfe_fraction_negative = None
        twfe_sigma_fe = None
        twfe_beta_fe = None
        if twfe_diagnostic_payload is not None:
            twfe_weights_df = twfe_diagnostic_payload.weights
            twfe_fraction_negative = twfe_diagnostic_payload.fraction_negative
            twfe_sigma_fe = twfe_diagnostic_payload.sigma_fe
            twfe_beta_fe = twfe_diagnostic_payload.beta_fe

        # When L_max >= 1, the overall estimand is per-group DID_1
        # (not per-period DID_M). The joiner/leaver decomposition is a
        # per-period DID_M concept and can differ from DID_1 on mixed
        # panels, so it's suppressed for all L_max >= 1 cases. N_S and
        # n_treated_obs are updated from the per-group path.
        effective_N_S = N_S
        effective_n_treated = n_treated_obs_post
        effective_joiners_available = joiners_available
        effective_leavers_available = leavers_available
        if (
            L_max is not None
            and L_max >= 1
            and multi_horizon_dids is not None
            and 1 in multi_horizon_dids
        ):
            # Use horizon-1 eligible switcher count as the effective N_S
            effective_N_S = multi_horizon_dids[1]["N_l"]
            if not is_binary:
                # For non-binary: count all observations where treatment
                # differs from baseline
                effective_n_treated = (
                    int(N_mat[D_mat != D_mat[:, 0:1]].sum()) if D_mat.shape[1] > 1 else 0
                )
            if not is_binary:
                # Suppress binary-only Phase 1 artifacts on non-binary
                # panels: per_period_effects and single-period placebo
                # are DID_M concepts that don't apply to non-binary data.
                per_period_effects = {}
                placebo_effect = float("nan")
                placebo_se = float("nan")
                placebo_t = float("nan")
                placebo_p = float("nan")
                placebo_ci = (float("nan"), float("nan"))
                placebo_available = False
                # The nested bootstrap's DID_M-family statistics are the
                # same binary-only per-period contrasts (a partial contrast
                # over the 0/1 switches): clear them. ``overall_*`` still
                # describes DID_M only under trends_linear (no headline);
                # otherwise it already holds DID_1 or delta.
                if bootstrap_results is not None:
                    if bootstrap_results.overall_target == "DID_M":
                        bootstrap_results.overall_se = float("nan")
                        bootstrap_results.overall_ci = (float("nan"), float("nan"))
                        bootstrap_results.overall_p_value = float("nan")
                        bootstrap_results.bootstrap_distribution = None
                    for _side in ("joiners", "leavers"):
                        setattr(bootstrap_results, f"{_side}_se", None)
                        setattr(bootstrap_results, f"{_side}_ci", None)
                        setattr(bootstrap_results, f"{_side}_p_value", None)
            # Suppress joiner/leaver decomposition for all L_max >= 1
            # (the decomposition is a per-period DID_M concept, not
            # applicable to the per-group DID_1 estimand)
            effective_joiners_available = False
            effective_leavers_available = False

        # Every estimate with replicate weights appends its number of valid
        # replicates to `_replicate_n_valid_list`, heterogeneity last, so the
        # design's degrees of freedom are known only here.
        _final_eff_df = _effective_df_survey(resolved_survey, _replicate_n_valid_list)
        # ONE canonical final inference df, shared by the refresh below and
        # by the `event_study_df` provenance recorded at construction, so the
        # two can never drift apart.
        _final_inf_df = _inference_df(_final_eff_df, resolved_survey)
        # Survey fits: with that df, or the smaller Satterthwaite one of each
        # effect (``_SurveyEffects``), recompute every reported row from its
        # final standard error, bootstrap ones included.
        _row_df: Dict[Any, Optional[float]] = {}
        _overall_name: Any = "DID_M" if L_max is None else (1 if L_max == 1 else "delta")
        if _survey_effects is not None:

            def _infer(row: Dict[str, Any], *names: Any) -> Optional[float]:
                assert _survey_effects is not None
                return _survey_effects.infer(row, names, _final_inf_df, self.alpha)

            _headline = {"effect": effective_overall_att, "se": effective_overall_se}
            _joiners = {"effect": joiners_att, "se": joiners_se}
            _leavers = {"effect": leavers_att, "se": leavers_se}
            _row_df["overall"] = _infer(_headline, _overall_name)
            if L_max is None:
                _infer(_joiners, "DID_+")
                _infer(_leavers, "DID_-")
                _, joiners_se, joiners_t, joiners_p, joiners_ci = _joiners.values()
                _, leavers_se, leavers_t, leavers_p, leavers_ci = _leavers.values()
            effective_overall_se = _headline["se"]
            effective_overall_t = _headline["t_stat"]
            effective_overall_p = _headline["p_value"]
            effective_overall_ci = _headline["conf_int"]

            for _l_r, _row in event_study_effects.items():
                _row_df[_l_r] = _infer(_row, "DID_M" if L_max is None else _l_r)
            for _l_r, _row in (placebo_event_study_dict or {}).items():
                _row_df[_l_r] = _infer(_row, _l_r)
            for _l_r, _row in (normalized_effects_out or {}).items():
                if not np.isfinite(_row["denominator"]):
                    continue
                _infer(_row, _l_r)

            def _infer_cumulated(
                row: Dict[str, Any], horizon: int, parts: Any, path: Any = None
            ) -> None:
                # A component without a standard error leaves none here either;
                # the warning then names that component.
                names: List[Any] = [_cumulated_name(horizon)]
                if not _finite_ses(parts, horizon):
                    row["se"], names = np.nan, list(range(1, horizon + 1))
                _infer(row, *(names if path is None else [(path, n) for n in names]))

            for _l_r, _row in (linear_trends_effects or {}).items():
                for _k, _part in _cumulated_parts[_l_r].items():
                    _infer(_part, _part_name(_k, _l_r))
                _infer_cumulated(_row, _l_r, {**event_study_effects, **_cumulated_parts[_l_r]})
            for _path, _data in (path_effects or {}).items():
                for _l_r, _row in _data["horizons"].items():
                    _infer(_row, (_path, _l_r))
            for _path, _rows in (path_placebos or {}).items():
                for _l_r, _row in _rows.items():
                    _infer(_row, (_path, _l_r))
            for _path, _rows in (path_cumulated_event_study or {}).items():
                for _l_r, _row in _rows.items():
                    _infer_cumulated(_row, _l_r, (path_effects or {})[_path]["horizons"], _path)
            # The heterogeneity regressions use the design's df.
            for _rows in (heterogeneity_effects, *(path_heterogeneity_effects or {}).values()):
                for _row in (_rows or {}).values():
                    if np.isfinite(_row["se"]):
                        _row["t_stat"], _row["p_value"], _row["conf_int"] = safe_inference(
                            _row["beta"], _row["se"], alpha=self.alpha, df=_final_inf_df
                        )
            if bootstrap_results is not None:
                _survey_effects.update_bootstrap(
                    bootstrap_results,
                    event_study_effects if L_max is not None else {},
                    placebo_event_study_dict or {},
                    {
                        "overall": (
                            (_did_m_att, "DID_M")
                            if bootstrap_results.overall_target == "DID_M"
                            else (effective_overall_att, _overall_name)
                        ),
                        "joiners": (joiners_att, "DID_+"),
                        "leavers": (leavers_att, "DID_-"),
                    },
                    _final_inf_df,
                )

        if bootstrap_results is not None and _is_trends_linear:
            # Report no standard error that a result row withholds.
            bootstrap_results.cumulated_ses = {
                k: row["se"] for k, row in (linear_trends_effects or {}).items()
            }
            bootstrap_results.path_cumulated_ses = path_cumulated_event_study and {
                path: {k: row["se"] for k, row in rows.items()}
                for path, rows in path_cumulated_event_study.items()
            }

        # Persist the final effective df_survey into survey_metadata so
        # downstream consumers — HonestDiD bounds (honest_did.py:973
        # reads results.survey_metadata.df_survey), exported metadata,
        # and users — all see the same df that the recomputed
        # inference above used. SurveyMetadata is a mutable @dataclass
        # (diff_diff/survey.py:681), so direct attribute assignment is
        # safe.
        if survey_metadata is not None:
            survey_metadata.df_survey = _final_eff_df

        # df PROVENANCE (spec section 5, row M-092): the df every stored
        # event-study / placebo row's safe_inference received, per row in survey
        # fits, whose effects differ in their degrees of freedom. None without
        # a survey design (normal theory, or bootstrap percentiles). A row whose
        # df is unknown, or that has no estimate or standard error, has no entry;
        # without any, the dict is empty, not None, so that no consumer takes the
        # design's df instead.
        _es_rows = {**event_study_effects, **(placebo_event_study_dict or {})}
        _es_df_provenance = (
            None
            if _survey_effects is None
            else {
                k: float(v)
                for k, v in _row_df.items()
                if k != "overall"
                and v is not None
                and v > 0
                and np.isfinite([_es_rows[k]["effect"], _es_rows[k]["se"]]).all()
            }
        )

        # Warn when cohort recentering erases most of a reported effect's
        # variance (a group alone in its cohort, such as a lone never-
        # treated control, has an identically zero centered score). Read
        # after bootstrap propagation, so it gates on the reported SEs.
        _erased_candidates: List[Tuple[str, float, float]] = []
        # Effects some of whose switchers have very few comparison groups.
        _few_labels: List[str] = []
        # DID_M and its parts: the main fields without L_max; with it, only the
        # standard errors on ``bootstrap_results`` (its overall one is DID_M's
        # under trends_linear with L_max >= 2).
        _did_m_rows: List[Tuple[str, str, int, Any]] = []
        if L_max is None:
            _did_m_rows = [
                ("DID_M", "overall", N_S, effective_overall_se),
                ("DID_+", "joiners", joiner_total, joiners_se),
                ("DID_-", "leavers", leaver_total, leavers_se),
            ]
        elif bootstrap_results is not None:
            _did_m_rows = [
                (f"{_name_m} in bootstrap_results", _key_m, _n_m, _se_m)
                for _name_m, _key_m, _n_m, _se_m in (
                    (
                        "DID_M",
                        "overall",
                        N_S,
                        (
                            bootstrap_results.overall_se
                            if bootstrap_results.overall_target == "DID_M"
                            else None
                        ),
                    ),
                    ("DID_+", "joiners", joiner_total, bootstrap_results.joiners_se),
                    ("DID_-", "leavers", leaver_total, bootstrap_results.leavers_se),
                )
            ]
        _did_m_rows = [row for row in _did_m_rows if row[3] is not None and np.isfinite(row[3])]
        if _did_m_rows and _survey_effects is None:
            _few_join, _few_leave = _did_m_few_controls(
                D_mat,
                N_mat_orig,
                _cohorts_did_m,
            )
            _few_by_key = {
                "overall": (_few_join[0] + _few_leave[0], _few_join[1] + _few_leave[1]),
                "joiners": _few_join,
                "leavers": _few_leave,
            }
            for _name_m, _key_m, _n_m, _se_m in _did_m_rows:
                _few_m = _few_by_key[_key_m]
                if _warns_few_controls(_few_m, _n_m):
                    _few_labels.append(f"{_name_m} ({_few_m[0]} of {_n_m} switches)")
                if _did_m_erased_shares:
                    _erased_candidates.append((_name_m, _did_m_erased_shares[_key_m], _se_m))
        if L_max is not None and _erased_spec is not None and _survey_effects is None:
            for _l_e, _share_e in sorted(_erased_spec.horizon_shares.items()):
                if _l_e in event_study_effects:
                    _erased_candidates.append(
                        (f"horizon {_l_e}", _share_e, event_study_effects[_l_e]["se"])
                    )
            if cost_benefit_result is not None:
                _erased_candidates.append(
                    ("the cost-benefit delta", _erased_spec.delta_share, effective_overall_se)
                )
            # A path's switchers can all be among the few.
            _by_path = self.by_path is not None or self.paths_of_interest is not None
            for _name_e, _rows_e, _source_e in (
                ("horizon", event_study_effects, multi_horizon_dids),
                ("placebo lag", placebo_event_study_dict, multi_horizon_placebos),
            ):
                for _l_e, _row_e in sorted((_rows_e or {}).items(), key=lambda kv: abs(kv[0])):
                    _few_l = (_source_e or {}).get(abs(_l_e), {}).get("few_controls", (0, 0))
                    if np.isfinite(_row_e["se"]) and _warns_few_controls(
                        _few_l, _row_e["n_obs"], any_share=_by_path
                    ):
                        _few_labels.append(
                            f"{_name_e} {abs(_l_e)} ({_few_l[0]} of {_row_e['n_obs']} switchers)"
                        )
        _erased_msg = _erased_variance_warning(_erased_candidates)
        if _erased_msg is not None:
            warnings.warn(_erased_msg, UserWarning, stacklevel=2)
        if _few_labels:
            _few_note = (
                "A comparison group that is alone in its cohort within its state "
                "set is compared with that cohort in the other sets and keeps "
                "its own variance. "
                if _cohorts.uses_pooled is not None and _cohorts.uses_pooled.any()
                else ""
            )
            if _cohorts.pooled is not None and any(m.startswith("DID_") for m in _few_labels):
                _few_note += "The cohorts of DID_M, DID_+ and DID_- ignore the state sets. "
            warnings.warn(
                f"Few comparison groups in {', '.join(_few_labels)}: some "
                f"switchers are compared with so few groups that fewer than "
                f"{_MIN_CONTROL_DF} differences between comparison groups of "
                f"the same {_cohorts.label} cohort are left to estimate "
                f"their variance. The standard errors can be far too small (with one "
                f"comparison group its variance is missing altogether). "
                f"{_few_note}"
                f"Results built from these effects (the cost-benefit delta, "
                f"normalized, path and cumulated trend effects, HonestDiD bounds) "
                f"are affected too. Point estimates are unaffected. See the Methodology Registry, "
                f"ChaisemartinDHaultfoeuille section.",
                UserWarning,
                stacklevel=2,
            )

        if _survey_effects is not None and _survey_effects.withheld:
            warnings.warn(
                f"No inference for {', '.join(_survey_effects.withheld)}: the share of "
                f"the variance in parentheses (with equally variable shocks per PSU and "
                f"period and per group and period) comes "
                f"from {_cohorts.label} cohorts that lie in a single survey PSU (or share "
                f"their replicate factors) and cannot be estimated; the limit is "
                f"{_MAX_OMITTED_SHARE:.0%}. Standard errors, p-values and confidence "
                f"intervals of these effects, and of results built from them, are NaN. "
                f"Point estimates are unaffected. See the Methodology Registry, "
                f"ChaisemartinDHaultfoeuille section.",
                UserWarning,
                stacklevel=2,
            )

        if _survey_effects is not None and _survey_effects.undetermined:
            warnings.warn(
                f"No inference for {', '.join(_survey_effects.undetermined)}: the variance "
                f"cannot be told from rounding error, so its degrees of freedom are "
                f"unknown. Standard errors, p-values and confidence intervals of these "
                f"effects, and of results built from them, are NaN. Check the scales of "
                f"the survey design (replicate_rscales, fpc).",
                UserWarning,
                stacklevel=2,
            )

        # Known limitations that depend on the options used. Each has a row
        # in TODO.md.
        if _obs_survey_info is not None and _survey_design_splits_groups(
            _obs_survey_info["resolved"],
            _obs_survey_info["group_ids"],
            _obs_survey_info["weights"],
            all_groups,
        ):
            warnings.warn(
                "The survey design assigns observations of the same group to "
                "different PSUs (or gives them different replicate-weight "
                "ratios). The standard errors of all effects and placebos "
                "(analytical or bootstrap) place a before-after contrast whole "
                "in one of its periods, so they omit the other period's design "
                "variance and can be too small. "
                + (
                    "The cost-benefit delta's also omits the covariance between "
                    "horizons carried through their shared baseline period. "
                    if _delta_split
                    else (
                        "Those of the cumulated trends_linear effects also omit "
                        "that covariance between horizons. "
                        if _is_trends_linear and (L_max or 0) >= 2
                        else ""
                    )
                )
                + "See the survey IF expansion Note in the Methodology Registry, "
                "ChaisemartinDHaultfoeuille section.",
                UserWarning,
                stacklevel=2,
            )
        if _het_unidentified and self.rank_deficient_action != "silent":
            _het_message = (
                f"heterogeneity: the covariate does not vary within switching "
                f"cohorts (same first-period treatment, date and direction of "
                f"the first switch) for {_het_unidentified[:5]}, so its "
                f"coefficient is not identified"
            )
            if self.rank_deficient_action == "error":
                raise ValueError(f"{_het_message}.")
            warnings.warn(f"{_het_message} and is NaN.", UserWarning, stacklevel=2)
        if _het_saturated:
            warnings.warn(
                f"heterogeneity: no standard error for {_het_saturated[:5]}. "
                f"One switching group (with a survey design, the groups of one "
                f"PSU, or with the same replicate factors) alone identifies the "
                f"coefficient: without it, the "
                f"covariate does not vary within switching cohorts, or hardly "
                f"does. The data then do not show how uncertain the "
                f"coefficient is. The coefficient is reported; its standard error "
                f"and inference are NaN.",
                UserWarning,
                stacklevel=2,
            )

        results = ChaisemartinDHaultfoeuilleResults(
            att=effective_overall_att,
            se=effective_overall_se,
            t_stat=effective_overall_t,
            p_value=effective_overall_p,
            conf_int=effective_overall_ci,
            joiners_att=joiners_att if effective_joiners_available else float("nan"),
            joiners_se=joiners_se if effective_joiners_available else float("nan"),
            joiners_t_stat=joiners_t if effective_joiners_available else float("nan"),
            joiners_p_value=joiners_p if effective_joiners_available else float("nan"),
            joiners_conf_int=(
                joiners_ci if effective_joiners_available else (float("nan"), float("nan"))
            ),
            n_joiner_cells=n_joiner_cells if effective_joiners_available else 0,
            n_joiner_obs=n_joiner_obs if effective_joiners_available else 0,
            joiners_available=effective_joiners_available,
            leavers_att=leavers_att if effective_leavers_available else float("nan"),
            leavers_se=leavers_se if effective_leavers_available else float("nan"),
            leavers_t_stat=leavers_t if effective_leavers_available else float("nan"),
            leavers_p_value=leavers_p if effective_leavers_available else float("nan"),
            leavers_conf_int=(
                leavers_ci if effective_leavers_available else (float("nan"), float("nan"))
            ),
            n_leaver_cells=n_leaver_cells if effective_leavers_available else 0,
            n_leaver_obs=n_leaver_obs if effective_leavers_available else 0,
            leavers_available=effective_leavers_available,
            placebo_effect=placebo_effect,
            placebo_se=placebo_se,
            placebo_t_stat=placebo_t,
            placebo_p_value=placebo_p,
            placebo_conf_int=placebo_ci,
            placebo_available=placebo_available,
            per_period_effects=per_period_effects,
            units=all_groups,
            time_periods=all_periods,
            n_obs=n_obs_post,
            n_treated_obs=effective_n_treated,
            n_switcher_cells=effective_N_S,
            n_cohorts=_cohorts.n_cohorts,
            n_groups_dropped_crossers=n_groups_dropped_crossers,
            n_groups_dropped_singleton_baseline=n_groups_dropped_singleton_baseline,
            n_groups_dropped_never_switching=n_groups_dropped_never_switching,
            event_study_effects=event_study_effects,
            L_max=L_max,
            placebo_event_study=placebo_event_study_dict,
            event_study_df=_es_df_provenance,
            _overall_df=(
                None if _survey_effects is None else float(_row_df["overall"] or float("nan"))
            ),
            twfe_weights=twfe_weights_df,
            twfe_fraction_negative=twfe_fraction_negative,
            twfe_sigma_fe=twfe_sigma_fe,
            twfe_beta_fe=twfe_beta_fe,
            alpha=self.alpha,
            normalized_effects=normalized_effects_out,
            cost_benefit_delta=cost_benefit_result,
            sup_t_bands=(
                {
                    "crit_value": bootstrap_results.cband_crit_value,
                    "alpha": self.alpha,
                    "n_bootstrap": self.n_bootstrap,
                    "method": ("multiplier_bootstrap" if _survey_effects is None else "bonferroni"),
                }
                if bootstrap_results is not None and bootstrap_results.cband_crit_value is not None
                else None
            ),
            bootstrap_results=bootstrap_results,
            covariate_residuals=(
                _build_covariate_diagnostics_df(covariate_diagnostics, controls)
                if covariate_diagnostics is not None
                else None
            ),
            linear_trends_effects=linear_trends_effects,
            trends_linear=_is_trends_linear,
            heterogeneity_effects=heterogeneity_effects,
            path_heterogeneity_effects=path_heterogeneity_effects,
            design2_effects=(
                _design2_effects_on_full_path(
                    cell_full_path,
                    all_groups=all_groups,
                    group=group,
                    time=time,
                    L_max=L_max if L_max is not None else 1,
                    cell_names=cn,
                )
                if design2
                else None
            ),
            path_effects=path_effects,
            path_placebo_event_study=path_placebos,
            path_cumulated_event_study=path_cumulated_event_study,
            path_sup_t_bands=(
                # When by_path + n_bootstrap > 0 is active, surface a
                # dict (possibly empty) — preserving the documented
                # `None` (not requested) vs `{}` (requested but empty)
                # contract that mirrors `path_effects` / `path_placebo_
                # event_study` empty-state behavior. The empty case
                # arises in two ways:
                #   1. `path_effects == {}` — no observed path has a
                #      complete window; the per-path bootstrap collector
                #      is skipped upstream and `path_cband_crit_values`
                #      stays `None`. We materialize `{}` here.
                #   2. Bootstrap ran but no path passed both gates
                #      (>=2 valid horizons AND a strict majority — more
                #      than 50% — of finite sup-t draws);
                #      `path_cband_crit_values == {}` — passes through.
                {
                    path_key: {
                        "crit_value": crit,
                        "alpha": self.alpha,
                        "n_bootstrap": self.n_bootstrap,
                        "method": "multiplier_bootstrap",
                        "n_valid_horizons": (
                            bootstrap_results.path_cband_n_valid_horizons.get(path_key, 0)
                            if bootstrap_results is not None
                            and bootstrap_results.path_cband_n_valid_horizons is not None
                            else 0
                        ),
                    }
                    for path_key, crit in (
                        bootstrap_results.path_cband_crit_values
                        if bootstrap_results is not None
                        and bootstrap_results.path_cband_crit_values is not None
                        else {}
                    ).items()
                    if np.isfinite(crit)
                }
                if (
                    (self.by_path is not None or self.paths_of_interest is not None)
                    and self.n_bootstrap > 0
                )
                else None
            ),
            survey_metadata=survey_metadata,
            _estimator_ref=self,
        )

        # ------------------------------------------------------------------
        # HonestDiD integration (when honest_did=True)
        # ------------------------------------------------------------------
        if honest_did and results.placebo_event_study:
            try:
                from diff_diff.honest_did import compute_honest_did

                results.honest_did_results = compute_honest_did(
                    results,
                    method="relative_magnitude",
                    M=1.0,
                    alpha=self.alpha,
                )
            except (ValueError, np.linalg.LinAlgError) as exc:
                warnings.warn(
                    f"HonestDiD computation failed ({type(exc).__name__}): "
                    f"{exc}. results.honest_did_results will be None. "
                    f"You can retry with compute_honest_did(results, ...) "
                    f"using different parameters.",
                    UserWarning,
                    stacklevel=2,
                )
                results.honest_did_results = None

        self.results_ = results
        self.is_fitted_ = True
        return results


# =============================================================================
# Module-level helpers
# =============================================================================


def _state_set_ids(
    data: pd.DataFrame,
    group: str,
    trends_nonparam: Any,
    L_max: Optional[int],
    survey_weights: Optional[np.ndarray],
    all_groups: List[Any],
) -> np.ndarray:
    """Validate the ``trends_nonparam`` column and return each group's state set."""
    if L_max is None:
        raise ValueError(
            "State-set-specific trends (trends_nonparam) requires "
            "L_max >= 1. Set L_max to use the per-group "
            "DID_{g,l} path with state-set trends."
        )
    set_col = str(trends_nonparam)
    if set_col not in data.columns:
        raise ValueError(
            f"trends_nonparam column {set_col!r} not found in "
            f"data. Available columns: {list(data.columns)}"
        )
    # SurveyDesign.subpopulation() contract: scope NaN and
    # time-invariance validation to positive-weight rows so
    # excluded obs with missing set IDs do not abort the fit.
    if survey_weights is not None:
        pos_mask_tnp = np.asarray(survey_weights) > 0
        data_tnp = data.loc[pos_mask_tnp]
    else:
        data_tnp = data
    # Reject NaN/missing set assignments (effective sample only)
    n_na_set = int(data_tnp[set_col].isna().sum())
    if n_na_set > 0:
        raise ValueError(
            f"trends_nonparam column {set_col!r} contains "
            f"{n_na_set} NaN/missing value(s). All groups must "
            f"have a valid set assignment."
        )
    # Aggregate set membership per group (must be time-invariant)
    set_per_group = data_tnp.groupby(group)[set_col].nunique()
    time_varying = set_per_group[set_per_group > 1]
    if len(time_varying) > 0:
        raise ValueError(
            f"trends_nonparam column {set_col!r} must be "
            f"time-invariant within each group. "
            f"{len(time_varying)} group(s) have varying values. "
            f"Examples: {time_varying.index.tolist()[:5]}"
        )
    # Set partition must be coarser than group (multiple groups
    # per set). A group-level partition creates singleton sets
    # with no within-set controls available.
    set_map_check = data_tnp.groupby(group)[set_col].first()
    n_sets = set_map_check.nunique()
    n_groups_total = len(set_map_check)
    if n_sets >= n_groups_total:
        raise ValueError(
            f"trends_nonparam column {set_col!r} defines "
            f"{n_sets} distinct sets for {n_groups_total} "
            f"groups. The set partition must be coarser than "
            f"group (multiple groups per set) to provide "
            f"within-set controls."
        )
    # Extract set membership per group aligned with all_groups
    set_map = data_tnp.groupby(group)[set_col].first()
    return np.array([set_map.loc[g] for g in all_groups], dtype=object)


def _check_forward_compat_gates(
    L_max: Optional[int],
    controls: Optional[List[str]],
    trends_linear: Optional[bool],
    trends_nonparam: Any,
    honest_did: bool,
) -> None:
    """Raise ``NotImplementedError`` for any non-default Phase 3 parameter.

    Phase 2 parameters (``L_max``) are validated inline in ``fit()``
    after period detection. Aggregation is a post-fit step
    (``results.aggregate()``); ``fit()`` takes no aggregation keyword.
    """
    # L_max is validated inline in fit() after period detection (needs
    # the period count). Not gated here.
    # controls gate lifted — DID^X covariate residualization implemented.
    # Validation (L_max >= 1 required) is in fit() after L_max detection.
    # trends_linear gate lifted - DID^{fd} linear trends implemented.
    # Validation (L_max >= 1, n_periods >= 3 required) is in fit().
    # trends_nonparam gate lifted - state-set trends implemented.
    # Validation (L_max >= 1, column exists, time-invariant) is in fit().
    # honest_did gate lifted - integration implemented.
    # Validation (L_max >= 1 required) is in fit() after L_max detection.


def _check_l_max_fits_panel(L_max: int, all_periods: List[Any]) -> None:
    """Raise if ``L_max`` exceeds the post-baseline periods in the sample."""
    n_post_baseline = len(all_periods) - 1
    if L_max > n_post_baseline:
        raise ValueError(
            f"L_max={L_max} exceeds available post-baseline periods "
            f"({n_post_baseline}). Maximum L_max for this panel "
            f"is {n_post_baseline}."
        )


def _crossed_baseline_mask(cell: pd.DataFrame, group_col: str, d_col: str) -> np.ndarray:
    """
    Cells from the point where a group has crossed its baseline treatment.

    True for a cell ``(g, t)`` when, up to and including ``t``, the
    treatment of ``g`` has been strictly above and strictly below its
    first-period value. Once True it stays True for the rest of the group's
    periods, and it is never True at the first period. ``cell`` must be
    sorted by group and time and contain every group's first period.
    """
    baseline = cell.groupby(group_col)[d_col].transform("first")
    above = (cell[d_col] > baseline).groupby(cell[group_col]).cummax()
    below = (cell[d_col] < baseline).groupby(cell[group_col]).cummax()
    return np.asarray(above & below, dtype=bool)


def _drop_crossing_cells(
    cell: pd.DataFrame, group_col: str, d_col: str
) -> Tuple[pd.DataFrame, int]:
    """
    Drop each group's periods after its treatment has crossed its baseline.

    This is the rule R ``DIDmultiplegtDYN`` applies by default
    (``dont_drop_larger_lower = FALSE``). ``DID_{g,l}`` compares a group
    with its own first-period treatment ``D_{g,1}``. Once the treatment has
    been both above and below that value, the effect mixes periods with more
    and with less treatment (Assumption 5 fails), so the cells from that
    point on are removed. The group's earlier cells stay in the sample, as a
    switcher at shorter horizons and as a control before its first switch.

    A binary treatment can only move to one side of its baseline, so nothing
    is removed, however often it switches. With non-binary treatment
    ``1 -> 2 -> 0`` loses its last period, while ``0 -> 2 -> 1`` and
    ``0 -> 1 -> 2`` lose nothing.

    Parameters
    ----------
    cell : pd.DataFrame
        Cell-level dataset with columns for ``group_col`` and ``d_col``.
        Must be sorted by group and time.
    group_col : str
    d_col : str
        Treatment column name.

    Returns
    -------
    filtered : pd.DataFrame
        ``cell`` without the crossing cells. Only the tail of a group's
        periods is removed, so no interior gap appears.
    n_groups : int
        Number of groups that lost at least one period.
    """
    crossed = _crossed_baseline_mask(cell, group_col, d_col)
    if not crossed.any():
        return cell, 0
    crossing_groups = cell.loc[crossed, group_col].unique().tolist()
    n_groups = len(crossing_groups)
    warnings.warn(
        f"drop_larger_lower=True dropped {int(crossed.sum())} group-period(s) "
        f"from {n_groups} group(s): the periods from the point where the "
        f"treatment has been both above and below its first-period value. "
        f"Earlier periods of these groups stay in the sample. Examples: "
        f"{crossing_groups[:5]}"
        + (f" (and {n_groups - 5} more)" if n_groups > 5 else "")
        + ". Set drop_larger_lower=False to keep them.",
        UserWarning,
        stacklevel=3,
    )
    return cell[~crossed].reset_index(drop=True), n_groups


def _compute_per_period_dids(
    D_mat: np.ndarray,
    Y_mat: np.ndarray,
    N_mat: np.ndarray,
    periods: List[Any],
) -> Tuple[
    Dict[Any, Dict[str, Any]],
    List[str],
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """
    Compute per-period DID_+,t and DID_-,t with explicit A11 zero-retention.

    Returns
    -------
    per_period_effects : dict
        Keyed by period; values are full per-period dicts including the
        ``did_*_t_a11_zeroed`` flags.
    a11_warnings : list of str
        One string per period that triggered an A11 violation.
    did_plus_t_arr : np.ndarray
        DID_+,t values aligned to ``periods[1:]``.
    did_minus_t_arr : np.ndarray
        DID_-,t values aligned to ``periods[1:]``.
    n_10_t_arr : np.ndarray
        Joiner cell counts aligned to ``periods[1:]``.
    n_01_t_arr : np.ndarray
        Leaver cell counts aligned to ``periods[1:]``.
    n_00_t_arr : np.ndarray
        Stable-untreated cell counts aligned to ``periods[1:]``.
    n_11_t_arr : np.ndarray
        Stable-treated cell counts aligned to ``periods[1:]``.
    a11_plus_zeroed_arr : np.ndarray
        Boolean flags marking periods where DID_+,t was zeroed by the
        A11 convention (joiners present but no stable_0 controls).
    a11_minus_zeroed_arr : np.ndarray
        Mirror for DID_-,t.
    """
    n_periods = len(periods)
    per_period_effects: Dict[Any, Dict[str, Any]] = {}
    a11_warnings: List[str] = []
    did_plus_t_list: List[float] = []
    did_minus_t_list: List[float] = []
    n_10_t_list: List[int] = []
    n_01_t_list: List[int] = []
    n_00_t_list: List[int] = []
    n_11_t_list: List[int] = []
    a11_plus_zeroed_list: List[bool] = []
    a11_minus_zeroed_list: List[bool] = []

    for t_idx in range(1, n_periods):
        d_curr = D_mat[:, t_idx]
        d_prev = D_mat[:, t_idx - 1]
        y_curr = Y_mat[:, t_idx]
        y_prev = Y_mat[:, t_idx - 1]
        n_curr = N_mat[:, t_idx]

        # Cell-presence guard: a (g, t) cell only counts if BOTH t and t-1
        # were observed for that group (n_gt > 0 and n_{g,t-1} > 0).
        n_prev = N_mat[:, t_idx - 1]
        present = (n_curr > 0) & (n_prev > 0)

        joiner_mask = (d_prev == 0) & (d_curr == 1) & present
        stable0_mask = (d_prev == 0) & (d_curr == 0) & present
        leaver_mask = (d_prev == 1) & (d_curr == 0) & present
        stable1_mask = (d_prev == 1) & (d_curr == 1) & present

        # Library equal-cell weighting: N_{a,b,t} here counts (g, t)
        # cells in each transition state. Each cell contributes once
        # regardless of how many original observations fed into the
        # y_gt cell mean. This is a documented library deviation from
        # AER 2020 Equation 3 (which defines N_{d,d',t} = sum N_{g,t},
        # i.e., observation-sum weighting) and from R DIDmultiplegtDYN
        # (individual-row weighting on unbalanced inputs). See
        # REGISTRY.md ## ChaisemartinDHaultfoeuille L517 "Note (deviation
        # from R DIDmultiplegtDYN ...)" for the full text.
        n_10 = int(joiner_mask.sum())
        n_00 = int(stable0_mask.sum())
        n_01 = int(leaver_mask.sum())
        n_11 = int(stable1_mask.sum())

        # --- DID_+,t (joiners side) ---
        did_plus_t_a11_zeroed = False
        if n_10 == 0:
            did_plus_t = 0.0
        elif n_00 == 0:
            # A11 violation: joiners exist but no stable_0 controls
            did_plus_t = 0.0
            did_plus_t_a11_zeroed = True
            a11_warnings.append(f"period {periods[t_idx]}: joiners present, no stable_0")
        else:
            # Unweighted means over cells (each cell contributes equally)
            joiner_avg = float((y_curr[joiner_mask] - y_prev[joiner_mask]).mean())
            stable0_avg = float((y_curr[stable0_mask] - y_prev[stable0_mask]).mean())
            did_plus_t = joiner_avg - stable0_avg

        # --- DID_-,t (leavers side) ---
        did_minus_t_a11_zeroed = False
        if n_01 == 0:
            did_minus_t = 0.0
        elif n_11 == 0:
            did_minus_t = 0.0
            did_minus_t_a11_zeroed = True
            a11_warnings.append(f"period {periods[t_idx]}: leavers present, no stable_1")
        else:
            stable1_avg = float((y_curr[stable1_mask] - y_prev[stable1_mask]).mean())
            leaver_avg = float((y_curr[leaver_mask] - y_prev[leaver_mask]).mean())
            did_minus_t = stable1_avg - leaver_avg

        per_period_effects[periods[t_idx]] = {
            "did_plus_t": did_plus_t,
            "did_minus_t": did_minus_t,
            "n_10_t": n_10,
            "n_01_t": n_01,
            "n_00_t": n_00,
            "n_11_t": n_11,
            "did_plus_t_a11_zeroed": did_plus_t_a11_zeroed,
            "did_minus_t_a11_zeroed": did_minus_t_a11_zeroed,
        }
        did_plus_t_list.append(did_plus_t)
        did_minus_t_list.append(did_minus_t)
        n_10_t_list.append(n_10)
        n_01_t_list.append(n_01)
        n_00_t_list.append(n_00)
        n_11_t_list.append(n_11)
        a11_plus_zeroed_list.append(did_plus_t_a11_zeroed)
        a11_minus_zeroed_list.append(did_minus_t_a11_zeroed)

    return (
        per_period_effects,
        a11_warnings,
        np.array(did_plus_t_list, dtype=float),
        np.array(did_minus_t_list, dtype=float),
        np.array(n_10_t_list, dtype=int),
        np.array(n_01_t_list, dtype=int),
        np.array(n_00_t_list, dtype=int),
        np.array(n_11_t_list, dtype=int),
        np.array(a11_plus_zeroed_list, dtype=bool),
        np.array(a11_minus_zeroed_list, dtype=bool),
    )


def _compute_placebo(
    D_mat: np.ndarray,
    Y_mat: np.ndarray,
    N_mat: np.ndarray,
    periods: List[Any],
) -> Optional[Tuple[float, bool, List[str]]]:
    """
    Compute the single-lag placebo DID_M^pl from AER 2020 placebo specification.

    Same logic as DID_M but evaluated on the pre-event difference
    ``Y_{g, t-1} - Y_{g, t-2}`` for cells with three-period histories.
    Requires ``T >= 3``.

    Mirrors the main path's A11 zero-retention machinery: when placebo
    joiners exist but no 3-period stable_0 controls do (or symmetric
    for leavers/stable_1), the affected per-period contribution is set
    to zero AND a warning string is appended to ``placebo_a11_warnings``.
    The caller is responsible for surfacing the consolidated warning.
    The zero-retention preserves the period's switcher count in the
    placebo ``N_S^pl`` denominator, biasing the placebo toward zero in
    the offending direction (matching placebo paper convention).

    Returns
    -------
    None if ``T < 3`` or no qualifying cells. Otherwise a tuple
    ``(placebo_effect, True, placebo_a11_warnings)`` where
    ``placebo_a11_warnings`` is a list of one string per period that
    triggered an A11 violation in the placebo numerator.
    """
    n_periods = len(periods)
    if n_periods < 3:
        return None

    placebo_plus_per_t: List[float] = []
    placebo_minus_per_t: List[float] = []
    n_10_per_t: List[int] = []
    n_01_per_t: List[int] = []
    placebo_a11_warnings: List[str] = []

    for t_idx in range(2, n_periods):
        d_curr = D_mat[:, t_idx]
        d_prev = D_mat[:, t_idx - 1]
        d_pre_prev = D_mat[:, t_idx - 2]
        y_prev = Y_mat[:, t_idx - 1]
        y_pre_prev = Y_mat[:, t_idx - 2]

        # Cell-presence guard: a (g, t) cell only counts if all three
        # consecutive periods (t-2, t-1, t) were observed for the group.
        present = (N_mat[:, t_idx] > 0) & (N_mat[:, t_idx - 1] > 0) & (N_mat[:, t_idx - 2] > 0)

        # Joiners that have a 3-period history with stable D=0 in t-2 and t-1
        joiner_mask = (d_pre_prev == 0) & (d_prev == 0) & (d_curr == 1) & present
        # Stable_0 controls with stable D=0 in t-2 and t-1
        stable0_mask = (d_pre_prev == 0) & (d_prev == 0) & (d_curr == 0) & present
        # Mirror for leavers/stable_1 (3-period stable treatment then leave)
        leaver_mask = (d_pre_prev == 1) & (d_prev == 1) & (d_curr == 0) & present
        stable1_mask = (d_pre_prev == 1) & (d_prev == 1) & (d_curr == 1) & present

        # Placebo weights: library equal-cell counts (same documented
        # deviation as the main DID_M path; see REGISTRY.md L517).
        n_10 = int(joiner_mask.sum())
        n_00 = int(stable0_mask.sum())
        n_01 = int(leaver_mask.sum())
        n_11 = int(stable1_mask.sum())

        # Joiners side: distinguish "no joiners" (natural zero) from
        # "joiners but no stable_0" (A11 violation, flagged + warned)
        if n_10 == 0:
            placebo_plus_t = 0.0
        elif n_00 == 0:
            placebo_plus_t = 0.0
            placebo_a11_warnings.append(
                f"period {periods[t_idx]}: placebo joiners present, no stable_0"
            )
        else:
            joiner_avg = float((y_prev[joiner_mask] - y_pre_prev[joiner_mask]).mean())
            stable0_avg = float((y_prev[stable0_mask] - y_pre_prev[stable0_mask]).mean())
            # Backward-difference convention (pre-period minus reference,
            # Y_{t-2} - Y_{t-1}), matching the multi-horizon placebo path
            # `_compute_multi_horizon_placebos` (`switcher_change - ctrl_avg`
            # with `Y_bwd - Y_ref`, times switch_direction=+1 for joiners) and
            # R `did_multiplegt_dyn`. Equivalently `stable0_avg - joiner_avg`.
            placebo_plus_t = stable0_avg - joiner_avg

        # Leavers side: symmetric A11 distinction
        if n_01 == 0:
            placebo_minus_t = 0.0
        elif n_11 == 0:
            placebo_minus_t = 0.0
            placebo_a11_warnings.append(
                f"period {periods[t_idx]}: placebo leavers present, no stable_1"
            )
        else:
            stable1_avg = float((y_prev[stable1_mask] - y_pre_prev[stable1_mask]).mean())
            leaver_avg = float((y_prev[leaver_mask] - y_pre_prev[leaver_mask]).mean())
            # Backward-difference convention times switch_direction=-1 for
            # leavers (see the joiners-side note above): the multi-horizon path
            # contributes `leaver_avg - stable1_avg` here.
            placebo_minus_t = leaver_avg - stable1_avg

        placebo_plus_per_t.append(placebo_plus_t)
        placebo_minus_per_t.append(placebo_minus_t)
        n_10_per_t.append(n_10)
        n_01_per_t.append(n_01)

    n_10_arr = np.array(n_10_per_t, dtype=int)
    n_01_arr = np.array(n_01_per_t, dtype=int)
    N_S_pl = int(n_10_arr.sum() + n_01_arr.sum())
    if N_S_pl == 0:
        return None
    placebo_effect = float(
        (n_10_arr @ np.array(placebo_plus_per_t) + n_01_arr @ np.array(placebo_minus_per_t))
        / N_S_pl
    )
    return placebo_effect, True, placebo_a11_warnings


# ======================================================================
# Phase 3: Covariate residualization helpers
# ======================================================================


def _compute_covariate_residualization(
    Y_mat: np.ndarray,
    X_cell: np.ndarray,
    N_mat: np.ndarray,
    baselines: np.ndarray,
    first_switch_idx: np.ndarray,
    switch_direction: np.ndarray,
    T_g: np.ndarray,
    L_max: int,
    names: List[str],
    set_ids: Optional[np.ndarray] = None,
    trends_linear: bool = False,
    rank_deficient_action: str = "warn",
) -> Tuple[np.ndarray, Dict[str, Any], set]:
    """Residualize outcomes by partialling out covariates per baseline treatment.

    Implements ``DID^X`` from Web Appendix Section 1.2 of de Chaisemartin &
    D'Haultfoeuille (2024). For each baseline treatment value *d*, estimates
    ``theta_hat_d`` via OLS of first-differenced outcomes on first-differenced
    covariates with time FEs, restricted to not-yet-treated observations.
    Then residualizes at levels: ``Y_tilde[g,t] = Y[g,t] - X[g,t] @ theta_hat_d``,
    so all downstream DID computations (which use ``Y[g, out] - Y[g, ref]``)
    produce the covariate-adjusted estimates.

    The first stage carries the trends the effects allow for, as in R: with
    ``set_ids`` the time FEs are set-by-period FEs, and with ``trends_linear``
    outcome and covariates are differenced once more, which removes the
    group-specific trends.

    A coefficient that the not-yet-treated observations do not identify is
    harmless when no effect depends on it (a constant covariate, or one of two
    proportional covariates). Otherwise ``theta_hat_d`` "cannot be computed"
    in the paper's terms, and the baseline fails.

    Parameters
    ----------
    Y_mat : np.ndarray, shape (n_groups, n_periods)
        Cell-level outcome means.
    X_cell : np.ndarray, shape (n_groups, n_periods, n_covariates)
        Cell-level covariate means.
    N_mat : np.ndarray, shape (n_groups, n_periods)
        Observation counts per cell (>0 if observed).
    baselines, first_switch_idx, switch_direction, T_g : np.ndarray
        From ``_compute_group_switch_metadata()``.
    L_max : int
        Largest horizon whose effects are estimated.
    names : list of str
        Covariate names, for messages.
    set_ids : np.ndarray, optional
        State set per group under ``trends_nonparam``.
    trends_linear : bool
        Whether the effects allow for group-specific linear trends.

    Returns
    -------
    Y_residualized : np.ndarray, shape (n_groups, n_periods)
        Outcome matrix with covariate effects removed.
    diagnostics : dict
        Keyed by baseline value (float). Each entry has ``theta_hat``
        (covariate coefficients), ``n_obs`` (OLS sample size), and
        ``r_squared`` (first-stage R-squared).
    failed_baselines : set
        Baseline values without an adjustment; their rows are NaN.
    """
    n_groups, n_periods, n_covariates = X_cell.shape
    Y_resid = Y_mat.copy()
    diagnostics: Dict[float, Dict[str, Any]] = {}
    failed_baselines: set = set()

    # Only differences of a covariate matter: take out its median, so that the
    # checks below do not depend on its level.
    observed = N_mat > 0
    X_raw = X_cell
    X_cell = X_cell - np.array([np.nanmedian(X_cell[observed, k]) for k in range(n_covariates)])

    Y_fs, X_fs, N_fs = Y_mat, X_cell, N_mat
    if trends_linear:
        Y_fs, N_fs = _compute_first_differenced_matrix(Y_mat, N_mat)
        X_fs = np.full(X_cell.shape, np.nan)
        X_fs[:, 1:] = np.diff(X_cell, axis=1)

    # First differences, and the cells the first stage uses: both periods
    # observed and the group not switched yet (-1 means never-switcher).
    dY = np.full((n_groups, n_periods), np.nan)
    dY[:, 1:] = np.diff(Y_fs, axis=1)
    dX = np.full(X_cell.shape, np.nan)
    dX[:, 1:] = np.diff(X_fs, axis=1)
    both_observed = np.zeros((n_groups, n_periods), dtype=bool)
    both_observed[:, 1:] = (N_fs[:, 1:] > 0) & (N_fs[:, :-1] > 0)
    f_g_col = first_switch_idx[:, np.newaxis]
    not_yet_switched = (f_g_col == -1) | (f_g_col > np.arange(n_periods))
    in_sample = both_observed & not_yet_switched
    in_sample &= np.isfinite(dY) & np.isfinite(dX).all(axis=2)

    set_codes = np.zeros(n_groups, dtype=int) if set_ids is None else pd.factorize(set_ids)[0]

    for d_val in np.unique(baselines):
        members = np.flatnonzero(baselines == d_val)
        in_baseline = np.zeros(n_groups, dtype=bool)
        in_baseline[members] = True
        obs_g, obs_t = np.nonzero(in_sample & in_baseline[:, np.newaxis])
        n_obs = len(obs_g)

        # One fixed effect per period, or per state set and period.
        fe_codes, fe_levels = pd.factorize(set_codes[obs_g] * n_periods + obs_t)
        n_params = len(fe_levels) + n_covariates

        # n_obs = 0, or fewer observations than parameters: no first stage.
        # Failed strata are excluded from the DID computation (raw and
        # adjusted outcomes must not mix).
        if n_obs < n_params:
            diagnostics[float(d_val)] = {
                "theta_hat": np.full(n_covariates, np.nan),
                "n_obs": n_obs,
                "r_squared": np.nan,
            }
            Y_resid[members] = np.nan
            failed_baselines.add(float(d_val))
            if n_obs == 0:
                message = (
                    f"No not-yet-treated observations for baseline treatment "
                    f"d={d_val}. Cannot estimate covariate slope theta_hat. "
                    f"Groups with this baseline are excluded from the "
                    f"covariate-adjusted estimation."
                )
            else:
                message = (
                    f"DID^X: baseline d={d_val} has {n_obs} not-yet-treated "
                    f"observations but {n_params} regressors. Groups with "
                    f"this baseline are excluded from covariate-adjusted "
                    f"estimation."
                )
            warnings.warn(message, UserWarning, stacklevel=3)
            continue

        # Regress net of the fixed effects. A design that contains them lets
        # the rank check drop a period in place of a covariate that moves
        # alike for all groups, which would leave that covariate with an
        # arbitrary coefficient.
        dY_obs = dY[obs_g, obs_t]
        dY_net = _net_of_cell_means(dY_obs, fe_codes)
        cells = in_baseline[:, np.newaxis] & observed
        rounding = np.array(
            [_rounding_cutoff(X_raw[cells, k], X_cell[cells, k]) for k in range(n_covariates)]
        )
        dX_net = np.column_stack(
            [_net_of_cell_means(dX[obs_g, obs_t, k], fe_codes) for k in range(n_covariates)]
        )
        dX_net[:, np.abs(dX_net).max(axis=0) <= rounding] = 0.0
        theta_hat, residuals, _ = solve_ols(
            dX_net,
            dY_net,
            return_vcov=False,
            rank_deficient_action=rank_deficient_action,
        )

        ss_res = float(np.sum(residuals**2))
        ss_tot = float(np.sum((dY_obs - dY_obs.mean()) ** 2))
        diagnostics[float(d_val)] = {
            "theta_hat": theta_hat.copy(),
            "n_obs": n_obs,
            "r_squared": 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan,
        }

        dropped = np.flatnonzero(~np.isfinite(theta_hat))
        if len(dropped):
            # A dropped covariate is a combination of the kept ones in the
            # first-stage sample. The effects do not depend on its coefficient
            # when that also holds for their covariate contrasts, which are
            # the effects computed with the difference as the outcome.
            kept = np.flatnonzero(np.isfinite(theta_hat))
            needed = []
            for k in dropped:
                gap = X_cell[members, :, k]
                if len(kept):
                    scale = np.abs(dX_net[:, kept]).max(axis=0)
                    combination = (
                        np.linalg.lstsq(dX_net[:, kept] / scale, dX_net[:, k], rcond=None)[0]
                        / scale
                    )
                    gap = gap - X_cell[members][:, :, kept] @ combination
                N_gap = N_mat[members]
                if trends_linear:
                    gap, N_gap = _compute_first_differenced_matrix(gap, N_gap)
                contrasts = _compute_multi_horizon_dids(
                    D_mat=gap,
                    Y_mat=gap,
                    N_mat=N_gap,
                    baselines=baselines[members],
                    first_switch_idx=first_switch_idx[members],
                    switch_direction=switch_direction[members],
                    T_g=T_g[members],
                    L_max=L_max,
                    set_ids=None if set_ids is None else set_ids[members],
                )
                largest = max(
                    np.nan_to_num(np.abs(contrasts[h]["did_g_l"])).max()
                    for h in range(1, L_max + 1)
                )
                if largest > max(_CONTRAST_TOL * np.abs(dX_net[:, k]).max(), rounding[k]):
                    needed.append(names[k])
            if needed:
                Y_resid[members] = np.nan
                failed_baselines.add(float(d_val))
                warnings.warn(
                    f"DID^X: for baseline treatment d={d_val} the effects depend "
                    f"on the coefficient of {needed}, which the groups that have "
                    f"not switched yet do not identify: there it changes alike "
                    f"for all groups (or in proportion to other covariates), but "
                    f"differently for switchers after the switch. Groups with "
                    f"this baseline are excluded from the covariate-adjusted "
                    f"estimation. Remove the covariate, or use a smaller L_max "
                    f"if only later horizons are concerned.",
                    UserWarning,
                    stacklevel=3,
                )
                continue
            if rank_deficient_action == "warn":
                warnings.warn(
                    f"DID^X: rank-deficient first-stage OLS for baseline "
                    f"d={d_val} dropped {len(dropped)} collinear control(s). "
                    f"Residualization uses the {len(kept)} "
                    f"identified control(s).",
                    UserWarning,
                    stacklevel=3,
                )
            theta_hat = np.where(np.isfinite(theta_hat), theta_hat, 0.0)

        # Residualize Y at levels for all groups with this baseline, on cells
        # that are observed and have finite covariates.
        adjustment = X_cell[members] @ theta_hat
        adjustable = (N_mat[members] > 0) & np.isfinite(X_cell[members]).all(axis=2)
        Y_resid[members] = np.where(adjustable, Y_mat[members] - adjustment, Y_mat[members])

    return Y_resid, diagnostics, failed_baselines


# An effect depends on a covariate without an identified coefficient when its
# contrast in that covariate exceeds this share of the covariate's largest
# first-stage value: an observed change net of the fixed effects, so neither
# the covariate's level nor a trend common to the groups enters.
_CONTRAST_TOL = 1e-6


def _rounding_cutoff(raw: np.ndarray, centered: np.ndarray) -> float:
    """Differences of a covariate up to this size count as rounding error.

    ``raw`` are its values as stored, ``centered`` the same net of a constant.
    """
    # A stored value is off by up to eps / 2 of its size. The longest chain,
    # under linear trends, takes a difference of differences (four values: 2
    # eps) and subtracts a mean of such terms (another 2 eps); a horizon's
    # contrast is the same chain. Doubled for averaging rows into cells.
    stored = 8 * np.finfo(float).eps * np.abs(raw).max()
    return float(max(stored, 1e-10 * np.abs(centered).max()))


# An HC2 standard error divides by one minus the leverage of each observation.
# Below this it is rounding error (same cutoff as linalg's HC2 variance).
_LEVERAGE_TOL = 1e-8


def _single_code_per_cell(
    codes: np.ndarray,
    rows: np.ndarray,
    cols: np.ndarray,
    use: np.ndarray,
    shape: Tuple[int, int],
) -> np.ndarray:
    """The code that all used observations of a cell share, -1 if there is none."""
    low = np.full(shape, np.iinfo(np.int64).max)
    high = np.full(shape, -1, dtype=np.int64)
    np.minimum.at(low, (rows[use], cols[use]), codes[use])
    np.maximum.at(high, (rows[use], cols[use]), codes[use])
    return np.where(low == high, high, -1)


def _one_psu_identifies(
    x: np.ndarray, cohort_idx: np.ndarray, psu: np.ndarray, cutoff: float
) -> bool:
    """Whether ``x`` is constant within every cohort without the groups of one PSU.

    Groups with a negative code belong to no PSU that could be left out.
    """
    by_cohort = pd.Series(x).groupby(cohort_idx)
    cohort = (by_cohort.max() - by_cohort.min()).idxmax()
    rows = np.flatnonzero(cohort_idx == cohort)
    # While both ends of this cohort's range stay in, x varies: only their PSUs matter.
    ends = psu[[rows[np.argmin(x[rows])], rows[np.argmax(x[rows])]]]
    for code in np.unique(ends[ends >= 0]):
        rest = pd.Series(x[psu != code]).groupby(cohort_idx[psu != code])
        if not ((rest.max() - rest.min()) > cutoff).any():
            return True
    return False


def _replicate_group_psus(
    resolved: Any, rows: np.ndarray, group: np.ndarray, weights: np.ndarray, n_groups: int
) -> np.ndarray:
    """Per group, a code for the groups with the same replicate factors.

    The replicate variance of group scores depends on their totals over these groups
    only, as the Taylor variance depends on the totals of the PSUs. ``rows`` are the
    observations with a positive weight and ``group`` their groups. The code is -1 for
    groups without such rows and for those that no replicate moves: like a PSU drawn
    with certainty, they add no sampling variance by design.
    """
    codes = np.full(n_groups, -1, dtype=np.int64)
    replicates = np.asarray(resolved.replicate_weights, dtype=np.float64)
    columns = _variance_replicate_columns(resolved)
    assert columns is not None
    columns = columns[np.asarray((replicates > 0).any(axis=0))[columns]]
    if not len(columns) or not len(rows):
        return codes
    present, cell = np.unique(group[rows], return_inverse=True)
    # Columns with scale zero are not in the variance and cannot tell PSUs apart
    unit, _, _ = _replicate_units(resolved, rows, cell, weights[rows], compare=columns)
    of_group = np.bincount(cell, weights=weights[rows])

    def factor(r: int) -> np.ndarray:
        in_replicate = replicates[rows, r] * (1.0 if resolved.combined_weights else weights[rows])
        return np.bincount(cell, weights=in_replicate) / of_group

    center = np.ones(len(present))
    if not resolved.mse:
        center = sum((factor(r) for r in columns), np.zeros(len(present))) / len(columns)
    moved = np.zeros(len(present), dtype=bool)
    for r in columns:
        value = factor(r)
        moved |= np.abs(value - center) > _SAME_FACTOR * np.maximum(value, center)
    codes[present] = np.where(moved, unit, -1)
    return codes


def _psu_drawn_with_certainty(resolved: Any, psu_codes: np.ndarray) -> np.ndarray:
    """Per PSU code, whether it adds no sampling variance by design.

    That is a PSU of a fully sampled stratum, or the only one of a stratum under
    ``lonely_psu="certainty"``: the rules of ``compute_survey_if_variance``.
    """
    first = np.unique(psu_codes, return_index=True)[1]
    if resolved.strata is None:
        stratum = np.zeros(len(first), dtype=np.int64)
    else:
        stratum = pd.factorize(np.asarray(resolved.strata)[first])[0]
    n_psu = np.bincount(stratum)[stratum]
    certain = np.zeros(len(first), dtype=bool)
    if resolved.fpc is not None:
        certain = n_psu >= np.asarray(resolved.fpc)[first]
    # "adjust" gives the only PSU of a stratum a variance, whatever its fpc
    alone = {"certainty": np.ones_like(certain), "adjust": np.zeros_like(certain)}
    return np.where(n_psu == 1, alone.get(resolved.lonely_psu, certain), certain)


def _net_of_cell_means(values: np.ndarray, codes: np.ndarray) -> np.ndarray:
    """``values`` minus the mean of their cell. The second pass removes the
    rounding error of the first."""
    counts = np.bincount(codes)
    for _ in range(2):
        values = values - (np.bincount(codes, values) / counts)[codes]
    return values


def _compute_first_differenced_matrix(
    Y_mat: np.ndarray,
    N_mat: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """First-difference the outcome matrix for ``DID^{fd}`` estimation.

    Transforms ``Y_mat`` into first-differences for the group-specific
    linear trends estimator (Web Appendix Section 1.3, Lemma 6). When
    passed to ``_compute_multi_horizon_dids()`` and the IF function,
    the standard ``DID_{g,l}`` formula on ``Z_mat`` produces
    ``DID^{fd}_{g,l}`` exactly.

    The ``F_g >= 3`` constraint (paper, 1-indexed) maps to
    ``first_switch_idx >= 2`` (0-indexed). This is enforced
    automatically: ``N_mat_fd[:, 0] = 0`` causes groups with
    ``first_switch_idx = 1`` to fail the ``N_mat > 0`` eligibility
    check at their reference period.

    Parameters
    ----------
    Y_mat : np.ndarray, shape (n_groups, n_periods)
        Cell-level outcome means (possibly already residualized).
    N_mat : np.ndarray, shape (n_groups, n_periods)
        Observation counts per cell.

    Returns
    -------
    Z_mat : np.ndarray, shape (n_groups, n_periods)
        First-differenced outcomes. ``Z[:, 0] = NaN``,
        ``Z[:, t] = Y[:, t] - Y[:, t-1]`` for ``t >= 1``.
    N_mat_fd : np.ndarray, shape (n_groups, n_periods)
        Adjusted observation counts. ``N_fd[:, 0] = 0``,
        ``N_fd[:, t] = min(N[:, t], N[:, t-1])`` for ``t >= 1``.
    """
    n_groups, n_periods = Y_mat.shape
    Z_mat = np.full((n_groups, n_periods), np.nan)
    Z_mat[:, 1:] = Y_mat[:, 1:] - Y_mat[:, :-1]

    N_mat_fd = np.zeros_like(N_mat)
    N_mat_fd[:, 1:] = np.minimum(N_mat[:, 1:], N_mat[:, :-1])

    return Z_mat, N_mat_fd


def _compute_heterogeneity_test(
    Y_mat: np.ndarray,
    N_mat: np.ndarray,
    baselines: np.ndarray,
    first_switch_idx: np.ndarray,
    switch_direction: np.ndarray,
    X_het: np.ndarray,
    L_max: int,
    placebo: int = 0,
    alpha: float = 0.05,
    rank_deficient_action: str = "warn",
    group_ids_order: Optional[np.ndarray] = None,
    obs_survey_info: Optional[Dict[str, Any]] = None,
    replicate_n_valid_list: Optional[List[int]] = None,
    path_groups: Optional[Set[int]] = None,
    unidentified: Optional[List[str]] = None,
    saturated: Optional[List[str]] = None,
    label: str = "",
) -> Dict[int, Dict[str, Any]]:
    """Test for heterogeneous treatment effects (Web Appendix Section 1.5).

    Regresses ``S_g * (Y_{g, F_g-1+l} - Y_{g, F_g-1})`` on ``X_g`` plus
    cohort indicator dummies ``(D_{g,1}, F_g, S_g)``. Under Assumption 15
    (Lemma 7), the coefficient on ``X_g`` is an unbiased estimator of the
    variance-weighted average of effect differences. Standard OLS inference
    is valid - no need to account for DID estimation error. Without a survey
    design the standard errors are HC2, as in R's ``predict_het``.

    The sample at ``l`` holds the switchers with an observed comparison group
    (same first-period treatment, not switched yet) at ``F_g - 1 + |l|``, the
    paper's ``F_g - 1 + l <= T_g``; R applies it to placebo lags in the same
    mirrored way (the switcher itself need not be observed there). The coefficient is identified by differences in ``X_g``
    within cohorts only, and is NaN when there are none.

    Forward horizons ``l in 1..L_max`` use ``out_idx = F_g - 1 + l`` (post-
    period). Backward placebo horizons ``l in -1..-placebo`` use the same
    construction with negated ``l``, so ``out_idx = F_g - 1 + l < F_g - 1``
    (pre-period). Lemma 7's OLS inference is symmetric — same regression
    structure with negated time index — and mirrors R's
    ``did_multiplegt_dyn(..., predict_het=list("X", c(-1)), placebo=N)``
    per-horizon dispatcher (``DIDmultiplegtDYN:::did_multiplegt_main``
    placebo block at the ``effect = matrix(-i, ...)`` rbind site).

    Parameters
    ----------
    Y_mat : np.ndarray, shape (n_groups, n_periods)
    N_mat : np.ndarray, shape (n_groups, n_periods)
    baselines, first_switch_idx, switch_direction : np.ndarray
    X_het : np.ndarray, shape (n_groups,)
        Time-invariant covariate to test for heterogeneity.
    L_max : int
    alpha : float
    group_ids_order : np.ndarray, optional
        Canonical post-filter group id list aligned to Y_mat row order.
        Required when ``obs_survey_info`` is supplied.
    obs_survey_info : dict, optional
        Observation-level survey info with keys ``group_ids`` (raw per-row
        group labels), ``time_ids`` (raw per-row period labels),
        ``weights`` (per-row survey weights), ``resolved``
        (ResolvedSurveyDesign), and ``periods`` (sorted canonical period
        array matching ``Y_mat``'s column order). When provided, the
        regression uses WLS with per-group weights
        ``W_g = sum of obs survey weights in group g``. The group-level
        WLS coefficient IF is
        ``ψ_g = inv(X'WX)[1,:] @ x_g * W_g * r_g``. Two observation-level
        expansions of ``ψ_g`` coexist on this path, split by variance
        helper so each path uses the allocator that preserves
        byte-identity for its aggregation rule:

        * **Binder TSL** (``compute_survey_if_variance``): the
          cell-period single-cell allocator —
          ``ψ_i = ψ_g * (w_i / W_{g, out_idx})`` for obs in
          ``(g, out_idx)``, zero elsewhere. Under PSU=group per-obs
          distribution differs from the legacy
          ``ψ_i = ψ_g * (w_i / W_g)`` but PSU-level aggregates
          telescope to the same ``ψ_g``, so Binder variance is
          byte-identical to the pre-cell-period release. Under
          within-group-varying PSU mass lands in the post-period PSU
          of the transition (DID_l post-period convention).
        * **Rao-Wu replicate** (``compute_replicate_if_variance``):
          the legacy group-level allocator ``ψ_i = ψ_g * (w_i / W_g)``.
          Replicate variance computes ``θ_r = sum_i ratio_ir * ψ_i``
          at observation level, so moving ψ_g mass onto the
          post-period cell would silently change the replicate SE
          whenever a replicate column's ratios vary within a group
          (which the library allows — e.g., per-row BRR/Fay/SDR
          matrices). Keeping the legacy allocator on this branch
          preserves byte-identity of replicate SE across every
          previously-supported fit. Replicate + within-group-varying
          PSU is unreachable by construction (``SurveyDesign``
          rejects ``replicate_weights`` combined with explicit
          ``strata/psu/fpc``).

        The effective df for t-critical values follows the site-level
        ``min(df_s, n_valid_het - 1)`` rule and the helper mutates
        ``replicate_n_valid_list`` so the final
        ``_effective_df_survey(...)`` sees this site's n_valid.
    replicate_n_valid_list : list[int], optional
        Shared accumulator for replicate-weight ``n_valid`` counts across
        IF sites. When provided and a replicate design is in use, this
        function appends its own ``n_valid_het`` before computing the
        local effective df — so both the local inference fields and the
        final ``survey_metadata.df_survey`` (set by ``fit()``) reflect
        this site's contribution.
    unidentified : list[str], optional
        Receives a label for each horizon at which ``X_g`` does not vary
        within cohorts.
    saturated : list[str], optional
        Receives a label for each horizon at which one switcher, or with a
        survey design the switchers of one PSU (with replicate weights, those
        with the same replicate factors), alone identifies the coefficient.
    label : str
        Prefix of these labels.

    Returns
    -------
    dict
        ``{l: {beta, se, t_stat, p_value, conf_int, n_obs}}`` per horizon.
    """
    from diff_diff.linalg import solve_ols
    from diff_diff.utils import safe_inference

    n_groups, n_periods = Y_mat.shape
    results: Dict[int, Dict[str, Any]] = {}

    # Survey setup (once, before horizon loop). When inactive, df_s=None and
    # the existing plain-OLS path runs unchanged. Forward-horizon survey
    # heterogeneity is supported; the per-iteration backward-horizon gate
    # below catches the unsupported case (survey + l_h < 0) defensively.
    # Under normal `fit()` flow the global / per-path call sites pass
    # `placebo=0` when survey is active (with a UserWarning), so the
    # backward iterations are never reached and the gate is a defensive
    # backstop only — direct callers passing `placebo > 0 + survey` get
    # the explicit raise.
    use_survey = obs_survey_info is not None and group_ids_order is not None
    if use_survey:
        # The flag definition above guarantees these (mypy can't track it).
        assert obs_survey_info is not None and group_ids_order is not None
        from diff_diff.survey import (
            compute_replicate_if_variance,
            compute_survey_if_variance,
        )

        obs_gids_raw = np.asarray(obs_survey_info["group_ids"])
        obs_w_raw = np.asarray(obs_survey_info["weights"], dtype=np.float64)
        resolved = obs_survey_info["resolved"]
        # df_s starts from the shared effective df (base-capped by
        # design df). Under replicate designs the helper handles the
        # min(resolved.df_survey, min(n_valid) - 1) reduction and
        # preserves None when the base df is undefined (QR-rank ≤ 1).
        # Using the helper here — rather than re-deriving locally —
        # keeps heterogeneity's df consistent with the main dCDH
        # surfaces (R2 P1a). `list(... or [])` avoids accidental
        # mutation of the caller's shared tracker at this site; the
        # explicit append happens inside the horizon loop below.
        df_s = _effective_df_survey(resolved, list(replicate_n_valid_list or []))
        # Contract: only obs whose cell is in the estimation sample
        # contribute. Rows of groups dropped upstream (interior gaps,
        # failed covariate first stage) and of periods removed by
        # drop_larger_lower appear in obs_gids_raw but must be
        # zero-weighted in the WLS totals and in the IF expansion.
        # Labels keep their dtype: a list of integers on both sides of 2**63
        # would become floats and merge groups.
        gid_list = pd.Index(group_ids_order)
        row_g = gid_list.get_indexer(obs_gids_raw)
        row_t = pd.Index(obs_survey_info["periods"]).get_indexer(
            np.asarray(obs_survey_info["time_ids"])
        )
        valid = (row_g >= 0) & (row_t >= 0)
        valid[valid] = N_mat[row_g[valid], row_t[valid]] > 0
        # Per-group total weight aligned to Y_mat row order
        W_g_all = np.zeros(n_groups, dtype=np.float64)
        for i, gid in enumerate(gid_list):
            mask_g = (obs_gids_raw == gid) & valid
            W_g_all[i] = obs_w_raw[mask_g].sum()
        # PSU of each cell, -1 when it has several or none
        cell_psu: Optional[np.ndarray] = None
        if getattr(resolved, "uses_replicate_variance", False):
            rows = np.flatnonzero(valid & (obs_w_raw > 0))
            group_psu = _replicate_group_psus(resolved, rows, row_g, obs_w_raw, n_groups)
            cell_psu = np.tile(group_psu[:, None], n_periods)
        elif resolved.psu is not None:
            psu_codes = pd.factorize(np.asarray(resolved.psu))[0]
            cell_psu = _single_code_per_cell(
                psu_codes, row_g, row_t, valid & (obs_w_raw > 0), (n_groups, n_periods)
            )
            # A PSU without sampling variance is not one that the variance misses
            certain = _psu_drawn_with_certainty(resolved, psu_codes)
            cell_psu[(cell_psu >= 0) & certain[cell_psu]] = -1
    else:
        df_s = None
        cell_psu = None

    # Iterate forward (1..L_max) and backward placebo (-1..-placebo)
    # horizons in a single loop. Backward horizons emit "placebo
    # predict_het" rows matching R's did_multiplegt_dyn(..., predict_het,
    # placebo) per-by_level dispatcher (R's placebo block at the
    # `effect = matrix(-i, ...)` rbind site).
    has_control = _has_control(baselines, first_switch_idx, N_mat)
    horizons_to_compute = list(range(1, L_max + 1)) + list(range(-1, -placebo - 1, -1))
    for l_h in horizons_to_compute:
        # Per-iteration survey gate (defensive backstop). Forward
        # iterations under survey work; backward iterations raise
        # because the Binder TSL cell-period allocator's REGISTRY
        # justification is tied to post-period attribution. fit() gates
        # this upstream by passing `placebo=0` when survey is active
        # (with a UserWarning when the user requested placebo het), so
        # the raise is reachable only via direct callers.
        if use_survey and l_h < 0:
            raise NotImplementedError(
                "survey_design with backward-horizon (placebo) "
                "predict_het is not yet supported. The Binder TSL "
                "cell-period allocator is derived for post-period "
                "attribution (REGISTRY.md ChaisemartinDHaultfoeuille "
                "survey IF expansion Note); pre-period (l < 0) "
                "attribution requires a separate methodology "
                "derivation. Forward-horizon predict_het + "
                "survey_design is supported."
            )
        # Eligible switchers at this horizon (same logic as multi-horizon DID)
        eligible = []
        dep_var = []
        x_vals = []
        cohort_keys = []

        for g in range(n_groups):
            if path_groups is not None and g not in path_groups:
                continue
            f_g = first_switch_idx[g]
            if f_g < 0:
                continue  # never-switcher
            ref_idx = f_g - 1
            out_idx = f_g - 1 + l_h
            control_idx = f_g - 1 + abs(l_h)
            if control_idx >= n_periods or not has_control[g, control_idx]:
                continue
            if ref_idx < 0:
                continue
            if out_idx < 0:
                # Backward horizons can push out_idx below 0 when
                # F_g - 1 + l_h < 0 (e.g., F_g=2, l_h=-2). numpy
                # negative indexing on N_mat[g, out_idx] would silently
                # wrap to a tail period rather than skip — guard
                # explicitly so the eligibility filter is correct for
                # any l_h sign.
                continue
            if N_mat[g, ref_idx] <= 0 or N_mat[g, out_idx] <= 0:
                continue
            S_g = float(switch_direction[g])
            y_diff = Y_mat[g, out_idx] - Y_mat[g, ref_idx]
            eligible.append(g)
            dep_var.append(S_g * y_diff)
            x_vals.append(X_het[g])
            cohort_keys.append((float(baselines[g]), int(f_g), int(switch_direction[g])))

        n_obs = len(eligible)
        if n_obs == 0:
            results[l_h] = {
                "beta": float("nan"),
                "se": float("nan"),
                "t_stat": float("nan"),
                "p_value": float("nan"),
                "conf_int": (float("nan"), float("nan")),
                "n_obs": n_obs,
            }
            continue

        dep_arr = np.array(dep_var)
        x_arr = np.array(x_vals)
        if not np.isfinite(x_arr).all():
            raise ValueError("The heterogeneity covariate is missing or infinite for a switcher.")
        cohort_idx, cohorts = pd.MultiIndex.from_tuples(cohort_keys).factorize()
        n_cohorts = len(cohorts)
        W_elig = W_g_all[eligible] if use_survey else np.ones(n_obs)

        # X_g net of its weighted cohort means. By Frisch-Waugh-Lovell the
        # regression on X_g and cohort dummies has the same coefficient,
        # residuals and variance, but a rank check on that design can drop a
        # cohort dummy in place of an X_g that hardly varies within cohorts,
        # and then return a difference between cohorts.
        # The level of X_g does not matter: its median is taken out first.
        x_raw = x_arr
        x_arr = x_arr - np.median(x_arr)
        x_size = float(np.abs(x_arr).max()) or 1.0
        x_cutoff = _rounding_cutoff(x_raw, x_arr) / x_size
        x_net = x_arr / x_size
        # Twice: the second pass removes the rounding error of the first.
        for _ in range(2):
            cohort_means = np.bincount(cohort_idx, W_elig * x_net) / np.bincount(cohort_idx, W_elig)
            x_net = x_net - cohort_means[cohort_idx]
        x_spread = float(np.abs(x_net).max())
        nan_row = {
            "beta": float("nan"),
            "se": float("nan"),
            "t_stat": float("nan"),
            "p_value": float("nan"),
            "conf_int": (float("nan"), float("nan")),
            "n_obs": n_obs,
        }
        if x_spread <= x_cutoff:
            if unidentified is not None:
                unidentified.append(f"{label}horizon {l_h}")
            results[l_h] = nan_row
            continue

        # A switcher that the regression fits exactly (leverage 1) adds
        # nothing to the estimated variance, however noisy its outcome. Among
        # switchers whose X_g differs from their cohort mean, that happens
        # when the coefficient is not identified without this switcher: X_g
        # varies in one cohort only, and is the same for all its other groups.
        # Weights do not matter for this.
        varying = np.unique(cohort_idx[np.abs(x_net) > x_cutoff])
        x_only = np.sort(x_net[cohort_idx == varying[0]])
        others_spread = min(x_only[-1] - x_only[1], x_only[-2] - x_only[0])
        exact_fit = len(varying) == 1 and others_spread <= x_cutoff
        if not exact_fit and cell_psu is not None:
            # The same holds for the total of a PSU, the unit of the design-based
            # variance, when X_g varies within cohorts through its groups only.
            out_cols = first_switch_idx[eligible] - 1 + l_h
            exact_fit = _one_psu_identifies(
                x_net, cohort_idx, cell_psu[eligible, out_cols], x_cutoff
            )
        if exact_fit:
            if saturated is not None:
                saturated.append(f"{label}horizon {l_h}")
            wx = W_elig * x_net
            results[l_h] = {**nan_row, "beta": float(wx @ dep_arr / (wx @ x_net)) / x_size}
            continue

        # Regress on x_net in units of its largest value; x_unit converts back.
        x_net = x_net / x_spread
        x_unit = x_size * x_spread
        cohort_dummies = (cohort_idx[:, None] == np.arange(1, n_cohorts)).astype(float)
        design = np.column_stack([np.ones(n_obs), x_net, cohort_dummies])

        # One coefficient per cohort plus X_g.
        df_ols = n_obs - (n_cohorts + 1)

        if not use_survey:
            # Plain OLS path: standard inference per Lemma 7, with the HC2
            # standard error of R's predict_het. A cohort of one switcher has
            # leverage 1 but x_net = 0: it says nothing about X_g and is left
            # out, where an HC2 matrix for all coefficients would be undefined.
            coefs, residuals, _ = solve_ols(
                design,
                dep_arr,
                return_vcov=False,
                rank_deficient_action=rank_deficient_action,
            )
            beta_het = float(coefs[1]) / x_unit
            cohort_size = np.bincount(cohort_idx)[cohort_idx]
            shared = cohort_size > 1
            x_ss = float(x_net @ x_net)
            slack = 1.0 - 1.0 / cohort_size[shared] - x_net[shared] ** 2 / x_ss
            se_het = float("nan")
            if slack.min() > _LEVERAGE_TOL:
                var_het = float(np.sum((x_net * residuals)[shared] ** 2 / slack)) / x_ss**2
                if np.isfinite(var_het) and var_het > 0:
                    se_het = float(np.sqrt(var_het)) / x_unit
            elif saturated is not None:
                saturated.append(f"{label}horizon {l_h}")
            t_stat, p_val, ci = safe_inference(beta_het, se_het, alpha=alpha, df=df_ols)
        else:
            # Survey-aware path: WLS with per-group weights + TSL IF variance.
            # solve_ols handles sqrt-weight scaling natively when
            # weight_type='pweight' (linalg.py). Skip vcov — we compute
            # design-based variance ourselves below.
            coefs, _residuals, _vcov_ignored = solve_ols(
                design,
                dep_arr,
                weights=W_elig,
                weight_type="pweight",
                return_vcov=False,
                rank_deficient_action=rank_deficient_action,
            )
            # Rank-deficiency short-circuit: if any coef is NaN, return NaN
            # inference. Mixing solve_ols's R-style drop with a pinv-derived
            # IF would describe different estimands.
            if not np.all(np.isfinite(coefs)):
                results[l_h] = {
                    "beta": float("nan"),
                    "se": float("nan"),
                    "t_stat": float("nan"),
                    "p_value": float("nan"),
                    "conf_int": (float("nan"), float("nan")),
                    "n_obs": n_obs,
                }
                continue

            beta_het = float(coefs[1]) / x_unit
            # Original-scale residuals (solve_ols applies sqrt-weight scaling
            # internally and back-transforms residuals, but we need them for
            # our IF computation below).
            r_g = dep_arr - design @ coefs

            # Group-level IF for β_X: ψ_g[X] = inv(X'WX)[1,:] @ x_g * W_g * r_g,
            # the score of X net of its weighted cohort means
            # (Frisch-Waugh-Lovell).
            psi_g = x_net * W_elig * r_g / (W_elig @ x_net**2) / x_unit

            # Allocator dispatch. Two observation-level expansions of
            # ψ_g coexist on this path, split by variance helper:
            #
            #   * Binder TSL (compute_survey_if_variance): cell-period
            #     single-cell allocator —
            #       ψ_i = ψ_g * (w_i / W_{g, out_idx})
            #     for obs in (g, out_idx), zero elsewhere. Under
            #     PSU=group, per-obs distribution differs from the
            #     legacy ψ_i = ψ_g * (w_i / W_g) but PSU-level
            #     aggregates telescope to ψ_g, so Binder variance is
            #     byte-identical. Under within-group-varying PSU, mass
            #     lands in the post-period PSU of the transition, which
            #     is what Binder needs. DID_l single-cell convention —
            #     see REGISTRY.md ChaisemartinDHaultfoeuille survey IF
            #     expansion Note.
            #
            #   * Rao-Wu replicate (compute_replicate_if_variance):
            #     legacy group-level allocator —
            #       ψ_i = ψ_g * (w_i / W_g)
            #     for obs in group g. Replicate variance computes
            #     θ_r = sum_i ratio_ir * ψ_i at observation level, so
            #     moving ψ_g onto the post-period cell only would
            #     silently change the replicate SE whenever a
            #     replicate column's ratios vary within group (e.g.,
            #     the per-row replicate matrices this library
            #     accepts). The group-level allocator preserves
            #     byte-identity for all replicate usages under
            #     PSU=group. The replicate + within-group-varying
            #     PSU case is not reachable (SurveyDesign rejects
            #     replicate_weights combined with explicit psu).
            if getattr(resolved, "uses_replicate_variance", False):
                psi_obs = np.zeros(len(obs_w_raw), dtype=np.float64)
                for e_idx, g_idx in enumerate(eligible):
                    gid = gid_list[g_idx]
                    mask_g = (obs_gids_raw == gid) & valid
                    w_sum_g = obs_w_raw[mask_g].sum()
                    if w_sum_g > 0:
                        psi_obs[mask_g] = psi_g[e_idx] * (obs_w_raw[mask_g] / w_sum_g)
                var_s, n_valid_het = compute_replicate_if_variance(psi_obs, resolved)
                if replicate_n_valid_list is not None:
                    replicate_n_valid_list.append(n_valid_het)
                # Reduce df_s to reflect this horizon's n_valid.
                # R2 P1a: when the shared base-capped df_s is None
                # (undefined base df, e.g., QR-rank ≤ 1), the
                # heterogeneity df MUST stay None — per-site n_valid
                # cannot rescue a rank-deficient design. The
                # _inference_df wrapper at the safe_inference call
                # below coerces None to 0 under replicate, forcing
                # NaN inference.
                if df_s is None:
                    df_s_local = None
                else:
                    df_s_local = min(int(df_s), int(n_valid_het) - 1)
            else:
                # Survey heterogeneity path: obs-level info is present.
                assert obs_survey_info is not None
                obs_tids = np.asarray(obs_survey_info["time_ids"])
                periods_arr = np.asarray(obs_survey_info["periods"])
                psi_obs = np.zeros(len(obs_w_raw), dtype=np.float64)
                for e_idx, g_idx in enumerate(eligible):
                    gid = gid_list[g_idx]
                    out_idx = first_switch_idx[g_idx] - 1 + l_h
                    t_val_out = periods_arr[out_idx]
                    mask_cell = (obs_gids_raw == gid) & (obs_tids == t_val_out) & valid
                    w_cell = obs_w_raw[mask_cell].sum()
                    if w_cell > 0:
                        psi_obs[mask_cell] = psi_g[e_idx] * (obs_w_raw[mask_cell] / w_cell)
                var_s = compute_survey_if_variance(psi_obs, resolved)
                df_s_local = df_s
            se_het = float(np.sqrt(var_s)) if np.isfinite(var_s) and var_s > 0 else float("nan")
            t_stat, p_val, ci = safe_inference(
                beta_het,
                se_het,
                alpha=alpha,
                df=_inference_df(df_s_local, resolved),
            )

        results[l_h] = {
            "beta": beta_het,
            "se": se_het,
            "t_stat": t_stat,
            "p_value": p_val,
            "conf_int": ci,
            "n_obs": n_obs,
        }

    return results


def _compute_design2_effects(
    D_mat: np.ndarray,
    Y_mat: np.ndarray,
    N_mat: np.ndarray,
    baselines: np.ndarray,
    first_switch_idx: np.ndarray,
    switch_direction: np.ndarray,
    T_g: np.ndarray,
    L_max: int,
) -> Optional[Dict[str, Any]]:
    """Compute Design-2 switch-in/switch-out effects (Web Appendix Section 1.6).

    Identifies groups with exactly 2 treatment changes (join then leave),
    computes the exit period E_g, and provides delta^+ (post-join) and
    delta^- (post-leave) summaries.

    This is a convenience wrapper that reports descriptive statistics about
    the switch-in and switch-out subpopulations rather than a full
    re-estimation (which would require specialized control pools as
    described in the paper). See REGISTRY.md for documentation.

    Returns None if no join-then-leave groups exist.
    """
    n_groups, n_periods = D_mat.shape

    # Identify join-then-leave groups: exactly 2 treatment changes where
    # the first is a join (D increases) and the second is a leave (D decreases)
    design2_groups = []
    exit_periods = []

    for g in range(n_groups):
        changes = []
        for t in range(1, n_periods):
            if N_mat[g, t] <= 0 or N_mat[g, t - 1] <= 0:
                continue
            if D_mat[g, t] != D_mat[g, t - 1]:
                direction = 1 if D_mat[g, t] > D_mat[g, t - 1] else -1
                changes.append((t, direction))
        if len(changes) == 2 and changes[0][1] == 1 and changes[1][1] == -1:
            design2_groups.append(g)
            exit_periods.append(changes[1][0])

    if len(design2_groups) == 0:
        return None

    # Compute summary statistics for the switch-in/switch-out subpopulation
    switch_in_effects = []
    switch_out_effects = []

    for i, g in enumerate(design2_groups):
        f_g = first_switch_idx[g]
        e_g = exit_periods[i]
        ref_idx = f_g - 1

        # Switch-in: Y[g, f_g] - Y[g, f_g-1] (effect of joining)
        if ref_idx >= 0 and N_mat[g, f_g] > 0 and N_mat[g, ref_idx] > 0:
            switch_in = float(Y_mat[g, f_g] - Y_mat[g, ref_idx])
            switch_in_effects.append(switch_in)

        # Switch-out: Y[g, e_g] - Y[g, e_g-1] (effect of leaving)
        if e_g - 1 >= 0 and N_mat[g, e_g] > 0 and N_mat[g, e_g - 1] > 0:
            switch_out = float(Y_mat[g, e_g] - Y_mat[g, e_g - 1])
            switch_out_effects.append(switch_out)

    result: Dict[str, Any] = {
        "n_design2_groups": len(design2_groups),
        "switch_in": {
            "n_groups": len(switch_in_effects),
            "mean_effect": float(np.mean(switch_in_effects)) if switch_in_effects else np.nan,
        },
        "switch_out": {
            "n_groups": len(switch_out_effects),
            "mean_effect": float(np.mean(switch_out_effects)) if switch_out_effects else np.nan,
        },
    }
    return result


def _design2_effects_on_full_path(
    cell: pd.DataFrame,
    all_groups: List[Any],
    group: str,
    time: str,
    L_max: int,
    cell_names: Optional[Dict[str, str]] = None,
) -> Optional[Dict[str, Any]]:
    """Design-2 summary from the cells before ``drop_larger_lower``.

    A Design-2 group has exactly two treatment changes over its whole
    path. ``drop_larger_lower`` can hide the second change
    (``1 -> 2 -> 0``) or a third one (``1 -> 2 -> 1 -> 0``), so membership
    and both effects are read from the unfiltered path. Outcomes are the
    raw cell means, without covariate or trend adjustment.
    """
    sub = cell[cell[group].isin(all_groups)]
    periods = _cell_periods(sub[time])

    def _matrix(column: str) -> np.ndarray:
        return (
            sub.pivot(index=group, columns=time, values=column)
            .reindex(index=all_groups, columns=periods)
            .to_numpy(dtype=float)
        )

    cn = cell_names if cell_names is not None else _cell_names([group, time])
    D_mat, Y_mat = _matrix(cn["d_gt"]), _matrix(cn["y_gt"])
    N_mat = np.nan_to_num(_matrix(cn["n_gt"]))
    baselines, first_switch_idx, switch_direction, T_g = _compute_group_switch_metadata(
        D_mat, N_mat
    )
    return _compute_design2_effects(
        D_mat=D_mat,
        Y_mat=Y_mat,
        N_mat=N_mat,
        baselines=baselines,
        first_switch_idx=first_switch_idx,
        switch_direction=switch_direction,
        T_g=T_g,
        L_max=L_max,
    )


def _build_covariate_diagnostics_df(
    diagnostics: Dict[str, Any],
    control_names: List[str],
) -> pd.DataFrame:
    """Build a tidy DataFrame from the per-baseline residualization diagnostics."""
    rows = []
    for d_val, diag in sorted(diagnostics.items()):
        theta = diag["theta_hat"]
        for k, name in enumerate(control_names):
            rows.append(
                {
                    "baseline_treatment": d_val,
                    "covariate": name,
                    "theta_hat": float(theta[k]) if np.isfinite(theta[k]) else np.nan,
                    "n_obs": diag["n_obs"],
                    "r_squared": diag["r_squared"],
                }
            )
    return pd.DataFrame(rows)


# ======================================================================
# Phase 2: Multi-horizon helpers
# ======================================================================


def _compute_group_switch_metadata(
    D_mat: np.ndarray,
    N_mat: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute per-group switch metadata from the pivoted panel matrices.

    For each group g, identifies the baseline treatment ``D_{g,1}``, the
    first-switch period index ``F_g`` (or -1 if never-switching), and the
    switch direction ``S_g`` (+1 joiner, -1 leaver, 0 never-switching).
    Also computes ``T_g`` - the last period index at which there is still
    a baseline-matched control that hasn't switched (needed for horizon
    eligibility).

    This helper is shared by Phase 1 (cohort-recentered IF in
    ``_compute_cohort_recentered_inputs``) and Phase 2 (multi-horizon
    ``DID_{g,l}`` computation).

    Parameters
    ----------
    D_mat : np.ndarray of shape (n_groups, n_periods)
        Pivoted treatment matrix (cell-level, binary in Phase 1).
    N_mat : np.ndarray of shape (n_groups, n_periods)
        Pivoted observation-count matrix. Zero means group g is missing
        at period t.

    Returns
    -------
    baselines : np.ndarray of shape (n_groups,), dtype int
        ``D_{g,1}`` for each group (treatment at the first global period).
    first_switch_idx : np.ndarray of shape (n_groups,), dtype int
        Period index of g's first treatment change (-1 if never-switching).
        This is ``F_g`` in the paper's notation, expressed as a column
        index into D_mat (0-based).
    switch_direction : np.ndarray of shape (n_groups,), dtype int
        ``S_g``: +1 if treatment increases at first switch (joiner),
        -1 if decreases (leaver), 0 if never-switching.
    T_g : np.ndarray of shape (n_groups,), dtype int
        For each group, the last period index at which a baseline-matched
        not-yet-switched control still exists. Groups whose baseline
        value has no other group that switches later get ``T_g = -1``
        (they have no valid control at any horizon). This is used for
        horizon eligibility: ``DID_{g,l}`` is computable iff
        ``first_switch_idx[g] - 1 + l <= T_g[g]``.

    Raises
    ------
    ValueError
        If any group is missing the first global period in N_mat (this
        should have been caught by fit() Step 5b validation).
    """
    n_groups, n_periods = D_mat.shape

    # Defensive: fit() Step 5b rejects groups missing the baseline.
    if N_mat.size > 0 and (N_mat[:, 0] <= 0).any():
        raise ValueError(
            "_compute_group_switch_metadata: at least one group is missing "
            "the first global period in N_mat. fit() Step 5b should have "
            "rejected this."
        )

    baselines = D_mat[:, 0].astype(float)
    first_switch_idx = np.full(n_groups, -1, dtype=int)
    switch_direction = np.zeros(n_groups, dtype=int)

    for g in range(n_groups):
        for t in range(1, n_periods):
            if N_mat[g, t] <= 0 or N_mat[g, t - 1] <= 0:
                continue
            if D_mat[g, t] != D_mat[g, t - 1]:
                first_switch_idx[g] = t
                switch_direction[g] = 1 if D_mat[g, t] > D_mat[g, t - 1] else -1
                break

    # T_g: for each group g, the last period at which there is still a
    # baseline-matched group whose treatment has NOT changed. This is
    # max_{g': D_{g',1} = D_{g,1}} (F_{g'} - 1), i.e., the period just
    # before the latest-switching control in g's baseline cohort.
    # Never-switching groups (F = -1) have F-1 = T (last period), so
    # they extend T_g to the panel end for their baseline cohort.
    unique_baselines = np.unique(baselines)
    max_control_period = {}  # baseline -> max period index with a valid control
    for d in unique_baselines:
        baseline_mask = baselines == d
        # For each group with this baseline, the last period at which it
        # can still serve as a not-yet-switched control is F_g - 1
        # (or n_periods - 1 if never-switching).
        f_vals = first_switch_idx[baseline_mask]
        control_last = np.where(f_vals == -1, n_periods - 1, f_vals - 1)
        max_control_period[float(d)] = int(control_last.max()) if control_last.size > 0 else -1

    T_g = np.array(
        [max_control_period.get(float(baselines[g]), -1) for g in range(n_groups)],
        dtype=int,
    )

    return baselines, first_switch_idx, switch_direction, T_g


@dataclass(frozen=True)
class _VarianceCohorts:
    """The groups whose mean score is subtracted from each group's score.

    ``ids`` numbers the variance cohorts, ``(D_{g,1}, F_g, S_g)`` and, with
    ``trends_nonparam``, the state set; -1 marks groups outside the
    variance-eligible set. ``pooled`` numbers the cohorts that ignore the
    state set (None without ``trends_nonparam``), ``uses_pooled`` flags the
    groups centered on those, because their own cohort leaves too little to
    estimate a variance from, and ``factor`` multiplies each group's centered
    score. In survey fits ``_SurveyEffects`` sets the last two per effect;
    ``omitted`` then flags the groups whose variance the effect's standard
    error leaves out.
    """

    ids: np.ndarray
    pooled: Optional[np.ndarray] = None
    uses_pooled: Optional[np.ndarray] = None
    factor: Optional[np.ndarray] = None
    omitted: Optional[np.ndarray] = None

    @property
    def eligible(self) -> np.ndarray:
        return np.asarray(self.ids >= 0)

    @property
    def n_cohorts(self) -> int:
        return len(np.unique(self.ids[self.eligible]))

    @property
    def codes(self) -> np.ndarray:
        """``ids``, with a cohort of its own for each group outside the
        variance-eligible set."""
        return np.where(self.eligible, self.ids, -1 - np.arange(len(self.ids)))

    @property
    def factors(self) -> np.ndarray:
        return np.ones(len(self.ids)) if self.factor is None else self.factor

    @property
    def label(self) -> str:
        return "(D_{g,1}, F_g, S_g)" + ("" if self.pooled is None else " and state-set")

    @property
    def erased(self) -> np.ndarray:
        """Groups whose recentered score is identically zero: those outside
        the variance-eligible set, and those centered on their own value."""
        alone = ~self.eligible | _alone_in_cohort(self.ids)
        return alone if self.uses_pooled is None else alone & ~self.uses_pooled

    def select(self, mask: np.ndarray) -> "_VarianceCohorts":
        parts = (self.ids, self.pooled, self.uses_pooled, self.factor, self.omitted)
        return _VarianceCohorts(*(None if p is None else p[mask] for p in parts))

    def without_sets(self) -> "_VarianceCohorts":
        return self if self.pooled is None else _VarianceCohorts(self.pooled)


def _alone_in_cohort(ids: np.ndarray) -> np.ndarray:
    return np.asarray(_cohort_sizes(ids) == 1)


def _cohort_sizes(ids: np.ndarray) -> np.ndarray:
    """The number of groups in each group's cohort."""
    _, inverse, counts = np.unique(ids, return_inverse=True, return_counts=True)
    return np.asarray(counts[inverse])


def _variance_cohorts(
    baselines: np.ndarray,
    first_switch_idx: np.ndarray,
    switch_direction: np.ndarray,
    eligible_mask: np.ndarray,
    set_ids: Optional[np.ndarray] = None,
) -> _VarianceCohorts:
    """Variance cohorts of all groups; the only place that defines them.

    With ``trends_nonparam``, the centered scores of a cohort of ``n`` groups
    are multiplied by ``sqrt(n / (n - 1))``, and a group alone in its cohort
    is centered on the pooled cohort when that one has more groups. Survey
    fits replace both parts per effect (``_SurveyEffects``).
    """

    def number(*keys: np.ndarray) -> np.ndarray:
        codes = np.asarray(pd.MultiIndex.from_arrays(keys).factorize()[0], dtype=int)
        return np.where(eligible_mask, codes, -1)

    pooled = number(baselines, first_switch_idx, switch_direction)
    if set_ids is None:
        return _VarianceCohorts(pooled)
    ids = number(baselines, first_switch_idx, switch_direction, pd.factorize(set_ids)[0])
    n = _cohort_sizes(ids).astype(float)
    factor = np.sqrt(n**3 / np.where(n > 1, n**3 - n**2, 1.0))
    uses_pooled = eligible_mask & (n == 1) & ~_alone_in_cohort(pooled)
    return _VarianceCohorts(ids, pooled, uses_pooled, factor)


# Survey fits withhold the inference of an effect when cohorts that lie in one
# survey PSU carry more than this share of its variance.
_MAX_OMITTED_SHARE = 0.2


def _effect_label(name: Any) -> str:
    """How warnings name an effect of ``_SurveyEffects``: a horizon, minus a
    placebo lag, either with a path, or a string."""
    if isinstance(name, tuple):
        return f"path {name[0]} {_effect_label(name[1])}"
    if isinstance(name, str):
        return "the cost-benefit delta" if name == "delta" else name
    return f"horizon {name}" if name > 0 else f"placebo lag {-name}"


class _VarianceForm(NamedTuple):
    """The reported variance as a quadratic form in the totals of the survey
    units: the matrix ``diag(diagonal) + left @ right.T``. With replicate
    weights ``left`` and ``right`` are the same dense array and ``diagonal``
    is zero, else they are sparse. The matrix times ``scale ** 2`` is in the
    units of the variance."""

    diagonal: np.ndarray
    left: Any
    right: Any
    scale: float = 1.0

    @property
    def weights(self) -> np.ndarray:
        """Diagonal of the matrix: what the variance of each unit counts."""
        if isinstance(self.left, np.ndarray):
            return self.diagonal + (self.left * self.right).sum(axis=1)
        return self.diagonal + np.asarray(self.left.multiply(self.right).sum(axis=1)).ravel()

    @classmethod
    def identity(cls, n_units: int) -> "_VarianceForm":
        """Sum of squares, the variance of the multiplier bootstrap."""
        none = sparse.csr_matrix((n_units, 0))
        return cls(np.ones(n_units), none, none)

    @classmethod
    def taylor(cls, resolved: Any, codes: np.ndarray, rows: np.ndarray) -> "_VarianceForm":
        """The variance of ``survey._compute_stratified_psu_meat``. ``codes``
        holds the unit of each of the ``rows`` of the design. All PSUs of the
        design count, also those without a unit."""
        n_units = int(codes.max()) + 1
        strata = np.zeros(len(resolved.psu)) if resolved.strata is None else resolved.strata
        stratum = pd.factorize(strata)[0]
        design = pd.DataFrame({"h": stratum, "psu": np.asarray(resolved.psu)})
        design["fpc"] = np.inf if resolved.fpc is None else np.asarray(resolved.fpc, dtype=float)
        n = design.groupby("h")["psu"].nunique().to_numpy(dtype=float)
        sampled = 1.0 - n / design.groupby("h")["fpc"].first().to_numpy()
        scale = np.where(n > 1, sampled * n / np.maximum(n - 1.0, 1.0), 0.0)
        of_unit = np.zeros(n_units, dtype=int)
        of_unit[codes] = stratum[rows]
        diagonal = scale[of_unit]
        right = sparse.csr_matrix(
            (np.ones(n_units), (np.arange(n_units), of_unit)), shape=(n_units, len(n))
        )
        left = -right @ sparse.diags(scale / n)
        if resolved.lonely_psu == "adjust" and resolved.strata is not None:
            # A stratum with one PSU: the square of its total minus the mean
            # over all PSUs.
            alone = 1.0 * (n[of_unit] == 1)
            total, ones = n.sum(), np.ones(n_units)
            diagonal = diagonal + alone
            all_alone = (n == 1).sum() / total**2 - alone / total
            left = sparse.hstack([left, np.column_stack([-alone / total, ones])], format="csr")
            right = sparse.hstack([right, np.column_stack([ones, all_alone])], format="csr")
        return cls(diagonal, left, right)


class _SurveyEffects:
    """Design-based corrections of the survey variance, one effect at a time.

    The working model is one equally variable shock per PSU and period (per
    set of replicate factors with replicate weights). An effect's score is
    linear in the outcomes, so its coefficients on the group-period cells
    give, under that model, what centering on cohort means removes from the
    variance of the PSU totals. ``cohorts`` returns the cohorts with factors
    that restore it; ``df`` keeps the Satterthwaite degrees of freedom of the
    corrected variance, NaN for an effect whose inference is withheld, and
    ``omitted`` the share of the variance that lies in cohorts with a single
    PSU, which centering removes entirely. The last two add independent
    noise of the same variance per group and period, because the shocks alone
    say little when they cancel between the cohorts of a PSU, and count each
    PSU as the reported variance does (``form``).
    """

    def __init__(
        self,
        cell_psu: np.ndarray,
        eligible: np.ndarray,
        form: _VarianceForm,
        bootstrap: bool = False,
    ) -> None:
        # Unit of each group's score: one column when no group changes its
        # PSU, else one per period.
        low = np.where(cell_psu >= 0, cell_psu, np.iinfo(cell_psu.dtype).max).min(axis=1)
        high = cell_psu.max(axis=1)
        self.by_period = not (low >= high)[eligible].all()
        self.unit = cell_psu if self.by_period else high[:, None]
        self.form, self.bootstrap = form, bootstrap
        self.df: Dict[Any, float] = {}
        self.omitted: Dict[Any, float] = {}
        # Labels of the withheld effects, in the order of the result rows: those
        # with a large omitted share, and those with unknown degrees of freedom.
        self.withheld: Dict[str, None] = {}
        self.undetermined: Dict[str, None] = {}
        self._parts: Dict[Any, Tuple[np.ndarray, _VarianceCohorts]] = {}

    @classmethod
    def from_design(
        cls,
        obs_survey_info: Optional[Dict[str, Any]],
        all_groups: List[Any],
        all_periods: List[Any],
        eligible: np.ndarray,
        bootstrap: bool,
    ) -> Optional["_SurveyEffects"]:
        """None without PSUs or replicate weights."""
        resolved = (obs_survey_info or {}).get("resolved")
        if obs_survey_info is None or resolved is None:
            return None
        g = pd.Index(all_groups).get_indexer(np.asarray(obs_survey_info["group_ids"]))
        t = pd.Index(all_periods).get_indexer(obs_survey_info["time_ids"])
        weights = np.asarray(obs_survey_info["weights"], dtype=np.float64)
        rows = np.flatnonzero((g >= 0) & (t >= 0) & (weights > 0))
        cell_psu = np.full((len(all_groups), len(all_periods)), -1, dtype=np.int64)
        if not len(rows):
            return None
        if resolved.psu is not None:
            codes = pd.factorize(np.asarray(resolved.psu)[rows])[0]
            form = (
                _VarianceForm.identity(int(codes.max()) + 1)
                if bootstrap
                else _VarianceForm.taylor(resolved, codes, rows)
            )
        elif _variance_replicate_columns(resolved) is not None:
            cell = pd.factorize(g[rows] * len(all_periods) + t[rows])[0]
            unit, deviations, scale = _replicate_units(resolved, rows, cell, weights[rows])
            codes = unit[cell]
            form = _VarianceForm(np.zeros(deviations.shape[0]), deviations, deviations, scale)
        else:
            return None
        cell_psu[g[rows], t[rows]] = codes
        return cls(cell_psu, eligible, form, bootstrap)

    def cohorts(
        self,
        name: Any,
        coef: Tuple[np.ndarray, np.ndarray],
        cohorts: _VarianceCohorts,
        differenced: bool,
        keep: bool = False,
    ) -> _VarianceCohorts:
        """``cohorts`` with the factors for the effect ``name``.

        ``coef`` holds the coefficients of its raw score on the outcome cell
        and on the reference cell of each contrast, of first differences with
        ``differenced``. When PSUs change within
        groups, a contrast's score belongs to the PSU of its outcome cell,
        and only the shocks of these cells enter. ``keep`` retains the
        coefficients, as large as the panel, for a later ``combine``."""
        at_outcome, at_reference = coef
        level = at_outcome.copy() if self.by_period else at_outcome + at_reference
        if differenced and not self.by_period:
            level = _differenced_to_level_coef(level)
        # Fractions that cancel leave rounding residue.
        level[np.abs(level) <= 1e-12 * np.abs(level).max(initial=0.0)] = 0.0
        result = (
            _psu_corrected_cohorts(level, cohorts, self.unit)
            if level.any()
            else _VarianceCohorts(cohorts.ids, cohorts.pooled, omitted=~cohorts.eligible)
        )
        if keep:
            self._parts[name] = (level, result)
        self._set_df(name, [(level, result)])
        return result

    def spread(
        self, score: np.ndarray, cells: np.ndarray, eligible: np.ndarray, error: bool = False
    ) -> float:
        """The root sum of squares of the PSU totals of a score, given per
        group and per cell for the ``eligible`` groups: the spread of its
        multiplier bootstrap. With ``error``, the standard error that
        independent errors as large as the score itself have in the reported
        variance."""
        values = cells if self.by_period else score[:, None]
        unit = self.unit[eligible]
        inside = unit >= 0
        values = np.abs(values[inside]) if error else values[inside]
        totals = np.bincount(unit[inside], weights=values, minlength=len(self.form.diagonal))
        if not error:
            return float(np.linalg.norm(totals))
        size = np.linalg.norm(totals * np.sqrt(np.maximum(self.form.weights, 0.0)))
        return float(size) * self.form.scale  # last, because its square can overflow

    def combine(self, name: Any, parts: Sequence[Any]) -> None:
        """Set the degrees of freedom of the effect ``name``, whose centered
        score is the sum of those of the kept effects in ``parts``, and
        release these; without parts there is no such effect."""
        if parts:
            self._set_df(name, [self._parts[p] for p in parts])
        self._parts.clear()

    def _set_df(self, name: Any, layers: List[Tuple[np.ndarray, _VarianceCohorts]]) -> None:
        lost, kept = (
            [(coef, m.omitted == flag) for coef, m in layers if m.omitted is not None]
            for flag in (True, False)
        )
        lost_2, kept_2 = (self._uncentered_variance(x) for x in (lost, kept))
        self.omitted[name] = lost_2 / (lost_2 + kept_2) if lost_2 > 0 else 0.0
        self.df[name] = (
            np.nan
            if self.omitted[name] > _MAX_OMITTED_SHARE
            else _satterthwaite_df(layers, self.unit, self.form)
        )

    def _uncentered_variance(self, parts: List[Tuple[np.ndarray, np.ndarray]]) -> float:
        """Under the working model with noise, up to a constant, for ``parts``
        of (coefficients, multiplier of each group)."""
        weights = np.maximum(self.form.weights, 0.0)
        shocks, noise = _Shocks(self.unit, parts), _Shocks(self.unit, parts, of_groups=True)
        return sum(float((weights[x.unit] * x.totals(parts) ** 2).sum()) for x in (shocks, noise))

    def update_bootstrap(
        self,
        results: DCDHBootstrapResults,
        horizons: Dict[int, Dict[str, Any]],
        placebos: Dict[int, Dict[str, Any]],
        single: Dict[str, Tuple[float, Any]],
        df: Optional[float],
    ) -> None:
        """Give the bootstrap results the inference of the final rows, and
        replace the critical value of the simultaneous band by Bonferroni's."""
        for prefix, rows in (("event_study", horizons), ("placebo_horizon", placebos)):
            stored = {k: getattr(results, f"{prefix}_{k}") for k in ("ses", "cis", "p_values")}
            for l_h in stored["ses"] or {}:
                row = rows.get(l_h if prefix == "event_study" else -l_h)
                if row is not None:
                    stored["ses"][l_h] = row["se"]
                    stored["cis"][l_h] = row["conf_int"]
                    stored["p_values"][l_h] = row["p_value"]
        for prefix, (effect, name) in single.items():
            se = getattr(results, f"{prefix}_se")
            if se is not None:
                row = {"effect": effect, "se": se}
                nested = bool(horizons) and str(name).startswith("DID_")
                self.infer(row, [name], df, results.alpha, " in bootstrap_results" * nested)
                setattr(results, f"{prefix}_se", row["se"])
                setattr(results, f"{prefix}_ci", row["conf_int"])
                setattr(results, f"{prefix}_p_value", row["p_value"])
        if results.cband_crit_value is None:
            return
        in_band = [
            min(self.df[l_h], np.inf if df is None else df)
            for l_h, row in horizons.items()
            if row["se"] > 0
        ]
        for row in horizons.values():
            row.pop("cband_conf_int", None)
        if len(in_band) < 2 or not min(in_band) > 0:
            results.cband_crit_value = None
            return
        # Not the quantile of the bootstrap maximum: with few PSUs the draws of
        # the horizons move together more than the estimates do.
        tail = results.alpha / (2 * len(in_band))
        crit = results.cband_crit_value = float(stats.t.isf(tail, min(in_band)))
        for row in horizons.values():
            if row["se"] > 0:
                row["cband_conf_int"] = (
                    row["effect"] - crit * row["se"],
                    row["effect"] + crit * row["se"],
                )

    def infer(
        self,
        row: Dict[str, Any],
        names: Sequence[Any],
        df: Optional[float],
        alpha: float,
        where: str = "",
    ) -> Optional[float]:
        """Recompute the inference of a result row built from the effects in
        ``names``, with the smallest of their degrees of freedom and ``df``.
        The standard error is NaN when one of them is withheld or has unknown
        degrees of freedom, which the design's never replace; ``where`` says
        in the warning where the row is reported."""
        from diff_diff.utils import safe_inference

        own = [self.df.get(name, np.inf) for name in names]
        if np.isposinf(own).all() and row["se"] > 0:
            # The model says that no outcome reaches this variance.
            own = [np.nan] * len(names)
        if np.isnan(own).any():
            for name, value in zip(names, own):
                if np.isnan(value) and np.isfinite(row["effect"]):
                    label, share = _effect_label(name) + where, self.omitted.get(name, 0.0)
                    if share > _MAX_OMITTED_SHARE:
                        self.withheld[f"{label} ({share:.0%})"] = None
                    else:
                        self.undetermined[label] = None
            # Without a standard error, no later step can build an interval.
            row["se"], df = np.nan, 0
        elif np.isfinite(min(own)):
            df = min(own) if df is None else min(df, *own)
        row["t_stat"], row["p_value"], row["conf_int"] = safe_inference(
            row["effect"], row["se"], alpha=alpha, df=df
        )
        return df


def _unit_of(unit: np.ndarray, g: np.ndarray, t: np.ndarray) -> np.ndarray:
    """The unit of cell ``(g, t)``; ``unit`` has one column per period, or one
    for all periods."""
    return np.asarray(unit[g, t if unit.shape[1] > 1 else 0])


class _Shocks:
    """The shocks per unit and period, or with ``of_groups`` per group and
    period, that reach scores with the coefficients in ``parts``. Only those of
    observed cells are kept: with one PSU per cell, units times periods is far
    larger than the panel. ``unit`` is the unit of each shock."""

    def __init__(
        self,
        unit: np.ndarray,
        parts: Sequence[Tuple[np.ndarray, Any]],
        of_groups: bool = False,
    ) -> None:
        self.cell_unit, self.of_groups = unit, of_groups
        self.n_periods = parts[0][0].shape[1]
        g, t = np.nonzero(np.any([coef != 0 for coef, _ in parts], axis=0))
        j = _unit_of(unit, g, t)
        g, t, j = (x[j >= 0] for x in (g, t, j))
        self.keys, first = np.unique(self._key(g, t), return_index=True)
        self.unit = j[first]

    def _key(self, g: np.ndarray, t: np.ndarray) -> np.ndarray:
        owner = g if self.of_groups else _unit_of(self.cell_unit, g, t)
        return np.asarray(owner * self.n_periods + t)

    def index(self, g: np.ndarray, t: np.ndarray) -> np.ndarray:
        """The shock of cells ``(g, t)`` with a coefficient and a unit."""
        return np.searchsorted(self.keys, self._key(g, t))

    def totals(self, parts: Sequence[Tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
        """Coefficients times the multiplier of each group, summed per shock."""
        total = np.zeros(len(self.keys))
        for coef, multiplier in parts:
            g, t = np.nonzero(coef * multiplier[:, None])
            g, t = (x[_unit_of(self.cell_unit, g, t) >= 0] for x in (g, t))
            np.add.at(total, self.index(g, t), coef[g, t] * multiplier[g])
        return total


def _psu_corrected_cohorts(
    coef: np.ndarray, cohorts: _VarianceCohorts, unit: np.ndarray
) -> _VarianceCohorts:
    """``cohorts`` with the factor, pooled mean and ``omitted`` flag of each
    group, for the effect with coefficients ``coef`` (groups x periods).

    Let ``R_jt`` be the coefficients of the cohort's groups summed over unit
    ``j`` in period ``t``, ``P_jt`` the same for all groups its mean is taken
    over (``R_jt``, unless that mean is pooled), and ``p_j`` the number of its
    groups in ``j`` divided by the number of groups in the mean. Under one
    equally variable shock per unit and period, the cohort's unit totals have
    an expected sum of squares proportional to ``sum R_jt ** 2``, and centering
    leaves ``sum (R_jt ** 2 - 2 * p_j * R_jt * P_jt) + sum_i p_i ** 2 * sum
    P_jt ** 2``. The factor is the square root of the ratio, ``sqrt(n / (n -
    1))`` for ``n`` units of equal size. Only groups with a coefficient enter
    ``R`` and ``P``. The sums run over all units and periods in which ``R`` or
    ``P`` is not zero, also when the cohort's own groups have no score there.

    A cohort whose entering groups all lie in one unit is ``omitted``. With
    ``trends_nonparam``, it is instead centered on the pooled cohort when that
    one has several units."""
    g, t = np.nonzero(coef)
    j = _unit_of(unit, g, t)
    g, t, j = (x[(cohorts.ids[g] >= 0) & (j >= 0)] for x in (g, t, j))
    ids = cohorts.ids
    pooled = ids if cohorts.pooled is None else cohorts.pooled
    # ``c``: the column of ``unit``; the mean is subtracted per column.
    cells = pd.DataFrame({"g": g, "t": t, "c": t if unit.shape[1] > 1 else 0, "j": j})
    cells["k"], cells["m"], cells["coef"] = ids[g], pooled[g], coef[g, t]

    def flag(of: np.ndarray, value: pd.Series) -> np.ndarray:
        return np.asarray(value.reindex(of, fill_value=False), dtype=bool)

    entering = cells.drop_duplicates(["g", "c"])
    size = entering.groupby(["k", "c", "j"]).size()
    n, n2 = (x.groupby(["k", "c"]).sum() for x in (size, size**2))
    omitted = flag(ids, (n**2 == n2).groupby("k").all())
    uses_pooled = np.zeros(len(ids), dtype=bool)
    if cohorts.pooled is not None:
        several = entering.groupby(["m", "c"])["j"].nunique() > 1
        uses_pooled = omitted & flag(pooled, several.groupby("m").any())
    omitted = ~cohorts.eligible | (omitted & ~uses_pooled)

    n_mean = np.where(uses_pooled, _cohort_sizes(pooled), _cohort_sizes(ids))
    g, c = np.nonzero(unit >= 0)
    members = pd.DataFrame({"k": ids[g], "c": c, "j": unit[g, c], "p": 1.0 / n_mean[g]})
    p = members.groupby(["k", "c", "j"])["p"].sum()
    p2 = (p**2).groupby(["k", "c"]).sum()
    by_unit = ["c", "j", "t"]
    own = cells.groupby(["k", *by_unit])["coef"].sum().rename("own").reset_index()
    own["mean"], own["raw"] = own["own"], own["own"] ** 2
    raw = own.groupby("k")["raw"].sum()
    # Squares of the coefficients in each cohort's mean, per column of ``unit``:
    # its own or, in every period that these reach, those of the pooled cohort.
    squares = own.groupby(["k", "c"])["raw"].sum()
    if uses_pooled.any():
        of_mean = pd.Series(pooled[uses_pooled], ids[uses_pooled]).groupby(level=0).first()
        in_mean = cells.groupby(["m", *by_unit])["coef"].sum()
        in_mean_2 = (in_mean**2).groupby(["m", "c"]).sum()

        def of_pooled(k: pd.Series, values: pd.Series, *keys: pd.Series) -> pd.Series:
            """``values`` at the pooled cohort of ``k``; NaN if it has none."""
            index = pd.MultiIndex.from_arrays([k.map(of_mean), *keys])
            return pd.Series(values.reindex(index).to_numpy(), k.index)

        found = of_pooled(own["k"], in_mean, *(own[x] for x in by_unit))
        own["mean"] = found.where(own["k"].isin(of_mean.index), own["own"])
        at = p2.index.to_frame()
        found = of_pooled(at["k"], in_mean_2, at["c"])
        squares = found.where(at["k"].isin(of_mean.index), squares.reindex(p2.index))
    share = p.reindex(pd.MultiIndex.from_frame(own[["k", "c", "j"]])).to_numpy()
    own["kept"] = own["raw"] - 2.0 * share * own["own"] * own["mean"]
    kept = own.groupby("k")["kept"].sum() + (p2 * squares).groupby("k").sum()
    raw, kept = (x.reindex(ids).to_numpy() for x in (raw, kept))
    known = ~omitted & (raw > 0)
    factor = np.ones(len(ids))
    factor[known] = np.sqrt(raw[known] / kept[known])
    return _VarianceCohorts(ids, cohorts.pooled, uses_pooled, factor, omitted)


def _satterthwaite_df(
    parts: List[Tuple[np.ndarray, _VarianceCohorts]],
    unit: np.ndarray,
    form: Optional[_VarianceForm] = None,
) -> float:
    """Satterthwaite degrees of freedom of the variance of an effect under one
    shock per unit and period and one per group and period, all independent
    and equally variable; ``inf`` when they do not reach the variance, which
    is then zero for all outcomes, and NaN when rounding error hides it.

    ``parts`` holds coefficients and cohorts of the scores that are summed.
    The unit totals are ``A @ shocks``. Column ``s`` of ``A`` is ``D[s]`` in
    the unit ``owner[s]`` that the shock belongs to, minus ``L @ R[:, s]``:
    ``D`` holds the coefficients times the factors, ``R`` those that enter
    each mean and ``L`` the weight of each mean in each unit. With ``Q = A @
    A.T`` and ``M`` the matrix of the reported variance (``form``; the identity
    without it), the result is ``tr(MQ)^2 / tr((MQ)^2)``. Both matrices are kept as a diagonal
    plus a product of thin matrices, because there can be as many units as
    groups. In a unit with most of a cohort, ``D`` and ``L @ R`` nearly
    cancel, so its rows of ``A`` are written out and leave the diagonal."""
    n_units = int(unit.max()) + 1
    scores = [(c, np.where(m.eligible, m.factors, 0.0)) for c, m in parts]
    shocks = [_Shocks(unit, scores)]
    # A group that is alone in its unit has the unit's shock already.
    if any(np.bincount(c[c >= 0]).max(initial=0) > 1 for c in unit.T):
        shocks.append(_Shocks(unit, scores, of_groups=True))
    D = np.concatenate([x.totals(scores) for x in shocks])
    owner = np.concatenate([x.unit for x in shocks])
    left: List[Any] = []
    right: List[Any] = []
    large = np.zeros(n_units, dtype=bool)
    for coef, m in parts:
        own = np.ones(len(m.ids), dtype=bool) if m.uses_pooled is None else ~m.uses_pooled
        for ids, subtracts in ((m.ids, own), (m.pooled, ~own)):
            if ids is None or not subtracts.any():
                continue
            n_columns = unit.shape[1]
            shape = (n_units, (int(ids.max()) + 1) * n_columns)
            g, c = np.nonzero((unit >= 0) & (subtracts & (ids >= 0))[:, None])
            where, p = (unit[g, c], ids[g] * n_columns + c), 1.0 / _cohort_sizes(ids)[g]
            share = sparse.coo_matrix((p, where), shape=shape).tocsr()
            large[share.tocoo().row[share.data > 0.5]] = True
            left.append(sparse.csr_matrix((p * m.factors[g], where), shape=shape))
            g, t = np.nonzero(coef)
            j = _unit_of(unit, g, t)
            g, t, j = (x[(ids[g] >= 0) & (j >= 0)] for x in (g, t, j))
            mean = ids[g] * n_columns + (t if n_columns > 1 else 0)
            columns = np.hstack(
                [shocks[0].index(g, t)] + [len(shocks[0].keys) + x.index(g, t) for x in shocks[1:]]
            )
            entries = (np.tile(coef[g, t], len(shocks)), (np.tile(mean, len(shocks)), columns))
            right.append(sparse.csr_matrix(entries, shape=(shape[1], D.size)))
    L, R = sparse.hstack(left, format="csr"), sparse.vstack(right, format="csr")
    RRt = R @ R.T
    # Per unit, what its rows of ``A`` would hold if nothing cancelled.
    uncentered = np.bincount(owner, weights=D**2, minlength=n_units)
    uncentered = uncentered + np.asarray(L.multiply(L @ RRt).sum(axis=1)).ravel()
    # A rounding error above this share would matter. The rows written out are
    # differences before they are squared, so their error is squared too.
    tolerance = np.where(large, 1e-20, 1e-10)
    if large.any():
        rows, keep = sparse.identity(n_units, format="csr")[large], sparse.diags(1.0 * ~large)
        s = np.flatnonzero(D * large[owner])
        by_unit = sparse.csr_matrix((D[s], (owner[s], s)), shape=(n_units, D.size))
        L, R = (
            sparse.hstack([keep @ L, rows.T], format="csr"),
            sparse.vstack([R, rows @ (L @ R - by_unit)], format="csr"),
        )
        RRt = R @ R.T
    D[large[owner]] = 0.0
    d = np.bincount(owner, weights=D**2, minlength=n_units)
    R_coo = R.tocoo()
    W = sparse.csr_matrix((R_coo.data * D[R_coo.col], (owner[R_coo.col], R_coo.row)), shape=L.shape)
    X = sparse.hstack([W, L], format="csr")
    Y = sparse.hstack([-L, L @ RRt - W], format="csr")
    if form is not None and isinstance(form.left, np.ndarray):
        # The scale of a replicate form is common to all units. Those outside
        # this effect do not count, and could be so large that the squares of
        # the others underflow.
        B = np.where((uncentered > 0)[:, None], form.left, 0.0)
        B = np.ldexp(B, -int(np.frexp(np.abs(B).max(initial=0.0))[1]))
        form = _VarianceForm(form.diagonal, B, B)
    if form is not None:
        tolerance *= np.maximum(form.weights, 0.0)
    error = float((tolerance * uncentered).sum())
    if form is not None and isinstance(form.left, np.ndarray):
        # Replicate weights: ``M = B @ B.T``, and both traces follow from
        # ``B.T @ Q @ B``. Deviations are nonzero in most units and replicates.
        B = form.left
        QB = d[:, None] * B + Y @ (X.T @ B)
        BQB = B.T @ QB
        return _satterthwaite_ratio(float((B * QB).sum()), float((BQB * BQB.T).sum()), error)
    if form is not None:
        weight = sparse.diags(form.diagonal)
        across = sparse.diags(d) @ form.right + Y @ (X.T @ form.right)
        Y = sparse.hstack([Y, across], format="csr")
        X = sparse.hstack([weight @ X, form.left], format="csr")
        d = form.diagonal * d
    diagonal = np.asarray(X.multiply(Y).sum(axis=1)).ravel()
    YX = (Y.T @ X).tocsr()
    trace = float(d.sum() + diagonal.sum())
    trace_2 = float((d**2).sum() + 2.0 * (d * diagonal).sum() + YX.multiply(YX.T).sum())
    return _satterthwaite_ratio(trace, trace_2, error)


def _satterthwaite_ratio(trace: float, trace_2: float, error: float) -> float:
    """``tr(MQ)^2 / tr((MQ)^2)``; ``error`` bounds the rounding error of
    ``trace``. Each unit counts in it as in the reported variance: scores that
    this one leaves out (a fully observed stratum) say nothing about its size."""
    if trace == 0.0:
        return np.inf
    if not trace > error or not trace_2 > 0:
        return np.nan
    return trace**2 / trace_2


# fit() warns about an effect when this share of its switchers has comparison
# groups with fewer than _MIN_CONTROL_DF degrees of freedom, or any has none.
_MIN_CONTROL_DF = 3
_FEW_CONTROLS_SHARE = 0.2


def _control_df(
    controls: np.ndarray,
    cohort_code: np.ndarray,
    cohorts: Optional[_VarianceCohorts] = None,
) -> int:
    """Degrees of freedom that cohort recentering leaves the control groups
    (integer indices): their number minus the number of their cohorts.

    ``cohorts`` holds the factors and pooled means of ``trends_nonparam``. When
    controls are centered on pooled means, the result is at most the rounded
    Satterthwaite degrees of freedom of the controls' part of the variance."""
    if (
        cohorts is None
        or cohorts.pooled is None
        or cohorts.uses_pooled is None
        # Groups of other state sets count when controls enter their mean.
        or not np.isin(cohorts.pooled[cohorts.uses_pooled], cohorts.pooled[controls]).any()
    ):
        return len(controls) - len(np.unique(cohort_code[controls]))
    own = controls[~cohorts.uses_pooled[controls]]
    enters = np.zeros((len(cohort_code), 1))
    enters[controls] = 1.0
    df = _satterthwaite_df([(enters, cohorts)], np.arange(len(cohort_code))[:, None])
    bound = len(controls) - len(np.unique(cohort_code[own]))
    return min(bound, int(round(df))) if np.isfinite(df) else min(bound, 0)


# Relative difference up to which two replicate factors count as equal: 0.1%, and
# a little more, so that rounding does not decide for a difference of exactly 0.1%
# (0.999 against 1).
_SAME_FACTOR = 1e-3 * (1 + 1e-9)


def _linked(factors: np.ndarray) -> np.ndarray:
    """Component of each row, where rows are linked that differ in no column by
    more than ``_SAME_FACTOR`` of the larger value."""
    label = np.full(len(factors), -1, dtype=np.int64)
    n_labels = 0
    for first in range(len(factors)):
        if label[first] >= 0:
            continue
        label[first] = n_labels
        reached = [first]
        while reached:
            row = factors[reached.pop()]
            near = np.flatnonzero(label < 0)
            for column, value in enumerate(row):
                if not len(near):
                    break
                other = factors[near, column]
                near = near[np.abs(other - value) <= _SAME_FACTOR * np.maximum(other, value)]
            label[near] = n_labels
            reached.extend(near.tolist())
        n_labels += 1
    return label


def _replicate_units(
    resolved: Any,
    rows: np.ndarray,
    cell: np.ndarray,
    weights: np.ndarray,
    compare: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, Any, float]:
    """Survey units of a replicate design, for the cells ``cell`` of its
    ``rows``. Returns the unit of each cell; per unit and replicate, what one
    unit of score adds to the root of the replicate's term in the variance,
    up to a common constant: the largest is between 1/2 and 1, so that powers
    of these terms neither overflow nor underflow; and that constant.

    A cell enters a replicate with its weight-averaged factor. Two cells agree
    when their factors differ by at most ``_SAME_FACTOR`` of the larger one in
    every replicate (or in the columns ``compare``), as after rounding of the
    weights; cells that agree move together, like one PSU. If A agrees with B and B with C, all three form a
    unit even if A and C do not agree, so the units do not depend on the order
    of the cells. A unit has the midpoint of its smallest and largest factor."""
    from diff_diff.survey import _replicate_term_factors

    active = _variance_replicate_columns(resolved)
    assert active is not None
    n_rep = resolved.n_replicates
    all_weights = np.asarray(resolved.replicate_weights, dtype=np.float64)
    compared = np.arange(n_rep) if compare is None else compare
    w_cell = np.bincount(cell, weights=weights)
    n_cells = len(w_cell)

    def cell_factor(r: int) -> np.ndarray:
        """Computed anew when needed: all replicates together are large."""
        factor = all_weights[rows, r]
        if not resolved.combined_weights:
            factor = factor * weights
        return np.bincount(cell, weights=factor) / w_cell

    columns = active[np.asarray((all_weights > 0).any(axis=0))[active]]
    scale, constant = np.ones(len(columns)), 1.0
    for f in _replicate_term_factors(resolved, np.ones(n_rep, dtype=bool), n_rep):
        largest = float(f[columns].max(initial=0.0)) or 1.0
        scale, constant = scale * np.sqrt(f[columns] / largest), constant * np.sqrt(largest)
    # First split at gaps between neighbours, one replicate at a time: cells that
    # agree are never separated here.
    unit = np.zeros(n_cells, dtype=np.int64)
    for r in compared:
        factor = cell_factor(r)
        order = np.lexsort((factor, unit))
        low, high = factor[order[:-1]], factor[order[1:]]
        apart = (np.diff(unit[order]) != 0) | (high - low > _SAME_FACTOR * high)
        unit[order] = np.concatenate([[0], np.cumsum(apart)])

    def ranges(r: int) -> Tuple[np.ndarray, np.ndarray]:
        """Smallest and largest factor of each unit."""
        factor = cell_factor(r)[by_unit]
        return np.minimum.reduceat(factor, starts), np.maximum.reduceat(factor, starts)

    # Then compare pairs, where a unit holds some that do not agree.
    by_unit = np.argsort(unit, kind="stable")
    starts = np.flatnonzero(np.diff(unit[by_unit], prepend=-1))
    mixed = np.zeros(len(starts), dtype=bool)
    for r in compared:
        low, high = ranges(r)
        mixed |= high - low > _SAME_FACTOR * high
    if mixed.any():
        cells = np.flatnonzero(mixed[unit])
        factors = np.column_stack([cell_factor(r)[cells] for r in compared])
        for u in np.flatnonzero(mixed):
            inside = np.flatnonzero(unit[cells] == u)
            unit[cells[inside]] = unit.max() + 1 + _linked(factors[inside])
        unit = np.unique(unit, return_inverse=True)[1]
        by_unit = np.argsort(unit, kind="stable")
        starts = np.flatnonzero(np.diff(unit[by_unit], prepend=-1))

    deviations = np.empty((len(starts), len(columns)))
    for k, r in enumerate(columns):
        low, high = ranges(r)
        deviations[:, k] = low + (high - low) / 2
    center = np.ones(len(starts))
    if not resolved.mse and len(columns):
        center = np.zeros(len(starts))
        for k in range(len(columns)):
            center += deviations[:, k] / len(columns)
    deviations = (deviations - center[:, None]) * scale
    # A power of two, which leaves the digits as they are.
    exponent = int(np.frexp(np.abs(deviations).max(initial=0.0))[1])
    return unit, np.ldexp(deviations, -exponent), float(np.ldexp(constant, exponent))


def _warns_few_controls(few: Tuple[int, int], total: int, any_share: bool = False) -> bool:
    """Whether to warn, given the switchers with fewer than
    ``_MIN_CONTROL_DF`` control degrees of freedom and those with none."""
    n_few, n_none = few
    return n_none > 0 or (n_few > 0 and (any_share or n_few >= _FEW_CONTROLS_SHARE * total))


def _did_m_few_controls(
    D_mat: np.ndarray,
    N_mat: np.ndarray,
    cohorts: _VarianceCohorts,
) -> List[Tuple[int, int]]:
    """The two counts of ``_warns_few_controls`` over the joiners and over the
    leavers in ``DID_M``. Switches without any control are reported separately."""
    cohort_code = cohorts.codes
    counts = []
    for d in (0.0, 1.0):
        n_few = n_none = 0
        for t in range(1, D_mat.shape[1]):
            seen = (N_mat[:, t - 1] > 0) & (N_mat[:, t] > 0)
            before = seen & (D_mat[:, t - 1] == d)
            stable = np.flatnonzero(before & (D_mat[:, t] == d))
            switches = int((before & (D_mat[:, t] != d)).sum())
            if switches and len(stable):
                df = _control_df(stable, cohort_code)
                n_few += switches * (df < _MIN_CONTROL_DF)
                n_none += switches * (df < 1)
        counts.append((n_few, n_none))
    return counts


def _has_control(
    baselines: np.ndarray,
    first_switch_idx: np.ndarray,
    N_mat: np.ndarray,
    set_ids: Optional[np.ndarray] = None,
) -> np.ndarray:
    """``[g, t]`` is True when a group with ``g``'s first-period treatment (and
    state set) is observed at ``t`` and has not switched yet."""
    switch = np.asarray(first_switch_idx)[:, None]
    unswitched = ((switch < 0) | (np.arange(N_mat.shape[1]) < switch)) & (N_mat > 0)
    pool = pd.factorize(baselines)[0]
    if set_ids is not None:
        sets, set_levels = pd.factorize(set_ids)
        # Number the observed pairs only.
        pool = pd.factorize(pool * len(set_levels) + sets)[0]
    by_pool = np.zeros((pool.max() + 1, N_mat.shape[1]), dtype=bool)
    np.logical_or.at(by_pool, pool, unswitched)
    return by_pool[pool]


def _compute_multi_horizon_dids(
    D_mat: np.ndarray,
    Y_mat: np.ndarray,
    N_mat: np.ndarray,
    baselines: np.ndarray,
    first_switch_idx: np.ndarray,
    switch_direction: np.ndarray,
    T_g: np.ndarray,
    L_max: int,
    set_ids: Optional[np.ndarray] = None,
    cohorts: Optional[_VarianceCohorts] = None,
) -> Dict[int, Dict[str, Any]]:
    """
    Compute the per-group building block ``DID_{g,l}`` and its aggregate
    ``DID_l`` for horizons ``l = 1, ..., L_max``.

    Implements Equation 3 and Equation 5 of the dynamic companion paper
    (NBER WP 29873). For each switching group g eligible at horizon l::

        DID_{g,l} = Y_{g, F_g-1+l} - Y_{g, F_g-1}
                    - mean_{g' in controls} (Y_{g', F_g-1+l} - Y_{g', F_g-1})

    where the control set is ``{g': D_{g',1} = D_{g,1}, F_{g'} > F_g-1+l}``.

    The aggregate is ``DID_l = (1/N_l) * sum S_g * DID_{g,l}`` over
    eligible groups.

    Parameters
    ----------
    D_mat, Y_mat, N_mat : np.ndarray of shape (n_groups, n_periods)
    baselines, first_switch_idx, switch_direction, T_g : np.ndarray
        From ``_compute_group_switch_metadata()``.
    L_max : int
        Maximum horizon to compute.

    Returns
    -------
    dict mapping horizon l -> {
        "did_l": float,           # aggregate DID_l (NaN if N_l=0)
        "N_l": int,               # count of eligible switching groups
        "did_g_l": np.ndarray,    # per-group DID_{g,l} (NaN for non-eligible)
        "eligible_mask": np.ndarray,  # boolean shape (n_groups,)
        "switcher_fraction": float,   # N_l / N_1 (NaN if N_1=0)
        "few_controls": (int, int),   # switchers with few controls, and with no
                                      # control degrees of freedom (absent if N_l=0)
    }
    """
    n_groups, n_periods = D_mat.shape
    is_switcher = first_switch_idx >= 0

    # Pre-compute per-baseline lookup of (group_indices, first_switch_indices)
    # for efficient control-pool identification.
    unique_baselines = np.unique(baselines)
    baseline_groups: Dict[float, np.ndarray] = {}
    baseline_f: Dict[float, np.ndarray] = {}
    for d in unique_baselines:
        mask = baselines == d
        baseline_groups[float(d)] = np.where(mask)[0]
        baseline_f[float(d)] = first_switch_idx[mask]

    results: Dict[int, Dict[str, Any]] = {}
    a11_multi_warnings: List[str] = []
    few_pools: Dict[Any, int] = {}
    cohort_code = None if cohorts is None else cohorts.codes
    N_1 = 0  # will be set at l=1 for switcher_fraction

    for l in range(1, L_max + 1):  # noqa: E741
        did_g_l = np.full(n_groups, np.nan)
        few = [0, 0]

        # Eligibility: switching group with F_g - 1 + l_h observable.
        # F_g is stored as a column index (0-based), so the outcome
        # period is first_switch_idx[g] - 1 + l. This must be a valid
        # column AND the group must be observed there (N_mat > 0).
        # Also, T_g[g] must be >= first_switch_idx[g] - 1 + l (controls
        # available at the outcome period).
        eligible = np.zeros(n_groups, dtype=bool)
        for g in range(n_groups):
            if not is_switcher[g]:
                continue
            f_g = first_switch_idx[g]
            ref_idx = f_g - 1  # period just before first switch
            out_idx = f_g - 1 + l  # outcome period for horizon l
            if ref_idx < 0 or out_idx >= n_periods:
                continue
            if N_mat[g, ref_idx] <= 0 or N_mat[g, out_idx] <= 0:
                continue
            if T_g[g] < out_idx:
                continue  # no baseline-matched control available
            eligible[g] = True

        N_l = int(eligible.sum())
        if l == 1:
            N_1 = N_l

        if N_l == 0:
            results[l] = {
                "did_l": float("nan"),
                "N_l": 0,
                "did_g_l": did_g_l,
                "eligible_mask": eligible,
                "switcher_fraction": float("nan"),
            }
            continue

        # Compute DID_{g,l} for each eligible group.
        for g in np.where(eligible)[0]:
            f_g = first_switch_idx[g]
            ref_idx = f_g - 1
            out_idx = f_g - 1 + l
            d_base = float(baselines[g])

            # Switcher's outcome change
            switcher_change = Y_mat[g, out_idx] - Y_mat[g, ref_idx]

            # Control pool: same baseline, not yet switched by out_idx.
            # F_{g'} > out_idx (hasn't switched yet) OR F_{g'} = -1
            # (never switches). Both must be observed at ref_idx and
            # out_idx.
            ctrl_indices = baseline_groups[d_base]
            ctrl_f = baseline_f[d_base]
            ctrl_mask = (
                ((ctrl_f > out_idx) | (ctrl_f == -1))
                & (N_mat[ctrl_indices, ref_idx] > 0)
                & (N_mat[ctrl_indices, out_idx] > 0)
            )
            # State-set trends: restrict controls to same set as switcher
            if set_ids is not None:
                ctrl_mask &= set_ids[ctrl_indices] == set_ids[g]
            ctrl_pool = ctrl_indices[ctrl_mask]

            if ctrl_pool.size == 0:
                # No observed controls at this horizon (may be terminal
                # missingness, not a true A11 violation). Exclude the
                # group from N_l rather than zero-retaining, so the
                # missing-data case doesn't bias DID_l toward zero.
                eligible[g] = False
                a11_multi_warnings.append(
                    f"horizon {l}, group_idx {g}: "
                    f"no baseline-matched controls at outcome period"
                )
                continue

            if cohorts is not None and cohort_code is not None:
                pool_key = (d_base, None if set_ids is None else set_ids[g], out_idx, ref_idx)
                if pool_key not in few_pools:
                    few_pools[pool_key] = _control_df(ctrl_pool, cohort_code, cohorts)
                few[0] += few_pools[pool_key] < _MIN_CONTROL_DF
                few[1] += few_pools[pool_key] < 1

            ctrl_changes = Y_mat[ctrl_pool, out_idx] - Y_mat[ctrl_pool, ref_idx]
            ctrl_avg = float(ctrl_changes.mean())
            did_g_l[g] = switcher_change - ctrl_avg

        # Recompute N_l after control-pool exclusions
        N_l = int(eligible.sum())
        if l == 1:
            N_1 = N_l
        if N_l == 0:
            results[l] = {
                "did_l": float("nan"),
                "N_l": 0,
                "did_g_l": did_g_l,
                "eligible_mask": eligible,
                "switcher_fraction": float("nan"),
            }
            continue

        # Aggregate: DID_l = (1/N_l) * sum S_g * DID_{g,l}
        S_eligible = switch_direction[eligible].astype(float)
        did_g_eligible = did_g_l[eligible]
        did_l = float((S_eligible * did_g_eligible).sum() / N_l)

        results[l] = {
            "did_l": did_l,
            "N_l": N_l,
            "did_g_l": did_g_l,
            "eligible_mask": eligible,
            "switcher_fraction": N_l / N_1 if N_1 > 0 else float("nan"),
            "few_controls": (few[0], few[1]),
        }

    # Attach A11 warnings to the results for the caller to surface
    if a11_multi_warnings:
        results["_a11_warnings"] = a11_multi_warnings  # type: ignore[index]  # sentinel str key in int-keyed dict

    return results


_ERASED_SHARE_THRESHOLD = 0.5


def _differenced_to_level_coef(coef: np.ndarray) -> np.ndarray:
    """
    Map coefficients on first-differenced cells to coefficients on levels.

    A coefficient ``c`` on ``Z_{g,t} = Y_{g,t} - Y_{g,t-1}`` is ``+c`` on
    ``Y_{g,t}`` and ``-c`` on ``Y_{g,t-1}``, so
    ``A[:, t] = C[:, t] - C[:, t+1]``. Column 0 of a differenced matrix is
    never used (its cell count is zero), so nothing is lost at the edge.
    """
    level = coef.copy()
    level[:, :-1] -= coef[:, 1:]
    return level


def _inverse_cell_size(N_mat: np.ndarray) -> np.ndarray:
    """``1 / N_{g,t}`` on observed cells, 0 elsewhere."""
    N_float = np.asarray(N_mat, dtype=float)
    return np.divide(1.0, N_float, out=np.zeros_like(N_float), where=N_float > 0)


def _erased_share(
    level_coef: np.ndarray,
    erased: np.ndarray,
    inv_n: np.ndarray,
) -> float:
    """
    Share of a score's variance carried by groups flagged in ``erased``.

    ``level_coef[g, t]`` is the coefficient of the cell mean ``Y_{g,t}`` in
    the raw (pre-recentering) score. Cell means are treated as independent
    with variance ``tau^2 + sigma^2 / N_{g,t}``: a group-period shock shared
    by the cell's rows plus independent row noise. The variance carried by
    group ``g`` is then ``sum_t level_coef[g, t]**2 * (tau^2 + sigma^2 /
    N_{g,t})`` and the flagged groups' share of the total is a ratio of two
    functions linear in ``(tau^2, sigma^2)``, hence monotone in
    ``tau^2 / sigma^2``; its largest value over all ratios is the larger of
    the two endpoints, ``sigma^2`` only (``1 / N_{g,t}`` weights) and
    ``tau^2`` only (equal weights on observed cells), which is returned.
    NaN when the score has no variance.
    """
    sq = level_coef * level_coef
    shares = []
    for cell_weight in (inv_n, (inv_n > 0).astype(float)):
        per_group = (sq * cell_weight).sum(axis=1)
        total = float(per_group.sum())
        if total > 0:
            shares.append(float(per_group[erased].sum() / total))
    return max(shares) if shares else float("nan")


@dataclass
class _ErasedShareSpec:
    """Inputs and outputs of the erased-variance share in the horizon IF pass."""

    erased: np.ndarray
    inv_n: np.ndarray
    differenced: bool
    delta_horizons: Set[int]
    # False in survey fits, which withhold inference instead.
    shares: bool = True
    horizon_shares: Dict[int, float] = field(default_factory=dict)
    delta_share: float = float("nan")
    # Record the contrasts of the positive-weight horizons (survey fits
    # only, where the split-group check reads them).
    track_delta_pairs: bool = False
    # (ref, horizon) -> bool per group: the groups that enter, as switcher
    # or control, a contrast of that horizon between the cells ref and
    # ref + horizon. None until a contrast is recorded.
    delta_pairs: Optional[Dict[Tuple[int, int], np.ndarray]] = None
    # Per horizon, in survey fits: recentering spreads a cohort's cells to
    # all groups that subtract its mean.
    cohorts: Dict[int, _VarianceCohorts] = field(default_factory=dict)
    # Test hook: when a dict, the raw per-horizon coefficient arrays
    # (before the level mapping) are kept here.
    coef_out: Optional[Dict[int, np.ndarray]] = None


def _erased_variance_warning(candidates: List[Tuple[str, float, float]]) -> Optional[str]:
    """
    Build the warning text for effects whose variance is mostly erased.

    ``candidates`` holds ``(label, share, reported_se)``. An effect is
    listed when its share exceeds ``_ERASED_SHARE_THRESHOLD`` and its
    reported standard error is finite and positive (a NaN or zero SE
    already signals that no usable variance was reported). Returns None
    when nothing is listed.
    """
    listed = [
        f"{label} (about {share:.0%})"
        for label, share, se in candidates
        if np.isfinite(share)
        and share > _ERASED_SHARE_THRESHOLD
        and se is not None
        and np.isfinite(se)
        and se > 0
    ]
    if not listed:
        return None
    return (
        f"ChaisemartinDHaultfoeuille: cohort recentering removes most of the "
        f"variance of {', '.join(listed)}. Each percentage is the share "
        f"carried by groups that are alone in their (D_{{g,1}}, F_g, S_g) "
        f"cohort, such as a lone never-treated control (an "
        f"approximation assuming a shock per "
        f"group and period, and row noise, taking the largest share over "
        f"their relative sizes). Their influence-function values are zero, "
        f"so these standard errors omit that variance and can be "
        f"far too small. "
        f"Placebo, path and cumulated trend effects built on the same "
        f"comparisons are likely affected too. Point estimates are "
        f"unaffected. See the Methodology Registry, "
        f"ChaisemartinDHaultfoeuille section."
    )


def _compute_per_group_if_multi_horizon(
    D_mat: np.ndarray,
    Y_mat: np.ndarray,
    N_mat: np.ndarray,
    baselines: np.ndarray,
    first_switch_idx: np.ndarray,
    switch_direction: np.ndarray,
    T_g: np.ndarray,
    L_max: int,
    set_ids: Optional[np.ndarray] = None,
    compute_per_period: bool = True,
    switcher_subset_mask: Optional[np.ndarray] = None,
    *,
    erased_share_spec: Optional[_ErasedShareSpec] = None,
    coef_out: Optional[Dict[int, Tuple[np.ndarray, np.ndarray]]] = None,
) -> Dict[int, Tuple[np.ndarray, Optional[np.ndarray]]]:
    """
    Compute per-group influence function ``U^G_{g,l}`` for ``l = 1..L_max``.

    Each group g contributes to ``DID_l`` in two capacities:

    1. **As a switcher** (if g is eligible at horizon l): contributes
       ``S_g * (Y_{g, F_g-1+l} - Y_{g, F_g-1})`` to the numerator.
    2. **As a control** (if g serves as a not-yet-switched control for
       some other switcher g'): contributes
       ``-S_{g'} * (1/N^{g'}_{out}) * (Y_{g, out} - Y_{g, ref})``
       where ref/out are g's reference/outcome periods.

    The result satisfies ``sum(U_l) == N_l * DID_l``, which is verified
    as a sanity check.

    Parameters
    ----------
    D_mat, Y_mat, N_mat : np.ndarray of shape (n_groups, n_periods)
    baselines, first_switch_idx, switch_direction, T_g : np.ndarray
        From ``_compute_group_switch_metadata()``.
    L_max : int
    switcher_subset_mask : np.ndarray of bool, shape (n_groups,), optional
        When supplied, restricts the switcher iteration to groups where
        the mask is ``True``. Groups outside the subset contribute as
        controls only (their switcher-side contribution is skipped). The
        control pool is unchanged — this mirrors how the joiners-only /
        leavers-only IF is constructed (see ``_compute_cohort_recentered_inputs``).
        Used by ``by_path`` to zero out switcher contributions for groups
        not in the selected path. Default ``None`` preserves the legacy
        behavior of iterating over all switchers.
    erased_share_spec : _ErasedShareSpec, optional
        When supplied, each horizon's score is also written as signed
        coefficients on the outcome cells (switcher ``+S_g`` at ``out`` and
        ``-S_g`` at ``ref``; each control ``-S_g / n_ctrl`` at ``out`` and
        ``+S_g / n_ctrl`` at ``ref``), mapped to levels when the outcome was
        first-differenced, and reduced to the share of variance carried by
        the flagged groups (``horizon_shares[l]``). The horizons in
        ``delta_horizons`` are summed into ``delta_share``: every positive-
        weight horizon enters the cost-benefit score with the same factor
        ``1 / total_dose``. One coefficient array is alive per horizon.
        Survey fits (``shares`` False) use only its ``delta_pairs``.
    coef_out : dict, optional
        When a dict, receives for each horizon the coefficients of the score
        on the outcome cells and on the reference cells (``_SurveyEffects``).

    Returns
    -------
    dict mapping horizon l -> (U_g_l, U_per_period_l) tuple
        - ``U_g_l``: np.ndarray of shape (n_groups,). NOT cohort-centered;
          the caller applies ``_cohort_recenter()`` before computing SE.
        - ``U_per_period_l``: np.ndarray of shape (n_groups, n_periods).
          Per-``(g, t)``-cell contributions attributed to the outcome
          period ``t = F_g - 1 + l`` (same column for switcher and its
          controls, since they share the outcome period). Satisfies
          ``U_per_period_l.sum(axis=1) == U_g_l``. Consumed by the cell-
          period IF allocator for within-group-varying PSU designs.
    """
    n_groups, n_periods = D_mat.shape
    is_switcher = first_switch_idx >= 0

    # Pre-compute per-baseline group indices for control-pool lookup.
    unique_baselines = np.unique(baselines)
    baseline_groups: Dict[float, np.ndarray] = {}
    baseline_f: Dict[float, np.ndarray] = {}
    for d in unique_baselines:
        mask = baselines == d
        baseline_groups[float(d)] = np.where(mask)[0]
        baseline_f[float(d)] = first_switch_idx[mask]

    results: Dict[int, Tuple[np.ndarray, Optional[np.ndarray]]] = {}
    delta_coef: Optional[np.ndarray] = None
    for l in range(1, L_max + 1):  # noqa: E741
        U_l = np.zeros(n_groups, dtype=float)
        U_per_period_l: Optional[np.ndarray] = (
            np.zeros((n_groups, n_periods), dtype=float) if compute_per_period else None
        )
        coef_l: Optional[np.ndarray] = (
            np.zeros((n_groups, n_periods), dtype=float)
            if coef_out is not None or (erased_share_spec is not None and erased_share_spec.shares)
            else None
        )
        # The part of the coefficients on the reference cells.
        rcoef_l = None if coef_l is None else np.zeros_like(coef_l)
        pairs_l: Optional[Dict[Tuple[int, int], np.ndarray]] = None
        if (
            erased_share_spec is not None
            and erased_share_spec.track_delta_pairs
            and l in erased_share_spec.delta_horizons
        ):
            if erased_share_spec.delta_pairs is None:
                erased_share_spec.delta_pairs = {}
            pairs_l = erased_share_spec.delta_pairs

        for g in range(n_groups):
            if not is_switcher[g]:
                continue
            if switcher_subset_mask is not None and not switcher_subset_mask[g]:
                continue
            f_g = first_switch_idx[g]
            ref_idx = f_g - 1
            out_idx = f_g - 1 + l
            if ref_idx < 0 or out_idx >= n_periods:
                continue
            if N_mat[g, ref_idx] <= 0 or N_mat[g, out_idx] <= 0:
                continue
            if T_g[g] < out_idx:
                continue

            d_base = float(baselines[g])
            S_g = float(switch_direction[g])

            # Control pool for this switcher at this horizon
            ctrl_indices = baseline_groups[d_base]
            ctrl_f = baseline_f[d_base]
            ctrl_mask = (
                ((ctrl_f > out_idx) | (ctrl_f == -1))
                & (N_mat[ctrl_indices, ref_idx] > 0)
                & (N_mat[ctrl_indices, out_idx] > 0)
            )
            # State-set trends: restrict controls to same set as switcher
            if set_ids is not None:
                ctrl_mask &= set_ids[ctrl_indices] == set_ids[g]
            ctrl_pool = ctrl_indices[ctrl_mask]
            n_ctrl = ctrl_pool.size

            if n_ctrl == 0:
                # No controls: A11-like, DID_{g,l} = 0. The switcher's
                # contribution to U_l is zero, but its count is in N_l.
                continue

            # Switcher contribution: +S_g * (Y_{g, out} - Y_{g, ref}).
            # Per-cell attribution convention: assign the whole contrast
            # to the outcome cell (g, out_idx). See REGISTRY.md's Note
            # on survey IF expansion for the rationale behind this
            # convention (library choice, not a derived result).
            switcher_change = Y_mat[g, out_idx] - Y_mat[g, ref_idx]
            U_l[g] += S_g * switcher_change
            if U_per_period_l is not None:
                U_per_period_l[g, out_idx] += S_g * switcher_change
            if coef_l is not None and rcoef_l is not None:
                coef_l[g, out_idx] += S_g
                rcoef_l[g, ref_idx] -= S_g
            pair_mask: Optional[np.ndarray] = None
            if pairs_l is not None:
                pair_mask = pairs_l.setdefault((int(ref_idx), l), np.zeros(n_groups, dtype=bool))
                pair_mask[g] = True

            # Control contributions: each control g' in the pool gets
            # -S_g * (1/n_ctrl) * (Y_{g', out} - Y_{g', ref}). Same
            # post-period attribution as the switcher side.
            ctrl_changes = Y_mat[ctrl_pool, out_idx] - Y_mat[ctrl_pool, ref_idx]
            ctrl_contrib = (S_g / n_ctrl) * ctrl_changes
            U_l[ctrl_pool] -= ctrl_contrib
            if U_per_period_l is not None:
                U_per_period_l[ctrl_pool, out_idx] -= ctrl_contrib
            if coef_l is not None and rcoef_l is not None:
                coef_l[ctrl_pool, out_idx] -= S_g / n_ctrl
                rcoef_l[ctrl_pool, ref_idx] += S_g / n_ctrl
            if pair_mask is not None:
                pair_mask[ctrl_pool] = True

        results[l] = (U_l, U_per_period_l)

        if coef_l is None or rcoef_l is None:
            continue
        if coef_out is not None:
            coef_out[l] = (coef_l, rcoef_l)
        if erased_share_spec is not None and erased_share_spec.shares:
            coef_l = coef_l + rcoef_l
            if erased_share_spec.coef_out is not None:
                erased_share_spec.coef_out[l] = coef_l.copy()
            level_l = (
                _differenced_to_level_coef(coef_l) if erased_share_spec.differenced else coef_l
            )
            erased_share_spec.horizon_shares[l] = _erased_share(
                level_l, erased_share_spec.erased, erased_share_spec.inv_n
            )
            if l in erased_share_spec.delta_horizons:
                delta_coef = level_l if delta_coef is None else delta_coef + level_l

    if delta_coef is not None and erased_share_spec is not None:
        erased_share_spec.delta_share = _erased_share(
            delta_coef, erased_share_spec.erased, erased_share_spec.inv_n
        )

    return results


def _enumerate_treatment_paths(
    D_mat: np.ndarray,
    first_switch_idx: np.ndarray,
    N_mat: np.ndarray,
    baselines: np.ndarray,
    set_ids: Optional[np.ndarray],
    L_max: int,
    by_path: Optional[int],
    paths_of_interest: Optional[List[Tuple[int, ...]]] = None,
    drop_larger_lower: bool = True,
) -> Tuple[
    List[Tuple[int, ...]],
    Dict[Tuple[int, ...], np.ndarray],
    Dict[Tuple[int, ...], int],
]:
    """
    Enumerate observed treatment paths and select either the top-``by_path``
    most common or the user-specified ``paths_of_interest`` subset.

    For each switcher group ``g``, the path is the treatment tuple
    ``(D_{g, F_g-1}, D_{g, F_g}, ..., D_{g, F_g-1+L_max})`` — length
    ``L_max + 1``, matching R's ``did_multiplegt_dyn`` window convention.
    Groups whose window falls outside the panel, contains unobserved cells or
    includes a period without an observed comparison group (same first-period
    treatment and state set, not switched yet) are skipped: they contribute
    to no path bucket, as in R.

    Paths are ranked by group frequency; ties are broken lexicographically
    on the path tuple for deterministic ordering. If ``by_path`` exceeds
    the number of observed paths, all observed paths are returned with
    a ``UserWarning``.

    When ``paths_of_interest`` is provided, the user-specified subset is
    used instead of the top-k ranking. Duplicate paths emit a
    ``UserWarning`` and are deduplicated; paths not observed in the
    panel emit a ``UserWarning`` and are omitted from the result.

    Parameters
    ----------
    D_mat : np.ndarray of shape (n_groups, n_periods)
        Treatment matrix. Binary (0/1) or integer-coded discrete
        treatment (D in Z); upstream validation enforces D == round(D)
        when ``not is_binary``.
    first_switch_idx : np.ndarray of shape (n_groups,)
        Index of first switch per group; ``-1`` for never-switching groups.
    N_mat : np.ndarray of shape (n_groups, n_periods)
        Cell-count matrix (zero where the cell is unobserved).
    baselines : np.ndarray of shape (n_groups,)
        First-period treatment per group.
    set_ids : np.ndarray of shape (n_groups,) or None
        State set per group under ``trends_nonparam``.
    L_max : int
        Event-study horizon; window length is ``L_max + 1``.
    by_path : int or None
        Number of most-common paths to select. Mutually exclusive with
        ``paths_of_interest``; exactly one of the two is non-None when
        the per-path branch fires.
    paths_of_interest : list of tuple[int, ...] or None, default None
        User-specified path subset. When provided, ``by_path`` is
        ignored.

    Returns
    -------
    selected_paths : list of tuple[int, ...]
        Selected path tuples. Under ``by_path``, ordered by descending
        frequency. Under ``paths_of_interest``, in user-specified order
        modulo deduplication and unobserved-path filtering.
    path_to_group_mask : dict[tuple[int, ...], np.ndarray of bool]
        Per-path boolean mask over all ``n_groups`` identifying switchers
        that follow that path.
    path_to_count : dict[tuple[int, ...], int]
        Count of switcher groups per selected path.
    """
    n_groups, n_periods = D_mat.shape
    has_control = _has_control(baselines, first_switch_idx, N_mat, set_ids)
    path_of_group: Dict[int, Tuple[int, ...]] = {}
    for g in range(n_groups):
        f_g = int(first_switch_idx[g])
        if f_g < 0:
            continue
        start = f_g - 1
        stop = start + L_max + 1
        if start < 0 or stop > n_periods:
            continue
        window_counts = N_mat[g, start:stop]
        if np.any(window_counts <= 0) or not has_control[g, start:stop].all():
            continue
        window = D_mat[g, start:stop]
        if np.any(np.isnan(window)):
            continue
        path_of_group[g] = tuple(int(round(float(v))) for v in window)

    path_counts: Dict[Tuple[int, ...], int] = {}
    for path in path_of_group.values():
        path_counts[path] = path_counts.get(path, 0) + 1

    if paths_of_interest is not None:
        # Canonicalization (Tuple[int, ...] with Python int) happens in
        # __init__ / set_params via _validate_paths_of_interest, so
        # duplicates such as `[(np.int64(0), 1, 1, 1), (0, 1, 1, 1)]`
        # collapse to the same tuple here and the seen-set check fires.
        observed_paths_set = set(path_counts.keys())
        seen: set = set()
        selected_paths: List[Tuple[int, ...]] = []
        for p in paths_of_interest:
            if p in seen:
                warnings.warn(
                    f"paths_of_interest contains duplicate path {p!r}; " f"deduplicating.",
                    UserWarning,
                    stacklevel=2,
                )
                continue
            seen.add(p)
            if p not in observed_paths_set:
                # The path starts at the group's first-period treatment, so
                # the filter's rule can be read off the path itself.
                removed = drop_larger_lower and min(p) < p[0] < max(p)
                warnings.warn(
                    f"paths_of_interest path {p!r} has zero observed "
                    f"groups in the panel with comparison groups at every "
                    f"horizon; this path will be omitted from path_effects."
                    + (
                        " This path goes both above and below its starting "
                        "treatment, so even if the data contain it, it is "
                        "available only with drop_larger_lower=False: the "
                        "default removes the periods from that point on."
                        if removed
                        else ""
                    ),
                    UserWarning,
                    stacklevel=2,
                )
                continue
            selected_paths.append(p)
    else:
        observed_paths = sorted(path_counts.keys(), key=lambda p: (-path_counts[p], p))
        n_observed = len(observed_paths)
        if by_path is None:
            # Defensive: caller always passes one of the two selectors.
            selected_paths = []
        elif by_path >= n_observed:
            if by_path > n_observed and n_observed > 0:
                warnings.warn(
                    f"by_path={by_path} exceeds the number of observed "
                    f"paths ({n_observed}). Returning all observed paths.",
                    UserWarning,
                    stacklevel=2,
                )
            selected_paths = observed_paths
        else:
            selected_paths = observed_paths[:by_path]

    path_to_group_mask: Dict[Tuple[int, ...], np.ndarray] = {}
    for path in selected_paths:
        mask = np.zeros(n_groups, dtype=bool)
        for g_idx, g_path in path_of_group.items():
            if g_path == path:
                mask[g_idx] = True
        path_to_group_mask[path] = mask

    path_to_count = {p: path_counts[p] for p in selected_paths}
    return selected_paths, path_to_group_mask, path_to_count


def _cumulated_name(horizon: int) -> str:
    """Name of a cumulated effect in ``_SurveyEffects`` and its warnings."""
    return f"the cumulated effect at horizon {horizon}"


def _part_name(horizon: int, last: int) -> str:
    """Name of a component of a cumulated effect over the switchers of ``last``."""
    return f"horizon {horizon} over the switchers of horizon {last}"


def _finite_ses(rows: Optional[Dict[int, Dict[str, Any]]], horizon: int) -> bool:
    """Whether the horizons ``1..horizon`` all have a standard error."""
    ses = [(rows or {}).get(k, {}).get("se", np.nan) for k in range(1, horizon + 1)]
    return bool(np.isfinite(ses).all())


def _reported_cumulated_se(
    horizon: int,
    ses: Dict[int, float],
    cancels: Dict[int, bool],
    rows: Optional[Dict[int, Dict[str, Any]]],
    path: Optional[Tuple[int, ...]],
    cancelled: List[str],
) -> float:
    """Final SE of a cumulated effect, analytical or bootstrap.

    ``rows`` holds its components, the effects at horizons ``1..horizon``
    over its switchers. NaN when one of them has no SE, and when
    ``cancels`` says that the components' scores cancel, which leaves zero or
    rounding residue. ``cancelled`` collects the names of these effects. SEs
    that are zero for every component (a survey census) are no cancellation.
    """
    if rows is None or not _finite_ses(rows, horizon):
        return float("nan")
    varies = any(rows[k]["se"] > 0 for k in range(1, horizon + 1))
    if varies and cancels.get(horizon, False):
        name = _cumulated_name(horizon)
        cancelled.append(name if path is None else _effect_label((path, name)))
        return float("nan")
    return ses.get(horizon, float("nan"))


def _cumulated_effect_se(
    name: Any,
    horizons: Sequence[int],
    scores: Dict[int, Tuple[np.ndarray, Optional[np.ndarray]]],
    coef: Dict[int, Tuple[np.ndarray, np.ndarray]],
    divisor: int,
    cohorts: _VarianceCohorts,
    survey_effects: Optional[_SurveyEffects],
    obs_survey_info: Optional[Dict[str, Any]],
    eligible_groups: Optional[List[Any]],
    replicate_n_valid_list: Optional[List[int]],
) -> Tuple[float, bool, np.ndarray, Optional[np.ndarray]]:
    """Standard error of a cumulated effect of ``trends_linear``.

    ``sum_{l' <= horizon} DID^{fd}_{horizon, l'}`` (Web Appendix Section 1.3)
    averages every component over the same ``divisor`` switchers, those of
    ``horizon``. Its score is the sum of the components' ``scores`` over these
    switchers, so one standard error of the sum contains the covariance
    between horizons. Also returns whether the components cancel in the sum,
    and the centered score, per group and, in survey fits, per cell. They
    cancel when the standard error of the sum is at most
    ``_DELTA_CANCEL_RTOL`` times the largest one of a component, all with the
    cohorts of the sum, or within the rounding error of the scores before
    centering. The multiplier bootstrap of a survey fit ignores strata and
    FPC, so there ``_SurveyEffects.spread`` takes the place of the standard
    error.
    """
    eligible = cohorts.eligible

    def total(parts: List[np.ndarray]) -> np.ndarray:
        out = parts[0].astype(float)
        for part in parts[1:]:
            out += part
        return out

    if survey_effects is not None:
        cohorts = survey_effects.cohorts(
            name,
            (total([coef[k][0] for k in horizons]), total([coef[k][1] for k in horizons])),
            cohorts,
            True,
        )
    cohorts = cohorts.select(eligible)

    def center(score: np.ndarray, cells: Optional[np.ndarray]) -> Any:
        return (
            _cohort_recenter(score, cohorts),
            None if cells is None else _cohort_recenter_per_period(cells, cohorts),
        )

    def standard_error(score: np.ndarray, cells: Optional[np.ndarray]) -> Any:
        return _compute_se(
            U_centered=score,
            divisor=divisor,
            obs_survey_info=obs_survey_info,
            eligible_groups=eligible_groups,
            U_centered_per_period=cells,
        )

    def spread(score: np.ndarray, cells: Any, known: Optional[float] = None) -> float:
        if survey_effects is not None and survey_effects.bootstrap:
            return survey_effects.spread(score, cells, eligible) / divisor
        # NaN: zero variance, or none for any score of this design.
        return float(np.nan_to_num(standard_error(score, cells)[0] if known is None else known))

    def rounding_error(score: np.ndarray, cells: Any) -> float:
        size = (
            float(np.linalg.norm(score))
            if survey_effects is None
            else survey_effects.spread(score, cells, eligible, error=True)
        )
        return 8 * np.finfo(float).eps * size / divisor

    centered, per_period = center(
        total([scores[k][0] for k in horizons])[eligible],
        (
            None
            if obs_survey_info is None
            else total([np.asarray(scores[k][1]) for k in horizons])[eligible]
        ),
    )
    se, n_valid = standard_error(centered, per_period)
    cancels = False
    if len(horizons) > 1:
        largest = rounding = 0.0
        for k in horizons:
            score, cells = scores[k]
            part = (score[eligible], None if cells is None else cells[eligible])
            largest = max(largest, spread(*center(*part)))
            rounding += rounding_error(*part)
        cancels = largest > 0 and spread(centered, per_period, se) <= max(
            _DELTA_CANCEL_RTOL * largest, rounding
        )
    if n_valid is not None and replicate_n_valid_list is not None:
        replicate_n_valid_list.append(n_valid)
    return se, cancels, centered, per_period


def _compute_path_effects(
    D_mat: np.ndarray,
    Y_mat: np.ndarray,
    N_mat: np.ndarray,
    baselines: np.ndarray,
    first_switch_idx: np.ndarray,
    switch_direction: np.ndarray,
    T_g: np.ndarray,
    L_max: int,
    by_path: Optional[int],
    cohorts: _VarianceCohorts,
    multi_horizon_dids: Dict[int, Dict[str, Any]],
    all_groups: List[Any],
    alpha: float,
    df_inference: Optional[int] = None,
    set_ids: Optional[np.ndarray] = None,
    paths_of_interest: Optional[List[Tuple[int, ...]]] = None,
    obs_survey_info: Optional[Dict[str, Any]] = None,
    eligible_groups: Optional[List[Any]] = None,
    replicate_n_valid_list: Optional[List[int]] = None,
    survey_effects: Optional[_SurveyEffects] = None,
    differenced: bool = False,
    drop_larger_lower: bool = True,
    cumulated_out: Optional[Tuple[Dict[Any, Dict[int, float]], Dict[Any, Dict[int, bool]]]] = None,
) -> Optional[Dict[Tuple[int, ...], Dict[str, Any]]]:
    """
    Compute per-path event-study effects using the joiners/leavers IF pattern.

    For each of the top-``by_path`` observed treatment paths, compute:

    - ``DID_{path, l}`` for ``l = 1..L_max`` as the within-path mean of
      ``DID_{g, l}`` — equals ``sum(U_l_path) / N_l_path`` where
      ``U_l_path`` is the per-group IF with switcher contributions zeroed
      for groups not in the path (control contributions and cohort
      structure unchanged).
    - SE depends on ``obs_survey_info``:

      * Non-survey (``obs_survey_info is None``): plug-in SE via
        ``_plugin_se(U_centered_path, divisor=N_l_path)`` after cohort-
        recentering with the ORIGINAL cohort structure. This mirrors how
        joiners_se / leavers_se use their respective counts as the
        divisor and preserve the full cohort structure.
      * Survey (``obs_survey_info is not None``): the path-restricted
        per-period IF is built and routed through
        ``_survey_se_from_group_if`` (analytical Binder TSL with the
        cell-period allocator; replicate-weight designs use the same
        cell allocator unconditionally). Under replicate weights every
        per-(path, l) fit appends ``n_valid`` to
        ``replicate_n_valid_list`` so the final ``df_survey`` reflects
        all per-path fits. ``fit()`` recomputes the inference of every
        entry at the end (``_SurveyEffects.infer``).

    ``cumulated_out`` receives, per path and horizon, the SE of the cumulated
    effect and whether its components cancel (``_cumulated_effect_se``).

    Returns an empty dict ``{}`` when ``by_path`` was requested but no
    switcher group has a complete ``[F_g - 1, F_g - 1 + L_max]`` window
    (all switchers too late in the panel or with unobserved cells). The
    empty dict is distinguished from ``None`` at the result layer: ``None``
    means the feature was not requested, ``{}`` means requested but empty.
    A ``UserWarning`` is emitted so the caller sees that ``by_path`` was
    a no-op on this panel.
    """
    from diff_diff.utils import safe_inference

    selected_paths, path_to_group_mask, path_to_count = _enumerate_treatment_paths(
        D_mat=D_mat,
        first_switch_idx=first_switch_idx,
        N_mat=N_mat,
        baselines=baselines,
        set_ids=set_ids,
        L_max=L_max,
        by_path=by_path,
        paths_of_interest=paths_of_interest,
        drop_larger_lower=drop_larger_lower,
    )

    if not selected_paths:
        if paths_of_interest is not None:
            # Every requested path was unobserved (each emitted its own
            # per-path "zero observed groups" warning inside the
            # enumerator). Distinguish from the by_path=k case where
            # the panel itself has no complete-window path.
            warnings.warn(
                "paths_of_interest was requested but every "
                "user-specified path was either unobserved in the "
                "panel, without comparison groups at some horizon, "
                "or had a window outside the L_max+1 "
                "convention (per-path 'zero observed groups' "
                "UserWarnings already issued). results.path_effects "
                "is populated as an empty dict to signal 'requested "
                "but empty'.",
                UserWarning,
                stacklevel=2,
            )
        else:
            warnings.warn(
                f"by_path={by_path} was requested but no observed "
                f"treatment path has a complete window [F_g-1, "
                f"F_g-1+L_max={L_max}] within the panel and comparison "
                f"groups at every horizon. "
                f"results.path_effects is populated as an empty dict "
                f"to signal 'requested but empty'. Extend the panel "
                f"so switchers have L_max+1 consecutive observed "
                f"cells starting at F_g-1 and controls that have not "
                f"switched, or reduce L_max.",
                UserWarning,
                stacklevel=2,
            )
        return {}

    eligible_mask_var = cohorts.eligible
    cohorts_eligible = cohorts.select(eligible_mask_var)

    path_effects: Dict[Tuple[int, ...], Dict[str, Any]] = {}

    # `frequency_rank` is the within-selected-paths rank by descending
    # group count (lex tiebreak on the path tuple). Decoupled from the
    # iteration order over `selected_paths` so that under
    # `paths_of_interest` (user-specified order) the rank still
    # reflects true frequency. Under `by_path=k`, `selected_paths` is
    # already sorted by descending frequency so ranks coincide with
    # iteration order.
    rank_sorted_paths = sorted(
        selected_paths,
        key=lambda p: (-path_to_count[p], p),
    )
    path_to_freq_rank = {p: i + 1 for i, p in enumerate(rank_sorted_paths)}

    for path in selected_paths:
        switcher_mask = path_to_group_mask[path]
        n_path_groups = int(switcher_mask.sum())

        coef: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
        per_path_if = _compute_per_group_if_multi_horizon(
            coef_out=None if survey_effects is None else coef,
            D_mat=D_mat,
            Y_mat=Y_mat,
            N_mat=N_mat,
            baselines=baselines,
            first_switch_idx=first_switch_idx,
            switch_direction=switch_direction,
            T_g=T_g,
            L_max=L_max,
            set_ids=set_ids,
            compute_per_period=(obs_survey_info is not None),
            switcher_subset_mask=switcher_mask,
        )

        horizons: Dict[int, Dict[str, Any]] = {}
        for l_h in range(1, L_max + 1):
            U_l_path, U_pp_l_path = per_path_if[l_h]

            # N_l_path: path-restricted count of eligible switchers at
            # horizon l. Mirror _compute_multi_horizon_dids' eligibility
            # (the did_g_l array is NaN for non-eligible switchers).
            did_g_l = multi_horizon_dids[l_h].get("did_g_l")
            if did_g_l is None:
                n_l_path = 0
            else:
                n_l_path = int(np.sum(switcher_mask & ~np.isnan(did_g_l)))

            if n_l_path == 0:
                horizons[l_h] = {
                    "effect": float("nan"),
                    "se": float("nan"),
                    "t_stat": float("nan"),
                    "p_value": float("nan"),
                    "conf_int": (float("nan"), float("nan")),
                    "n_obs": 0,
                }
                continue

            U_l_path_elig = U_l_path[eligible_mask_var]
            # Point estimate: within-path mean DID
            effect_path = float(U_l_path.sum() / n_l_path)

            # SE: cohort-recenter with ORIGINAL cohort structure. Under
            # survey, route through _survey_se_from_group_if (cell-period
            # allocator). Otherwise plug-in with path-specific divisor
            # (joiners/leavers pattern).
            if survey_effects is not None:
                cohorts_eligible = survey_effects.cohorts(
                    (path, l_h), coef[l_h], cohorts, differenced
                ).select(eligible_mask_var)
            U_centered_path = _cohort_recenter(U_l_path_elig, cohorts_eligible)
            if obs_survey_info is None:
                se_path = _plugin_se(U_centered=U_centered_path, divisor=n_l_path)
            else:
                assert U_pp_l_path is not None
                assert eligible_groups is not None
                U_pp_l_path_elig = U_pp_l_path[eligible_mask_var]
                U_centered_pp_path = _cohort_recenter_per_period(U_pp_l_path_elig, cohorts_eligible)
                U_scaled = U_centered_path / n_l_path
                U_pp_scaled = U_centered_pp_path / n_l_path
                se_path, n_valid_replicates = _survey_se_from_group_if(
                    U_centered=U_scaled,
                    eligible_groups=eligible_groups,
                    obs_survey_info=obs_survey_info,
                    U_centered_per_period=U_pp_scaled,
                )
                if n_valid_replicates is not None and replicate_n_valid_list is not None:
                    replicate_n_valid_list.append(n_valid_replicates)

            # Path-scoped degenerate-cohort warning. Mirrors the overall-
            # path surface (`Cohort-recentered analytical variance is
            # unidentified...` at the main fit() site): when the centered
            # path IF is identically zero, the variance is unidentified
            # for this (path, horizon) despite n_l_path > 0. Common when
            # a low-frequency path's switchers all fall in singleton
            # (D_{g,1}, F_g, S_g) cohorts after the path subset.
            if np.isnan(se_path) and U_centered_path.size > 0 and n_l_path > 0:
                warnings.warn(
                    f"Cohort-recentered analytical variance is "
                    f"unidentified for path={path} at horizon l={l_h}: "
                    f"the path-subset centered influence function is "
                    f"identically zero (every variance-eligible path "
                    f"switcher forms its own {cohorts.label} "
                    f"cohort, or the path has a single contributing "
                    f"group). DID_{{path,l}} point estimate is still "
                    f"valid; SE / t_stat / p_value / conf_int are "
                    f"NaN-consistent. Rare paths with few contributing "
                    f"groups routinely hit this case — include more "
                    f"groups following this trajectory for a non-"
                    f"degenerate analytical SE.",
                    UserWarning,
                    stacklevel=2,
                )

            t_p, p_p, ci_p = safe_inference(effect_path, se_path, alpha=alpha, df=df_inference)

            horizons[l_h] = {
                "effect": effect_path,
                "se": se_path,
                "t_stat": t_p,
                "p_value": p_p,
                "conf_int": ci_p,
                "n_obs": n_l_path,
            }

        if cumulated_out is not None:
            # Every horizon of a path covers the same switchers.
            cumulated = {
                l_h: _cumulated_effect_se(
                    (path, _cumulated_name(l_h)),
                    range(1, l_h + 1),
                    per_path_if,
                    coef,
                    horizons[l_h]["n_obs"],
                    cohorts,
                    survey_effects,
                    obs_survey_info,
                    eligible_groups,
                    replicate_n_valid_list,
                )
                for l_h in range(1, L_max + 1)
            }
            cumulated_out[0][path] = {l_h: entry[0] for l_h, entry in cumulated.items()}
            cumulated_out[1][path] = {l_h: entry[1] for l_h, entry in cumulated.items()}

        path_effects[path] = {
            "n_groups": n_path_groups,
            "frequency_rank": path_to_freq_rank[path],
            "horizons": horizons,
        }

    return path_effects


def _compute_path_cumulated_event_study(
    D_mat: np.ndarray,
    N_mat: np.ndarray,
    baselines: np.ndarray,
    first_switch_idx: np.ndarray,
    switch_direction: np.ndarray,
    L_max: int,
    by_path: Optional[int],
    multi_horizon_dids: Dict[int, Dict[str, Any]],
    path_effects: Dict[Tuple[int, ...], Dict[str, Any]],
    cumulated_se: Dict[Tuple[int, ...], Dict[int, float]],
    cumulated_cancels: Dict[Tuple[int, ...], Dict[int, bool]],
    cancelled: List[str],
    alpha: float,
    df_inference: Optional[int] = None,
    paths_of_interest: Optional[List[Tuple[int, ...]]] = None,
    set_ids: Optional[np.ndarray] = None,
) -> Dict[Tuple[int, ...], Dict[int, Dict[str, Any]]]:
    """
    Per-path cumulated level effects under ``trends_linear=True``.

    Mirrors the global ``linear_trends_effects`` cumulation
    (``chaisemartin_dhaultfoeuille.py:3340-3398``): for each enumerated
    path, accumulate per-group running sums of ``DID^{fd}_{g, l'}`` over
    ``l' = 1..l``, then average over the path's switchers eligible at
    horizon ``l``. ``cumulated_se`` holds the SEs (``_cumulated_effect_se``
    or the bootstrap); ``_reported_cumulated_se`` says when they are
    withheld. Inference (t-stat, p-value, CI) via
    ``safe_inference``.

    Returns ``{path: {horizon: {effect, se, t_stat, p_value, conf_int,
    n_obs}}}`` directly (no ``horizons`` wrapper), aligned with the
    ``path_placebo_event_study`` and global ``linear_trends_effects``
    shapes. The outer keys match ``path_effects.keys()``; horizons that
    have NaN cumulated values still appear (for to_dataframe alignment).
    R parity: matches R ``did_multiplegt_dyn(..., by_path, trends_lin)``
    which returns cumulated ``Effect_l`` per path under single-baseline
    panels (validated against ``joiners_only_trends_lin`` empirically).
    """
    from diff_diff.utils import safe_inference

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        selected_paths, path_to_group_mask, _ = _enumerate_treatment_paths(
            D_mat=D_mat,
            first_switch_idx=first_switch_idx,
            N_mat=N_mat,
            baselines=baselines,
            set_ids=set_ids,
            L_max=L_max,
            by_path=by_path,
            paths_of_interest=paths_of_interest,
        )

    n_groups_total = D_mat.shape[0]
    S_arr = switch_direction.astype(float)

    path_cumulated: Dict[Tuple[int, ...], Dict[int, Dict[str, Any]]] = {}

    for path in selected_paths:
        if path not in path_effects:
            continue
        switcher_mask = path_to_group_mask[path]
        # Per-group running sum of DID^{fd}_{g, l'} for path switchers
        running_per_group = np.zeros(n_groups_total)
        path_horizons = path_effects[path].get("horizons", {})
        cumulated_path: Dict[int, Dict[str, Any]] = {}

        for l_h in range(1, L_max + 1):
            if l_h not in multi_horizon_dids:
                continue
            mh = multi_horizon_dids[l_h]
            did_g_l = mh.get("did_g_l")
            eligible_global = mh.get("eligible_mask")
            if did_g_l is None or eligible_global is None:
                cumulated_path[l_h] = {
                    "effect": float("nan"),
                    "se": float("nan"),
                    "t_stat": float("nan"),
                    "p_value": float("nan"),
                    "conf_int": (float("nan"), float("nan")),
                    "n_obs": 0,
                }
                continue
            # Add this horizon's per-group DID to running sum (NaN -> 0
            # for accumulation, matching the global cumulation pattern)
            increment = np.where(np.isfinite(did_g_l), did_g_l, 0.0)
            running_per_group += increment
            # Path-restricted eligible mask at horizon l
            eligible_path = switcher_mask & eligible_global
            n_l_path = int(eligible_path.sum())
            if n_l_path == 0:
                cumulated_path[l_h] = {
                    "effect": float("nan"),
                    "se": float("nan"),
                    "t_stat": float("nan"),
                    "p_value": float("nan"),
                    "conf_int": (float("nan"), float("nan")),
                    "n_obs": 0,
                }
                continue
            cum_effect = float(
                np.sum(S_arr[eligible_path] * running_per_group[eligible_path]) / n_l_path
            )
            cum_se = _reported_cumulated_se(
                l_h,
                cumulated_se.get(path, {}),
                cumulated_cancels.get(path, {}),
                path_horizons,
                path,
                cancelled,
            )
            cum_t, cum_p, cum_ci = safe_inference(
                cum_effect,
                cum_se,
                alpha=alpha,
                df=df_inference,
            )
            cumulated_path[l_h] = {
                "effect": cum_effect,
                "se": cum_se,
                "t_stat": cum_t,
                "p_value": cum_p,
                "conf_int": cum_ci,
                "n_obs": n_l_path,
            }

        path_cumulated[path] = cumulated_path

    return path_cumulated


def _compute_path_placebos(
    D_mat: np.ndarray,
    Y_mat: np.ndarray,
    N_mat: np.ndarray,
    baselines: np.ndarray,
    first_switch_idx: np.ndarray,
    switch_direction: np.ndarray,
    T_g: np.ndarray,
    L_max: int,
    by_path: Optional[int],
    cohorts: _VarianceCohorts,
    multi_horizon_placebos: Dict[int, Dict[str, Any]],
    alpha: float,
    df_inference: Optional[int] = None,
    set_ids: Optional[np.ndarray] = None,
    paths_of_interest: Optional[List[Tuple[int, ...]]] = None,
    obs_survey_info: Optional[Dict[str, Any]] = None,
    eligible_groups: Optional[List[Any]] = None,
    replicate_n_valid_list: Optional[List[int]] = None,
    survey_effects: Optional[_SurveyEffects] = None,
    differenced: bool = False,
) -> Optional[Dict[Tuple[int, ...], Dict[int, Dict[str, Any]]]]:
    """
    Compute per-path backward-horizon placebos ``DID^{pl}_{path, l}``.

    Sibling of ``_compute_path_effects``: walks the same path enumeration
    and cohort-id pipeline but loops over backward horizons (lag
    ``l = 1..L_max``) using ``_compute_per_group_if_placebo_horizon``
    with the new ``switcher_subset_mask`` parameter to zero out switcher
    contributions for groups not in the selected path. SE depends on
    ``obs_survey_info`` exactly like ``_compute_path_effects``:

    * Non-survey: cohort-recentered plug-in with path-specific divisor
      ``N^{pl}_{l, path}`` (joiners/leavers IF precedent applied
      backward).
    * Survey: the path-restricted per-period IF is routed through
      ``_survey_se_from_group_if`` (analytical Binder TSL cell-period
      allocator; replicate-weight designs use the cell allocator
      unconditionally). Under replicate weights, every per-(path, lag)
      fit appends ``n_valid`` to ``replicate_n_valid_list``, and
      ``fit()`` recomputes the inference of every entry at the end
      (``_SurveyEffects.infer``).

    Inner-dict keys are **negative** ints (-l for lag l) to match the
    overall ``placebo_event_study`` convention, so a unified
    ``{**path_effects[p]["horizons"], **path_placebo_event_study[p]}``
    view is well-formed.

    Returns ``{path: {-l: {effect, se, t_stat, p_value, conf_int,
    n_obs}}}`` directly (no ``n_groups`` / ``frequency_rank`` wrapper —
    those are already on ``path_effects[path]``; the rendering layer
    sorts by that rank). Returns ``{}`` when ``by_path`` was requested
    but no path has a complete window (mirrors ``_compute_path_effects``);
    the empty dict is the "requested but empty" sentinel distinct from
    ``None``.

    Inherits the cross-path cohort-sharing SE deviation from R that
    PR #360 documented for ``_compute_path_effects`` (full-panel
    cohort-centered plug-in vs R's per-path re-run): tracks R within
    numerical tolerance on single-path cohort panels; diverges on
    cohort-mixed panels. See ``Note (Phase 3 by_path ...)`` in
    ``docs/methodology/REGISTRY.md``.

    The ``_enumerate_treatment_paths`` call here is wrapped in
    ``warnings.catch_warnings`` to suppress the overflow ``UserWarning``
    duplicate — the analytical event-study pass
    (``_compute_path_effects``) has already surfaced that warning to
    the caller.
    """
    from diff_diff.utils import safe_inference

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        selected_paths, path_to_group_mask, _ = _enumerate_treatment_paths(
            D_mat=D_mat,
            first_switch_idx=first_switch_idx,
            N_mat=N_mat,
            baselines=baselines,
            set_ids=set_ids,
            L_max=L_max,
            by_path=by_path,
            paths_of_interest=paths_of_interest,
        )

    if not selected_paths:
        return {}

    eligible_mask_var = cohorts.eligible
    cohorts_eligible = cohorts.select(eligible_mask_var)

    path_placebos: Dict[Tuple[int, ...], Dict[int, Dict[str, Any]]] = {}

    for path in selected_paths:
        switcher_mask = path_to_group_mask[path]

        coef: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
        per_path_pl_if = _compute_per_group_if_placebo_horizon(
            coef_out=None if survey_effects is None else coef,
            D_mat=D_mat,
            Y_mat=Y_mat,
            N_mat=N_mat,
            baselines=baselines,
            first_switch_idx=first_switch_idx,
            switch_direction=switch_direction,
            T_g=T_g,
            L_max=L_max,
            set_ids=set_ids,
            compute_per_period=(obs_survey_info is not None),
            switcher_subset_mask=switcher_mask,
        )

        horizons: Dict[int, Dict[str, Any]] = {}
        for lag_l in range(1, L_max + 1):
            U_pl_l_path, U_pp_pl_l_path = per_path_pl_if[lag_l]

            pl_data = multi_horizon_placebos.get(lag_l)
            if pl_data is None:
                n_pl_l_path = 0
            else:
                eligible_mask_pl = pl_data.get("eligible_mask")
                if eligible_mask_pl is None:
                    n_pl_l_path = 0
                else:
                    n_pl_l_path = int(np.sum(switcher_mask & eligible_mask_pl))

            if n_pl_l_path == 0:
                horizons[-lag_l] = {
                    "effect": float("nan"),
                    "se": float("nan"),
                    "t_stat": float("nan"),
                    "p_value": float("nan"),
                    "conf_int": (float("nan"), float("nan")),
                    "n_obs": 0,
                }
                continue

            U_pl_l_path_elig = U_pl_l_path[eligible_mask_var]
            effect_pl_path = float(U_pl_l_path.sum() / n_pl_l_path)

            if survey_effects is not None:
                cohorts_eligible = survey_effects.cohorts(
                    (path, -lag_l), coef[lag_l], cohorts, differenced
                ).select(eligible_mask_var)
            U_centered_pl_path = _cohort_recenter(U_pl_l_path_elig, cohorts_eligible)
            if obs_survey_info is None:
                se_pl_path = _plugin_se(U_centered=U_centered_pl_path, divisor=n_pl_l_path)
            else:
                assert U_pp_pl_l_path is not None
                assert eligible_groups is not None
                U_pp_pl_l_path_elig = U_pp_pl_l_path[eligible_mask_var]
                U_centered_pp_pl_path = _cohort_recenter_per_period(
                    U_pp_pl_l_path_elig, cohorts_eligible
                )
                U_pl_scaled = U_centered_pl_path / n_pl_l_path
                U_pp_pl_scaled = U_centered_pp_pl_path / n_pl_l_path
                se_pl_path, n_valid_pl_replicates = _survey_se_from_group_if(
                    U_centered=U_pl_scaled,
                    eligible_groups=eligible_groups,
                    obs_survey_info=obs_survey_info,
                    U_centered_per_period=U_pp_pl_scaled,
                )
                if n_valid_pl_replicates is not None and replicate_n_valid_list is not None:
                    replicate_n_valid_list.append(n_valid_pl_replicates)

            if np.isnan(se_pl_path) and U_centered_pl_path.size > 0 and n_pl_l_path > 0:
                warnings.warn(
                    f"Cohort-recentered analytical variance is "
                    f"unidentified for path={path} at placebo lag "
                    f"l={lag_l}: the path-subset centered placebo "
                    f"influence function is identically zero (every "
                    f"variance-eligible path switcher forms its own "
                    f"{cohorts.label} cohort, or the path has a "
                    f"single contributing group). DID^{{pl}}_{{path,l}} "
                    f"point estimate is still valid; SE / t_stat / "
                    f"p_value / conf_int are NaN-consistent. Rare paths "
                    f"with few contributing groups routinely hit this "
                    f"case at placebo horizons.",
                    UserWarning,
                    stacklevel=2,
                )

            t_pl, p_pl, ci_pl = safe_inference(
                effect_pl_path, se_pl_path, alpha=alpha, df=df_inference
            )

            horizons[-lag_l] = {
                "effect": effect_pl_path,
                "se": se_pl_path,
                "t_stat": t_pl,
                "p_value": p_pl,
                "conf_int": ci_pl,
                "n_obs": n_pl_l_path,
            }

        path_placebos[path] = horizons

    return path_placebos


def _compute_path_heterogeneity_test(
    Y_mat: np.ndarray,
    N_mat: np.ndarray,
    baselines: np.ndarray,
    first_switch_idx: np.ndarray,
    switch_direction: np.ndarray,
    X_het: np.ndarray,
    L_max: int,
    by_path: Optional[int],
    paths_of_interest: Optional[List[Tuple[int, ...]]],
    D_mat: np.ndarray,
    placebo: int = 0,
    alpha: float = 0.05,
    rank_deficient_action: str = "warn",
    group_ids_order: Optional[np.ndarray] = None,
    obs_survey_info: Optional[Dict[str, Any]] = None,
    replicate_n_valid_list: Optional[List[int]] = None,
    unidentified: Optional[List[str]] = None,
    saturated: Optional[List[str]] = None,
) -> Optional[Dict[Tuple[int, ...], Dict[int, Dict[str, Any]]]]:
    """Per-path heterogeneity test (Web Appendix Section 1.5, Lemma 7).

    For each selected path ``p``, runs ``_compute_heterogeneity_test`` on
    the path-restricted switcher subsample. Cohort dummies absorb baseline
    by construction, so the path-restricted regression is methodologically
    well-posed even when path switchers span multiple baselines.

    Mirrors R ``did_multiplegt_dyn(..., by_path, predict_het)`` semantics:
    the R per-path dispatcher re-runs ``did_multiplegt_main(...,
    predict_het=...)`` on each path-restricted subsample, which is exactly
    what this helper does in Python.

    When ``placebo > 0``, ``_compute_heterogeneity_test`` also emits
    per-path heterogeneity on backward (placebo) horizons. Inner-dict keys
    are negative ints ``-1..-placebo`` to match the global
    ``heterogeneity_effects`` convention and the existing per-path
    placebo allocator at ``_compute_path_placebos`` (negative keys for
    unified ``{**positive, **negative}`` dict merging downstream).

    The ``_enumerate_treatment_paths`` call here re-derives the path
    enumeration (already computed elsewhere in fit() for ``path_effects``).
    The call is wrapped in ``warnings.catch_warnings()`` to suppress
    duplicate unobserved-path / by_path-exceeds-observed warnings; the
    upstream ``_compute_path_effects`` call already surfaced them.

    Returns
    -------
    Dict[Tuple[int, ...], Dict[int, Dict[str, Any]]]
        ``{path: {l: {beta, se, t_stat, p_value, conf_int, n_obs}}}``.
        Returns ``{}`` if ``selected_paths`` is empty. Return type is
        ``Optional[...]`` for caller-contract symmetry; the helper itself
        never produces ``None`` (the empty-state distinction
        ``None`` not requested vs ``{}`` requested but empty lives at
        the caller site in ``fit()``).
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        selected_paths, path_to_group_mask, _ = _enumerate_treatment_paths(
            D_mat=D_mat,
            first_switch_idx=first_switch_idx,
            N_mat=N_mat,
            baselines=baselines,
            set_ids=None,  # heterogeneity is not available with trends_nonparam
            L_max=L_max,
            by_path=by_path,
            paths_of_interest=paths_of_interest,
        )
    out: Dict[Tuple[int, ...], Dict[int, Dict[str, Any]]] = {}
    for path in selected_paths:
        mask = path_to_group_mask[path]
        path_groups: Set[int] = {int(g) for g in np.flatnonzero(mask)}
        out[path] = _compute_heterogeneity_test(
            Y_mat=Y_mat,
            N_mat=N_mat,
            baselines=baselines,
            first_switch_idx=first_switch_idx,
            switch_direction=switch_direction,
            X_het=X_het,
            L_max=L_max,
            placebo=placebo,
            alpha=alpha,
            rank_deficient_action=rank_deficient_action,
            group_ids_order=group_ids_order,
            obs_survey_info=obs_survey_info,
            replicate_n_valid_list=replicate_n_valid_list,
            path_groups=path_groups,
            unidentified=unidentified,
            saturated=saturated,
            label=f"path {path}, ",
        )
    return out


def _collect_path_bootstrap_inputs(
    D_mat: np.ndarray,
    Y_mat: np.ndarray,
    N_mat: np.ndarray,
    baselines: np.ndarray,
    first_switch_idx: np.ndarray,
    switch_direction: np.ndarray,
    T_g: np.ndarray,
    L_max: int,
    by_path: Optional[int],
    cohorts: _VarianceCohorts,
    multi_horizon_dids: Dict[int, Dict[str, Any]],
    path_effects: Dict[Tuple[int, ...], Dict[str, Any]],
    set_ids: Optional[np.ndarray] = None,
    paths_of_interest: Optional[List[Tuple[int, ...]]] = None,
) -> Dict[Tuple[int, ...], Dict[int, Tuple[np.ndarray, int, float, None]]]:
    """
    Collect per-(path, horizon) inputs for the bootstrap mixin.

    Walks the same path enumeration / per-path IF / cohort-recentering
    pipeline that ``_compute_path_effects`` uses, but returns the
    intermediate ``(U_centered_path, n_l_path, effect_path)`` triples
    needed by ``_compute_dcdh_bootstrap``. Lives as a sibling of
    ``_compute_path_effects`` (not extending it) to keep the
    already-large analytical helper focused and avoid a polymorphic
    return shape. The bootstrap-only recomputation is O(n_paths *
    n_groups * L_max), which is small compared to the bootstrap draw
    loop itself.

    The point estimate per ``(path, horizon)`` is read from
    ``path_effects`` to stay bit-identical with the analytical pass;
    the bootstrap distribution gets centered on this value by
    ``_bootstrap_one_target`` downstream.

    Returns a nested dict ``{path: {horizon: (U_centered, n, effect, None)}}``;
    the 4th slot is always ``None`` because the multiplier-bootstrap
    path under ``survey_design + by_path`` is gated out at fit-time
    (``n_bootstrap > 0`` + ``survey_design`` + per-path selectors raises
    ``NotImplementedError``); analytical and replicate-weight survey
    SE under per-path selectors flows through ``_compute_path_effects``
    directly and does not reach this helper.

    ``_enumerate_treatment_paths`` is called again here (the analytical
    pass already called it inside ``_compute_path_effects``). The
    enumeration result is deterministic given identical arguments, so
    the selected paths and group masks will match bit-for-bit. The
    surrounding ``warnings.catch_warnings`` suppresses the overflow
    ``UserWarning`` from the re-enumeration — the analytical pass has
    already surfaced that warning to the caller, and re-emitting it
    from the bootstrap helper would be a spurious duplicate.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        selected_paths, path_to_group_mask, _ = _enumerate_treatment_paths(
            D_mat=D_mat,
            first_switch_idx=first_switch_idx,
            N_mat=N_mat,
            baselines=baselines,
            set_ids=set_ids,
            L_max=L_max,
            by_path=by_path,
            paths_of_interest=paths_of_interest,
        )

    eligible_mask_var = cohorts.eligible
    cohorts_eligible = cohorts.select(eligible_mask_var)

    path_bootstrap_inputs: Dict[Tuple[int, ...], Dict[int, Tuple[np.ndarray, int, float, None]]] = (
        {}
    )

    for path in selected_paths:
        switcher_mask = path_to_group_mask[path]

        per_path_if = _compute_per_group_if_multi_horizon(
            D_mat=D_mat,
            Y_mat=Y_mat,
            N_mat=N_mat,
            baselines=baselines,
            first_switch_idx=first_switch_idx,
            switch_direction=switch_direction,
            T_g=T_g,
            L_max=L_max,
            set_ids=set_ids,
            compute_per_period=False,
            switcher_subset_mask=switcher_mask,
        )

        horizon_inputs: Dict[int, Tuple[np.ndarray, int, float, None]] = {}
        path_analytical = path_effects.get(path)
        if path_analytical is None:
            continue

        for l_h in range(1, L_max + 1):
            U_l_path, _ = per_path_if[l_h]
            did_g_l = multi_horizon_dids[l_h].get("did_g_l")
            if did_g_l is None:
                continue
            n_l_path = int(np.sum(switcher_mask & ~np.isnan(did_g_l)))
            if n_l_path == 0:
                continue

            U_l_path_elig = U_l_path[eligible_mask_var]
            U_centered_path = _cohort_recenter(U_l_path_elig, cohorts_eligible)

            effect_path = float(path_analytical["horizons"][l_h]["effect"])
            horizon_inputs[l_h] = (U_centered_path, n_l_path, effect_path, None)

        if horizon_inputs:
            path_bootstrap_inputs[path] = horizon_inputs

    return path_bootstrap_inputs


def _collect_path_placebo_bootstrap_inputs(
    D_mat: np.ndarray,
    Y_mat: np.ndarray,
    N_mat: np.ndarray,
    baselines: np.ndarray,
    first_switch_idx: np.ndarray,
    switch_direction: np.ndarray,
    T_g: np.ndarray,
    L_max: int,
    by_path: Optional[int],
    cohorts: _VarianceCohorts,
    multi_horizon_placebos: Dict[int, Dict[str, Any]],
    path_placebos: Dict[Tuple[int, ...], Dict[int, Dict[str, Any]]],
    set_ids: Optional[np.ndarray] = None,
    paths_of_interest: Optional[List[Tuple[int, ...]]] = None,
) -> Dict[Tuple[int, ...], Dict[int, Tuple[np.ndarray, int, float, None]]]:
    """
    Collect per-(path, lag) inputs for the placebo bootstrap mixin
    dispatch.

    Sibling of ``_collect_path_bootstrap_inputs``. Walks the same path
    enumeration / per-path placebo IF / cohort-recentering pipeline
    that ``_compute_path_placebos`` uses, but returns the
    ``(U_centered_path, n_pl_l_path, effect_pl_path)`` triples needed
    by ``_compute_dcdh_bootstrap``'s per-`(path, lag_l)` placebo
    dispatch block.

    Returned dict keys lag by **positive** int (l = 1..L_max), matching
    the inner-key convention of ``placebo_horizon_inputs`` already
    consumed by the bootstrap mixin. The propagation block in
    ``fit()`` translates back to negative-keyed
    ``path_placebo_event_study[path][-lag_l]`` post-bootstrap.

    The point estimate per ``(path, lag_l)`` is read from
    ``path_placebos[path][-lag_l]["effect"]`` (note: no ``["horizons"]``
    wrapper -- ``_compute_path_placebos`` returns the negative-keyed
    inner dict directly, unlike ``_compute_path_effects`` which wraps
    its horizons under a ``["horizons"]`` key) to stay bit-identical
    with the analytical pass; the bootstrap distribution gets centered
    on this value by ``_bootstrap_one_target`` downstream.

    The ``warnings.catch_warnings`` block suppresses the
    re-enumeration overflow ``UserWarning``; the analytical
    event-study pass (``_compute_path_effects``) already surfaced that
    warning.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        selected_paths, path_to_group_mask, _ = _enumerate_treatment_paths(
            D_mat=D_mat,
            first_switch_idx=first_switch_idx,
            N_mat=N_mat,
            baselines=baselines,
            set_ids=set_ids,
            L_max=L_max,
            by_path=by_path,
            paths_of_interest=paths_of_interest,
        )

    eligible_mask_var = cohorts.eligible
    cohorts_eligible = cohorts.select(eligible_mask_var)

    path_placebo_bootstrap_inputs: Dict[
        Tuple[int, ...], Dict[int, Tuple[np.ndarray, int, float, None]]
    ] = {}

    for path in selected_paths:
        switcher_mask = path_to_group_mask[path]

        per_path_pl_if = _compute_per_group_if_placebo_horizon(
            D_mat=D_mat,
            Y_mat=Y_mat,
            N_mat=N_mat,
            baselines=baselines,
            first_switch_idx=first_switch_idx,
            switch_direction=switch_direction,
            T_g=T_g,
            L_max=L_max,
            set_ids=set_ids,
            compute_per_period=False,
            switcher_subset_mask=switcher_mask,
        )

        horizon_inputs: Dict[int, Tuple[np.ndarray, int, float, None]] = {}
        path_analytical = path_placebos.get(path)
        if path_analytical is None:
            continue

        for lag_l in range(1, L_max + 1):
            U_pl_l_path, _ = per_path_pl_if[lag_l]
            pl_data = multi_horizon_placebos.get(lag_l)
            if pl_data is None:
                continue
            eligible_mask_pl = pl_data.get("eligible_mask")
            if eligible_mask_pl is None:
                continue
            n_pl_l_path = int(np.sum(switcher_mask & eligible_mask_pl))
            if n_pl_l_path == 0:
                continue

            U_pl_l_path_elig = U_pl_l_path[eligible_mask_var]
            U_centered_pl_path = _cohort_recenter(U_pl_l_path_elig, cohorts_eligible)

            effect_pl_path = float(path_analytical[-lag_l]["effect"])
            horizon_inputs[lag_l] = (
                U_centered_pl_path,
                n_pl_l_path,
                effect_pl_path,
                None,
            )

        if horizon_inputs:
            path_placebo_bootstrap_inputs[path] = horizon_inputs

    return path_placebo_bootstrap_inputs


def _compute_per_group_if_placebo_horizon(
    D_mat: np.ndarray,
    Y_mat: np.ndarray,
    N_mat: np.ndarray,
    baselines: np.ndarray,
    first_switch_idx: np.ndarray,
    switch_direction: np.ndarray,
    T_g: np.ndarray,
    L_max: int,
    set_ids: Optional[np.ndarray] = None,
    compute_per_period: bool = True,
    switcher_subset_mask: Optional[np.ndarray] = None,
    coef_out: Optional[Dict[int, Tuple[np.ndarray, np.ndarray]]] = None,
) -> Dict[int, Tuple[np.ndarray, Optional[np.ndarray]]]:
    """
    Compute per-group influence function for placebo horizons.

    Mirrors ``_compute_per_group_if_multi_horizon`` but for backward
    horizons, matching ``_compute_multi_horizon_placebos`` eligibility
    and control-pool logic exactly.

    For placebo lag ``l``, switcher ``g``'s contribution uses the
    backward outcome change ``Y_{g, F_g-1-l} - Y_{g, F_g-1}`` (paper
    convention: pre-period minus reference). Controls are identified
    by the **positive**-horizon cutoff ``F_{g'} > F_g - 1 + l`` AND
    observation at ``ref_idx``, ``backward_idx``, AND ``forward_idx``
    (the terminal-missingness guard from Phase 2 Round 9).

    Parameters
    ----------
    switcher_subset_mask : np.ndarray of bool, shape (n_groups,), optional
        When supplied, restricts the switcher iteration to groups where
        the mask is ``True``. Groups outside the subset contribute as
        controls only (their switcher-side contribution is skipped). The
        control pool is unchanged. Mirrors the same parameter on
        ``_compute_per_group_if_multi_horizon`` and is used by
        ``by_path`` placebos to zero out switcher contributions for
        groups not in the selected path. Default ``None`` preserves the
        legacy behavior of iterating over all switchers.
    coef_out : dict, optional
        As in ``_compute_per_group_if_multi_horizon``, for the backward and
        the reference cells of each lag.

    Returns
    -------
    dict mapping lag l (positive int) -> (U_pl_l, U_per_period_pl_l) tuple
        - ``U_pl_l``: np.ndarray of shape (n_groups,). NOT cohort-
          centered; the caller applies ``_cohort_recenter()``.
        - ``U_per_period_pl_l``: np.ndarray of shape (n_groups, n_periods).
          Per-``(g, t)`` contributions attributed to ``t = backward_idx``
          (the pre-period observation that supports the contrast).
          Satisfies ``U_per_period_pl_l.sum(axis=1) == U_pl_l``.
    """
    n_groups, n_periods = D_mat.shape
    is_switcher = first_switch_idx >= 0

    unique_baselines = np.unique(baselines)
    baseline_groups: Dict[float, np.ndarray] = {}
    baseline_f: Dict[float, np.ndarray] = {}
    for d in unique_baselines:
        mask = baselines == d
        baseline_groups[float(d)] = np.where(mask)[0]
        baseline_f[float(d)] = first_switch_idx[mask]

    results: Dict[int, Tuple[np.ndarray, Optional[np.ndarray]]] = {}

    for l in range(1, L_max + 1):  # noqa: E741
        U_pl = np.zeros(n_groups, dtype=float)
        if coef_out is not None:
            coef_out[l] = (np.zeros((n_groups, n_periods)), np.zeros((n_groups, n_periods)))
        U_per_period_pl: Optional[np.ndarray] = (
            np.zeros((n_groups, n_periods), dtype=float) if compute_per_period else None
        )

        for g in range(n_groups):
            if not is_switcher[g]:
                continue
            if switcher_subset_mask is not None and not switcher_subset_mask[g]:
                continue
            f_g = first_switch_idx[g]
            ref_idx = f_g - 1
            backward_idx = ref_idx - l
            forward_idx = ref_idx + l

            # Dual eligibility (matches _compute_multi_horizon_placebos)
            if backward_idx < 0 or forward_idx >= n_periods:
                continue
            if N_mat[g, ref_idx] <= 0 or N_mat[g, backward_idx] <= 0:
                continue
            # As in R, lag l uses the switchers that enter horizon l.
            if N_mat[g, forward_idx] <= 0:
                continue
            if T_g[g] < forward_idx:
                continue

            d_base = float(baselines[g])
            S_g = float(switch_direction[g])

            # Control pool: same baseline, not switched by forward_idx,
            # observed at ref, backward, AND forward (terminal-missingness
            # guard). Matches _compute_multi_horizon_placebos exactly.
            ctrl_indices = baseline_groups[d_base]
            ctrl_f = baseline_f[d_base]
            ctrl_mask = (
                ((ctrl_f > forward_idx) | (ctrl_f == -1))
                & (N_mat[ctrl_indices, ref_idx] > 0)
                & (N_mat[ctrl_indices, backward_idx] > 0)
                & (N_mat[ctrl_indices, forward_idx] > 0)
            )
            # State-set trends: restrict controls to same set
            if set_ids is not None:
                ctrl_mask &= set_ids[ctrl_indices] == set_ids[g]
            ctrl_pool = ctrl_indices[ctrl_mask]
            n_ctrl = ctrl_pool.size

            if n_ctrl == 0:
                continue

            # Switcher contribution: paper convention backward - ref.
            # Attribute the whole contrast to the backward cell
            # (mirrors the multi-horizon / DID_M post-period
            # attribution convention).
            switcher_change = Y_mat[g, backward_idx] - Y_mat[g, ref_idx]
            U_pl[g] += S_g * switcher_change
            if U_per_period_pl is not None:
                U_per_period_pl[g, backward_idx] += S_g * switcher_change

            # Control contributions
            ctrl_changes = Y_mat[ctrl_pool, backward_idx] - Y_mat[ctrl_pool, ref_idx]
            ctrl_contrib = (S_g / n_ctrl) * ctrl_changes
            U_pl[ctrl_pool] -= ctrl_contrib
            if U_per_period_pl is not None:
                U_per_period_pl[ctrl_pool, backward_idx] -= ctrl_contrib
            if coef_out is not None:
                for sign, coef, idx in zip((1.0, -1.0), coef_out[l], (backward_idx, ref_idx)):
                    coef[g, idx] += sign * S_g
                    coef[ctrl_pool, idx] -= sign * S_g / n_ctrl

        results[l] = (U_pl, U_per_period_pl)

    return results


def _compute_multi_horizon_placebos(
    D_mat: np.ndarray,
    Y_mat: np.ndarray,
    N_mat: np.ndarray,
    baselines: np.ndarray,
    first_switch_idx: np.ndarray,
    switch_direction: np.ndarray,
    T_g: np.ndarray,
    L_max: int,
    cohorts: Optional[_VarianceCohorts] = None,
    set_ids: Optional[np.ndarray] = None,
) -> Dict[int, Dict[str, Any]]:
    """
    Compute dynamic placebo estimators ``DID^{pl}_l`` for ``l = 1..L_pl_max``.

    Mirrors ``_compute_multi_horizon_dids`` but looks BACKWARD from
    each group's reference period (Web Appendix Section 1.1, Lemma 5).

    **Dual eligibility condition:** a group g is eligible for placebo
    lag l iff:
    - ``F_g - 1 - l >= 0`` (enough pre-treatment history), AND
    - ``F_g - 1 + l <= T_g`` (positive-horizon control pool exists)

    The control set uses the *positive*-horizon cutoff:
    ``{g': D_{g',1} = D_{g,1}, F_{g'} > F_g - 1 + l}``.

    Returns
    -------
    dict mapping lag l (positive int) -> {
        "placebo_l": float,
        "N_pl_l": int,
        "eligible_mask": np.ndarray,
        "few_controls": (int, int),   # as in _compute_multi_horizon_dids
    }
    """
    n_groups, n_periods = D_mat.shape
    is_switcher = first_switch_idx >= 0

    unique_baselines = np.unique(baselines)
    baseline_groups: Dict[float, np.ndarray] = {}
    baseline_f: Dict[float, np.ndarray] = {}
    for d in unique_baselines:
        mask = baselines == d
        baseline_groups[float(d)] = np.where(mask)[0]
        baseline_f[float(d)] = first_switch_idx[mask]

    results: Dict[int, Dict[str, Any]] = {}
    a11_placebo_warnings: List[str] = []
    cohort_code = None if cohorts is None else cohorts.codes

    for l in range(1, L_max + 1):  # noqa: E741
        eligible = np.zeros(n_groups, dtype=bool)
        pl_g_l = np.full(n_groups, np.nan)
        few = [0, 0]
        few_pools: Dict[Any, int] = {}

        for g in range(n_groups):
            if not is_switcher[g]:
                continue
            f_g = first_switch_idx[g]
            ref_idx = f_g - 1
            backward_idx = ref_idx - l  # the pre-treatment outcome period
            forward_idx = ref_idx + l  # for control-pool eligibility

            # Dual eligibility: backward must be in range, forward must
            # have controls available
            if backward_idx < 0 or forward_idx >= n_periods:
                continue
            if N_mat[g, ref_idx] <= 0 or N_mat[g, backward_idx] <= 0:
                continue
            # As in R, lag l uses the switchers that enter horizon l.
            if N_mat[g, forward_idx] <= 0:
                continue
            if T_g[g] < forward_idx:
                continue
            eligible[g] = True

        N_pl_l = int(eligible.sum())
        if N_pl_l == 0:
            results[l] = {
                "placebo_l": float("nan"),
                "N_pl_l": 0,
                "eligible_mask": eligible,
            }
            continue

        for g in np.where(eligible)[0]:
            f_g = first_switch_idx[g]
            ref_idx = f_g - 1
            backward_idx = ref_idx - l
            forward_idx = ref_idx + l
            d_base = float(baselines[g])

            # Switcher's backward outcome change: pre-period minus reference
            # (paper convention: Y_{F_g-1-l} - Y_{F_g-1})
            switcher_change = Y_mat[g, backward_idx] - Y_mat[g, ref_idx]

            # Control pool: same baseline, not switched by forward_idx,
            # AND observed at all three relevant periods (ref, backward,
            # AND forward - the last ensures terminally missing controls
            # don't leak into the placebo computation).
            ctrl_indices = baseline_groups[d_base]
            ctrl_f = baseline_f[d_base]
            ctrl_mask = (
                ((ctrl_f > forward_idx) | (ctrl_f == -1))
                & (N_mat[ctrl_indices, ref_idx] > 0)
                & (N_mat[ctrl_indices, backward_idx] > 0)
                & (N_mat[ctrl_indices, forward_idx] > 0)
            )
            # State-set trends: restrict controls to same set
            if set_ids is not None:
                ctrl_mask &= set_ids[ctrl_indices] == set_ids[g]
            ctrl_pool = ctrl_indices[ctrl_mask]

            if ctrl_pool.size == 0:
                eligible[g] = False
                a11_placebo_warnings.append(f"placebo lag {l}, group_idx {g}: no controls")
                continue

            if cohorts is not None and cohort_code is not None:
                pool_key = (d_base, None if set_ids is None else set_ids[g], ref_idx)
                if pool_key not in few_pools:
                    few_pools[pool_key] = _control_df(ctrl_pool, cohort_code, cohorts)
                few[0] += few_pools[pool_key] < _MIN_CONTROL_DF
                few[1] += few_pools[pool_key] < 1

            ctrl_changes = Y_mat[ctrl_pool, backward_idx] - Y_mat[ctrl_pool, ref_idx]
            ctrl_avg = float(ctrl_changes.mean())
            pl_g_l[g] = switcher_change - ctrl_avg

        # Recompute N_pl_l after control-pool exclusions
        N_pl_l = int(eligible.sum())
        if N_pl_l == 0:
            results[l] = {
                "placebo_l": float("nan"),
                "N_pl_l": 0,
                "eligible_mask": eligible,
            }
            continue

        S_eligible = switch_direction[eligible].astype(float)
        pl_g_eligible = pl_g_l[eligible]
        placebo_l = float((S_eligible * pl_g_eligible).sum() / N_pl_l)

        results[l] = {
            "placebo_l": placebo_l,
            "N_pl_l": N_pl_l,
            "eligible_mask": eligible,
            "few_controls": (few[0], few[1]),
        }

    if a11_placebo_warnings:
        results["_a11_warnings"] = a11_placebo_warnings  # type: ignore[index]  # sentinel str key in int-keyed dict

    return results


def _compute_normalized_effects(
    multi_horizon_dids: Dict[int, Dict[str, Any]],
    D_mat: np.ndarray,
    baselines: np.ndarray,
    first_switch_idx: np.ndarray,
    L_max: int,
) -> Dict[int, Dict[str, Any]]:
    """
    Compute normalized event-study effects ``DID^n_l = DID_l / delta^D_l``.

    Uses the general formula (Eq 15) that works for both binary and
    non-binary treatment (future-proofing for Phase 3).

    For a binary group that stays switched, ``delta^D_{g,l} = l`` (joiners)
    or ``-l`` (leavers), so ``|delta^D_{g,l}| = l``. If all groups do,
    ``DID^n_l = DID_l / l``. A group that switches back accumulates less:
    ``0 -> 1 -> 0 -> 0`` has ``delta^D_{g,l} = 1`` at every ``l``.

    Returns
    -------
    dict mapping l -> {effect, denominator}
    """
    n_groups = D_mat.shape[0]
    results: Dict[int, Dict[str, Any]] = {}

    for l in range(1, L_max + 1):  # noqa: E741
        h = multi_horizon_dids.get(l)
        if h is None or h["N_l"] == 0:
            results[l] = {"effect": float("nan"), "denominator": float("nan")}
            continue

        eligible = h["eligible_mask"]
        N_l = h["N_l"]
        did_l = h["did_l"]

        # Per-group incremental dose: delta^D_{g,l} = sum_{k=0}^{l-1} (D_{g,F_g+k} - D_{g,1})
        # General formula, works for non-binary treatment.
        delta_D_g = np.zeros(n_groups)
        for g in np.where(eligible)[0]:
            f_g = first_switch_idx[g]
            d_base = baselines[g]
            dose_sum = 0.0
            for k in range(l):
                col = f_g + k
                if col < D_mat.shape[1]:
                    dose_sum += D_mat[g, col] - d_base
            delta_D_g[g] = dose_sum

        # Aggregate dose denominator
        delta_D_l = float(np.abs(delta_D_g[eligible]).sum() / N_l)

        if delta_D_l <= 0:
            results[l] = {"effect": float("nan"), "denominator": 0.0}
            continue

        results[l] = {
            "effect": did_l / delta_D_l,
            "denominator": delta_D_l,
        }

    return results


def _compute_cost_benefit_delta(
    multi_horizon_dids: Dict[int, Dict[str, Any]],
    D_mat: np.ndarray,
    baselines: np.ndarray,
    first_switch_idx: np.ndarray,
    switch_direction: np.ndarray,
    L_max: int,
) -> Dict[str, Any]:
    """
    Compute the cost-benefit aggregate ``delta`` (dynamic companion paper,
    Section 3.3, Equation 17 truncated at ``L_max``; weights from Lemma 4).

    ``delta = sum_l w_l * DID_l`` with ``w_l = N_l / total_dose`` and::

        total_dose = sum_l sum_{g eligible at l} S_g * (D_{g,F_g-1+l} - D_{g,1})

    Since ``N_l * DID_l = sum_g S_g * DID_{g,l}``, this is Equation 17's
    ratio of summed effects to summed treatment increments: ``delta`` is an
    effect per unit of treatment. The weights are non-negative under
    Assumption 7 and sum to 1 only when the average eligible increment is 1
    (for example sustained binary adoption).

    The direction-signed increment ``S_g * (D_{g,F_g-1+l} - D_{g,1})``,
    with ``S_g`` the direction of the group's first switch, equals
    Equation 17's increment under Assumption 7. With leavers the pooled
    ratio follows R ``DIDmultiplegtDYN``'s ``Av_tot_eff`` convention
    (matched on the leavers-only and mixed-direction parity scenarios).
    A path that crosses back past its baseline (reachable only with
    ``drop_larger_lower=False``) violates Assumption 7 within its own
    direction; its increments keep the first-switch sign, where R signs a
    group by its average treatment after the switch. The paper recommends separate
    analyses by switch direction when Assumption 7 fails, reported here as
    ``delta_joiners`` / ``delta_leavers`` when leavers are present. A pooled
    ``total_dose <= 0`` leaves ``delta`` NaN and ``weights`` empty; the
    per-direction values do not depend on the pooled denominator.

    Returns
    -------
    dict with keys: delta, weights, total_dose, has_leavers,
    has_baseline_crossing, delta_joiners, delta_leavers
    """
    n_periods = D_mat.shape[1]
    S_all = switch_direction.astype(float)

    # Per-horizon signed increments of the eligible groups.
    total_dose = 0.0
    dir_dose = {1: 0.0, -1: 0.0}
    dir_n: Dict[int, Dict[int, int]] = {1: {}, -1: {}}
    has_baseline_crossing = False
    for l in range(1, L_max + 1):  # noqa: E741
        h = multi_horizon_dids.get(l)
        if h is None or h["N_l"] == 0:
            continue
        elig_idx = np.where(h["eligible_mask"])[0]
        cols = first_switch_idx[elig_idx] - 1 + l
        in_range = (cols >= 0) & (cols < n_periods)
        elig_idx = elig_idx[in_range]
        cols = cols[in_range]
        inc = S_all[elig_idx] * (
            D_mat[elig_idx, cols].astype(float) - baselines[elig_idx].astype(float)
        )
        if np.any(inc < 0):
            has_baseline_crossing = True
        total_dose += float(inc.sum())
        for direction in (1, -1):
            dmask = switch_direction[elig_idx] == direction
            dir_dose[direction] += float(inc[dmask].sum())
            dir_n[direction][l] = int(dmask.sum())

    weights: Dict[int, float] = {}
    delta = float("nan")
    if total_dose > 0:
        delta = 0.0
        for l in range(1, L_max + 1):  # noqa: E741
            h = multi_horizon_dids.get(l)
            if h is None or h["N_l"] == 0:
                weights[l] = 0.0
                continue
            w_l = h["N_l"] / total_dose
            weights[l] = w_l
            delta += w_l * h["did_l"]

    # Leavers present: Assumption 7 fails for the pooled ratio.
    has_leavers = bool(np.any(switch_direction < 0))

    delta_joiners = float("nan")
    delta_leavers = float("nan")
    if has_leavers:
        for direction in (1, -1):
            d_dose = dir_dose[direction]
            if not d_dose > 0:
                continue
            num = 0.0
            for l in range(1, L_max + 1):  # noqa: E741
                h = multi_horizon_dids.get(l)
                if h is None or h["N_l"] == 0 or dir_n[direction].get(l, 0) == 0:
                    continue
                dir_eligible = h["eligible_mask"] & (switch_direction == direction)
                # sum_g S_g * DID_{g,l} over this direction's eligible groups
                num += float((S_all[dir_eligible] * h["did_g_l"][dir_eligible]).sum())
            if direction == 1:
                delta_joiners = num / d_dose
            else:
                delta_leavers = num / d_dose

    return {
        "delta": delta,
        "weights": weights,
        "total_dose": total_dose,
        "has_leavers": has_leavers,
        "has_baseline_crossing": has_baseline_crossing,
        "delta_joiners": delta_joiners,
        "delta_leavers": delta_leavers,
    }


def _compute_full_per_group_contributions(
    D_mat: np.ndarray,
    Y_mat: np.ndarray,
    N_mat: np.ndarray,
    n_10_t_arr: np.ndarray,
    n_00_t_arr: np.ndarray,
    n_01_t_arr: np.ndarray,
    n_11_t_arr: np.ndarray,
    a11_plus_zeroed_arr: np.ndarray,
    a11_minus_zeroed_arr: np.ndarray,
    side: str = "overall",
    compute_per_period: bool = True,
    coef_out: Optional[Tuple[np.ndarray, np.ndarray]] = None,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """
    Compute the per-group influence function ``U^G_g`` for ``DID_M``,
    ``DID_+``, or ``DID_-`` by summing role-weighted outcome differences
    across all periods (full ``Lambda^G_{g,l=1}`` from Section 3.7.2 of
    the dynamic companion paper, evaluated at horizon ``l = 1``).

    Decomposition (for ``side='overall'``)::

        N_S * DID_M = sum_t [
              sum_{g in joiners(t)}  (Y_{g,t} - Y_{g,t-1})
            - (n_10_t / n_00_t) * sum_{g in stable_0(t)} (Y_{g,t} - Y_{g,t-1})
            + (n_01_t / n_11_t) * sum_{g in stable_1(t)} (Y_{g,t} - Y_{g,t-1})
            - sum_{g in leavers(t)}  (Y_{g,t} - Y_{g,t-1})
        ]

    Each ``(g, t)`` cell contributes to ``U^G_g`` once per period, with
    the role weight determined by its ``(D_{g,t-1}, D_{g,t})`` transition.
    A switching group typically contributes from MULTIPLE periods (its
    own switch period + every period where it serves as a stable
    control); a never-switching group contributes only via its stable-
    control roles (which can be non-zero when it serves as a control
    for other cohorts' switches).

    Periods where ``DID_+,t`` or ``DID_-,t`` were zeroed under the A11
    convention contribute zero on the affected side, matching the
    point estimate.

    Parameters
    ----------
    D_mat, Y_mat, N_mat : np.ndarray of shape (n_groups, n_periods)
        Pivoted treatment, outcome, and observation-count matrices.
    n_10_t_arr, n_00_t_arr, n_01_t_arr, n_11_t_arr : np.ndarray
        Per-period CELL counts aligned to ``periods[1:]``.
    a11_plus_zeroed_arr, a11_minus_zeroed_arr : np.ndarray of bool
        Per-period A11-zeroing flags aligned to ``periods[1:]``.
    side : {"overall", "joiners", "leavers"}
        Which contribution to compute:

        - ``"overall"``: returns ``U^G_g`` such that ``U.sum() == N_S * DID_M``
        - ``"joiners"``: returns ``U^G_g`` such that ``U.sum() == joiner_total * DID_+``
          (only the joiners + stable_0 terms)
        - ``"leavers"``: returns ``U^G_g`` such that ``U.sum() == leaver_total * DID_-``
          (only the leavers + stable_1 terms, with the leavers side's sign convention)
    coef_out : tuple of two np.ndarray of shape (n_groups, n_periods), optional
        When supplied, the score is also accumulated as signed coefficients
        on the outcome levels: a coefficient ``c`` on ``(Y_{g,t} -
        Y_{g,t-1})`` adds ``+c`` at ``t`` of the first array and ``-c`` at
        ``t - 1`` of the second.

    Returns
    -------
    U : np.ndarray of shape (n_groups,)
        Per-group contributions. NOT cohort-centered; the caller is
        responsible for centering before computing the SE.
    U_per_period : np.ndarray of shape (n_groups, n_periods) or ``None``
        Per-``(g, t)``-cell contributions, attributed to the post-
        period ``t`` of each transition pair. Satisfies
        ``U_per_period.sum(axis=1) == U`` exactly. NOT cohort-centered.
        Used by the cell-period IF allocator in
        ``_survey_se_from_group_if`` so that PSU/strata that vary
        across the cells of g can be honored by design-based variance.
        ``None`` when ``compute_per_period=False`` (the caller has no
        survey design, so the allocator is not needed and building the
        dense O(n_groups * n_periods) tensor would be wasted work).
    """
    if side not in ("overall", "joiners", "leavers"):
        raise ValueError(f"side must be one of overall/joiners/leavers, got {side!r}")

    n_groups, n_periods = D_mat.shape
    U = np.zeros(n_groups, dtype=float)
    U_per_period: Optional[np.ndarray] = (
        np.zeros((n_groups, n_periods), dtype=float) if compute_per_period else None
    )

    include_joiners_side = side in ("overall", "joiners")
    include_leavers_side = side in ("overall", "leavers")

    # Per-cell attribution convention (not a derivation from the
    # observation-level survey linearization — see REGISTRY.md
    # ``ChaisemartinDHaultfoeuille`` Note on survey IF expansion):
    # attribute each (Y_curr - Y_prev) transition as a single
    # difference to its post-period cell (g, t_idx). Preserves the
    # row-sum identity U_per_period.sum(axis=1) == U and therefore
    # the group-sum invariance that makes the cell expansion
    # byte-identical to the pre-allocator convention under PSU=group.
    for t_idx in range(1, n_periods):
        d_curr = D_mat[:, t_idx]
        d_prev = D_mat[:, t_idx - 1]
        y_diff = Y_mat[:, t_idx] - Y_mat[:, t_idx - 1]
        n_curr = N_mat[:, t_idx]
        n_prev = N_mat[:, t_idx - 1]
        present = (n_curr > 0) & (n_prev > 0)

        joiner_mask = (d_prev == 0) & (d_curr == 1) & present
        stable0_mask = (d_prev == 0) & (d_curr == 0) & present
        leaver_mask = (d_prev == 1) & (d_curr == 0) & present
        stable1_mask = (d_prev == 1) & (d_curr == 1) & present

        n_10_t = int(n_10_t_arr[t_idx - 1])
        n_00_t = int(n_00_t_arr[t_idx - 1])
        n_01_t = int(n_01_t_arr[t_idx - 1])
        n_11_t = int(n_11_t_arr[t_idx - 1])

        # Joiners side (+y_diff for joiners; -(n_10/n_00)*y_diff for stable_0)
        if (
            include_joiners_side
            and not bool(a11_plus_zeroed_arr[t_idx - 1])
            and n_10_t > 0
            and n_00_t > 0
        ):
            U[joiner_mask] += y_diff[joiner_mask]
            U[stable0_mask] -= (n_10_t / n_00_t) * y_diff[stable0_mask]
            if U_per_period is not None:
                U_per_period[joiner_mask, t_idx] += y_diff[joiner_mask]
                U_per_period[stable0_mask, t_idx] -= (n_10_t / n_00_t) * y_diff[stable0_mask]
            if coef_out is not None:
                for sign, coef, col in zip((1.0, -1.0), coef_out, (t_idx, t_idx - 1)):
                    coef[joiner_mask, col] += sign
                    coef[stable0_mask, col] -= sign * n_10_t / n_00_t

        # Leavers side (-y_diff for leavers; +(n_01/n_11)*y_diff for stable_1)
        if (
            include_leavers_side
            and not bool(a11_minus_zeroed_arr[t_idx - 1])
            and n_01_t > 0
            and n_11_t > 0
        ):
            U[leaver_mask] -= y_diff[leaver_mask]
            U[stable1_mask] += (n_01_t / n_11_t) * y_diff[stable1_mask]
            if U_per_period is not None:
                U_per_period[leaver_mask, t_idx] -= y_diff[leaver_mask]
                U_per_period[stable1_mask, t_idx] += (n_01_t / n_11_t) * y_diff[stable1_mask]
            if coef_out is not None:
                for sign, coef, col in zip((1.0, -1.0), coef_out, (t_idx, t_idx - 1)):
                    coef[leaver_mask, col] -= sign
                    coef[stable1_mask, col] += sign * n_01_t / n_11_t

    return U, U_per_period


def _cohort_recenter(
    U: np.ndarray,
    cohorts: Union[np.ndarray, _VarianceCohorts],
) -> np.ndarray:
    """
    Subtract cohort-conditional means from U.

    For each cohort id, computes ``U_bar_k = mean(U[cohort==k])`` and
    returns ``U - U_bar_{cohort(g)}``. This is the per-group cohort-
    recentering step from Web Appendix Section 3.7.3 of the dynamic
    companion paper. Critical: subtracts the cohort mean, NOT a single
    grand mean — using a grand mean silently produces a smaller,
    incorrect variance.

    With ``trends_nonparam`` and in survey fits the centered scores are
    multiplied by ``cohorts.factor``, and with ``trends_nonparam`` the groups
    flagged in ``cohorts.uses_pooled`` are instead centered on the mean of the
    cohort that ignores the state set.

    ``U`` holds one score per group, or one row per group (columns are then
    recentered separately).
    """
    if not isinstance(cohorts, _VarianceCohorts):
        cohorts = _VarianceCohorts(cohorts)
    U_centered = U.astype(float).copy()
    if U.size == 0:
        return U_centered
    for k in np.unique(cohorts.ids):
        in_cohort = cohorts.ids == k
        U_centered[in_cohort] = U[in_cohort] - U[in_cohort].mean(axis=0)
        if cohorts.factor is not None:
            U_centered[in_cohort] *= cohorts.factor[in_cohort][0]
    if cohorts.pooled is not None and cohorts.uses_pooled is not None:
        for k in np.unique(cohorts.pooled[cohorts.uses_pooled]):
            in_pooled = cohorts.pooled == k
            member = in_pooled & cohorts.uses_pooled
            U_centered[member] = U[member] - U[in_pooled].mean(axis=0)
            if cohorts.factor is not None:
                factor = cohorts.factor[member]
                U_centered[member] *= factor if U.ndim == 1 else factor[:, None]
    return U_centered


def _cohort_recenter_per_period(
    U_per_period: np.ndarray,
    cohorts: Union[np.ndarray, _VarianceCohorts],
) -> np.ndarray:
    """
    Column-wise cohort recentering of a per-(g, t) IF attribution.

    For each period column t, subtract the cohort-conditional mean of
    that column: ``U_centered[g, t] = U[g, t] - mean_{g' in cohort(g)}
    U[g', t]``. The row sum identity is preserved:

        sum_t U_centered[g, t]
            = sum_t U[g, t] - sum_t cohort_mean[cohort(g), t]
            = U[g] - cohort_mean_of_U[cohort(g)]
            = U_centered[g]

    and also with the factors and the pooled means of ``trends_nonparam``,
    which are the same in every column. Hence the cell-level Binder TSL aggregation telescopes to the same
    group-level sum produced by ``_cohort_recenter`` on ``U``, giving
    byte-identical variance under within-group-constant PSU (old
    validator's accepted input set) and a per-cell attribution under
    within-group-varying PSU that follows the library's post-period
    convention (see the REGISTRY.md Note on survey IF expansion — a
    formal derivation from the observation-level survey linearization
    is still open, tracked in ``DEFERRED.md``).
    """
    return _cohort_recenter(U_per_period, cohorts)


def _compute_cohort_recentered_inputs(
    D_mat: np.ndarray,
    Y_mat: np.ndarray,
    N_mat: np.ndarray,
    n_10_t_arr: np.ndarray,
    n_00_t_arr: np.ndarray,
    n_01_t_arr: np.ndarray,
    n_11_t_arr: np.ndarray,
    a11_plus_zeroed_arr: np.ndarray,
    a11_minus_zeroed_arr: np.ndarray,
    all_groups: List[Any],
    switch_direction: np.ndarray,
    cohorts: _VarianceCohorts,
    compute_per_period: bool = True,
    erased_share_out: Optional[Dict[str, float]] = None,
    survey_effects: Optional[_SurveyEffects] = None,
) -> Tuple[
    np.ndarray,  # U_centered_overall (n_eligible,)
    int,  # n_groups_for_overall
    int,  # n_cohorts
    int,  # n_groups_dropped_never_switching
    np.ndarray,  # U_centered_joiners
    np.ndarray,  # U_centered_leavers
    List[Any],  # eligible_group_ids
    Optional[np.ndarray],  # U_centered_per_period_overall (n_eligible, n_periods) or None
    Optional[np.ndarray],  # U_centered_per_period_joiners or None
    Optional[np.ndarray],  # U_centered_per_period_leavers or None
]:
    """
    Compute the cohort-centered influence-function vectors for variance.

    Implements the full ``Lambda^G_{g,l=1}`` weight vector from
    Section 3.7.2 of the dynamic companion paper (NBER WP 29873) at
    horizon ``l = 1``: each group's per-period role weights (joiner,
    stable_0, leaver, stable_1) sum to a per-group ``U^G_g`` value
    that, summed across groups, recovers ``N_S * DID_M``.

    Cohorts are defined by the triple ``(D_{g,1}, F_g, S_g)`` where
    ``F_g`` is the first switch period and ``S_g`` is the switch
    direction (+1 joiner, -1 leaver, 0 never-switching). Never-
    switching groups form their own cohorts indexed by baseline only.
    They do not include the state set of ``trends_nonparam``, which
    ``DID_M`` ignores.

    Per footnote 15 of the dynamic paper (applied in
    ``cohorts``), groups whose baseline ``D_{g,1}``
    value is unique in the post-drop panel have no cohort peer and are
    excluded from the variance computation only. They remain in the
    point-estimate sample as period-based stable controls (this
    matches Python's documented period-vs-cohort stable-control
    interpretation; the cell DataFrame entering ``_compute_per_period_dids``
    retains them).

    Returns
    -------
    U_centered_overall : np.ndarray
        Cohort-centered IF vector for ``DID_M`` over the variance-
        eligible groups (post-singleton-filter).
    n_groups_for_overall : int
        ``U_centered_overall.size`` for sanity-checking by the caller.
    n_cohorts : int
        Distinct cohorts in the variance-eligible group set.
    n_groups_dropped_never_switching : int
        Count of never-switching groups for results metadata. (They
        ARE included in the variance computation under the full IF
        formula because they can have non-zero contributions when
        serving as stable controls; this count is reported for
        backwards compatibility with the existing results dataclass
        field but no longer represents an actual exclusion.)
    U_centered_joiners : np.ndarray
        Cohort-centered IF vector for ``DID_+`` (joiners-only side).
    U_centered_leavers : np.ndarray
        Cohort-centered IF vector for ``DID_-`` (leavers-only side).

    When ``erased_share_out`` is a dict, it receives the share of each
    score's variance carried by groups that cohort recentering zeroes
    (``"overall"``, ``"joiners"``, ``"leavers"``; see ``_erased_share``),
    with cells sized by ``N_mat``.
    ``survey_effects`` corrects the three scores in survey fits, under the
    names ``"DID_M"``, ``"DID_+"`` and ``"DID_-"``.
    """
    n_groups, n_periods = D_mat.shape

    if n_groups == 0:
        empty_pp: Optional[np.ndarray] = (
            np.zeros((0, 0), dtype=float) if compute_per_period else None
        )
        return (
            np.array([], dtype=float),
            0,
            0,
            0,
            np.array([], dtype=float),
            np.array([], dtype=float),
            [],
            empty_pp,
            empty_pp,
            empty_pp,
        )

    n_groups_dropped_never_switching = int((switch_direction == 0).sum())
    eligible_mask = cohorts.eligible
    n_cohorts = cohorts.n_cohorts
    inv_n = _inverse_cell_size(N_mat)

    # Per side: the full IF vector and its per-period attribution, restricted
    # to variance-eligible groups (without singleton-baseline ones) and
    # cohort-recentered. The per-period tensor serves the cell-period survey
    # allocator. Column-wise centering preserves sum_t U_centered_pp[g, t] =
    # U_centered[g], so Binder TSL PSU-level aggregation telescopes to the
    # same group-level sum under within-group-constant PSU (byte-identical to
    # the old allocator). Under within-group-varying PSU the per-cell
    # attribution follows the library's post-period convention - a formal
    # derivation from the observation-level survey linearization is an open
    # question tracked in DEFERRED.md. It is not allocated without a survey.
    centered: Dict[str, Tuple[np.ndarray, Optional[np.ndarray]]] = {}
    for side, name in (("overall", "DID_M"), ("joiners", "DID_+"), ("leavers", "DID_-")):
        coef: Optional[Tuple[np.ndarray, np.ndarray]] = None
        if erased_share_out is not None or survey_effects is not None:
            coef = (np.zeros((n_groups, n_periods)), np.zeros((n_groups, n_periods)))
        U_full, U_per_period_full = _compute_full_per_group_contributions(
            D_mat=D_mat,
            Y_mat=Y_mat,
            N_mat=N_mat,
            n_10_t_arr=n_10_t_arr,
            n_00_t_arr=n_00_t_arr,
            n_01_t_arr=n_01_t_arr,
            n_11_t_arr=n_11_t_arr,
            a11_plus_zeroed_arr=a11_plus_zeroed_arr,
            a11_minus_zeroed_arr=a11_minus_zeroed_arr,
            side=side,
            compute_per_period=compute_per_period,
            coef_out=coef,
        )
        side_cohorts = cohorts
        if coef is not None and survey_effects is not None:
            side_cohorts = survey_effects.cohorts(name, coef, cohorts, differenced=False)
        elif coef is not None and erased_share_out is not None:
            erased_share_out[side] = _erased_share(coef[0] + coef[1], cohorts.erased, inv_n)
        side_cohorts = side_cohorts.select(eligible_mask)
        centered[side] = (
            _cohort_recenter(U_full[eligible_mask], side_cohorts),
            (
                None
                if U_per_period_full is None
                else _cohort_recenter_per_period(U_per_period_full[eligible_mask], side_cohorts)
            ),
        )
    U_centered_overall, U_centered_pp_overall = centered["overall"]
    U_centered_joiners, U_centered_pp_joiners = centered["joiners"]
    U_centered_leavers, U_centered_pp_leavers = centered["leavers"]

    # Eligible group IDs for survey IF expansion
    eligible_group_ids = [all_groups[g] for g in range(n_groups) if eligible_mask[g]]

    return (
        U_centered_overall,
        U_centered_overall.size,
        n_cohorts,
        n_groups_dropped_never_switching,
        U_centered_joiners,
        U_centered_leavers,
        eligible_group_ids,
        U_centered_pp_overall,
        U_centered_pp_joiners,
        U_centered_pp_leavers,
    )


def _plugin_se(U_centered: np.ndarray, divisor: int) -> float:
    """
    Compute the cohort-recentered plug-in standard error.

    Implements ``SE = sqrt(sum_g U_centered[g]^2 / N_l) / sqrt(N_l)``,
    which is the simplified form of Section 3.7.3's plug-in formula
    after the cohort recentering has been applied to ``U_centered``.

    The plain ``(1/N_l) * sum_g U_centered^2 / N_l`` form gives the
    variance; we take its square root for the SE.

    Returns ``NaN`` in three degenerate cases:

    1. ``U_centered`` is empty (no variance-eligible groups).
    2. ``divisor <= 0`` (no switching cells in N_S).
    3. ``sum(U_centered**2) <= 0`` — every cohort is a singleton, so
       cohort recentering produces an identically-zero centered IF
       vector and the variance is unidentified. The caller should
       detect this case (NaN return + non-empty input) and emit a
       user-facing warning explaining the degenerate-cohort condition.
       Returning ``NaN`` rather than ``0.0`` prevents the silently
       implies-infinite-precision failure mode.
    """
    n = U_centered.size
    if n == 0 or divisor <= 0:
        return float("nan")
    sum_sq = float((U_centered**2).sum())
    if sum_sq <= 0:
        # Degenerate-cohort case: every cohort is a singleton, so
        # cohort recentering produces all zeros. The variance is
        # unidentified — return NaN rather than 0.0 so downstream
        # inference is NaN-consistent and the caller surfaces a
        # warning. See the **Note** in REGISTRY.md
        # ChaisemartinDHaultfoeuille.
        return float("nan")
    sigma_hat_sq = sum_sq / divisor
    if not np.isfinite(sigma_hat_sq) or sigma_hat_sq < 0:
        return float("nan")
    return float(np.sqrt(sigma_hat_sq) / np.sqrt(divisor))


def _cost_benefit_delta_se(
    delta: float,
    weights: Dict[int, float],
    multi_horizon_dids: Dict[int, Dict[str, Any]],
    centered: Dict[int, np.ndarray],
    centered_pp: Dict[int, np.ndarray],
    horizon_se: Dict[int, float],
    obs_survey_info: Optional[dict],
    eligible_groups: Optional[list],
    warn_on_cancel: bool = True,
) -> Tuple[float, Optional[int]]:
    """Analytical SE of the cost-benefit ``delta`` from one combined score.

    ``delta = sum_l w_l * DID_l``, and each ``DID_l``'s raw per-group
    score ``U_l`` sums to ``N_l * DID_l``, so ``sum_l (w_l / N_l) * U_l``
    is the raw score of ``delta``. Cohort recentering subtracts cohort
    means, a linear map, so it commutes with that weighted sum: the
    centered score of ``delta``, which enters the variance, is
    ``U = sum_{w_l > 0} (w_l / N_l) * U_centered_l`` (and the same
    combination of the per-cell tensors on survey fits). Routing it
    through ``_compute_se`` with ``divisor=1`` keeps the cross-horizon
    covariance on the plug-in, Taylor-linearization and replicate paths.

    Returns ``(nan, None)`` (no replicate count) when there is no positive
    weight, ``delta`` is not finite, or any positive-weight horizon's own
    SE is not finite (no partial aggregation). When the horizon scores
    cancel (a zero or rounding-level SE against the weighted horizon
    SEs), returns NaN and warns unless ``warn_on_cancel`` is False.
    """
    pos = {l_w: w for l_w, w in weights.items() if w > 0}
    if not pos or not np.isfinite(delta):
        return float("nan"), None
    U: Optional[np.ndarray] = None
    U_pp: Optional[np.ndarray] = None
    use_pp = True
    for l_w, w in sorted(pos.items()):
        if not np.isfinite(horizon_se.get(l_w, float("nan"))) or l_w not in centered:
            return float("nan"), None
        scale = w / multi_horizon_dids[l_w]["N_l"]
        term = scale * centered[l_w]
        U = term if U is None else U + term
        pp = centered_pp.get(l_w)
        if pp is None:
            use_pp = False
        elif use_pp:
            U_pp = scale * pp if U_pp is None else U_pp + scale * pp
    assert U is not None
    se, n_valid = _compute_se(
        U_centered=U,
        divisor=1,
        obs_survey_info=obs_survey_info,
        eligible_groups=eligible_groups,
        U_centered_per_period=U_pp if use_pp else None,
    )
    # Horizon scores that cancel leave a zero (NaN-returned) or roundoff
    # variance; a replicate NaN with fewer than two valid replicates is a
    # replicate failure instead, reported by the replicate machinery.
    replicate_failure = n_valid is not None and n_valid < 2
    if _delta_horizon_ses_all_zero(pos, horizon_se):
        # Zero variance inherited from the horizons (e.g. a survey census
        # under FPC): NaN inference, as for each horizon; no cancellation.
        return float("nan"), n_valid
    if not replicate_failure and _delta_spread_cancels(se, pos, horizon_se):
        if warn_on_cancel:
            warnings.warn(_DELTA_CANCEL_WARNING, UserWarning, stacklevel=3)
        return float("nan"), n_valid
    return se, n_valid


def _variance_replicate_columns(resolved: Any) -> Optional[np.ndarray]:
    """Indices of the replicate columns that can move the replicate
    variance; None for non-replicate designs.

    Mirrors ``compute_replicate_if_variance``: a column enters through a
    positive own scale (its ``replicate_rscales`` entry, or its JK1 / JKn
    stratum factor ``(n_h - 1) / n_h``; BRR, Fay and SDR scale every
    column). Under ``mse=False`` the center is the mean of those same
    positive-scale columns (``survey._centering_scales``), so it adds none.
    When no column has a positive scale the variance is zero and none is
    returned.
    """
    rep = getattr(resolved, "replicate_weights", None)
    if not getattr(resolved, "uses_replicate_variance", False) or rep is None:
        return None
    n_rep = int(np.shape(rep)[1]) if np.ndim(rep) == 2 else 0
    method = getattr(resolved, "replicate_method", None)
    rscales = getattr(resolved, "replicate_rscales", None)
    # Which columns have a positive scale, decided without multiplying
    # scale magnitudes (a tiny or huge product can underflow or overflow);
    # SurveyDesign guarantees a positive replicate_scale.
    if method in ("JK1", "JKn"):
        if rscales is not None:
            active = np.asarray(rscales, dtype=np.float64) > 0
        elif method == "JKn":
            strata = np.asarray(getattr(resolved, "replicate_strata", None))
            _, inv, counts = np.unique(strata, return_inverse=True, return_counts=True)
            active = counts[inv] > 1
        else:
            active = np.full(n_rep, n_rep > 1)
    else:
        active = np.ones(n_rep, dtype=bool)
    if not active.any():
        return np.zeros(0, dtype=int)
    return np.flatnonzero(active)


def _delta_endpoints_differ(
    spec: Optional[_ErasedShareSpec],
    resolved: Any,
    group_ids: np.ndarray,
    time_ids: np.ndarray,
    weights: np.ndarray,
    all_groups: List[Any],
    all_periods: List[Any],
) -> bool:
    """Whether the two endpoint cells (baseline and outcome) of some
    contrast of the cost-benefit delta differ in survey design.

    The survey allocator places a contrast whole on its outcome cell and
    spreads a cell's score over its rows by survey weight, so a cell's
    design enters only through its PSU (one per cell) and its
    weight-averaged replicate factor in each column that can move the
    variance (``_variance_replicate_columns``) (replicate
    variance is linear in the factors). Moving a contrast between two
    cells that agree on these changes nothing. Contrasts are those of the
    positive-weight horizons that a group enters as switcher or control
    (``spec.delta_pairs``, recorded before contributions net out), widened
    to its variance cohort (recentering subtracts the cohort's mean
    score); groups whose recentered score is identically zero, and cells
    with no positive-weight rows, are skipped. False when no contrast was
    recorded.
    """
    if spec is None or not spec.delta_pairs or resolved is None:
        return False
    n_groups, n_periods = len(spec.erased), len(all_periods)
    w_all = np.asarray(weights, dtype=np.float64)
    g_idx = pd.Index(all_groups).get_indexer(np.asarray(group_ids))
    t_idx = pd.Index(all_periods).get_indexer(np.asarray(time_ids))
    rows = np.flatnonzero((g_idx >= 0) & (t_idx >= 0) & (w_all > 0))
    if not len(rows):
        return False
    w = w_all[rows]
    cell = g_idx[rows] * n_periods + t_idx[rows]
    n_cells = n_groups * n_periods
    w_cell = np.bincount(cell, weights=w, minlength=n_cells)

    contrasts: List[Tuple[np.ndarray, np.ndarray]] = []
    for (ref, lag), mask in sorted(spec.delta_pairs.items()):
        cohorts = spec.cohorts.get(lag)
        if cohorts is not None:
            entered = mask & cohorts.eligible
            reached = np.isin(cohorts.ids, cohorts.ids[entered])
            if cohorts.pooled is not None and cohorts.uses_pooled is not None:
                in_pooled = np.isin(cohorts.pooled, cohorts.pooled[entered])
                reached = np.where(cohorts.uses_pooled, in_pooled, reached)
            mask = mask | reached
        g_sel = np.flatnonzero(mask & ~spec.erased)
        c0 = g_sel * n_periods + ref
        c1 = g_sel * n_periods + ref + lag
        both = (w_cell[c0] > 0) & (w_cell[c1] > 0)
        if both.any():
            contrasts.append((c0[both], c1[both]))
    if not contrasts:
        return False

    psu = getattr(resolved, "psu", None)
    if psu is not None:
        # The fit requires one PSU per (group, period) cell.
        cell_psu = np.full(n_cells, -1, dtype=np.int64)
        cell_psu[cell] = pd.factorize(np.asarray(psu)[rows])[0]
        if any(bool((cell_psu[c0] != cell_psu[c1]).any()) for c0, c1 in contrasts):
            return True
    cols = _variance_replicate_columns(resolved)
    if cols is not None and len(cols):
        rep_arr = np.asarray(resolved.replicate_weights, dtype=np.float64)
        combined = bool(getattr(resolved, "combined_weights", True))
        safe_w = np.where(w_cell > 0, w_cell, 1.0)
        chunk = 32
        for start in range(0, len(cols), chunk):
            factors = rep_arr[np.ix_(rows, cols[start : start + chunk])]
            if combined:
                factors = factors / w[:, None]
            means = np.column_stack(
                [
                    np.bincount(cell, weights=factors[:, j] * w, minlength=n_cells) / safe_w
                    for j in range(factors.shape[1])
                ]
            )
            for c0, c1 in contrasts:
                m0, m1 = means[c0], means[c1]
                # Relative to the factor size in each column, so a large
                # factor elsewhere cannot mask a difference.
                scale = np.maximum(np.abs(m0), np.abs(m1))
                if bool((np.abs(m0 - m1) > 1e-10 * scale).any()):
                    return True
    return False


def _design_constant_by_key(
    resolved: Any,
    codes: np.ndarray,
    rows: np.ndarray,
    w_rows: np.ndarray,
    stop_early: bool = False,
) -> Optional[np.ndarray]:
    """For each key code ``0..K-1`` of the given rows, whether the survey
    design treats all of that key's rows alike: one PSU, and (replicate
    designs) one factor per variance replicate column
    (``_variance_replicate_columns``; ``w_r / w`` for combined weights).

    ``stop_early`` returns as soon as some key is found to vary (the
    remaining keys are then left True). None when the design has neither
    a PSU column nor variance replicate columns, so rows are not grouped
    into shared design units.
    """
    n_keys = int(codes.max()) + 1 if len(codes) else 0
    psu = getattr(resolved, "psu", None)
    cols = _variance_replicate_columns(resolved)
    has_reps = cols is not None and len(cols) > 0
    if psu is None and not has_reps:
        return None
    constant = np.ones(n_keys, dtype=bool)
    if psu is not None:
        p_rows = np.asarray(psu)[rows]
        n_psu = pd.DataFrame({"k": codes, "p": p_rows}).groupby("k")["p"].nunique()
        constant &= n_psu.reindex(range(n_keys), fill_value=1).to_numpy() <= 1
        if stop_early and not constant.all():
            return constant
    if has_reps:
        assert cols is not None
        rep_arr = np.asarray(resolved.replicate_weights, dtype=np.float64)
        combined = bool(getattr(resolved, "combined_weights", True))
        block = 32
        for start in range(0, len(cols), block):
            factors = rep_arr[np.ix_(rows, cols[start : start + block])]
            if combined:
                factors = factors / w_rows[:, None]
            grouped = pd.DataFrame(factors).groupby(codes)
            k_max = grouped.max().reindex(range(n_keys)).to_numpy()
            k_min = grouped.min().reindex(range(n_keys)).to_numpy()
            # Relative to each key's own factor size in each column, so a
            # large factor elsewhere cannot mask a difference.
            scale = np.maximum(np.abs(k_max), np.abs(k_min))
            varies = np.nan_to_num(k_max - k_min) > 1e-10 * np.nan_to_num(scale)
            constant &= ~varies.any(axis=1)
            if stop_early and not constant.all():
                return constant
    return constant


def _survey_design_splits_groups(
    resolved: Any,
    group_ids: np.ndarray,
    weights: np.ndarray,
    eligible_groups: Optional[List[Any]] = None,
) -> bool:
    """Whether the survey design treats rows of one group differently.

    True when the PSU varies within a group, or (replicate-weight
    designs) when some variance replicate column's factor varies within a
    group (``_design_constant_by_key``). Positive-weight rows only
    (subpopulation contract) and, when ``eligible_groups`` is given, only
    rows of those groups. When False, no contrast can have endpoints that
    differ in design, so the fit skips the per-contrast check
    (``_delta_endpoints_differ``).
    """
    if resolved is None:
        return False
    w = np.asarray(weights, dtype=np.float64)
    pos = w > 0
    if eligible_groups is not None:
        pos &= pd.Index(eligible_groups).get_indexer(np.asarray(group_ids)) >= 0
    if not pos.any():
        return False
    rows = np.flatnonzero(pos)
    codes = pd.factorize(np.asarray(group_ids)[pos])[0]
    constant = _design_constant_by_key(resolved, codes, rows, w[pos], stop_early=True)
    return constant is not None and not bool(constant.all())


def _strata_psu_vary_within_group(
    resolved: Any,
    data: pd.DataFrame,
    group_col: str,
    survey_weights: Optional[np.ndarray],
) -> Tuple[bool, bool]:
    """Return (strata_varies_within_group, psu_varies_within_group).

    Diagnostic helper. No longer used to gate any out-of-scope
    combination in ``fit()`` — the analytical TSL path, the
    heterogeneity WLS path, and the PSU-level wild multiplier
    bootstrap all support within-group-varying PSU/strata via the
    cell-period allocator. The helper is retained for callers that
    need to branch on the regime (e.g., documentation, diagnostic
    warnings). Zero-weight rows are excluded (subpopulation
    contract).
    """
    if resolved is None:
        return False, False
    pos_mask = np.asarray(survey_weights) > 0
    if not pos_mask.any():
        return False, False
    g_eff = np.asarray(data[group_col].values)[pos_mask]
    strata_varies = False
    psu_varies = False
    if resolved.strata is not None:
        s_eff = np.asarray(resolved.strata)[pos_mask]
        strata_varies = bool(
            pd.DataFrame({"g": g_eff, "s": s_eff}).groupby("g")["s"].nunique().gt(1).any()
        )
    if resolved.psu is not None:
        p_eff = np.asarray(resolved.psu)[pos_mask]
        psu_varies = bool(
            pd.DataFrame({"g": g_eff, "p": p_eff}).groupby("g")["p"].nunique().gt(1).any()
        )
    return strata_varies, psu_varies


def _validate_cell_constant_strata_psu(
    resolved: Any,
    data: pd.DataFrame,
    group_col: str,
    time_col: str,
    survey_weights: Optional[np.ndarray],
) -> None:
    """Reject survey designs where strata or PSU vary within a (g, t) cell.

    Under the cell-period IF allocator, ``psi_i`` attributes each
    observation's mass to its ``(g, t)`` cell scaled by proportional
    weight share:
    ``psi_i = U_centered_per_period[g, t] * (w_i / W_{g, t})``. Binder
    TSL aggregates at PSU level, so strata / PSU labels within a cell
    must be unambiguous. In one-obs-per-cell panels (the canonical dCDH
    structure) this check is trivially satisfied; in multi-obs-per-cell
    panels, a cell split across strata or PSUs is rejected. This is a
    strict relaxation of the old within-group constancy rule shipped
    before the cell-period allocator (REGISTRY.md
    ``ChaisemartinDHaultfoeuille`` Note on survey IF expansion).

    Zero-weight rows are excluded (subpopulation contract).
    """
    if resolved is None:
        return
    pos_mask = np.asarray(survey_weights) > 0
    if not pos_mask.any():
        return
    g_eff = np.asarray(data[group_col].values)[pos_mask]
    t_eff = np.asarray(data[time_col].values)[pos_mask]
    if resolved.strata is not None:
        s_eff = np.asarray(resolved.strata)[pos_mask]
        df_cell = pd.DataFrame({"g": g_eff, "t": t_eff, "s": s_eff})
        varying = df_cell.groupby(["g", "t"])["s"].nunique()
        bad = varying[varying > 1]
        if len(bad) > 0:
            raise ValueError(
                f"ChaisemartinDHaultfoeuille survey support requires "
                f"strata to be constant within each (group, time) cell "
                f"under the cell-period IF allocator, but {len(bad)} "
                f"cell(s) have multiple strata (examples: "
                f"{bad.index.tolist()[:5]}). The cell allocator treats "
                f"the (g, t) cell as the effective sampling unit for "
                f"stratified Binder variance; within-cell stratum "
                f"variation is ambiguous. The allocator DOES support "
                f"strata that vary across cells of the same group "
                f"(relaxation over the previous within-group constancy "
                f"rule shipped in earlier releases)."
            )
    if resolved.psu is not None:
        p_eff = np.asarray(resolved.psu)[pos_mask]
        df_cell = pd.DataFrame({"g": g_eff, "t": t_eff, "p": p_eff})
        varying = df_cell.groupby(["g", "t"])["p"].nunique()
        bad = varying[varying > 1]
        if len(bad) > 0:
            raise ValueError(
                f"ChaisemartinDHaultfoeuille survey support requires "
                f"PSU to be constant within each (group, time) cell "
                f"under the cell-period IF allocator, but {len(bad)} "
                f"cell(s) have multiple PSUs (examples: "
                f"{bad.index.tolist()[:5]}). The cell allocator treats "
                f"the (g, t) cell as the effective sampling unit; "
                f"within-cell PSU variation is ambiguous. The allocator "
                f"DOES support PSU that varies across cells of the same "
                f"group (relaxation over the previous within-group "
                f"constancy rule shipped in earlier releases)."
            )


def _inference_df(
    effective_df: Optional[int],
    resolved_survey: Any,
) -> Optional[int]:
    """Coerce an effective-df value for use in ``safe_inference(df=...)``.

    ``_effective_df_survey()`` returns ``None`` when the replicate
    design's base df is undefined (QR-rank ≤ 1) or when the reduced
    df would be < 1. ``safe_inference`` treats ``df=None`` as the
    standard normal (z-inference) and only returns NaN for
    ``df <= 0``. Under a replicate design, "undefined effective df"
    MUST map to NaN inference per REGISTRY.md — NOT to z-inference.

    Returns:
    - ``effective_df`` when defined (t-inference with that df).
    - ``0`` when ``effective_df is None`` AND ``resolved_survey`` uses
      replicate variance — forces ``safe_inference`` to return NaN
      t/p/CI via its ``df <= 0`` branch.
    - ``None`` otherwise (no survey, or TSL design where the resolver
      always returns an int df — z-inference is never reachable here).
    """
    if effective_df is not None:
        return effective_df
    if resolved_survey is None:
        return None
    if getattr(resolved_survey, "uses_replicate_variance", False):
        return 0
    return None


def _effective_df_survey(
    resolved_survey: Any,
    replicate_n_valid_list: List[int],
) -> Optional[int]:
    """Compute the effective ``df_survey`` for t-critical values.

    Under replicate-weight designs, each IF site returns an ``n_valid``
    count (number of replicate columns that produced a finite estimate).
    This helper **reduces** — never overwrites — the design-level
    ``resolved_survey.df_survey`` (which for replicate designs is
    ``QR-rank - 1`` per R's ``survey::degf()`` convention; see
    ``diff_diff/survey.py:590``). Returns
    ``min(resolved_survey.df_survey, min(n_valid) - 1)`` when both are
    defined.

    Same arithmetic as the library-wide rule
    :func:`diff_diff.survey.cap_replicate_df` (dropped replicates cap the
    design df, never replace it), with two dCDH-specific differences: it
    returns ``None`` rather than the ``0`` sentinel when the df is
    undefined (``_inference_df`` maps that to the sentinel), and it is ONE
    global minimum over every IF site, so a late site with fewer than two
    valid replicates turns every surface's inference NaN (fail-closed).
    Under TSL (analytical) or non-survey fits,
    ``replicate_n_valid_list`` is empty and this falls through to the
    design-level df. Returns ``None`` when either the base df is
    undefined (rank ≤ 1) or the reduced df would be < 1 — preserving
    the NaN-inference contract from ``safe_inference``.
    """
    if resolved_survey is None:
        return None
    base_df = resolved_survey.df_survey
    if not replicate_n_valid_list:
        return base_df
    reduced_df = int(min(replicate_n_valid_list)) - 1
    if base_df is None or reduced_df < 1:
        return None
    return min(int(base_df), reduced_df)


def _compute_se(
    U_centered: np.ndarray,
    divisor: int,
    obs_survey_info: Optional[dict],
    eligible_groups: Optional[list] = None,
    U_centered_per_period: Optional[np.ndarray] = None,
) -> Tuple[float, Optional[int]]:
    """Dispatch to plug-in SE or survey-design-aware SE.

    When ``obs_survey_info`` is ``None``, falls back to the simple
    plug-in formula.  Otherwise, expands group-level IFs and delegates
    to TSL variance (or replicate-weight variance when the resolved
    design carries replicate weights).

    ``U_centered_per_period`` is the cell-period attribution of
    ``U_centered``. Each row ``g`` satisfies
    ``U_centered_per_period[g, :].sum() == U_centered[g]``. When
    supplied, the survey-aware path expands influence to observations
    using the cell-level allocator
    ``psi_i = U_centered_per_period[g_i, t_i] * (w_i / W_{g_i, t_i})``;
    when ``None`` the path falls back to the group-level allocator
    ``psi_i = U_centered[g_i] * (w_i / W_{g_i})``. Byte-identical
    under within-group-constant PSU since both allocators telescope to
    the same PSU-level sum (REGISTRY.md survey IF expansion Note).

    Returns ``(se, n_valid_replicates)``. ``n_valid_replicates`` is
    ``None`` under the plug-in / TSL paths, and the number of valid
    replicate columns under the replicate path.
    """
    if obs_survey_info is None:
        return _plugin_se(U_centered=U_centered, divisor=divisor), None
    if eligible_groups is None:
        return _plugin_se(U_centered=U_centered, divisor=divisor), None
    if divisor <= 0:
        return float("nan"), None
    # dCDH IFs are numerator-scale (U.sum() == N_S * DID_M).
    # compute_survey_if_variance() expects estimator-scale psi.
    # Scale by 1/divisor to normalize before survey expansion.
    U_scaled = U_centered / divisor
    U_pp_scaled = U_centered_per_period / divisor if U_centered_per_period is not None else None
    return _survey_se_from_group_if(
        U_centered=U_scaled,
        eligible_groups=eligible_groups,
        obs_survey_info=obs_survey_info,
        U_centered_per_period=U_pp_scaled,
    )


def _dcdh_uses_cell_allocator(
    U_centered_per_period: Optional[np.ndarray],
    eligible_groups: list,
    obs_survey_info: Optional[dict],
) -> bool:
    """Whether the survey variance expands the per-cell scores (cell-period
    allocator) rather than the group totals: a per-cell tensor exists and
    the design is a replicate design or its PSU varies within a group.
    Shared by ``_survey_se_from_group_if`` and the fit's zero-variance
    diagnostics so both read the same scores."""
    if obs_survey_info is None:
        return False
    time_ids = obs_survey_info.get("time_ids")
    periods = obs_survey_info.get("periods")
    resolved = obs_survey_info["resolved"]
    weights_arr = np.asarray(obs_survey_info["weights"], dtype=np.float64)
    pos_mask = weights_arr > 0
    gids_eff = np.asarray(obs_survey_info["group_ids"])[pos_mask]
    use_cell_allocator = (
        U_centered_per_period is not None
        and time_ids is not None
        and periods is not None
        and U_centered_per_period.size > 0
    )

    # Binder TSL fallback: when the cell allocator would apply but
    # PSU is within-group-constant (PSU=group, strictly-coarser PSU
    # within-group-constant, or the auto-inject default), the cell
    # and group allocators are equivalent at PSU-level aggregation
    # via the row-sum identity `sum_{c in g} u_cell[c] == u_centered[g]`.
    # Prefer the legacy group-level path in that regime: it sidesteps
    # the sentinel-mass guard (below) that would otherwise fire
    # spuriously on terminally-missing panels whose PSU structure
    # does not require cell-level resolution. Matches the bootstrap
    # dispatcher's routing rule (`_compute_dcdh_bootstrap` +
    # `_psu_varies_within_group`).
    #
    # **Replicate-weight carve-out:** replicate designs do not carry
    # `resolved.psu`, but the Class A replicate contract shipped in
    # PR #323 applies `compute_replicate_if_variance` to the cell-
    # allocator `psi_obs` — per-row-varying replicate ratios are
    # allocator-sensitive, so forcing replicate fits onto the legacy
    # group-level allocator would silently change their SE. The
    # fallback therefore skips replicate fits; the sentinel-mass
    # guard still fires on mass leakage when it applies. The Class
    # A replicate allocator contract is asserted by
    # `tests/test_survey_dcdh_replicate_psu.py::TestReplicateClassA::
    # test_att_cell_allocator_with_varying_replicate_ratios`.
    if use_cell_allocator and not getattr(resolved, "uses_replicate_variance", False):
        psu_arr = getattr(resolved, "psu", None)
        if psu_arr is None:
            use_cell_allocator = False
        else:
            psu_eff = np.asarray(psu_arr)[pos_mask]
            eligible_set = set(eligible_groups)
            elig_row_mask = np.array([g in eligible_set for g in gids_eff], dtype=bool)
            if elig_row_mask.any():
                psu_varies_within = bool(
                    pd.DataFrame(
                        {
                            "g": gids_eff[elig_row_mask],
                            "p": psu_eff[elig_row_mask],
                        }
                    )
                    .groupby("g")["p"]
                    .nunique()
                    .gt(1)
                    .any()
                )
                if not psu_varies_within:
                    use_cell_allocator = False
            else:
                use_cell_allocator = False
    return use_cell_allocator


def _survey_se_from_group_if(
    U_centered: np.ndarray,
    eligible_groups: list,
    obs_survey_info: dict,
    U_centered_per_period: Optional[np.ndarray] = None,
) -> Tuple[float, Optional[int]]:
    """Compute survey-design-aware SE from per-group / per-cell centered IFs.

    Expands influence-function mass to observation level using the
    **cell-period allocator**
    ``psi_i = U_centered_per_period[g_i, t_i] * (w_i / W_{g_i, t_i})``
    when ``U_centered_per_period`` is supplied, or the legacy group-
    level allocator ``psi_i = U_centered[g_i] * (w_i / W_{g_i})``
    otherwise. Both allocators are equivalent at the PSU-level sum
    under within-group-constant PSU (per-cell sums telescope to
    ``U_centered[g]``), so Binder TSL variance is byte-identical on
    inputs the old within-group-constant validator accepted. The cell-
    period allocator additionally supports PSU/strata that vary across
    cells of g — the lift the allocator buys for Stage 2. Dispatches
    to ``compute_survey_if_variance()`` (TSL) or
    ``compute_replicate_if_variance()`` (BRR/Fay/JK1/JKn/SDR) based on
    the resolved design. See REGISTRY.md ``ChaisemartinDHaultfoeuille``
    Note on survey IF expansion for the contract.

    Parameters
    ----------
    U_centered : np.ndarray
        Cohort-recentered per-group IF values (one per eligible group).
        Used for degenerate-cohort detection and fallback expansion.
    eligible_groups : list
        Group IDs corresponding to entries of ``U_centered`` /
        ``U_centered_per_period`` (variance-eligible groups after
        singleton-baseline exclusion).
    obs_survey_info : dict
        Observation-level survey data retained from ``fit()`` setup:
        ``{"group_ids", "time_ids", "weights", "resolved", "periods"}``.
        ``time_ids`` and ``periods`` are required for the cell-level
        allocator; when either is absent, the group-level allocator is
        used.
    U_centered_per_period : np.ndarray of shape (n_eligible, n_periods), optional
        Cohort-recentered per-``(g, t)``-cell IF attributions, with
        ``U_centered_per_period.sum(axis=1) == U_centered``. When
        supplied, the cell allocator is used.

    Returns
    -------
    Tuple[float, Optional[int]]
        ``(se, n_valid_replicates)``. ``se`` is the survey-design-aware
        SE, or NaN if degenerate. ``n_valid_replicates`` is the number
        of valid replicate columns used for variance under the replicate
        path, or ``None`` under the TSL (analytical) path.
    """
    from diff_diff.survey import (
        compute_replicate_if_variance,
        compute_survey_if_variance,
    )

    # Degenerate-cohort contract (mirror _plugin_se): when the centered
    # IF is empty or every cohort is a singleton (→ recentered IF is
    # identically zero), the variance is unidentified. Return NaN
    # rather than sqrt(0)=0 so the fit-time warning fires and
    # inference stays NaN-consistent across every surface routed
    # through _compute_se (overall, joiners/leavers, multi-horizon
    # ATT, placebos, normalized/cumulated, heterogeneity).
    if U_centered.size == 0:
        return float("nan"), None

    group_ids = obs_survey_info["group_ids"]
    weights = obs_survey_info["weights"]
    resolved = obs_survey_info["resolved"]
    time_ids = obs_survey_info.get("time_ids")
    periods = obs_survey_info.get("periods")

    # Zero-weight rows are out-of-sample (SurveyDesign.subpopulation()).
    # Skip them before the group-ID factorization so NaN / non-comparable
    # group IDs on excluded rows cannot crash np.unique. psi stays full-
    # length with zeros in excluded positions so the alignment with
    # resolved.strata / resolved.psu inside compute_survey_if_variance
    # is preserved.
    weights_arr = np.asarray(weights, dtype=np.float64)
    pos_mask = weights_arr > 0
    n_obs = len(weights_arr)
    psi = np.zeros(n_obs, dtype=np.float64)

    if not pos_mask.any():
        return float("nan"), None

    gids_eff = np.asarray(group_ids)[pos_mask]
    w_eff = weights_arr[pos_mask]

    use_cell_allocator = _dcdh_uses_cell_allocator(
        U_centered_per_period, eligible_groups, obs_survey_info
    )

    # Zero-variance check on the scores the chosen allocator expands: a
    # zero group total can hold non-zero cell scores (an aggregate whose
    # horizons cancel within a group), which the cell allocator weights
    # by their own PSU / replicate ratios.
    if use_cell_allocator:
        assert U_centered_per_period is not None
        if float((U_centered_per_period**2).sum()) <= 0:
            return float("nan"), None
    elif float((U_centered**2).sum()) <= 0:
        return float("nan"), None

    if use_cell_allocator:
        # The flag definition above guarantees these (mypy can't track it).
        assert U_centered_per_period is not None and time_ids is not None and periods is not None
        tids_eff = np.asarray(time_ids)[pos_mask]
        # Map row's group to an index in eligible_groups (−1 when the
        # group is ineligible — singleton-baseline exclusion drops it).
        eligible_idx_by_gid = {gid: i for i, gid in enumerate(eligible_groups)}
        elig_idx_eff = np.array(
            [eligible_idx_by_gid.get(gid, -1) for gid in gids_eff],
            dtype=np.int64,
        )
        # Map row's time to a column index in U_centered_per_period.
        # get_indexer returns −1 for values absent from `periods`
        # (should be rare in practice — positive-weight rows almost
        # always survive cell aggregation; if one slips through we
        # treat it like an ineligible row rather than crash).
        col_idx_eff = np.asarray(pd.Index(periods).get_indexer(tids_eff), dtype=np.int64)
        valid_cell = (elig_idx_eff >= 0) & (col_idx_eff >= 0)
        n_eligible = len(eligible_groups)
        n_periods_pp = U_centered_per_period.shape[1]
        # Per-(g, t) weight totals W_{g,t} over the effective sample.
        W_cell = np.zeros((n_eligible, n_periods_pp), dtype=np.float64)
        np.add.at(
            W_cell,
            (elig_idx_eff[valid_cell], col_idx_eff[valid_cell]),
            w_eff[valid_cell],
        )
        # Sentinel-mass guard (mirror of `_unroll_target_to_cells` on
        # the bootstrap path). Under terminal missingness,
        # `_cohort_recenter_per_period` subtracts cohort column means
        # across the full period grid, so a group with no observation
        # at period t can acquire non-zero centered mass at that cell.
        # The cell-level expansion `psi_i = U[g,t] * (w_i / W_{g,t})`
        # has no observation to attach that mass to (W_{g,t} = 0), so
        # silently dropping it would understate the SE. Raise a
        # targeted ValueError instead (consistent with the cell-level
        # bootstrap's `_unroll_target_to_cells` guard).
        missing_cell_mask = W_cell == 0
        if missing_cell_mask.any():
            leaked = U_centered_per_period[missing_cell_mask]
            if leaked.size > 0 and bool(np.any(np.abs(leaked) > 1e-12)):
                # Branch the wording on replicate-vs-TSL so replicate
                # ATT users debugging this error are not misdirected
                # to "within-group-varying PSU" (replicate designs
                # have no PSU structure). Core mechanics and the
                # pre-processing workaround are shared.
                is_replicate = bool(getattr(resolved, "uses_replicate_variance", False))
                path_name = (
                    "Rao-Wu replicate-weight ATT variance"
                    if is_replicate
                    else "Analytical Binder TSL survey SE"
                )
                trigger_detail = (
                    "terminal missingness on a replicate-weight "
                    "design (replicate ATT unconditionally uses the "
                    "cell-period allocator per the Class A contract; "
                    "PSU structure is not involved)"
                    if is_replicate
                    else "terminal missingness combined with within-"
                    "group-varying PSU (the Binder TSL cell-period "
                    "allocator cannot allocate leaked mass to any "
                    "observation)"
                )
                raise ValueError(
                    f"{path_name} cannot be computed on this panel: "
                    "cohort-recentered IF mass landed on (g, t) cells "
                    "with no positive-weight observations "
                    f"(W_{{g, t}} = 0). This typically occurs with "
                    f"{trigger_detail}: _cohort_recenter_per_period "
                    "subtracts cohort column means across the full "
                    "period grid, so a group with no observation at "
                    "period t acquires non-zero centered mass there, "
                    "which the cell-period allocator cannot allocate "
                    "to any observation. Pre-process the panel to "
                    "remove terminal missingness (drop late-exit "
                    "groups or trim to a balanced sub-panel) before "
                    "fitting."
                )
        # Lookup U_centered_per_period and W_cell per row.
        u_obs_cell = np.zeros(w_eff.shape[0], dtype=np.float64)
        u_obs_cell[valid_cell] = U_centered_per_period[
            elig_idx_eff[valid_cell], col_idx_eff[valid_cell]
        ]
        w_cell_at_row = np.zeros(w_eff.shape[0], dtype=np.float64)
        w_cell_at_row[valid_cell] = W_cell[elig_idx_eff[valid_cell], col_idx_eff[valid_cell]]
        safe_w = np.where(w_cell_at_row > 0, w_cell_at_row, 1.0)
        psi[pos_mask] = u_obs_cell * (w_eff / safe_w)
    else:
        # Legacy group-level allocator (no per-period attribution
        # provided, or time/period info unavailable). Preserved for
        # defensive fallback and for unit tests that exercise the
        # legacy allocator. No current caller in fit() uses this
        # branch — ATT / joiners / leavers / placebos all thread
        # U_centered_per_period, and heterogeneity (as of PR 3)
        # constructs its own cell-period psi_obs and calls
        # compute_survey_if_variance directly.
        group_to_u = {gid: U_centered[idx] for idx, gid in enumerate(eligible_groups)}
        u_obs_eff = np.array([group_to_u.get(gid, 0.0) for gid in gids_eff])
        unique_gids, inverse = np.unique(gids_eff, return_inverse=True)
        w_totals_per_group = np.bincount(inverse, weights=w_eff)
        w_obs_total_eff = w_totals_per_group[inverse]
        safe_w = np.where(w_obs_total_eff > 0, w_obs_total_eff, 1.0)
        psi[pos_mask] = u_obs_eff * (w_eff / safe_w)

    # Dispatch: replicate variance (BRR/Fay/JK1/JKn/SDR) vs TSL.
    # Mirrors the inline branch in TripleDifference:1206-1238 and
    # EfficientDiD:1119-1142. Under replicate, returns (variance, n_valid);
    # the caller propagates min(n_valid) to df_survey.
    if getattr(resolved, "uses_replicate_variance", False):
        variance, n_valid = compute_replicate_if_variance(psi, resolved)
        if not np.isfinite(variance) or variance < 0:
            return float("nan"), n_valid
        return float(np.sqrt(variance)), n_valid

    variance = compute_survey_if_variance(psi, resolved)
    if not np.isfinite(variance) or variance < 0:
        return float("nan"), None
    return float(np.sqrt(variance)), None


def _build_group_time_design(
    cell: pd.DataFrame,
    group_col: str,
    time_col: str,
) -> Tuple[np.ndarray, List[str]]:
    """
    Build a dense (intercept + group dummies + time dummies) design matrix.

    Used by the TWFE decomposition diagnostic. The first group and first
    period are dropped as the reference categories. Returns the matrix
    and a list of column names.
    """
    if cell.empty:
        raise ValueError(
            "Cannot compute TWFE diagnostic on an empty cell DataFrame. "
            "Provide a panel with at least 2 groups and 2 time periods."
        )
    groups = sorted(cell[group_col].unique().tolist())
    times = _cell_periods(cell[time_col])
    n = len(cell)
    n_groups = len(groups)
    n_times = len(times)
    if n_groups < 2 or n_times < 2:
        raise ValueError(
            f"TWFE diagnostic requires at least 2 groups and 2 time periods, "
            f"got {n_groups} group(s) and {n_times} period(s)."
        )

    # Columns: [intercept, group_1, ..., group_{G-1}, time_1, ..., time_{T-1}]
    n_cols = 1 + (n_groups - 1) + (n_times - 1)
    X = np.zeros((n, n_cols), dtype=float)
    X[:, 0] = 1.0  # intercept

    group_to_col = {g: 1 + i for i, g in enumerate(groups[1:])}
    time_to_col = {t: 1 + (n_groups - 1) + i for i, t in enumerate(times[1:])}

    group_arr = cell[group_col].to_numpy()
    time_arr = cell[time_col].to_numpy()
    for i in range(n):
        g = group_arr[i]
        t = time_arr[i]
        if g in group_to_col:
            X[i, group_to_col[g]] = 1.0
        if t in time_to_col:
            X[i, time_to_col[t]] = 1.0

    column_names = (
        ["intercept"] + [f"group[{g}]" for g in groups[1:]] + [f"time[{t}]" for t in times[1:]]
    )
    return X, column_names


def _compute_twfe_diagnostic(
    cell: pd.DataFrame,
    group_col: str,
    time_col: str,
    rank_deficient_action: str,
    cell_names: Optional[Dict[str, str]] = None,
) -> TWFEWeightsResult:
    """
    Compute the per-cell TWFE decomposition diagnostic from Theorem 1 of AER 2020.

    Steps:

    1. Regress ``d_gt`` on group + time fixed effects via :func:`solve_ols`.
    2. Compute residuals ``eps_{g, t}`` from the regression.
    3. Compute per-cell **contribution weights** (the Theorem 1
       decomposition object):
       ``cw_{g,t} = N_{g,t} * eps_{g,t} / sum_{treated} N * eps``
       These are exported in the ``weights`` column of the returned
       ``TWFEWeightsResult``.
    4. Count negative contribution weights among treated cells.
    5. Compute the plain TWFE coefficient as a separate regression of
       ``y_gt`` on the same FE plus the treatment indicator.
    6. Compute ``sigma_fe`` from the Corollary 1 **paper weights**
       (a distinct object from the contribution weights):
       ``w_paper = eps / sum_treated(s * eps)`` where
       ``s = N_{g,t} / N_1`` are observation shares. The paper weight
       is centered at 1 under observation-share weighting. Then:
       ``sigma_fe = |beta_fe| / sqrt(sum_treated(s * (w_paper - 1)^2))``
       which is the smallest standard deviation of cell-level treatment
       effects that could flip the sign of the plain TWFE estimator.
    """
    cn = cell_names if cell_names is not None else _cell_names([group_col, time_col])
    X, _ = _build_group_time_design(cell, group_col, time_col)
    d_arr = cell[cn["d_gt"]].to_numpy().astype(float)
    # Cell weight for Theorem 1: under survey_design, survey-weighted
    # cell totals (w_gt) replace raw cell counts (n_gt) so the FE
    # regressions, normalization denominator, and Corollary 1 shares
    # match the observation-level pweighted TWFE estimand. Without
    # survey_design (w_gt column absent), fall back to n_gt — the
    # non-survey path is unchanged.
    if cn["w_gt"] in cell.columns:
        cell_weight = cell[cn["w_gt"]].to_numpy().astype(float)
    else:
        cell_weight = cell[cn["n_gt"]].to_numpy().astype(float)
    y_arr = cell[cn["y_gt"]].to_numpy().astype(float)
    # The weights table holds the user's group/time columns plus a weight
    # column, named "weight" unless group or time already uses that name.
    wt_name = _unused_name("weight", [group_col, time_col])

    # Step 1-2: regress d on FE
    coef_d, residuals_d, _ = solve_ols(
        X,
        d_arr,
        return_vcov=False,
        rank_deficient_action=rank_deficient_action,
        weights=cell_weight,
    )
    eps = residuals_d

    # Step 3: per-cell weights — normalize by sum over treated cells
    treated_mask = d_arr == 1
    denom = float((cell_weight[treated_mask] * eps[treated_mask]).sum())
    if denom == 0:
        # Cannot normalize: the design has zero treated mass after FE absorption.
        # Warn so the user knows the diagnostic returned NaN values rather than
        # silently substituting them.
        warnings.warn(
            "TWFE decomposition diagnostic could not normalize per-cell "
            "weights: the sum of N_{g,t} * residual over treated cells is "
            "zero. This typically means the design matrix has perfect "
            "collinearity between treatment and the group/period fixed "
            "effects. Returning NaN for fraction_negative, sigma_fe, and "
            "beta_fe.",
            UserWarning,
            stacklevel=3,
        )
        weights_df = cell[[group_col, time_col]].copy()
        weights_df[wt_name] = 0.0
        return TWFEWeightsResult(
            weights=weights_df,
            fraction_negative=float("nan"),
            sigma_fe=float("nan"),
            beta_fe=float("nan"),
        )
    contribution_weights = (cell_weight * eps) / denom

    weights_df = cell[[group_col, time_col]].copy()
    weights_df[wt_name] = contribution_weights

    fraction_negative = float((contribution_weights[treated_mask] < 0).sum() / treated_mask.sum())

    # Step 5: plain TWFE regression of y on (FE + d_gt)
    X_with_d = np.column_stack([X, d_arr.reshape(-1, 1)])
    coef_fe, _, _ = solve_ols(
        X_with_d,
        y_arr,
        return_vcov=False,
        rank_deficient_action=rank_deficient_action,
        weights=cell_weight,
    )
    beta_fe = float(coef_fe[-1])

    # Step 6: sigma_fe per Corollary 1 of AER 2020
    #
    # The paper defines w_{g,t} = eps_{g,t} / E_treated[eps], which
    # is DIFFERENT from the contribution weights w_gt exported in the
    # weights DataFrame (contribution_weight = s * w_paper). The paper
    # weight has the property that sum(s * w_paper) = 1 (centered at
    # 1 under observation-share weighting). sigma_fe uses the paper
    # weight:
    #
    #   w_paper = eps / sum_treated(s * eps)
    #   sigma(w) = sqrt(sum_treated(s * (w_paper - 1)^2))
    #   sigma_fe = |beta_fe| / sigma(w)
    #
    # where s_{g,t} = N_{g,t} / N_1 are observation shares (under
    # survey_design, cell_weight is w_gt so shares are effective-
    # weight shares; non-survey path is byte-identical).
    eps_treated = eps[treated_mask]
    w_treated_arr = cell_weight[treated_mask]
    w1 = float(w_treated_arr.sum())  # total treated weight (N_1 or W_1)
    if w1 > 0:
        shares = w_treated_arr / w1  # s_{g,t} = w_{g,t} / w_1
        denom_paper = float((shares * eps_treated).sum())
        if abs(denom_paper) > 0:
            w_paper = eps_treated / denom_paper  # paper's w_{g,t}
            # Weighted variance around 1 (the weighted mean of w_paper is 1 by construction)
            var_w = float((shares * (w_paper - 1.0) ** 2).sum())
        else:
            var_w = 0.0
    else:
        var_w = 0.0
    if var_w > 0 and np.isfinite(beta_fe):
        sigma_fe = float(abs(beta_fe) / np.sqrt(var_w))
    else:
        sigma_fe = float("nan")

    return TWFEWeightsResult(
        weights=weights_df,
        fraction_negative=fraction_negative,
        sigma_fe=sigma_fe,
        beta_fe=beta_fe,
    )


# =============================================================================
# Convenience functions
# =============================================================================


def twowayfeweights(
    data: pd.DataFrame,
    outcome: str,
    unit: str,
    time: str,
    treatment: str,
    rank_deficient_action: str = "warn",
    survey_design: Any = None,
) -> TWFEWeightsResult:
    """
    Standalone TWFE decomposition diagnostic.

    Computes the per-cell weights, fraction negative, and ``sigma_fe``
    from Theorem 1 of de Chaisemartin & D'Haultfoeuille (2020), without
    fitting the full dCDH estimator. Mirrors the standalone Stata
    ``twowayfeweights`` package.

    Parameters
    ----------
    data : pd.DataFrame
        Individual-level panel.
    outcome : str
    unit : str
        Unit identifier column (the R/Stata ``twowayfeweights`` "group").
    time : str
    treatment : str
    rank_deficient_action : str, default="warn"
        Action when the FE design matrix is rank-deficient.
    survey_design : SurveyDesign, optional
        If provided, cell aggregation uses survey-weighted cell means
        (matching ``fit(..., survey_design=sd).twfe_*``). Required to preserve
        fit-vs-helper parity under survey-backed inputs. Only
        ``weight_type='pweight'`` is supported; other types raise ValueError.
        Replicate-weight designs (BRR/Fay/JK1/JKn/SDR) are accepted —
        the TWFE diagnostic has no SE field on ``TWFEWeightsResult``,
        so replicate weights only affect the cell aggregation path
        (aggregated numbers are identical to
        ``fit(..., survey_design=sd).twfe_*`` under the same input).

    Returns
    -------
    TWFEWeightsResult
        Object with attributes ``weights`` (DataFrame), ``fraction_negative``
        (float), ``sigma_fe`` (float), and ``beta_fe`` (float). The
        ``weights`` table holds the ``unit`` and ``time`` columns plus a
        ``weight`` column; when ``unit`` or ``time`` is itself named
        ``weight``, the weight column takes the first free name formed by
        appending ``_`` (``weight_``, ``weight__``, ...).
    """
    # Body-local name (the R/Stata "group" vocabulary); the public parameter is unit.
    group = unit
    # Survey resolution (optional): mirrors the fit() path so that the
    # standalone helper produces identical numbers to fit(..., survey_design=sd).
    survey_weights = None
    if survey_design is not None:
        from diff_diff.survey import _resolve_survey_for_fit

        resolved, survey_weights, _, _ = _resolve_survey_for_fit(survey_design, data, "analytical")
        if resolved is not None and resolved.weight_type != "pweight":
            raise ValueError(
                f"twowayfeweights() survey support requires "
                f"weight_type='pweight', got '{resolved.weight_type}'. "
                f"The TWFE diagnostic under survey uses survey-weighted cell "
                f"means; other weight types are not supported."
            )
        # Replicate-weight designs are accepted. TWFE diagnostic has no
        # SE field on TWFEWeightsResult — the replicate weights only
        # participate through the full-sample weight (resolved.weights),
        # which drives survey-weighted cell aggregation in
        # _validate_and_aggregate_to_cells. Diagnostic numbers
        # (beta_fe, sigma_fe, fraction_negative) match
        # fit(..., survey_design=sd).twfe_* under replicate input.

    # Validation + cell aggregation via the same helper used by
    # ChaisemartinDHaultfoeuille.fit() — enforces NaN/binary/within-cell
    # rules from REGISTRY.md so the standalone diagnostic does not
    # silently mishandle malformed input.
    cn = _cell_names([group, time])
    cell = _validate_and_aggregate_to_cells(
        data=data,
        outcome=outcome,
        group=group,
        time=time,
        treatment=treatment,
        weights=survey_weights,
        cell_names=cn,
    )
    # TWFE diagnostic assumes binary treatment (d_arr == 1 for treated mask).
    if not set(cell[cn["d_gt"]].unique()).issubset({0.0, 1.0, 0, 1}):
        raise ValueError(
            "twowayfeweights() requires binary treatment {0, 1}. "
            "Non-binary treatment is supported by fit() with L_max >= 1 "
            "but the TWFE diagnostic (Theorem 1 of AER 2020) assumes "
            "binary treatment."
        )
    return _compute_twfe_diagnostic(
        cell=cell,
        group_col=group,
        time_col=time,
        rank_deficient_action=rank_deficient_action,
        cell_names=cn,
    )
