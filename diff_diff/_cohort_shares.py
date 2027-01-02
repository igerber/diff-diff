"""Variance of the estimated cohort shares in the averages of ``SunAbraham`` and ``WooldridgeDiD``.

An average over cells ``(cohort, period)`` weighs each cell by its share of the treated rows, and
the shares are estimated from the sample (Sun & Abraham 2021, Proposition 6; Wooldridge 2025,
Section 7). The variance therefore has two parts: that of the cell estimates, and that of the
shares. See REGISTRY.md, SunAbraham and WooldridgeDiD, "Cohort shares in the standard errors".

``SunAbraham`` computes the covariance of its averages in one step (``_share_adjusted_covariance``).
``WooldridgeDiD`` forms averages after the fit too, so it keeps the joint covariance of the cell
estimates and the sizes behind the shares (``_size_covariance``). The rules are the same.
"""

import warnings
from typing import TYPE_CHECKING, Callable, NamedTuple, Optional, Tuple

import numpy as np
import pandas as pd

from diff_diff.conley import ConleyMetric, _compute_conley_meat
from diff_diff.linalg import _cr2_bm_core, _robust_vcov_factor
from diff_diff.survey import _compute_stratified_psu_meat
from diff_diff.utils import stacklevel_outside_package

if TYPE_CHECKING:
    from diff_diff.survey import ResolvedSurveyDesign


class _Conley(NamedTuple):
    """Location and kernel of a Conley fit, by row."""

    coords: np.ndarray
    time: np.ndarray
    cutoff_km: float
    metric: ConleyMetric
    kernel: str


class _ShareFit(NamedTuple):
    """The saturated regression as fitted, by row: what the shares' variance needs of it."""

    design: np.ndarray  # columns with a coefficient only
    residuals: np.ndarray
    cell_column: np.ndarray  # column of each cell in `design`, -1 if it has none
    cell: np.ndarray  # cell of each row, -1 for a row in none
    unit: np.ndarray  # codes
    vcov_type: str
    cluster_ids: Optional[np.ndarray]
    cluster_k_adjustment: int
    survey: Optional["ResolvedSurveyDesign"]
    conley: Optional[_Conley]


class _ShareVariance(NamedTuple):
    """Covariance of the averages, and what the ``hc2_bm`` degrees of freedom need."""

    vcov: np.ndarray
    regression: np.ndarray  # variance of each average with the shares held fixed
    share: np.ndarray  # variance of the shares on its own
    shares_matter: np.ndarray
    share_draws: int  # clusters that hold whole units, else units
    split_clusters: Optional[int]  # number of clusters where they split units

    def bm_df(self, k: int, bm_df: float) -> float:
        """Degrees of freedom of average ``k`` under ``hc2_bm``."""
        if not self.shares_matter[k]:
            return bm_df
        return _combined_bm_df(
            self.regression[k], self.share[k], bm_df, self.share_draws, self.split_clusters
        )


class _SizeCovariance(NamedTuple):
    """Joint covariance of the cell estimates and of ``z``, with sizes ``root.T @ z``.

    The sizes are those of the cells, then those of the cohorts.
    """

    vcov: np.ndarray
    root: np.ndarray
    draws: int  # clusters that hold whole units, else units
    split_clusters: Optional[int]  # number of clusters where they split units


def _nested(inner: np.ndarray, outer: np.ndarray) -> bool:
    """Whether every group of ``inner`` lies in one group of ``outer`` (codes by row)."""
    first = np.zeros(int(inner.max(initial=-1)) + 1, dtype=np.int64)
    first[inner] = outer
    return bool((first[inner] == outer).all())


def _group_sums(values: np.ndarray, codes: np.ndarray, n_groups: int) -> np.ndarray:
    out = np.zeros((n_groups, values.shape[1]))
    np.add.at(out, codes, values)
    return out


def _share_influence(
    fit: _ShareFit, contrasts: np.ndarray, effects: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Each row's influence on the averages through the shares, and whether it can matter.

    The influence is ``m (effect - average) / M``, with ``m`` the row's weight and ``M`` the
    weight of all rows of the average. The shares cannot matter with a single cell, or with one
    cohort whose units all have the same observed cells and a constant weight.
    """
    mass_row = np.ones(len(fit.cell)) if fit.survey is None else fit.survey.weights
    rows = np.flatnonzero((fit.cell >= 0) & (mass_row > 0))
    cell, unit, mass = fit.cell[rows], fit.unit[rows], mass_row[rows]
    cell_mass = np.bincount(cell, weights=mass, minlength=len(effects))
    influence = np.zeros((len(fit.cell), contrasts.shape[1]))
    matters = np.zeros(contrasts.shape[1], dtype=bool)
    for k, weights in enumerate(contrasts.T):
        cells = np.flatnonzero(weights)
        if _same_for_all_units(cells, cell, unit, mass):
            continue
        matters[k] = True
        gaps = np.zeros(len(effects))
        gaps[cells] = effects[cells] - effects[cells[0]]
        gaps[cells] -= weights[cells] @ gaps[cells]
        influence[rows, k] = mass * weights[cell] * gaps[cell] / cell_mass[cell]
    return influence, matters


def _same_for_all_units(
    cells: np.ndarray, cell: np.ndarray, unit: np.ndarray, mass: np.ndarray
) -> bool:
    """Whether every unit with a row in ``cells`` has the same weight in each of them."""
    if len(cells) < 2:
        return True
    used = np.isin(cell, cells)
    units, code = np.unique(unit[used], return_inverse=True)
    pair = code * len(cells) + np.searchsorted(cells, cell[used])
    pairs, at = np.unique(pair, return_inverse=True)
    if len(pairs) < len(units) * len(cells):
        return False
    by_unit = np.bincount(at, weights=mass[used]).reshape(len(units), len(cells))
    return bool((by_unit == by_unit[:, :1]).all())


def _regression_influence(fit: _ShareFit, contrasts: np.ndarray) -> np.ndarray:
    """Each row's influence on the averages through the cell estimates, no small-sample factor."""
    weights = np.ones(len(fit.residuals)) if fit.survey is None else fit.survey.weights
    rows = weights > 0
    root = np.sqrt(weights[rows])
    design = fit.design[rows] * root[:, None]
    scale = np.linalg.norm(design, axis=0)
    scale = np.where(scale > 0, scale, 1.0)
    Q, R = np.linalg.qr(design / scale)
    leverage = Q @ np.linalg.solve(R.T, contrasts / scale[:, None])
    unweighted = fit.survey is not None and fit.survey.weight_type == "aweight"
    out = np.zeros((len(weights), contrasts.shape[1]))
    out[rows] = leverage * (fit.residuals[rows] * (1 / root if unweighted else root))[:, None]
    return out


def _survey_share_variance(
    influence: np.ndarray, unit: np.ndarray, survey: "ResolvedSurveyDesign"
) -> np.ndarray:
    """The design's variance of the shares, with units as draws where PSUs split them.

    What a stratum contributes is read from the design's own PSUs: nothing if its single PSU is
    removed or certain, and otherwise their sampling fraction. A sampled stratum with one unit has
    no spread between units; that unit counts by its distance from the mean of all units.
    """
    n = len(unit)
    strata = np.zeros(n, dtype=int) if survey.strata is None else survey.strata
    psu = np.arange(n) if survey.psu is None else survey.psu
    # Frequency weights without a named PSU: each copy is a PSU, and a unit one draw per copy
    by_row = np.ones(n) if survey.psu_copies is None else survey.psu_copies
    _, first_row = np.unique(unit, return_index=True)
    overall_mean = influence.sum(axis=0) / by_row[first_row].sum()
    out = np.zeros((influence.shape[1], influence.shape[1]))
    for stratum in np.unique(strata):
        rows = np.flatnonzero(strata == stratum)
        n_psu = by_row[rows[np.unique(psu[rows], return_index=True)[1]]].sum()
        if n_psu == 0 or (n_psu < 2 and survey.lonely_psu != "adjust"):
            continue
        fraction = 0.0 if survey.fpc is None else min(1.0, n_psu / survey.fpc[rows[0]])
        codes, units = pd.factorize(unit[rows])
        sums = _group_sums(influence[rows], codes, len(units))
        copies = by_row[rows[np.unique(codes, return_index=True)[1]]]
        n_units = copies.sum()
        if n_units == 0:
            continue
        per_copy = sums / np.where(copies > 0, copies, 1.0)[:, None]
        if n_units > 1:
            gaps = per_copy - sums.sum(axis=0) / n_units
            factor = n_units / (n_units - 1)
        else:
            gaps, factor = per_copy - overall_mean, 1.0
        gaps = np.sqrt(copies)[:, None] * gaps
        out += (1.0 - fraction) * factor * (gaps.T @ gaps)
    return out


def _survey_variance(influence: np.ndarray, survey: "ResolvedSurveyDesign") -> np.ndarray:
    """The design's variance of a sum of ``influence``; NaN when no stratum defines one."""
    meat, computed, legitimate_zeros = _compute_stratified_psu_meat(influence, survey)
    if not np.any(meat != 0) and not computed and legitimate_zeros == 0:
        return np.full_like(meat, np.nan)
    return meat


def _conley_share_variance(
    share_unit: np.ndarray,
    unit: np.ndarray,
    cluster_ids: Optional[np.ndarray],
    conley: _Conley,
    estimator: str,
) -> np.ndarray:
    """The shares' influence of each unit under the fit's spatial kernel.

    By unit, because the kernel over rows treats a unit's periods as unrelated. A unit that moves
    counts at the location of its first observed period.
    """
    order = np.lexsort((conley.time, unit))
    first = order[np.unique(unit[order], return_index=True)[1]]
    coords = conley.coords[first]
    if (coords[unit] != conley.coords).any():
        warnings.warn(
            f"{estimator}(vcov_type='conley'): some units change location. The part of the "
            "variance that comes from the estimated cohort shares uses each unit's location in "
            "its first observed period.",
            UserWarning,
            stacklevel=stacklevel_outside_package(),
        )
    return _compute_conley_meat(
        share_unit,
        coords,
        conley.cutoff_km,
        conley.metric,
        conley.kernel,
        cluster_ids=None if cluster_ids is None else np.asarray(cluster_ids)[first],
    )


def _size_covariance(
    vcov_cells: np.ndarray,
    cell: np.ndarray,
    cohort: np.ndarray,
    n_cohorts: int,
    unit: np.ndarray,
    weights: Optional[np.ndarray],
    cell_influence: Callable[[], np.ndarray],
    *,
    cluster_ids: Optional[np.ndarray],
    survey: Optional["ResolvedSurveyDesign"],
    conley: Optional[_Conley],
    estimator: str,
) -> _SizeCovariance:
    """Joint covariance of the cell estimates and of the sizes that weigh them in averages.

    ``cell``, ``cohort`` and ``unit`` are codes by row, -1 for a row in no cell or cohort. The size
    of a cell is its rows, or their total weight; that of a cohort its units. ``cell_influence``
    gives each row's influence on the cell estimates, with its small-sample factor; it is used
    where clusters or PSUs hold whole units, so that the covariance of estimates and sizes counts.
    Elsewhere the two are taken as uncorrelated, and the sizes vary by unit.

    Sizes of cells with almost the same units nearly cancel in an average. Their influence is
    therefore factored as ``Q @ root`` by sampling unit, and the covariance is that of the
    orthonormal ``Q``: a gradient goes through ``root`` first, where it cancels before anything
    is squared (``_through_root``). A survey design or a spatial kernel can make directions of
    ``Q`` cancel in turn, by centring or by pooling units. There ``Q`` is rotated to the
    principal axes of its variance, and the variance is computed again from the rotated ``Q``.

    The sizes' block is not centred. It is only used for contrasts that sum to zero over the units.
    """
    n_cells = len(vcov_cells)
    n_sizes = n_cells + n_cohorts
    rows = np.flatnonzero(cell >= 0)
    mass = np.ones(len(rows)) if weights is None else weights[rows]
    first = np.unique(unit, return_index=True)[1]
    first = first[cohort[first] >= 0]

    def factored(codes: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """``Q`` by group of ``codes``, and ``root``, for the directions that the sizes have."""
        at = np.concatenate([codes[rows], codes[first]]) * n_sizes
        at += np.concatenate([cell[rows], n_cells + cohort[first]])
        values = np.concatenate([mass, np.ones(len(first))])
        n_groups = int(codes.max()) + 1
        sums = np.bincount(at, weights=values, minlength=n_groups * n_sizes)
        sums = sums.reshape(n_groups, n_sizes)
        scale = np.linalg.norm(sums, axis=0)
        scale[scale == 0] = 1.0
        Q, R = np.linalg.qr(sums / scale)
        U, sv, Vt = np.linalg.svd(R, full_matrices=False)
        own = sv > max(n_groups, n_sizes) * np.finfo(float).eps * sv[0]
        return Q @ U[:, own], sv[own, None] * Vt[own] * scale

    def rotated(
        Q: np.ndarray, root: np.ndarray, variance: Callable[[np.ndarray], np.ndarray]
    ) -> Tuple[np.ndarray, np.ndarray]:
        """``Q`` and ``root`` along the principal axes of ``variance``."""
        first_pass = variance(Q)
        if not np.isfinite(first_pass).all():
            return Q, root
        axes = np.linalg.eigh(first_pass)[1]
        return Q @ axes, axes.T @ root

    def on_rows(Q: np.ndarray, codes: np.ndarray, weighted: np.ndarray) -> np.ndarray:
        """``Q`` on one row with weight of each group, as the variance of a design reads rows."""
        out = np.zeros((len(codes), Q.shape[1]))
        held = np.flatnonzero(weighted)
        groups, at = np.unique(codes[held], return_index=True)
        out[held[at]] = Q[groups]
        return out

    def influence() -> np.ndarray:
        """That of the cells; 0 if none has a variance, as on a saturated fit (NaN below)."""
        if np.isfinite(np.diag(vcov_cells)).any():
            return cell_influence()
        return np.zeros((len(cell), n_cells))

    n_units = int(unit.max()) + 1
    draws, split = n_units, None
    both: Optional[np.ndarray] = None
    by_unit: np.ndarray
    if survey is not None:
        psu = None if survey.psu is None else pd.factorize(survey.psu)[0]
        weighted = survey.weights > 0  # a row without weight has no part in either term
        nested = psu is not None and _nested(unit[weighted], psu[weighted])
        strata = np.zeros(len(unit), dtype=int) if survey.strata is None else survey.strata
        sampled = psu if nested and psu is not None else unit
        codes = pd.DataFrame({"stratum": strata, "sampled": sampled})
        codes = codes.groupby(["stratum", "sampled"], sort=False).ngroup().to_numpy()
        Q, root = factored(codes)
        Q = on_rows(Q, codes, weighted)
        if nested:
            Q, root = rotated(Q, root, lambda q: _survey_variance(q, survey))
            both = _survey_variance(np.hstack([influence(), Q]), survey)
        else:
            Q, root = rotated(Q, root, lambda q: _survey_share_variance(q, unit, survey))
            by_unit = _survey_share_variance(Q, unit, survey)
    elif conley is not None:
        Q, root = factored(unit)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # told once, below
            Q, root = rotated(
                Q,
                root,
                lambda q: _conley_share_variance(q, unit, cluster_ids, conley, estimator),
            )
        by_unit = _conley_share_variance(Q, unit, cluster_ids, conley, estimator)
    else:
        clusters = None if cluster_ids is None else pd.factorize(cluster_ids)[0]
        if clusters is not None and _nested(unit, clusters):
            draws = int(clusters.max()) + 1
            Q, root = factored(clusters)
            Q = np.sqrt(draws / max(draws - 1, 1)) * Q
            sums = np.hstack([_group_sums(influence(), clusters, draws), Q])
            both = sums.T @ sums
        else:
            split = None if clusters is None else int(clusters.max()) + 1
            Q, root = factored(unit)
            by_unit = n_units / (n_units - 1) * (Q.T @ Q)
    if both is None:
        joint = np.zeros((n_cells + len(root),) * 2)
        joint[n_cells:, n_cells:] = by_unit
    else:
        joint = both
        undefined = ~np.isfinite(np.diag(vcov_cells))
        joint[:n_cells][undefined] = np.nan
        joint[:, :n_cells][:, undefined] = np.nan
    joint[:n_cells, :n_cells] = vcov_cells
    return _SizeCovariance(joint, root, draws, split)


def _through_root(root: np.ndarray, gradient: np.ndarray) -> np.ndarray:
    """A gradient in the sizes as one in ``z`` of ``_SizeCovariance``; 0 if it is rounding.

    It is 0 when no sampling unit changes the average through the sizes.
    """
    out = root @ gradient
    terms = np.linalg.norm(np.abs(root) @ np.abs(gradient))
    rounding = 10 * np.sqrt(root.shape[1]) * np.finfo(float).eps * terms
    return out if np.linalg.norm(out) > rounding else np.zeros(len(out))


def _share_adjusted_covariance(
    contrasts: np.ndarray,
    effects: np.ndarray,
    vcov_cells: np.ndarray,
    fit: _ShareFit,
) -> _ShareVariance:
    """Covariance of averages of cells whose weights are estimated shares.

    ``contrasts`` (cells x averages) holds the shares, ``effects`` the cell estimates and
    ``vcov_cells`` their covariance. An average whose shares cannot matter keeps its variance.
    A negative variance (Conley) is returned as it is. An entry is NaN when a covariance of the
    cells of its own two averages is; the other entries do not depend on it.
    """
    used = contrasts.any(axis=1)
    weights, cells = contrasts[used], vcov_cells[np.ix_(used, used)]
    undefined = ~np.isfinite(cells)
    fixed = weights.T @ np.where(undefined, 0.0, cells) @ weights
    support = (weights != 0).astype(float)
    fixed[support.T @ undefined @ support > 0] = np.nan
    share_row, matters = _share_influence(fit, contrasts, effects)
    n_units = int(fit.unit.max()) + 1
    share_unit = _group_sums(share_row, fit.unit, n_units)
    share_vcov = n_units / (n_units - 1) * (share_unit.T @ share_unit)
    draws, split = n_units, None
    if not matters.any() or np.isnan(np.diag(fixed)).all():
        regression = np.diag(fixed).copy()
        return _ShareVariance(fixed, regression, np.diag(share_vcov), matters, draws, split)

    in_design = np.zeros((fit.design.shape[1], contrasts.shape[1]))
    in_design[fit.cell_column[used]] = contrasts[used]

    if fit.survey is not None:
        psu = None if fit.survey.psu is None else pd.factorize(fit.survey.psu)[0]
        weighted = fit.survey.weights > 0  # a row without weight has no part in either term
        if psu is not None and _nested(fit.unit[weighted], psu[weighted]):
            vcov = _survey_variance(_regression_influence(fit, in_design) + share_row, fit.survey)
        else:
            vcov = fixed + _survey_share_variance(share_row, fit.unit, fit.survey)
    elif fit.conley is not None:
        vcov = fixed + _conley_share_variance(
            share_unit, fit.unit, fit.cluster_ids, fit.conley, "SunAbraham"
        )
    elif fit.cluster_ids is None:
        vcov = fixed + share_vcov
    else:
        ids = np.asarray(fit.cluster_ids)
        clusters = np.unique(ids)
        codes = np.searchsorted(clusters, ids)
        n_clusters = len(clusters)
        if not _nested(fit.unit, codes):
            vcov = fixed + share_vcov
            split = n_clusters
        else:
            if fit.vcov_type == "hc2_bm":
                _, _, influence, _ = _cr2_bm_core(
                    fit.design, ids, np.zeros((len(in_design), 0)), residuals=fit.residuals
                )
                assert influence is not None
                regression_part = influence @ in_design
            else:
                n, k = fit.design.shape
                factor = _robust_vcov_factor(n, k, n_clusters, fit.cluster_k_adjustment)
                regression_part = np.sqrt(factor) * _group_sums(
                    _regression_influence(fit, in_design), codes, n_clusters
                )
            share_part = np.sqrt(n_clusters / (n_clusters - 1)) * _group_sums(
                share_row, codes, n_clusters
            )
            joint = regression_part + share_part
            vcov = joint.T @ joint
            share_vcov = share_part.T @ share_part
            draws = n_clusters

    keep = ~matters
    vcov[np.ix_(keep, keep)] = fixed[np.ix_(keep, keep)]
    vcov[np.isnan(fixed)] = np.nan
    return _ShareVariance(vcov, np.diag(fixed).copy(), np.diag(share_vcov), matters, draws, split)


def _combined_bm_df(
    regression: float, share: float, bm_df: float, draws: int, split_clusters: Optional[int]
) -> float:
    """Degrees of freedom of an average under ``hc2_bm`` whose shares matter.

    Satterthwaite for the sum of two variances, with ``bm_df`` for the regression's and
    ``draws - 1`` for the shares'. Capped at the number of clusters less one.
    """
    if not np.isfinite(bm_df) or bm_df <= 0 or not regression + share > 0:
        return bm_df
    a = regression / (regression + share)
    combined = 1 / (a**2 / bm_df + (1 - a) ** 2 / (draws - 1))
    cap: float = draws - 1
    if split_clusters is not None:
        cap = max(bm_df, min(split_clusters, draws) - 1)
    return float(min(combined, cap))
