"""Variance of the estimated cohort shares in ``SunAbraham``'s averages.

An average over cells ``(cohort, event time)`` weighs each cell by its share of the treated rows,
and the shares are estimated from the sample (Sun & Abraham 2021, Proposition 6). The variance
therefore has two parts: that of the cell estimates, and that of the shares. See REGISTRY.md,
SunAbraham, "Cohort shares in the standard errors".
"""

import warnings
from typing import TYPE_CHECKING, NamedTuple, Optional, Tuple

import numpy as np
import pandas as pd

from diff_diff.conley import ConleyMetric, _compute_conley_meat
from diff_diff.linalg import _cr2_bm_core, _robust_vcov_factor
from diff_diff.survey import _compute_stratified_psu_meat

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
    overall_mean = influence.sum(axis=0) / len(np.unique(unit))
    out = np.zeros((influence.shape[1], influence.shape[1]))
    for stratum in np.unique(strata):
        rows = np.flatnonzero(strata == stratum)
        n_psu = len(np.unique(psu[rows]))
        if n_psu < 2 and survey.lonely_psu != "adjust":
            continue
        fraction = 0.0 if survey.fpc is None else min(1.0, n_psu / survey.fpc[rows[0]])
        codes, units = pd.factorize(unit[rows])
        sums = _group_sums(influence[rows], codes, len(units))
        if len(units) > 1:
            gaps = sums - sums.mean(axis=0)
            factor = len(units) / (len(units) - 1)
        else:
            gaps, factor = sums - overall_mean, 1.0
        out += (1.0 - fraction) * factor * (gaps.T @ gaps)
    return out


def _survey_variance(influence: np.ndarray, survey: "ResolvedSurveyDesign") -> np.ndarray:
    """The design's variance of a sum of ``influence``; NaN when no stratum defines one."""
    meat, computed, legitimate_zeros = _compute_stratified_psu_meat(influence, survey)
    if not np.any(meat != 0) and not computed and legitimate_zeros == 0:
        return np.full_like(meat, np.nan)
    return meat


def _conley_share_variance(
    share_unit: np.ndarray, fit: _ShareFit, conley: _Conley, stacklevel: int
) -> np.ndarray:
    """The shares' influence of each unit under the fit's spatial kernel.

    By unit, because the kernel over rows treats a unit's periods as unrelated. A unit that moves
    counts at the location of its first observed period.
    """
    order = np.lexsort((conley.time, fit.unit))
    first = order[np.unique(fit.unit[order], return_index=True)[1]]
    coords = conley.coords[first]
    if (coords[fit.unit] != conley.coords).any():
        warnings.warn(
            "SunAbraham(vcov_type='conley'): some units change location. The part of the variance "
            "that comes from the estimated cohort shares uses each unit's location in its first "
            "observed period.",
            UserWarning,
            stacklevel=stacklevel + 1,
        )
    return _compute_conley_meat(
        share_unit,
        coords,
        conley.cutoff_km,
        conley.metric,
        conley.kernel,
        cluster_ids=None if fit.cluster_ids is None else np.asarray(fit.cluster_ids)[first],
    )


def _share_adjusted_covariance(
    contrasts: np.ndarray,
    effects: np.ndarray,
    vcov_cells: np.ndarray,
    fit: _ShareFit,
    *,
    stacklevel: int = 2,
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
        vcov = fixed + _conley_share_variance(share_unit, fit, fit.conley, stacklevel)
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


def _combined_bm_df(variance: _ShareVariance, k: int, bm_df: float) -> float:
    """Degrees of freedom of average ``k`` under ``hc2_bm``.

    Satterthwaite for the sum of two variances, with ``bm_df`` for the regression's and
    ``draws - 1`` for the shares'. Capped at the number of clusters less one.
    """
    if not variance.shares_matter[k] or not np.isfinite(bm_df) or bm_df <= 0:
        return bm_df
    regression, share = variance.regression[k], variance.share[k]
    if not regression + share > 0:
        return bm_df
    a = regression / (regression + share)
    combined = 1 / (a**2 / bm_df + (1 - a) ** 2 / (variance.share_draws - 1))
    cap: float = variance.share_draws - 1
    if variance.split_clusters is not None:
        cap = max(bm_df, min(variance.split_clusters, variance.share_draws) - 1)
    return float(min(combined, cap))
