"""Chained difference-in-differences on overlapping incomplete panels."""

import warnings
from collections import Counter
from itertools import combinations
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_complex_dtype, is_numeric_dtype
from scipy.special import expit

from diff_diff import _input_boundary
from diff_diff._base import BaseEstimator
from diff_diff._covariate_support import (
    is_poor_overlap,
    poor_overlap_message,
    share_outside_range,
)
from diff_diff._lone_clusters import (
    AVERAGES_THAT_KEEP_THEIR_SE,
    ONE_TREATED_UNIT,
    LoneSide,
    lone_average,
    warn_lone_sides,
)
from diff_diff.aggregation import AggregationKit
from diff_diff.chained_did_results import _NO_OBSERVATION_REASONS, ChainedDiDResults
from diff_diff.linalg import _HC_LEVERAGE_THRESHOLD, solve_logit
from diff_diff.staggered import max_regression_leverage
from diff_diff.utils import (
    ClusterArg,
    RoundingScreen,
    outcome_scale,
    safe_inference,
    validate_cluster,
)

_MIN_PAIR_COUNT = 20
_MIN_CONTROL_ESS = 20


class _PropensityFitError(ValueError):
    """A pair's propensity model could not be fitted or used; local to that pair."""


def _standardise(covariates):
    """The covariates of a pair, centred and with unit spread.

    The propensity fit and the leverage check both use these columns, so neither depends
    on the origin or the unit of a covariate.
    """
    scale = np.maximum(np.abs(covariates).max(axis=0), np.finfo(float).tiny)
    x = covariates / scale
    x = x - x.mean(axis=0)
    spread = np.sqrt(np.mean(x * x, axis=0))
    if (spread == 0).any():
        raise _PropensityFitError("IPW covariates are rank deficient (constant column)")
    return x / spread


def _pair_ipw(changes, treated, covariates=None, *, epv_threshold=10, epv_diagnostics_out=None):
    """Return a normalised pair contrast and O(1/n) unit contributions.

    Raises ``_PropensityFitError`` when the pair's propensity model cannot be
    fitted or used, and a plain ``ValueError`` for faults that do not depend on
    that model. The shared logit's low-EPV warning is re-emitted only when
    ``epv_diagnostics_out`` is None; otherwise the caller reports it.
    """
    nt = int(treated.sum())
    nc = len(treated) - nt
    if min(nt, nc) < _MIN_PAIR_COUNT:
        raise ValueError("Pair IPW requires at least 20 observed units in each arm")
    info = {"n_treated": nt, "n_control": nc}
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        mt = changes[treated].mean()
        mc = changes[~treated].mean()
        contributions = np.where(treated, (changes - mt) / nt, -(changes - mc) / nc)
        # The unweighted contrast needs no propensity model. Its overflow is a data fault
        # with or without covariates, so it must not be recorded as a failed propensity fit.
        if not np.isfinite(mt - mc) or not np.isfinite(contributions).all():
            raise ValueError("Non-finite outcome moments or influence contributions")
        if covariates is None or not covariates.shape[1]:
            info.update(
                propensity_min=nt / len(treated),
                propensity_max=nt / len(treated),
                control_ess=float(nc),
            )
        else:
            # Reparameterise before forming the score Jacobian to preserve affine scale invariance.
            x = _standardise(covariates)
            try:
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always", UserWarning)
                    beta, _ = solve_logit(
                        x,
                        treated.astype(float),
                        rank_deficient_action="warn",
                        epv_threshold=epv_threshold,
                        diagnostics_out=epv_diagnostics_out,
                        epv_remedy="Consider reducing the number of covariates.",
                    )
            except (ValueError, np.linalg.LinAlgError) as exc:
                raise _PropensityFitError(f"IPW propensity fit failed: {exc}") from exc
            failure = None
            for warning in caught:
                if not issubclass(warning.category, UserWarning):
                    # Other categories (a dependency deprecation, say) describe no fit fault.
                    # Pass them on so the caller's warning filter cannot change which pairs fit.
                    warnings.warn_explicit(
                        warning.message, warning.category, warning.filename, warning.lineno
                    )
                elif str(warning.message).startswith("Low Events Per Variable"):
                    if epv_diagnostics_out is None:
                        warnings.warn(warning.message, stacklevel=2)
                elif failure is None:
                    failure = str(warning.message)
            if failure is not None:
                raise _PropensityFitError(f"IPW propensity fit failed: {failure}")
            z = np.column_stack([np.ones(len(x)), x])
            p = expit(z @ beta)
            if not np.isfinite(beta).all() or ((p <= 0) | (p >= 1)).any():
                raise _PropensityFitError(
                    "IPW propensity fit has non-finite or boundary probabilities"
                )
            score_beta = z * (treated - p)[:, None]
            if np.max(np.abs(score_beta.sum(axis=0))) > 1e-8 * len(x):
                raise _PropensityFitError("IPW propensity fit did not solve its score equations")
            odds = p / (1 - p)
            weights = (~treated) * odds
            mass = weights.sum()
            mc = weights @ changes / mass
            scores = np.column_stack(
                [score_beta, treated * (changes - mt), weights * (changes - mc)]
            )
            k = z.shape[1]
            jacobian = np.zeros((k + 2, k + 2))
            jacobian[:k, :k] = -(z.T * (p * (1 - p))) @ z
            jacobian[k, k] = -nt
            jacobian[k + 1, :k] = (weights * (changes - mc)) @ z
            jacobian[k + 1, k + 1] = -mass
            try:
                parameter_if = -np.linalg.solve(jacobian, scores.T).T
            except np.linalg.LinAlgError as exc:
                raise _PropensityFitError("IPW score Jacobian is singular") from exc
            contributions = parameter_if[:, k] - parameter_if[:, k + 1]
            # The unweighted moments above are finite, so this is a weighting breakdown.
            if not np.isfinite(mt - mc) or not np.isfinite(contributions).all():
                raise _PropensityFitError("Non-finite IPW moments or influence contributions")
            info.update(
                propensity_min=float(p.min()),
                propensity_max=float(p.max()),
                control_ess=float(mass**2 / (weights @ weights)),
            )
        effect = mt - mc
    return float(effect), contributions, info


def _lone_pair(
    target: np.ndarray,
    x: Optional[np.ndarray],
    cluster: Optional[str],
    labels: Optional[np.ndarray],
) -> Optional[LoneSide]:
    """The side of a pair whose variance is not identified, by the rule of CallawaySantAnna.

    That is a side in one cluster, or comparison units whose covariates fit one unit or
    cluster exactly (leverage 1). The comparison side goes first: it withholds more.
    A covariate direction below about 1e-7 of the spread of the covariates is not seen.
    """
    codes = None if labels is None else pd.factorize(labels)[0]
    level = "unit" if codes is None else f"{cluster!r} cluster"
    if codes is not None and _all_equal(codes[~target]):
        return LoneSide("comparison", level)
    if x is not None:
        leverage = max_regression_leverage(
            _standardise(x)[~target], None, None if codes is None else codes[~target]
        )
        if leverage >= _HC_LEVERAGE_THRESHOLD:
            return LoneSide("comparison", f"{level} in a direction of its covariates (leverage 1)")
    if codes is not None and _all_equal(codes[target]):
        return LoneSide("treated", f"{level} in a pair of dates that it uses")
    return None


def _all_equal(labels: np.ndarray) -> bool:
    return bool((labels == labels[0]).all())


class ChainedDiD(BaseEstimator):
    """Estimate chained ATT(g,t) from overlapping outcome observations.

    Uses normalised IPW comparisons, never-treated controls, PT-post and
    fixed identity-weighted GMM. Earlier trend differences remain free.
    Each used observation pair must preserve the joint distribution of
    covariates and actual outcome changes within its cohort. There is no
    correction for covariate-dependent attrition.

    Parameters
    ----------
    alpha : float, default=0.05
        Significance level for pointwise intervals and tests.
    cluster : str, False or None, default=None
        Unit-constant cluster column for one-way CR1 covariance. Without
        clustering (None or False), inference uses unit-level HC0 covariance.
    epv_threshold : float, default=10
        Flag a pair when its minority-arm count per predictor (excluding the
        intercept) is below this value. A fit warns once, summarising retained
        low-EPV pairs. See results.epv_diagnostics and the per-pair
        diagnostics. Low EPV alone does not exclude a pair.
    Notes
    -----
    Treatment is binary and absorbing with zero anticipation. Dates are
    integer-valued numbers; treatment dates must be stored dates with a
    preceding date. Never-treated
    units are marked 0 or +inf; 0 is refused when time labels go below 0.
    Reference cells (g, b), with b the stored date before g, have effect 0
    and NaN inference.
    No optimal GMM weighting, survey weights or simultaneous bands are offered.
    Pairs need at least 20 observed units per arm and control effective sample
    size at least 20. Failed propensity fits exclude the affected pair.
    Exclusions are recorded and may leave targets unsupported. Identity GMM
    ignores pair precision, so retained thin pairs can still reduce precision.
    A pair with one side in a single cluster withholds the inference of the
    cells and averages that use it. When a whole cohort lies in one cluster, an
    average keeps its standard error if another of its cohorts has two or more
    clusters; it then misses the variance of the single cluster.
    These safeguards do not establish general interval calibration.
    See Bellégo, Benatia and Dortet-Bernadet, doi:10.1016/j.jeconom.2024.105783.
    """

    def __init__(
        self,
        alpha: float = 0.05,
        cluster: ClusterArg = None,
        epv_threshold: float = 10,
    ) -> None:
        self.alpha: float = alpha
        self.cluster: ClusterArg = cluster
        self.epv_threshold: float = epv_threshold
        self.is_fitted_: bool = False
        self.results_: Optional[ChainedDiDResults] = None
        self._validate_parameters()

    def _validate_parameters(self) -> None:
        if isinstance(self.alpha, (bool, np.bool_)) or not isinstance(
            self.alpha, (int, float, np.integer, np.floating)
        ):
            raise ValueError("alpha must be a finite number between 0 and 1")
        if not (np.isfinite(float(self.alpha)) and 0 < float(self.alpha) < 1):
            raise ValueError("alpha must be a finite number between 0 and 1")
        validate_cluster(self.cluster)
        if (
            isinstance(self.epv_threshold, (bool, np.bool_))
            or not isinstance(self.epv_threshold, (int, float, np.integer, np.floating))
            or not np.isfinite(self.epv_threshold)
            or self.epv_threshold <= 0
        ):
            raise ValueError("epv_threshold must be a finite positive number")

    def fit(
        self,
        data: pd.DataFrame,
        outcome: str,
        unit: str,
        time: str,
        first_treat: str,
        covariates: Optional[List[str]] = None,
    ) -> ChainedDiDResults:
        """Fit all supported pairs without balancing or imputing the panel.

        Parameters
        ----------
        data : pandas.DataFrame
            Long panel. Missing outcomes (NaN, or ``pd.NA``/``None`` in a
            nullable or object column) and absent unit-date rows are
            unobserved. Every supplied unit remains in population accounting,
            including units with zero or one finite outcome. Infinity is
            invalid.
        outcome, unit, time, first_treat : str
            Column names. Cohort membership is supplied, never inferred from
            missing outcomes. Every treated date requires a preceding date.
            ``first_treat`` is 0 or +inf for never-treated units; use +inf
            when time labels go below 0.
        covariates : list of str or None
            Complete static numeric covariates, with an automatically added
            intercept. Omit for unconditional differences in mean changes.

        Returns
        -------
        ChainedDiDResults
            Canonical results with per-cell support and full joint covariance.

        Raises
        ------
        TypeError
            The outcome column is not numeric.
        ValueError
            Invalid data, unsupported timing, or non-finite outcome changes or
            outcome moments. A failed pair propensity fit excludes that pair
            instead of raising.
        """
        self.is_fitted_, self.results_ = False, None
        self._validate_parameters()
        # Missing outcomes are unobserved unit-dates here (documented IC-01/IC-03 exception).
        data = _input_boundary.check_inputs(
            data,
            owner="ChainedDiD",
            outcome=outcome,
            missing_outcome="unobserved",
            unit_time=(unit, time),
            labels=(time, first_treat),
            negative_cohorts=True,
            covariates=covariates,
        )
        covariates = [] if covariates is None else covariates
        if not isinstance(covariates, list) or any(not isinstance(c, str) for c in covariates):
            raise ValueError("covariates must be a list of column names")
        roles = [outcome, unit, time, first_treat] + covariates
        if any(not isinstance(c, str) for c in roles) or len(set(roles)) != len(roles):
            raise ValueError("Column roles and covariates must have distinct column names")
        if not isinstance(data, pd.DataFrame) or data.empty or not data.columns.is_unique:
            raise ValueError("data must be a non-empty DataFrame with unique columns")
        cluster = self.cluster if isinstance(self.cluster, str) else None
        required = roles + ([cluster] if cluster is not None else [])
        missing = [c for c in required if c not in data.columns]
        if missing:
            raise ValueError(f"Missing columns: {missing}")
        static = list(
            dict.fromkeys([first_treat] + covariates + ([cluster] if cluster is not None else []))
        )
        if data[[unit, time] + static].isna().any().any():
            raise ValueError("Unit, time, cohort, covariates and cluster metadata must be complete")
        if data.duplicated([unit, time]).any():
            raise ValueError("Duplicate unit-date rows are not allowed")
        for col in [time, first_treat] + covariates:
            if (
                not is_numeric_dtype(data[col])
                or is_complex_dtype(data[col])
                or is_bool_dtype(data[col])
            ):
                raise ValueError(f"Column {col!r} must contain finite numeric values")
            values = data[col].to_numpy(dtype=float)
            # +inf is the documented never-treated marker (IC-15); no other column takes it.
            allowed = np.isposinf(values) if col == first_treat else np.zeros(len(values), bool)
            if not (np.isfinite(values) | allowed).all():
                if col == first_treat:
                    raise ValueError(
                        f"Column {col!r} must contain finite numeric treatment dates, "
                        "or 0 or +inf for never-treated units"
                    )
                raise ValueError(f"Column {col!r} must contain finite numeric values")
        outcomes = data[outcome].to_numpy(dtype=float, na_value=np.nan)
        if np.isinf(outcomes).any():
            raise ValueError("Infinite outcomes are not allowed")
        grouped = data.groupby(unit, sort=False, observed=True)
        if (grouped[static].nunique(dropna=False) > 1).any().any():
            raise ValueError("Cohort, covariates and cluster must be constant within each unit")
        registry = grouped[static].first()
        times = sorted(data[time].unique().tolist())
        # 0 and +inf both mark never-treated units. Only cohort membership is normalised; the
        # caller's frame and any cluster column (which may be the same column) keep their
        # raw values.
        raw_cohorts = registry[first_treat].to_numpy()
        memberships = np.where(np.isposinf(raw_cohorts), 0, raw_cohorts)
        cohorts = sorted(set(memberships.tolist()))
        if 0 not in cohorts or len(cohorts) < 2:
            raise ValueError("At least one treated cohort and never-treated controls are required")
        cohorts.remove(0)
        if any(g not in times or g == times[0] for g in cohorts):
            raise ValueError("Each treatment date must be a stored date with a preceding date")
        y = (
            data.pivot(index=unit, columns=time, values=outcome)
            .reindex(index=registry.index, columns=times)
            .to_numpy(dtype=float, na_value=np.nan)
        )
        x = registry[covariates].to_numpy(dtype=float) if covariates else None
        n = len(registry)
        cells, influence, catalogue, link_info, ranks = {}, {}, [], [], {}
        excluded_links = []
        epv_diagnostics = {}
        controls = memberships == 0
        in_pair = np.zeros(y.shape, dtype=bool)  # the outcomes behind the estimates
        cluster_labels = None if cluster is None else registry[cluster].to_numpy()
        lone_cells: Dict[Any, LoneSide] = {}  # withheld with every average over them
        one_cluster_cells: Dict[Any, LoneSide] = {}  # averages with other cohorts keep an SE
        poor_overlap: Dict[Any, float] = {}  # cells that use a pair with poor overlap
        for g in cohorts:
            in_one_cluster = cluster_labels is not None and _all_equal(
                pd.factorize(cluster_labels[memberships == g])[0]
            )
            base = times.index(g) - 1
            columns = [j for j in range(len(times)) if j != base]
            rows, differences, pair_if, pair_lookup = [], [], [], {}
            pair_epv = []
            pair_lone: List[Optional[LoneSide]] = []
            lone_by_units: Dict[bytes, Optional[LoneSide]] = {}
            pair_outside: List[float] = []
            outside_by_units: Dict[bytes, float] = {}
            for s, t in combinations(range(len(times)), 2):
                observed = np.isfinite(y[:, s]) & np.isfinite(y[:, t])
                target = memberships == g
                nt = int((observed & target).sum())
                nc = int((observed & controls).sum())
                if min(nt, nc) < _MIN_PAIR_COUNT:
                    reason = (
                        "no_treated_observations"
                        if nt == 0
                        else ("no_control_observations" if nc == 0 else "insufficient_pair_count")
                    )
                    excluded_links.append(
                        {
                            "group": g,
                            "s": times[s],
                            "t": times[t],
                            "n_treated": nt,
                            "n_control": nc,
                            "reason": reason,
                        }
                    )
                    continue
                mask = observed & (target | controls)
                with np.errstate(over="ignore", invalid="ignore"):
                    delta = y[mask, t] - y[mask, s]
                if not np.isfinite(delta).all():
                    raise ValueError(
                        f"Non-finite outcome changes for cohort {g}, pair {times[s], times[t]}"
                    )
                epv = {}
                try:
                    estimate, q, info = _pair_ipw(
                        delta,
                        target[mask],
                        x[mask] if x is not None else None,
                        epv_threshold=self.epv_threshold,
                        epv_diagnostics_out=epv,
                    )
                except _PropensityFitError as exc:
                    excluded_links.append(
                        {
                            "group": g,
                            "s": times[s],
                            "t": times[t],
                            "n_treated": nt,
                            "n_control": nc,
                            "reason": "propensity_fit_failed",
                            "detail": str(exc),
                            "epv": epv,
                        }
                    )
                    continue
                # Equal weights at the boundary can round ESS just below 20.
                ess_tolerance = 8 * np.finfo(float).eps * _MIN_CONTROL_ESS
                if info["control_ess"] < _MIN_CONTROL_ESS - ess_tolerance:
                    excluded_links.append(
                        {
                            "group": g,
                            "s": times[s],
                            "t": times[t],
                            **info,
                            "reason": "insufficient_control_ess",
                            "epv": epv,
                        }
                    )
                    continue
                in_pair[mask, s] = in_pair[mask, t] = True
                row = np.zeros(len(columns))
                if s != base:
                    row[columns.index(s)] = -1
                if t != base:
                    row[columns.index(t)] = 1
                full_q = np.zeros(n)
                full_q[mask] = q
                pair_lookup[s, t] = len(rows)
                rows.append(row)
                if x is None and cluster_labels is None:
                    pair_lone.append(None)  # two sides of 20 or more units each
                    pair_outside.append(0.0)
                else:
                    units = np.packbits(mask).tobytes()
                    if units not in lone_by_units:
                        lone_by_units[units] = _lone_pair(
                            target[mask],
                            x[mask] if x is not None else None,
                            cluster,
                            None if cluster_labels is None else cluster_labels[mask],
                        )
                        outside_by_units[units] = (
                            share_outside_range(x[mask & target], x[mask & controls])
                            if x is not None
                            else 0.0
                        )
                    pair_lone.append(lone_by_units[units])
                    pair_outside.append(outside_by_units[units])
                differences.append(estimate)
                pair_if.append(full_q)
                pair_epv.append({"s": times[s], "t": times[t], **epv} if epv else None)
                catalogue.append((g, times[s], times[t]))
                link_info.append(
                    {"group": g, "s": times[s], "t": times[t], "att": estimate, **info, "epv": epv}
                )
            a = np.asarray(rows).reshape(-1, len(columns))
            d = np.asarray(differences)
            q = np.column_stack(pair_if) if pair_if else np.empty((n, 0))
            u, singular, vt = np.linalg.svd(a, full_matrices=False)
            cutoff = max(a.shape) * np.finfo(float).eps * (singular[0] if len(singular) else 0)
            keep = singular > cutoff
            basis = vt[keep]
            inverse = (basis.T / singular[keep]) @ u[:, keep].T
            ranks[g] = int(keep.sum())
            for t, label in enumerate(times):
                estimate, contribution, reason = np.nan, np.full(n, np.nan), "unsupported_target"
                loading = np.zeros(len(rows))
                if t == base:
                    estimate, contribution, reason = 0.0, np.zeros(n), None
                elif t < base:
                    k = pair_lookup.get((t, base))
                    if k is not None:
                        estimate, contribution, reason = -d[k], -q[:, k], None
                        loading[k] = -1
                    else:
                        reason = "unsupported_direct_pre_comparison"
                else:
                    contrast = np.zeros(len(columns))
                    contrast[columns.index(t)] = 1
                    residual = contrast - (contrast @ basis.T) @ basis
                    if np.linalg.norm(residual) <= 4 * max(a.shape) * np.finfo(float).eps:
                        loading = contrast @ inverse
                        estimate, contribution, reason = float(loading @ d), q @ loading, None
                contribution = contribution - contribution.mean()
                cells[g, label] = {
                    "effect": estimate,
                    "se": np.nan,
                    "t_stat": np.nan,
                    "p_value": np.nan,
                    "conf_int": (np.nan, np.nan),
                    "n_treated": int((memberships == g).sum()),
                    "n_control": int(controls.sum()),
                    "skip_reason": reason,
                }
                # SVD round-off must not invent dependencies on disconnected pairs.
                active = np.abs(loading) > 4 * max(a.shape) * np.finfo(float).eps
                used_epv = [diag for used, diag in zip(active, pair_epv) if used and diag]
                if reason is None and used_epv:
                    weakest = min(used_epv, key=lambda diag: diag["epv"])
                    epv_diagnostics[g, label] = {
                        **{key: weakest[key] for key in ("epv", "n_events", "k", "is_low")},
                        "pairs": used_epv,
                    }
                outside = max((s for used, s in zip(active, pair_outside) if used), default=0.0)
                if reason is None and is_poor_overlap(outside):
                    poor_overlap[g, label] = outside
                lone = [side for used, side in zip(active, pair_lone) if used and side]
                if in_one_cluster:
                    lone = [side for side in lone if side.side == "comparison"]
                if reason is None and lone:
                    lone_cells[g, label] = lone[0]
                    contribution = np.full(n, np.nan)
                elif reason is None and in_one_cluster and t != base:
                    one_cluster_cells[g, label] = LoneSide("treated", f"{cluster!r} cluster")
                influence[g, label] = contribution
        rejected = [row for row in excluded_links if row["reason"] not in _NO_OBSERVATION_REASONS]
        if rejected:
            reasons = Counter(row["reason"] for row in rejected)
            message = (
                f"ChainedDiD: {len(rejected)} pair(s) excluded ("
                + ", ".join(f"{reason}: {count}" for reason, count in sorted(reasons.items()))
                + "). Pairs need at least 20 observed units in each arm, control effective "
                "sample size at least 20 and a successful propensity fit. "
            )
            details = Counter(row["detail"] for row in rejected if "detail" in row)
            if details:
                detail, count = details.most_common(1)[0]
                message += (
                    f"Most frequent propensity failure ({count} pair(s)): {detail.rstrip('.')}. "
                )
            warnings.warn(
                message + "Inspect diagnostics['excluded_links'] for every reason. "
                "Some targets may be unsupported after exclusion.",
                UserWarning,
                stacklevel=2,
            )
        low_epv = [row for row in link_info if row["epv"].get("is_low")]
        if low_epv:
            # One summary for retained pairs only; excluded attempts keep their own records.
            weakest = min(low_epv, key=lambda row: row["epv"]["epv"])
            warnings.warn(
                "Low Events Per Variable (EPV) detected in propensity score estimation for "
                f"{len(low_epv)} of {len(link_info)} retained pair(s). Minimum EPV = "
                f"{weakest['epv']['epv']:.1f} (cohort g={weakest['group']}, pair "
                f"({weakest['s']}, {weakest['t']})); epv_threshold={self.epv_threshold:g}. "
                "Consider reducing the number of covariates. See results.epv_diagnostics "
                "and diagnostics['links'] for details.",
                UserWarning,
                stacklevel=2,
            )
        if poor_overlap:
            warnings.warn(
                poor_overlap_message(
                    "ChainedDiD",
                    [(f"({g}, {t})", share) for (g, t), share in poor_overlap.items()],
                    "A cell can combine several pairs of dates; the largest share among them "
                    "is given.",
                ),
                UserWarning,
                stacklevel=2,
            )
        kit = AggregationKit(
            bookkeeping={
                "unit_cohorts": memberships.copy(),
                "all_units": registry.index.to_numpy(copy=True),
                "clusters": registry[cluster].to_numpy(copy=True) if cluster is not None else None,
                "times": times,
                "cohorts": cohorts,
                "references": {g: times[times.index(g) - 1] for g in cohorts},
                "one_cluster_cells": frozenset(one_cluster_cells),
            },
            influence=influence,
            alpha=self.alpha,
            anticipation=0,
            cband=False,
        )
        result = ChainedDiDResults(
            cells,
            kit,
            {
                "catalogue": catalogue,
                "links": link_info,
                "excluded_links": excluded_links,
                "pair_support": {
                    "minimum_per_arm": _MIN_PAIR_COUNT,
                    "minimum_control_ess": _MIN_CONTROL_ESS,
                },
                "rank": ranks,
                "gmm_weighting": "identity",
                "selection": "none",
            },
            groups=cohorts,
            time_periods=times,
            # Observed outcomes only, so explicit-NaN and absent-row layouts agree.
            n_obs=int(np.isfinite(outcomes).sum()),
            cluster_name=cluster,
            n_clusters=registry[cluster].nunique() if cluster is not None else None,
            epv_diagnostics=epv_diagnostics or None,
            epv_threshold=self.epv_threshold,
        )
        covariance = result._covariance(result.influence_functions)
        withheld_cells = [k for k, key in enumerate(cells) if key in one_cluster_cells]
        covariance[withheld_cells, :] = covariance[:, withheld_cells] = np.nan
        result.vcov = covariance
        references = {(g, times[times.index(g) - 1]) for g in cohorts}
        for k, (key, cell) in enumerate(cells.items()):
            # A reference cell is 0 by construction and carries no inference (as CallawaySantAnna).
            cell["se"] = np.nan if key in references else float(np.sqrt(covariance[k, k]))
            cell["t_stat"], cell["p_value"], cell["conf_int"] = safe_inference(
                cell["effect"], cell["se"], self.alpha
            )
        result.att, *overall = result._overall()
        scale = kit.bookkeeping["outcome_scale"] = outcome_scale([y[in_pair]])
        screen = RoundingScreen(scale)
        result.se, result.t_stat, result.p_value, result.conf_int = screen.scalar(
            "overall", *overall
        )
        result._headline_se_withheld = bool(screen.withheld)
        at_rounding_level = set(screen.rows(cells, "cell"))
        positions = [k for k, key in enumerate(cells) if key in at_rounding_level]
        covariance[positions, :] = covariance[:, positions] = np.nan
        screen.warn("ChainedDiD", ("overall", "cell"))
        post = result._post_keys()
        # The overall ATT uses every post-treatment cell.
        lone_overall = next((lone_cells[key] for key in post if key in lone_cells), None)
        if lone_overall is None and post and set(post) <= set(one_cluster_cells):
            lone_overall = lone_average(
                {key: (one_cluster_cells[key].level, key[0]) for key in post}
            )
        withheld: Dict[Any, LoneSide] = {}
        if lone_overall is not None and np.isfinite(result.att):
            withheld["overall"] = lone_overall
            result._headline_se_withheld = True
            result._inference_withheld_reason = lone_overall.reason
        withheld.update({**one_cluster_cells, **lone_cells})
        advice = ONE_TREATED_UNIT if any(s.side == "treated" for s in withheld.values()) else ""
        if one_cluster_cells and {g for g, _ in cells} > {g for g, _ in one_cluster_cells}:
            advice += AVERAGES_THAT_KEEP_THEIR_SE
        if lone_cells:
            shown = ", ".join(f"ATT(g={g}, t={t})" for g, t in list(lone_cells)[:5])
            more = f" and {len(lone_cells) - 5} more" if len(lone_cells) > 5 else ""
            advice += f" Every average over {shown}{more} has no standard error either."
        names = {key: f"ATT(g={key[0]}, t={key[1]})" for key in withheld if key != "overall"}
        warn_lone_sides("ChainedDiD", withheld, {"overall": "the overall ATT", **names}, advice)
        self.results_, self.is_fitted_ = result, True
        return result
