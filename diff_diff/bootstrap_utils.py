"""
Shared bootstrap utilities for multiplier bootstrap inference.

Provides weight generation, percentile statistics (CI / p-value / per-effect
stats), and the percentile-override appliers shared across the estimator
bootstrap engines.
"""

import warnings
from typing import TYPE_CHECKING, Any, Dict, Iterator, List, Optional, Protocol, Sequence, Tuple

import numpy as np

from diff_diff._backend import HAS_RUST_BACKEND, _rust_bootstrap_weights
from diff_diff.utils import (
    ROUNDING_SE_RTOL,
    RoundingScreen,
    ScreenLabel,
    safe_inference_batch,
)

if TYPE_CHECKING:
    from diff_diff.survey import ResolvedSurveyDesign, _CopyLayout

__all__ = [
    "generate_bootstrap_weights",
    "generate_bootstrap_weights_batch",
    "generate_bootstrap_weights_batch_numpy",
    "generate_survey_multiplier_weights_batch",
    "apply_stratum_centering",
    "generate_rao_wu_weights",
    "generate_rao_wu_weights_batch",
    "compute_percentile_ci",
    "compute_bootstrap_pvalue",
    "compute_effect_bootstrap_stats",
    "compute_effect_bootstrap_stats_batch",
    "warn_bootstrap_failure_rate",
    "stratified_bootstrap_indices",
    "apply_bootstrap_event_study_overrides",
    "apply_bootstrap_group_overrides",
]

# Draws closer than this many standard deviations are tied. Measured on binary outcomes with
# up to 40 units: residue below 1e-12 standard deviations, other draws at least 5e-3 away.
_TIE_SE_RTOL = 1e-9


def stratified_bootstrap_indices(
    rng: np.random.Generator,
    n_control: int,
    n_treated: int,
    n_bootstrap: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate stratified bootstrap sample indices.

    Draws controls first, then treated, per replicate. A single ``rng``
    advances through all replicates so Python and Rust consumers share an
    identical bytestream under the same seed.

    Parameters
    ----------
    rng : np.random.Generator
        Seeded numpy generator. Consumed positionally; caller owns seeding.
    n_control : int
        Size of the control pool. Indices drawn in ``[0, n_control)``.
    n_treated : int
        Size of the treated pool. Indices drawn in ``[0, n_treated)``.
    n_bootstrap : int
        Number of bootstrap replicates.

    Returns
    -------
    (control_indices, treated_indices) : tuple of np.ndarray
        Shapes ``(n_bootstrap, n_control)`` and ``(n_bootstrap, n_treated)``,
        dtype ``int64``. Each row is one replicate's sample-with-replacement
        indices. Callers map these back to unit identities via their own pool.
    """
    control_idx = np.empty((n_bootstrap, n_control), dtype=np.int64)
    treated_idx = np.empty((n_bootstrap, n_treated), dtype=np.int64)
    for b in range(n_bootstrap):
        if n_control > 0:
            control_idx[b] = rng.choice(n_control, size=n_control, replace=True)
        if n_treated > 0:
            treated_idx[b] = rng.choice(n_treated, size=n_treated, replace=True)
    return control_idx, treated_idx


def warn_bootstrap_failure_rate(
    n_success: int,
    n_attempted: int,
    context: str,
    threshold: float = 0.05,
    stacklevel: int = 3,
) -> None:
    """Emit one proportional failure-rate warning after a replicate loop.

    Replaces the hard-coded ``< N successes`` pattern that lets high-failure
    runs (e.g. 11 of 200) pass silently. Does not emit when
    ``n_attempted == 0`` (callers handle that degenerate path explicitly);
    when ``n_success == 0`` and ``n_attempted > 0``, the warning fires
    describing the all-failed run.

    Parameters
    ----------
    n_success : int
        Number of replicates that produced a finite estimate.
    n_attempted : int
        Total replicates attempted (``self.n_bootstrap``).
    context : str
        Short label for the caller (e.g. ``"TROP global bootstrap"``).
    threshold : float, default=0.05
        Failure-rate threshold above which a warning is emitted. ``0.05``
        matches the existing SyntheticDiD bootstrap and placebo guards.
    stacklevel : int, default=3
        Passed to :func:`warnings.warn`.
    """
    if n_attempted <= 0 or n_success >= n_attempted:
        return
    failure_rate = 1.0 - (n_success / n_attempted)
    if failure_rate <= threshold:
        return
    warnings.warn(
        f"Only {n_success}/{n_attempted} bootstrap iterations succeeded in "
        f"{context} ({failure_rate:.1%} failure rate). "
        "Standard errors may be unreliable.",
        UserWarning,
        stacklevel=stacklevel,
    )


def generate_bootstrap_weights(
    n_units: int,
    weight_type: str,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Generate bootstrap weights for multiplier bootstrap.

    Parameters
    ----------
    n_units : int
        Number of units (clusters) to generate weights for.
    weight_type : str
        Type of weights: "rademacher", "mammen", or "webb".
    rng : np.random.Generator
        Random number generator.

    Returns
    -------
    np.ndarray
        Array of bootstrap weights with shape (n_units,).
    """
    if weight_type == "rademacher":
        return rng.choice([-1.0, 1.0], size=n_units)
    elif weight_type == "mammen":
        sqrt5 = np.sqrt(5)
        val1 = -(sqrt5 - 1) / 2
        val2 = (sqrt5 + 1) / 2
        p1 = (sqrt5 + 1) / (2 * sqrt5)
        return rng.choice([val1, val2], size=n_units, p=[p1, 1 - p1])
    elif weight_type == "webb":
        values = np.array(
            [
                -np.sqrt(3 / 2),
                -np.sqrt(2 / 2),
                -np.sqrt(1 / 2),
                np.sqrt(1 / 2),
                np.sqrt(2 / 2),
                np.sqrt(3 / 2),
            ]
        )
        return rng.choice(values, size=n_units)
    else:
        raise ValueError(
            f"weight_type must be 'rademacher', 'mammen', or 'webb', " f"got '{weight_type}'"
        )


def generate_bootstrap_weights_batch(
    n_bootstrap: int,
    n_units: int,
    weight_type: str,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Generate all bootstrap weights at once (vectorized).

    Uses Rust backend if available for parallel generation.

    Parameters
    ----------
    n_bootstrap : int
        Number of bootstrap iterations.
    n_units : int
        Number of units (clusters) to generate weights for.
    weight_type : str
        Type of weights: "rademacher", "mammen", or "webb".
    rng : np.random.Generator
        Random number generator.

    Returns
    -------
    np.ndarray
        Array of bootstrap weights with shape (n_bootstrap, n_units).
    """
    if HAS_RUST_BACKEND and _rust_bootstrap_weights is not None:
        seed = rng.integers(0, 2**63 - 1)
        return _rust_bootstrap_weights(n_bootstrap, n_units, weight_type, seed)
    return generate_bootstrap_weights_batch_numpy(n_bootstrap, n_units, weight_type, rng)


def generate_bootstrap_weights_batch_numpy(
    n_bootstrap: int,
    n_units: int,
    weight_type: str,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    NumPy fallback implementation of :func:`generate_bootstrap_weights_batch`.

    Parameters
    ----------
    n_bootstrap : int
        Number of bootstrap iterations.
    n_units : int
        Number of units (clusters) to generate weights for.
    weight_type : str
        Type of weights: "rademacher", "mammen", or "webb".
    rng : np.random.Generator
        Random number generator.

    Returns
    -------
    np.ndarray
        Array of bootstrap weights with shape (n_bootstrap, n_units).
    """
    if weight_type == "rademacher":
        return rng.choice([-1.0, 1.0], size=(n_bootstrap, n_units))
    elif weight_type == "mammen":
        sqrt5 = np.sqrt(5)
        val1 = -(sqrt5 - 1) / 2
        val2 = (sqrt5 + 1) / 2
        p1 = (sqrt5 + 1) / (2 * sqrt5)
        return rng.choice([val1, val2], size=(n_bootstrap, n_units), p=[p1, 1 - p1])
    elif weight_type == "webb":
        values = np.array(
            [
                -np.sqrt(3 / 2),
                -np.sqrt(2 / 2),
                -np.sqrt(1 / 2),
                np.sqrt(1 / 2),
                np.sqrt(2 / 2),
                np.sqrt(3 / 2),
            ]
        )
        return rng.choice(values, size=(n_bootstrap, n_units))
    else:
        raise ValueError(
            f"weight_type must be 'rademacher', 'mammen', or 'webb', " f"got '{weight_type}'"
        )


def compute_percentile_ci(
    boot_dist: np.ndarray,
    alpha: float,
) -> Tuple[float, float]:
    """
    Compute percentile confidence interval from bootstrap distribution.

    Parameters
    ----------
    boot_dist : np.ndarray
        Bootstrap distribution (1-D array).
    alpha : float
        Significance level (e.g., 0.05 for 95% CI).

    Returns
    -------
    tuple of float
        ``(lower, upper)`` confidence interval bounds.
    """
    lower = float(np.percentile(boot_dist, alpha / 2 * 100))
    upper = float(np.percentile(boot_dist, (1 - alpha / 2) * 100))
    return (lower, upper)


def _tie_tolerance(se: float, scale: Optional[float]) -> float:
    """How far a draw can be from the value it is compared with and still be tied with it.

    Two values that are equal in exact arithmetic differ by residue of either sign, whose
    size follows the draws (``se`` is their standard deviation) and the outcome they are
    computed from (``scale`` is its largest magnitude, if known).
    """
    return max(_TIE_SE_RTOL * se, ROUNDING_SE_RTOL * (scale or 0.0))


def _percentile_pvalue(effect: float, draws: np.ndarray, tol: float, n_valid: int) -> float:
    """Two-sided percentile p-value; draws within ``tol`` of zero count as zero."""
    below, above = np.mean(draws <= tol), np.mean(draws >= -tol)
    if abs(effect) <= tol:  # no side of its own: the same p-value for the negated outcome
        p_one_sided = min(below, above)
    else:
        p_one_sided = below if effect > 0 else above
    return float(max(min(2 * p_one_sided, 1.0), 1 / (n_valid + 1)))


def compute_bootstrap_pvalue(
    original_effect: float,
    boot_dist: np.ndarray,
    n_valid: Optional[int] = None,
    scale: Optional[float] = None,
) -> float:
    """
    Compute two-sided bootstrap p-value using the percentile method.

    A draw at zero counts, also when rounding has moved it to either side: draws within
    1e-9 standard deviations of the draws, or within 1e-12 of ``scale``, are at zero.

    Parameters
    ----------
    original_effect : float
        Original point estimate.
    boot_dist : np.ndarray
        Bootstrap distribution of the effect.
    n_valid : int, optional
        Number of valid bootstrap samples for p-value floor.
        If None, uses ``len(boot_dist)``.
    scale : float, optional
        Largest magnitude of the outcome, for estimates in its units.

    Returns
    -------
    float
        Two-sided bootstrap p-value.
    """
    boot_dist = np.asarray(boot_dist)
    finite = boot_dist[np.isfinite(boot_dist)]
    tol = _tie_tolerance(float(np.std(finite)) if finite.size else 0.0, scale)
    return _percentile_pvalue(
        original_effect, boot_dist, tol, n_valid if n_valid is not None else len(boot_dist)
    )


def compute_effect_bootstrap_stats(
    original_effect: float,
    boot_dist: np.ndarray,
    alpha: float = 0.05,
    context: str = "bootstrap distribution",
    screen: Optional[RoundingScreen] = None,
    label: ScreenLabel = ("overall", None),
    scale: Optional[float] = None,
) -> Tuple[float, Tuple[float, float], float]:
    """
    Compute bootstrap statistics for a single effect.

    Filters non-finite samples, returning NaN for all statistics if
    fewer than 50% of samples are valid.

    Parameters
    ----------
    original_effect : float
        Original point estimate.
    boot_dist : np.ndarray
        Bootstrap distribution of the effect.
    alpha : float, default=0.05
        Significance level.
    context : str, optional
        Description for warning messages.
    screen : RoundingScreen, optional
        Withholds a standard error at the rounding level of the outcome:
        all statistics are NaN and ``label`` is recorded on the screen,
        whose owner issues the warning.
    label : tuple, optional
        ``(kind, key)`` naming this effect on ``screen``.
    scale : float, optional
        Largest magnitude of the outcome, for the ties at zero of the
        p-value (see :func:`compute_bootstrap_pvalue`). Default: the scale
        of ``screen``.

    Returns
    -------
    se : float
        Bootstrap standard error.
    ci : tuple of float
        Percentile confidence interval.
    p_value : float
        Bootstrap p-value.
    """
    if not np.isfinite(original_effect):
        return np.nan, (np.nan, np.nan), np.nan

    finite_mask = np.isfinite(boot_dist)
    n_valid = np.sum(finite_mask)
    n_total = len(boot_dist)

    if n_valid < n_total:
        n_nonfinite = n_total - n_valid
        warnings.warn(
            f"Dropping {n_nonfinite}/{n_total} non-finite bootstrap samples "
            f"in {context}. Bootstrap estimates based on remaining valid samples.",
            RuntimeWarning,
            stacklevel=3,
        )

    if n_valid < n_total * 0.5:
        warnings.warn(
            f"Too few valid bootstrap samples ({n_valid}/{n_total}) in {context}. "
            "Returning NaN for SE/CI/p-value to signal invalid inference.",
            RuntimeWarning,
            stacklevel=3,
        )
        return np.nan, (np.nan, np.nan), np.nan

    valid_dist = boot_dist[finite_mask]
    se = float(np.std(valid_dist, ddof=1))

    # Guard: if SE is not finite or zero, all inference fields must be NaN.
    # An EXACTLY CONSTANT distribution is degenerate too, even when its
    # np.std comes back tiny-positive from mean-subtraction roundoff at a
    # non-zero constant level (e.g. census-FPC zero-weight draws leave every
    # replicate at the original effect): a t built on that roundoff SE would
    # be astronomically large and silently "significant".
    if not np.isfinite(se) or se <= 0 or float(valid_dist.max()) == float(valid_dist.min()):
        warnings.warn(
            f"Bootstrap SE is non-finite or zero (n_valid={n_valid}) in {context}. "
            "Returning NaN for SE/CI/p-value.",
            RuntimeWarning,
            stacklevel=3,
        )
        return np.nan, (np.nan, np.nan), np.nan

    if screen is not None and np.isnan(screen.se([se], [label])[0]):
        return np.nan, (np.nan, np.nan), np.nan

    ci = compute_percentile_ci(valid_dist, alpha)
    if scale is None and screen is not None:
        scale = screen.scale
    p_value = _percentile_pvalue(
        original_effect, valid_dist, _tie_tolerance(se, scale), len(valid_dist)
    )
    return se, ci, p_value


def compute_effect_bootstrap_stats_batch(
    original_effects: np.ndarray,
    bootstrap_matrix: np.ndarray,
    alpha: float = 0.05,
    screen: Optional[RoundingScreen] = None,
    labels: Optional[Sequence[ScreenLabel]] = None,
) -> tuple:
    """
    Batch-compute bootstrap statistics for multiple effects at once.

    Parameters
    ----------
    original_effects : np.ndarray
        Array of original point estimates, shape (n_effects,).
    bootstrap_matrix : np.ndarray
        Bootstrap distributions, shape (n_bootstrap, n_effects).
    alpha : float, default=0.05
        Significance level.
    screen : RoundingScreen, optional
        Withholds standard errors at the rounding level of the outcome, as
        in :func:`compute_effect_bootstrap_stats`.
    labels : sequence of tuple, optional
        One ``(kind, key)`` per effect; required with ``screen``.

    Returns
    -------
    ses : np.ndarray
        Bootstrap SEs for each effect.
    ci_lowers : np.ndarray
        Lower CI bounds for each effect.
    ci_uppers : np.ndarray
        Upper CI bounds for each effect.
    p_values : np.ndarray
        Bootstrap p-values for each effect.
    """
    if screen is not None and labels is None:
        raise ValueError("labels are required with screen")
    n_bootstrap, n_effects = bootstrap_matrix.shape
    ses = np.full(n_effects, np.nan)
    ci_lowers = np.full(n_effects, np.nan)
    ci_uppers = np.full(n_effects, np.nan)
    p_values = np.full(n_effects, np.nan)

    # Check for non-finite original effects
    valid_effects = np.isfinite(original_effects)
    if not np.any(valid_effects):
        return ses, ci_lowers, ci_uppers, p_values

    # Count valid bootstrap samples per effect
    finite_mask = np.isfinite(bootstrap_matrix)  # (n_bootstrap, n_effects)
    n_valid = finite_mask.sum(axis=0)  # (n_effects,)

    # Determine which effects have enough valid samples
    enough_valid = (n_valid >= n_bootstrap * 0.5) & valid_effects

    if not np.any(enough_valid):
        n_insufficient = int(np.sum(valid_effects))
        if n_insufficient > 0:
            warnings.warn(
                f"{n_insufficient} effect(s) had too few valid bootstrap samples (<50%). "
                "Returning NaN for SE/CI/p-value.",
                RuntimeWarning,
                stacklevel=2,
            )
        return ses, ci_lowers, ci_uppers, p_values

    # Warn about subset with insufficient samples
    n_insufficient = int(np.sum(valid_effects & ~enough_valid))
    if n_insufficient > 0:
        warnings.warn(
            f"{n_insufficient} effect(s) had too few valid bootstrap samples (<50%). "
            "Returning NaN for SE/CI/p-value.",
            RuntimeWarning,
            stacklevel=2,
        )

    # For effects with all-finite bootstraps (common case), use vectorized ops
    all_finite = (n_valid == n_bootstrap) & enough_valid
    if np.any(all_finite):
        idx = np.where(all_finite)[0]
        sub = bootstrap_matrix[:, idx]

        # Vectorized SE: std across bootstrap dimension
        batch_ses = np.std(sub, axis=0, ddof=1)

        # Vectorized percentile CI
        lower_pct = alpha / 2 * 100
        upper_pct = (1 - alpha / 2) * 100
        batch_ci = np.percentile(sub, [lower_pct, upper_pct], axis=0)

        # Vectorized p-values
        scale = screen.scale if screen is not None else None
        batch_p = np.array(
            [
                _percentile_pvalue(
                    original_effects[eff_idx],
                    sub[:, j],
                    _tie_tolerance(float(batch_ses[j]), scale),
                    n_bootstrap,
                )
                for j, eff_idx in enumerate(idx)
            ]
        )

        # Guard: SE must be positive and finite, and the distribution must
        # not be EXACTLY CONSTANT (a constant non-zero level can produce a
        # tiny-positive np.std from mean-subtraction roundoff - e.g.
        # census-FPC zero-weight draws - which would otherwise leak a
        # roundoff SE and an astronomically large t past the zero check).
        is_constant = sub.max(axis=0) == sub.min(axis=0)
        se_valid = np.isfinite(batch_ses) & (batch_ses > 0) & ~is_constant
        n_bad_se = int(np.sum(~se_valid))
        if n_bad_se > 0:
            warnings.warn(
                f"{n_bad_se} effect(s) had non-finite or zero bootstrap SE. "
                "Returning NaN for SE/CI/p-value.",
                RuntimeWarning,
                stacklevel=2,
            )
        if screen is not None and labels is not None:
            kept = np.flatnonzero(se_valid)
            screened = screen.se(batch_ses[kept], [labels[idx[i]] for i in kept])
            se_valid[kept] = ~np.isnan(screened)
        ses[idx[se_valid]] = batch_ses[se_valid]
        ci_lowers[idx[se_valid]] = batch_ci[0][se_valid]
        ci_uppers[idx[se_valid]] = batch_ci[1][se_valid]
        p_values[idx[se_valid]] = batch_p[se_valid]

    # Handle effects with some non-finite bootstraps (rare) via scalar fallback
    partial_valid = enough_valid & ~all_finite
    if np.any(partial_valid):
        for j in np.where(partial_valid)[0]:
            se, ci, pv = compute_effect_bootstrap_stats(
                original_effects[j],
                bootstrap_matrix[:, j],
                alpha=alpha,
                context=f"effect {j}",
                screen=screen,
                label=labels[j] if labels is not None else ("overall", None),
            )
            ses[j] = se
            ci_lowers[j] = ci[0]
            ci_uppers[j] = ci[1]
            p_values[j] = pv

    return ses, ci_lowers, ci_uppers, p_values


# ---------------------------------------------------------------------------
# Survey-aware bootstrap weight generators
# ---------------------------------------------------------------------------


def generate_survey_multiplier_weights_batch(
    n_bootstrap: int,
    resolved_survey: "ResolvedSurveyDesign",
    weight_type: str,
    rng: np.random.Generator,
    *,
    center_unstratified: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate PSU-level multiplier weights for survey-aware bootstrap.

    Raw iid multipliers are drawn per PSU (independently within each
    stratum) and then passed through :func:`_center_survey_multipliers`,
    which applies the ``sqrt(1 - f_h)`` FPC factor, centers the draws
    within each stratum and rescales them by ``sqrt(n_h / (n_h - 1))``.
    For PSU totals ``z`` the bootstrap variance of ``w @ z`` then equals
    the Taylor-linearization variance
    ``sum_{h: n_h >= 2} (1 - f_h) n_h/(n_h - 1) sum_j (z_hj - zbar_h)^2``
    exactly, plus ``sum_s (z_s - G)^2`` over ``lonely_psu="adjust"``
    singleton PSUs (``G`` the mean of all PSU totals; see below).
    Unstratified designs are one implicit stratum.

    Singleton strata follow ``lonely_psu``: ``"remove"`` / ``"certainty"``
    give them zero weight; ``"adjust"`` gives each singleton PSU its own
    multiplier (no FPC) and subtracts the mean singleton multiplier sum
    from every column, which reproduces the Taylor rule that centers a
    singleton PSU total at the grand mean of all PSU totals.

    Under frequency weights without a named PSU every copy of a row is a PSU.
    The multiplier of a row is then the mean of its copies' multipliers, and
    ``n_h`` counts copies (see :func:`iter_copy_multiplier_blocks`).

    Parameters
    ----------
    n_bootstrap : int
        Number of bootstrap iterations.
    resolved_survey : ResolvedSurveyDesign
        Resolved survey design.
    weight_type : str
        Multiplier distribution: ``"rademacher"``, ``"mammen"``, or ``"webb"``.
    rng : np.random.Generator
        Random number generator.
    center_unstratified : bool, default True
        When False, designs with neither strata nor FPC keep their raw
        draws (no centering, no ``n/(n-1)`` factor), so the bootstrap
        targets the uncentered meat ``sum_j z_j^2``. TwoStageDiD uses this
        to match its analytical GMM sandwich on those designs.

    Returns
    -------
    weights : np.ndarray
        Multiplier weights, shape ``(n_bootstrap, n_psu)``.
    psu_ids : np.ndarray
        Unique PSU identifiers aligned to columns of *weights*.
    """
    psu = resolved_survey.psu
    strata = resolved_survey.strata

    if getattr(resolved_survey, "psu_copies", None) is not None:
        psu_ids, blocks = iter_copy_multiplier_blocks(
            n_bootstrap,
            resolved_survey,
            weight_type,
            rng,
            block_size=max(n_bootstrap, 1),
            center_unstratified=center_unstratified,
        )
        # One block holds all draws (none without draws)
        weights = next((block for _, block in blocks), np.empty((0, len(psu_ids))))
        return weights, psu_ids

    if psu is None:
        # Each observation is its own PSU
        n_psu = len(resolved_survey.weights)
        psu_ids = np.arange(n_psu)
    else:
        psu_ids = np.unique(psu)
        n_psu = len(psu_ids)

    if strata is None:
        if n_psu < 2:
            # Single PSU — variance unidentified (matches compute_survey_vcov).
            # Return before any draw or FPC check.
            weights = np.zeros((n_bootstrap, n_psu), dtype=np.float64)
            return weights, psu_ids
        _unstratified_fpc_fraction(resolved_survey, n_psu)  # validate first
        raw = generate_bootstrap_weights_batch(n_bootstrap, n_psu, weight_type, rng)
    else:
        groups = _stratum_groups(_psu_strata(resolved_survey, psu_ids))
        # Validate every stratum's FPC before drawing, so an error leaves
        # the caller's RNG untouched.
        _stratified_fpc_fractions(resolved_survey, groups)
        raw = np.zeros((n_bootstrap, n_psu), dtype=np.float64)
        singleton_cols: list = []
        for _h, cols in groups:
            if len(cols) < 2:
                if resolved_survey.lonely_psu == "adjust":
                    singleton_cols.extend(cols.tolist())
                continue
            raw[:, cols] = generate_bootstrap_weights_batch_numpy(
                n_bootstrap, len(cols), weight_type, rng
            )
        if singleton_cols:
            raw[:, np.asarray(singleton_cols)] = generate_bootstrap_weights_batch_numpy(
                n_bootstrap, len(singleton_cols), weight_type, rng
            )

    weights = _center_survey_multipliers(
        raw,
        resolved_survey,
        psu_ids,
        center_unstratified=center_unstratified,
        overwrite_raw=True,
        _groups=groups if strata is not None else None,
    )
    return weights, psu_ids


def _sum_of_multipliers(
    copies: np.ndarray, weight_type: str, rng: np.random.Generator
) -> np.ndarray:
    """One draw, by PSU, of the sum of ``copies`` independent multipliers.

    The sum is drawn from its own distribution, so the cost does not grow with the
    number of copies. From ``2**53`` copies on, which float64 no longer counts one by
    one, it is a normal draw with the same variance.
    """
    many = copies > 2.0**53
    counts = np.where(many, 0.0, copies).astype(np.int64)
    if weight_type == "rademacher":
        total = 2.0 * rng.binomial(counts, 0.5) - counts
    elif weight_type == "mammen":
        # Two values sqrt(5) apart with mean 0: the lower one has probability p
        p = (np.sqrt(5) + 1) / (2 * np.sqrt(5))
        total = -np.sqrt(5) * (rng.binomial(counts, p) - counts * p)
    elif weight_type == "webb":
        values = np.sqrt([1.5, 1.0, 0.5])
        by_value = rng.multinomial(counts, np.full(6, 1 / 6))
        total = (by_value[..., :3] - by_value[..., 3:]) @ values
    else:
        raise ValueError(
            f"weight_type must be 'rademacher', 'mammen', or 'webb', got '{weight_type}'"
        )
    total = np.asarray(total, dtype=np.float64)
    if many.any():
        total[many] = np.sqrt(copies[many]) * rng.standard_normal(int(many.sum()))
    return total


def iter_copy_multiplier_blocks(
    n_bootstrap: int,
    resolved_survey: "ResolvedSurveyDesign",
    weight_type: str,
    rng: np.random.Generator,
    *,
    block_size: int,
    center_unstratified: bool = True,
) -> Tuple[np.ndarray, Iterator[Tuple[int, np.ndarray]]]:
    """Multipliers of PSUs that stand for several copies (``psu_copies``), by blocks of draws.

    With ``T_i`` the sum of the multipliers of the ``c_i`` copies of PSU ``i``, the PSU gets
    ``(T_i / c_i - sum_h T / n_h) sqrt((1 - f_h) n_h / (n_h - 1))``, the mean over its
    copies of what :func:`_center_survey_multipliers` gives each of them when the data are
    written out. ``n_h`` is the number of copies in the stratum. Lonely copies follow the
    same rules as lonely PSUs there.

    Draws are made one after the other, so they do not depend on ``block_size``. They come
    from NumPy on every backend. The design is checked before the first draw.
    """
    from diff_diff.survey import _copy_layout

    layout = _copy_layout(resolved_survey)
    copies, stratum, n_h = layout.copies, layout.psu_stratum, layout.n_h
    psu_ids = (
        np.arange(len(copies)) if resolved_survey.psu is None else np.unique(resolved_survey.psu)
    )
    present = copies > 0
    single = layout.single[stratum] & present
    drawn = np.where((n_h >= 2)[stratum] | single, copies, 0.0)
    factor = np.sqrt(layout.factor)
    raw = not center_unstratified and not layout.stratified and resolved_survey.fpc is None

    def one_draw() -> np.ndarray:
        total = _sum_of_multipliers(drawn, weight_type, rng)
        mean = total / np.where(present, copies, 1.0)
        if raw:
            return mean
        centre = np.bincount(stratum, weights=total, minlength=len(n_h)) / np.maximum(n_h, 1.0)
        out = (mean - centre[stratum]) * factor[stratum]
        if single.any():
            out[single] = total[single]
            out -= total[single].sum() / n_h.sum()
        out[~present] = 0.0
        return np.asarray(out)

    def blocks() -> Iterator[Tuple[int, np.ndarray]]:
        for start in range(0, n_bootstrap, block_size):
            rows = min(block_size, n_bootstrap - start)
            block = np.empty((rows, len(copies)), dtype=np.float64)
            for b in range(rows):
                block[b] = one_draw()
            yield start, block

    return psu_ids, blocks()


def _psu_strata(resolved_survey: "ResolvedSurveyDesign", psu_ids: np.ndarray) -> np.ndarray:
    """Stratum label of each PSU in ``psu_ids`` (requires ``strata``).

    PSUs are nested in strata by the ``SurveyDesign.resolve`` contract, so
    the stratum of a PSU's first unit is the PSU's stratum.
    """
    strata = np.asarray(resolved_survey.strata)
    n_psu = len(psu_ids)
    if resolved_survey.psu is None:
        # Each unit is its own PSU; psu_ids = arange(n_psu).
        return strata.copy()
    unit_psu = np.asarray(resolved_survey.psu)
    psu_ids = np.asarray(psu_ids)
    order = np.argsort(psu_ids, kind="stable")
    unit_cols = order[np.searchsorted(psu_ids[order], unit_psu)]
    cols, first_unit = np.unique(unit_cols, return_index=True)
    psu_stratum = np.empty(n_psu, dtype=strata.dtype)
    psu_stratum[cols] = strata[first_unit]
    return psu_stratum


def _stratum_groups(psu_stratum: np.ndarray) -> List[Tuple[Any, np.ndarray]]:
    """``(label, cols)`` per stratum, labels ascending, ``cols`` ascending.

    One stable sort instead of a full ``psu_stratum == h`` scan per stratum:
    the same groups, in the same order, as
    ``[(h, np.flatnonzero(psu_stratum == h)) for h in np.unique(psu_stratum)]``.
    """
    order = np.argsort(psu_stratum, kind="stable")
    labels, starts = np.unique(psu_stratum[order], return_index=True)
    bounds = list(starts[1:]) + [len(order)]
    return [(h, order[a:b]) for h, a, b in zip(labels, starts, bounds)]


def _unstratified_fpc_fraction(resolved_survey: "ResolvedSurveyDesign", n_psu: int) -> float:
    """Sampling fraction ``n / N`` of an unstratified design (0 without FPC)."""
    fpc = resolved_survey.fpc
    if fpc is None:
        return 0.0
    if fpc[0] < n_psu:
        raise ValueError(
            f"FPC ({fpc[0]}) is less than the number of PSUs "
            f"({n_psu}). FPC must be >= number of PSUs."
        )
    return float(n_psu / fpc[0])


def _stratified_fpc_fractions(
    resolved_survey: "ResolvedSurveyDesign", groups: List[Tuple[Any, np.ndarray]]
) -> Dict[Any, float]:
    """Sampling fraction ``n_h / N_h`` per stratum with 2+ PSUs (0 without FPC).

    Singleton strata get no FPC, matching the Taylor lonely-PSU rules.
    Raises the FPC ``ValueError`` when ``N_h < n_h``.
    """
    fractions: Dict[Any, float] = {}
    fpc = resolved_survey.fpc
    stratum_fpc: Dict[Any, Any] = {}
    if fpc is not None:
        # The FPC is constant within a stratum: read it at each stratum's
        # first unit (one pass, not one scan per stratum).
        labels, first = np.unique(np.asarray(resolved_survey.strata), return_index=True)
        stratum_fpc = dict(zip(labels, np.asarray(fpc)[first]))
    for h, cols in groups:
        n_h = len(cols)
        if n_h < 2:
            continue
        if fpc is None:
            fractions[h] = 0.0
            continue
        N_h = stratum_fpc[h]
        if N_h < n_h:
            raise ValueError(
                f"FPC ({N_h}) is less than the number of PSUs "
                f"({n_h}) in stratum {resolved_survey.stratum_label(h)}. "
                "FPC must be >= n_PSU."
            )
        fractions[h] = float(n_h / N_h)
    return fractions


def _center_survey_multipliers(
    raw: np.ndarray,
    resolved_survey: "ResolvedSurveyDesign",
    psu_ids: np.ndarray,
    *,
    center_unstratified: bool = True,
    overwrite_raw: bool = False,
    _groups: Optional[List[Tuple[Any, np.ndarray]]] = None,
) -> np.ndarray:
    """Turn raw iid PSU multipliers into design-calibrated multipliers.

    ``raw`` has shape ``(B, n_psu)``, columns aligned to ``psu_ids``, with
    mean-0 / variance-1 entries. Returns an array ``w`` (a new one, or
    ``raw`` itself transformed in place when ``overwrite_raw=True`` and
    ``raw`` is a writable float64 array) such that, for
    PSU totals ``z``, ``Var(w @ z)`` over the multiplier distribution
    equals the Taylor-linearization variance of ``z`` under the design
    (the formula in :func:`generate_survey_multiplier_weights_batch`).
    Steps, applied row by row (so draw-blocks can be transformed
    independently):

    1. FPC: stratum ``h`` (2+ PSUs) is multiplied by ``sqrt(1 - f_h)``,
       or zeroed when ``f_h >= 1``. Singleton strata get no FPC.
    2. ``lonely_psu="remove"`` / ``"certainty"`` singleton columns are
       zeroed.
    3. Within-stratum centering and ``sqrt(n_h / (n_h - 1))`` rescale via
       :func:`apply_stratum_centering`. Skipped when
       ``center_unstratified=False`` and the design has neither strata
       nor FPC.
    4. ``lonely_psu="adjust"``: subtract ``S / n_psu`` from every column,
       where ``S`` is the row's sum of singleton multipliers. Each
       singleton then contributes ``(z_s - G)^2``, with ``G`` the mean of
       all PSU totals, as in the Taylor rule.
    """
    if (
        overwrite_raw
        and isinstance(raw, np.ndarray)
        and raw.dtype == np.float64
        and raw.flags.writeable
    ):
        out = raw
    else:
        out = np.array(raw, dtype=np.float64, copy=True)
    n_psu = out.shape[1]

    if resolved_survey.strata is None:
        if n_psu < 2:
            return np.zeros_like(out)
        f = _unstratified_fpc_fraction(resolved_survey, n_psu)
        if f >= 1.0:
            out[:] = 0.0
        elif f > 0.0:
            out *= np.sqrt(1.0 - f)
        if center_unstratified or resolved_survey.fpc is not None:
            apply_stratum_centering(out, resolved_survey, psu_ids, psu_axis=1)
        return out

    groups = (
        _groups if _groups is not None else _stratum_groups(_psu_strata(resolved_survey, psu_ids))
    )
    fractions = _stratified_fpc_fractions(resolved_survey, groups)
    singleton_cols = []
    for h, cols in groups:
        if len(cols) < 2:
            singleton_cols.extend(cols.tolist())
            if resolved_survey.lonely_psu != "adjust":
                out[:, cols] = 0.0
            continue
        f_h = fractions[h]
        if f_h >= 1.0:
            out[:, cols] = 0.0
        elif f_h > 0.0:
            out[:, cols] *= np.sqrt(1.0 - f_h)

    _center_groups(out, groups, psu_axis=1)

    if resolved_survey.lonely_psu == "adjust" and singleton_cols:
        out -= out[:, np.asarray(singleton_cols)].sum(axis=1, keepdims=True) / n_psu
    return out


def _center_groups(tensor: np.ndarray, groups: List[Tuple[Any, np.ndarray]], psu_axis: int) -> None:
    """Within-stratum demean + ``sqrt(n_h / (n_h - 1))`` rescale, in place.

    One integer-index gather per stratum: extra memory is one stratum block,
    not the whole tensor. The gathered block has the layout of a boolean-mask
    gather, so its mean (and every result) is bit-identical to the
    per-stratum mask version. Singleton strata are skipped (the caller's
    lonely-PSU handling decides them; no ``sqrt(n_h / 0)``).
    """
    slc_list: list = [slice(None)] * tensor.ndim
    for _h, cols in groups:
        n_h = len(cols)
        if n_h < 2:
            continue
        slc_list[psu_axis] = cols
        slc = tuple(slc_list)
        block = tensor[slc]
        block -= block.mean(axis=psu_axis, keepdims=True)
        block *= np.sqrt(n_h / (n_h - 1))
        tensor[slc] = block


def apply_stratum_centering(
    tensor: np.ndarray,
    resolved_survey: "ResolvedSurveyDesign",
    psu_ids: np.ndarray,
    psu_axis: int = 0,
) -> np.ndarray:
    """Within-stratum demean + sqrt(n_h/(n_h-1)) Bessel rescale along the
    PSU axis of a tensor. Mutates ``tensor`` in place AND returns it.

    :func:`generate_survey_multiplier_weights_batch` applies this to its
    raw draws (PSU axis = 1 on the ``(n_bootstrap, n_psu)`` multiplier
    matrix, after the ``(1 - f_h)`` FPC factor), so every consumer of the
    shared generator receives centered multipliers. Because the
    multipliers enter linearly, centering them is equivalent to centering
    the PSU-aggregated influence tensor (PSU axis = 0 on a
    ``(n_psu, k)`` tensor) instead: ``center(W) @ Psi == W @ center(Psi)``
    up to floating-point reassociation.

    The combined correction makes ``Var_xi[xi @ Psi_psu]`` match the
    analytical Binder-TSL stratified target
    ``V = sum_h (1 - f_h) (n_h / (n_h - 1)) sum_j (psi_hj - psi_h_bar)²``
    exactly. See REGISTRY § Survey Data Support — "Survey-Aware
    Bootstrap" for the derivation.

    Parameters
    ----------
    tensor : np.ndarray
        Tensor with the PSU dimension on ``psu_axis``. Modified
        in-place.
    resolved_survey : ResolvedSurveyDesign
        Resolved survey design. Provides ``.psu`` (per-unit PSU IDs;
        may be None for the implicit-PSU case where each unit is its
        own PSU) and ``.strata`` (per-unit stratum labels; may be None
        for the single-implicit-stratum case).
    psu_ids : np.ndarray, shape ``(n_psu,)``
        Unique PSU identifiers aligned to the ``psu_axis`` of
        ``tensor``. Output of
        :func:`generate_survey_multiplier_weights_batch`.
    psu_axis : int, default 0
        Axis of ``tensor`` along which PSUs are indexed.

    Returns
    -------
    np.ndarray
        Same object as ``tensor`` (in-place mutation; returned for
        chaining). Singleton strata are skipped (no ``sqrt(n_h / 0)``);
        the caller's lonely-PSU handling decides their entries.

    Notes
    -----
    Under ``strata=None``, the correction is applied uniformly with a
    single implicit stratum (``n_h = n_psu``) — demean across all PSUs
    along ``psu_axis`` and rescale by ``sqrt(n_psu / (n_psu - 1))``.
    This is the standard small-sample correction for an iid cluster
    wild bootstrap (Wu 1986; Liu 1988).
    """
    n_psu = tensor.shape[psu_axis]

    if resolved_survey.strata is not None:
        psu_stratum = _psu_strata(resolved_survey, psu_ids)
        _center_groups(tensor, _stratum_groups(psu_stratum), psu_axis)
    else:
        # Single implicit stratum — demean across all PSUs along
        # psu_axis, rescale by sqrt(n_psu / (n_psu - 1)).
        if n_psu >= 2:
            tensor -= tensor.mean(axis=psu_axis, keepdims=True)
            tensor *= np.sqrt(n_psu / (n_psu - 1))

    return tensor


def _rao_wu_resamples(layout: "_CopyLayout") -> np.ndarray:
    """By stratum: whether the Rao-Wu bootstrap resamples its copies.

    Not in a census, nor a lonely copy, unless ``lonely_psu="adjust"`` has another one to
    pool it with.
    """
    pooled = layout.single if np.count_nonzero(layout.single) >= 2 else np.zeros(1, dtype=bool)
    return np.asarray(((layout.n_h >= 2) & (layout.fraction < 1)) | pooled)


def _rao_wu_copy_weights(
    resolved_survey: "ResolvedSurveyDesign", rng: np.random.Generator
) -> np.ndarray:
    """:func:`generate_rao_wu_weights` for PSUs that stand for several copies.

    ``n_h - 1`` of the stratum's ``n_h`` copies are drawn. The draws of a PSU's ``c`` copies
    add up to a multinomial count ``r``, and the copies' mean multiplier is the PSU's.
    """
    from diff_diff.survey import _copy_layout

    layout = _copy_layout(resolved_survey)
    copies, n_h = layout.copies, layout.n_h
    # Beyond this, rounding in the multinomial's probabilities loses the rare PSUs.
    if n_h.max(initial=0.0) > 2.0**40:
        raise ValueError(
            "The frequency weights of a stratum add up to more than the bootstrap can draw "
            f"({n_h.max():.3g}). Use n_bootstrap=0."
        )
    multiplier = np.ones(len(copies))
    resampled = _rao_wu_resamples(layout)
    order = np.argsort(layout.psu_stratum, kind="stable")
    ends = np.cumsum(np.bincount(layout.psu_stratum, minlength=len(n_h)))
    for h in np.flatnonzero(resampled & ~layout.single):
        psus = order[ends[h - 1] if h else 0 : ends[h]]
        psus = psus[copies[psus] > 0]
        f_h = layout.fraction[h]
        # 1 - sqrt(1 - f) without cancellation
        offset = f_h / (1.0 + np.sqrt(1.0 - f_h))
        drawn = rng.multinomial(int(n_h[h]) - 1, copies[psus] / n_h[h])
        ratio = n_h[h] / (n_h[h] - 1)
        multiplier[psus] = offset + (1.0 - offset) * ratio * (drawn / copies[psus])
    lonely = np.flatnonzero(layout.single[layout.psu_stratum] & (copies > 0))
    if len(lonely) >= 2:
        m = len(lonely) - 1  # no FPC for pooled singletons
        multiplier[lonely] = len(lonely) / m * rng.multinomial(m, np.full(m + 1, 1 / (m + 1)))
    elif len(lonely) == 1:
        _warn_single_adjusted_psu(stacklevel=4)
    return np.asarray(resolved_survey.weights * multiplier[layout.psu_codes])


def _warn_single_adjusted_psu(stacklevel: int) -> None:
    warnings.warn(
        "lonely_psu='adjust' with only 1 singleton stratum in "
        "bootstrap: singleton PSU contributes zero variance "
        "(same as 'remove'). At least 2 singleton strata are "
        "needed for pooled pseudo-stratum bootstrap.",
        UserWarning,
        stacklevel=stacklevel,
    )


def generate_rao_wu_weights(
    resolved_survey: "ResolvedSurveyDesign",
    rng: np.random.Generator,
) -> np.ndarray:
    """Generate one set of Rao-Wu rescaled observation weights.

    Within each stratum *h* with *n_h* PSUs, draw ``m_h = n_h - 1`` PSUs with
    replacement and multiply the weights of PSU *i* by
    ``1 - lambda_h + lambda_h * (n_h / m_h) * r_hi``, where ``r_hi`` is the
    number of times PSU *i* is drawn and ``lambda_h = sqrt(1 - f_h)`` with a
    finite population correction (``f_h = n_h / N_h``), ``1`` without. Without
    the correction this is Eq. 3.4 of Rao, Wu & Yue (1992), which rescales the
    weights where Rao & Wu (1988) rescale the data values. Eq. 3.4 has no
    finite population correction; the factor ``sqrt(1 - f_h)`` is that of
    Rao & Wu (1984, Eq. 4.1) for sampling without replacement.

    For a linear estimator the bootstrap variance is then
    ``lambda_h**2 * (n_h / m_h) * sum_i (z_hi - zbar_h)**2``, which equals the
    first-stage (between-PSU) variance estimator for PSUs drawn by simple
    random sampling without replacement within strata,
    ``(1 - f_h) * n_h / (n_h - 1) * sum_i (z_hi - zbar_h)**2`` (``z_hi`` the
    weighted PSU totals), the form the library's Taylor variance uses. The
    expected weight is the original weight, and with ``0 < f_h < 1`` no PSU
    gets weight zero. A census stratum (``f_h = 1``) keeps its weights, so,
    as in the Taylor variance, it adds no variance even when units are
    subsampled within its PSUs; unequal-probability PSU selection is not
    modelled beyond the weights. Checked by this derivation and by
    simulation against the analytical variance.

    For ``lonely_psu="adjust"``, singleton PSUs are pooled into a combined
    pseudo-stratum and resampled together (no FPC scaling on pooled group).

    Under frequency weights without a named PSU the copies of each row are the
    PSUs: ``n_h`` counts copies and ``r_hi / c_hi``, the draws per copy, takes the
    place of ``r_hi``.

    Parameters
    ----------
    resolved_survey : ResolvedSurveyDesign
        Resolved survey design.
    rng : np.random.Generator
        Random number generator.

    Returns
    -------
    np.ndarray
        Rescaled observation weights, shape ``(n_obs,)``.
    """
    if getattr(resolved_survey, "psu_copies", None) is not None:
        return _rao_wu_copy_weights(resolved_survey, rng)

    n_obs = len(resolved_survey.weights)
    base_weights = resolved_survey.weights
    psu = resolved_survey.psu
    strata = resolved_survey.strata

    _lonely_psu_rw = resolved_survey.lonely_psu

    rescaled = np.zeros(n_obs, dtype=np.float64)

    if psu is None:
        obs_psu = np.arange(n_obs)
    else:
        obs_psu = psu

    if strata is None:
        strata_masks = [np.ones(n_obs, dtype=bool)]
    else:
        unique_strata = np.unique(strata)
        strata_masks = [strata == h for h in unique_strata]

    # Collect singleton PSUs for "adjust" pooling
    _singleton_info = []  # list of (mask_h, unique_psu_h) tuples

    for mask_h in strata_masks:
        psu_h = obs_psu[mask_h]
        unique_psu_h = np.unique(psu_h)
        n_h = len(unique_psu_h)

        if n_h < 2:
            if _lonely_psu_rw == "adjust":
                _singleton_info.append((mask_h, unique_psu_h))
            else:
                # remove / certainty — keep original weights (zero variance)
                rescaled[mask_h] = base_weights[mask_h]
            continue

        # Compute resample size
        if resolved_survey.fpc is not None:
            N_h = resolved_survey.fpc[mask_h][0]
            if N_h < n_h:
                raise ValueError(
                    f"FPC ({N_h}) is less than the number of PSUs "
                    f"({n_h}). FPC must be >= number of PSUs."
                )
            f_h = n_h / N_h
            if f_h >= 1.0:
                # Census stratum — keep original weights (zero variance)
                rescaled[mask_h] = base_weights[mask_h]
                continue
            # 1 - sqrt(1 - f) written without cancellation, so it stays positive
            # for a tiny sampling fraction
            offset_h = f_h / (1.0 + np.sqrt(1.0 - f_h))
        else:
            offset_h = 0.0
        lam_h = 1.0 - offset_h
        m_h = n_h - 1

        # Draw m_h PSUs with replacement
        drawn_indices = rng.choice(n_h, size=m_h, replace=True)
        counts = np.bincount(drawn_indices, minlength=n_h)

        # Rescale factor per PSU: 1 - lambda_h + lambda_h * (n_h / m_h) * r_hi
        scale_per_psu = offset_h + lam_h * (n_h / m_h) * counts.astype(np.float64)

        # Map PSU → local index for vectorized application
        psu_to_local = {int(p): i for i, p in enumerate(unique_psu_h)}
        obs_in_h = np.where(mask_h)[0]
        local_indices = np.array([psu_to_local[int(obs_psu[idx])] for idx in obs_in_h])
        rescaled[obs_in_h] = base_weights[obs_in_h] * scale_per_psu[local_indices]

    # Pool singleton PSUs into a pseudo-stratum for "adjust"
    if _singleton_info:
        # Combine all singleton PSUs into one group
        pooled_psus = np.concatenate([p for _, p in _singleton_info])
        n_pooled = len(pooled_psus)

        if n_pooled >= 2:
            m_pooled = n_pooled - 1  # No FPC for pooled singletons
            drawn = rng.choice(n_pooled, size=m_pooled, replace=True)
            counts = np.bincount(drawn, minlength=n_pooled)
            scale_per_psu = (n_pooled / m_pooled) * counts.astype(np.float64)

            # Build PSU → scale mapping and apply
            psu_scale_map = {int(pooled_psus[i]): scale_per_psu[i] for i in range(n_pooled)}
            for mask_h, _ in _singleton_info:
                obs_in_h = np.where(mask_h)[0]
                for idx in obs_in_h:
                    p = int(obs_psu[idx])
                    rescaled[idx] = base_weights[idx] * psu_scale_map.get(p, 1.0)
        else:
            # Single singleton — cannot pool, keep base weights (library-specific
            # fallback; bootstrap adjust with one singleton = remove).
            _warn_single_adjusted_psu(stacklevel=3)
            for mask_h, _ in _singleton_info:
                rescaled[mask_h] = base_weights[mask_h]

    return rescaled


def generate_rao_wu_weights_batch(
    n_bootstrap: int,
    resolved_survey: "ResolvedSurveyDesign",
    rng: np.random.Generator,
) -> np.ndarray:
    """Generate multiple sets of Rao-Wu rescaled weights.

    Parameters
    ----------
    n_bootstrap : int
        Number of bootstrap iterations.
    resolved_survey : ResolvedSurveyDesign
        Resolved survey design.
    rng : np.random.Generator
        Random number generator.

    Returns
    -------
    np.ndarray
        Rescaled weights, shape ``(n_bootstrap, n_obs)``.
    """
    n_obs = len(resolved_survey.weights)
    result = np.empty((n_bootstrap, n_obs), dtype=np.float64)
    for b in range(n_bootstrap):
        result[b] = generate_rao_wu_weights(resolved_survey, rng)
    return result


# =============================================================================
# Bootstrap override helpers (shared by fit and the post-fit replay)
# =============================================================================
# Extracted verbatim from CallawaySantAnna.fit()'s inline blocks (and adopted
# by EfficientDiD's fit/replay) so the post-fit aggregate() replay applies
# EXACTLY the same percentile overrides the fit-time path applies — one
# implementation, no twin drift. (The staggered DDD engine behind
# TripleDifference keeps its OWN copy of the group replacement loop; unifying it is sequenced
# with the M-014 container port.) Note on warning attribution: when the
# engines run under the post-fit replay their fit-tuned stacklevels resolve
# into library frames rather than the user's aggregate() call — accepted as
# cosmetic (recorded decision).


class _BootstrapOverrideSource(Protocol):
    """Structural contract for bootstrap containers the appliers consume.

    Both ``CSBootstrapResults`` and ``EDiDBootstrapResults`` satisfy it by
    field name; a Protocol keeps this module free of estimator imports.
    """

    event_study_ses: Optional[Dict[Any, float]]
    event_study_cis: Optional[Dict[Any, Tuple[float, float]]]
    event_study_p_values: Optional[Dict[Any, float]]
    group_effect_ses: Optional[Dict[Any, float]]
    group_effect_cis: Optional[Dict[Any, Tuple[float, float]]]
    group_effect_p_values: Optional[Dict[Any, float]]


def apply_bootstrap_event_study_overrides(
    event_study_effects: Optional[Dict[int, Dict[str, Any]]],
    bootstrap_results: _BootstrapOverrideSource,
    alpha: float,
) -> None:
    """Overwrite per-event-time se/CI/p with percentile-bootstrap values.

    Mutates ``event_study_effects`` in place; t is recomputed from the
    percentile SE via ``safe_inference_batch``. No-op when either side has
    no event-study surface.
    """
    if (
        event_study_effects is not None
        and bootstrap_results.event_study_ses is not None
        and bootstrap_results.event_study_cis is not None
        and bootstrap_results.event_study_p_values is not None
    ):
        es_keys = [e for e in event_study_effects if e in bootstrap_results.event_study_ses]
        if es_keys:
            es_effects_arr = np.array([float(event_study_effects[e]["effect"]) for e in es_keys])
            es_ses_arr = np.array([float(bootstrap_results.event_study_ses[e]) for e in es_keys])
            es_t_stats, _, _, _ = safe_inference_batch(es_effects_arr, es_ses_arr, alpha=alpha)
            for idx, e in enumerate(es_keys):
                event_study_effects[e]["se"] = bootstrap_results.event_study_ses[e]
                event_study_effects[e]["conf_int"] = bootstrap_results.event_study_cis[e]
                event_study_effects[e]["p_value"] = bootstrap_results.event_study_p_values[e]
                event_study_effects[e]["t_stat"] = float(es_t_stats[idx])


def apply_bootstrap_group_overrides(
    group_effects: Optional[Dict[Any, Dict[str, Any]]],
    bootstrap_results: _BootstrapOverrideSource,
    alpha: float,
) -> None:
    """Overwrite per-group se/CI/p with percentile-bootstrap values.

    Mutates ``group_effects`` in place and clears each row's ``df_used``
    (the percentile inference never used the analytical df, so keeping it
    would claim a t-reference that governed nothing). No-op when either
    side has no group surface.
    """
    if (
        group_effects is not None
        and bootstrap_results.group_effect_ses is not None
        and bootstrap_results.group_effect_cis is not None
        and bootstrap_results.group_effect_p_values is not None
    ):
        grp_keys = [g for g in group_effects if g in bootstrap_results.group_effect_ses]
        if grp_keys:
            grp_effects_arr = np.array([float(group_effects[g]["effect"]) for g in grp_keys])
            grp_ses_arr = np.array([float(bootstrap_results.group_effect_ses[g]) for g in grp_keys])
            grp_t_stats, _, _, _ = safe_inference_batch(grp_effects_arr, grp_ses_arr, alpha=alpha)
            for idx, g in enumerate(grp_keys):
                group_effects[g]["se"] = bootstrap_results.group_effect_ses[g]
                group_effects[g]["conf_int"] = bootstrap_results.group_effect_cis[g]
                group_effects[g]["p_value"] = bootstrap_results.group_effect_p_values[g]
                group_effects[g]["t_stat"] = float(grp_t_stats[idx])
                # Same clearing rule the ES df provenance follows: these
                # se/p/CI are now percentile-bootstrap values that never used
                # the analytical df, so keeping df_used would claim a
                # t-reference that governed nothing.
                group_effects[g]["df_used"] = None
