"""
Pre-trends power analysis for difference-in-differences designs.

This module implements the power analysis framework from Roth (2022) for assessing
the informativeness of pre-trends tests. It answers the question: "If my pre-trends
test passed, what violations would I have been able to detect?"

Key concepts:
- **Minimum Detectable Violation (MDV)**: The smallest pre-trends violation that
  would be detected with given power (e.g., 80%).
- **Power of Pre-Trends Test**: Probability of rejecting parallel trends given
  a specific violation pattern.
- **Relationship to HonestDiD**: If MDV is large relative to your estimated effect,
  a passing pre-trends test provides limited reassurance.

References
----------
Roth, J. (2022). Pretest with Caution: Event-Study Estimates after Testing for
    Parallel Trends. American Economic Review: Insights, 4(3), 305-322.
    https://doi.org/10.1257/aeri.20210236

See Also
--------
https://github.com/jonathandroth/pretrends - R package implementation
diff_diff.honest_did - Sensitivity analysis for parallel trends violations
"""

import datetime
import inspect
import warnings
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Literal, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import optimize, stats

from diff_diff._base import BaseEstimator
from diff_diff.fit_ledger import _user_helper
from diff_diff.results_base import (
    Diagnostic,
    _calendar_order,
    _resolve_scalar_df_survey,
    _validate_vcov_subblock,
)

# Absolute error tolerance requested from scipy.stats.multivariate_normal.cdf
# (randomized Genz QMC integration). SciPy >= 1.16 accepts ``rng``, so the
# integration is seeded there and repeated calls agree; older releases cannot
# be seeded and NIS power moves by about the requested error between calls.
_NIS_CDF_ABSEPS = 1e-5
# Shortfall of power below the target that PreTrendsPowerResults.power_adequate
# attributes to integration error when the tested violation is at least the
# MDV. Well above the error measured at the MDV on unseeded releases (1.2e-5).
_ADEQUACY_BAND = 1e-3
_MVN_CDF_SUPPORTS_RNG = "rng" in inspect.signature(stats.multivariate_normal.cdf).parameters
# Smallest eigenvalue of the pre-period CORRELATION matrix below which the Wald
# pretest is refused as numerically singular. Below it, inverting the covariance
# amplifies rounding error by more than 1/sqrt(eps). A cluster-robust covariance
# with fewer clusters than tested coefficients has eigenvalues of order 1e-13 here;
# full-rank fits with 12 clusters and 9 coefficients sit at 6.6e-4.
_WALD_CORR_EIG_TOL = float(np.sqrt(np.finfo(float).eps))
_WALD_CORR_SYM_ATOL = 1e-10


def _wald_inspect(vcov: np.ndarray) -> Tuple[Optional[np.ndarray], Optional[int], Optional[str]]:
    """Classify a pre-period covariance for the Wald pretest.

    Returns ``(precision, rank, problem)``. ``precision`` is
    ``np.linalg.inv(vcov)`` when the covariance is usable, else ``None``.
    ``problem`` is ``None`` for a usable covariance, a short description of
    the defect for an invalid one (``rank`` is then ``None``), or
    ``"singular"`` for a numerically singular one (``rank`` is then the number
    of correlation eigenvalues at or above ``_WALD_CORR_EIG_TOL``).
    """
    V = np.asarray(vcov, dtype=float)
    k = V.shape[0]
    if not np.all(np.isfinite(V)):
        return None, None, "non-finite entries"
    diag = np.diag(V)
    if np.any(diag <= 0):
        return None, None, "a non-positive variance"
    # Divide by the two standard deviations in turn: the outer product of
    # reciprocals overflows for variances near the float64 limits.
    sd = np.sqrt(diag)
    corr = V / sd[:, None] / sd[None, :]
    if not np.all(np.isfinite(corr)):
        return None, None, "non-finite entries"
    if not np.allclose(corr, corr.T, rtol=0.0, atol=_WALD_CORR_SYM_ATOL):
        return None, None, "an asymmetric correlation matrix"
    eig = np.linalg.eigvalsh(0.5 * (corr + corr.T))
    rank = int(np.sum(eig >= _WALD_CORR_EIG_TOL))
    if rank < k:
        return None, rank, "singular"
    precision = np.linalg.inv(V)
    if not np.all(np.isfinite(precision)):
        # Well-conditioned, but the inverse is not representable in float64
        # (variances near 1e-308): refuse rather than report MDV 0.
        return None, None, "variances too small to invert in double precision (rescale the outcome)"
    return precision, k, None


def _wald_precision(vcov: np.ndarray) -> Tuple[Optional[np.ndarray], Optional[int]]:
    """Inverse of a pre-period covariance for the Wald pretest, or a refusal.

    Returns ``(np.linalg.inv(vcov), K)`` for a usable covariance. Returns
    ``(None, None)`` when the covariance is invalid (a non-finite entry, a
    non-positive variance, or a correlation matrix that is not symmetric to
    ``1e-10``), and ``(None, r)`` when it is numerically singular: the smallest
    eigenvalue of the correlation matrix ``D^-1/2 V D^-1/2`` is below
    ``_WALD_CORR_EIG_TOL`` (``sqrt(eps)``), with ``r`` the number of
    eigenvalues at or above it. The check runs on the correlation matrix, so
    it does not depend on the units of the outcome or of any one coefficient.
    """
    precision, rank, _ = _wald_inspect(vcov)
    return precision, rank


def _wald_refusal_reason(vcov: Any) -> Optional[str]:
    """Plain-English reason the Wald pretest is undefined on ``vcov``, or None."""
    if vcov is None:
        return None
    V = np.asarray(vcov, dtype=float)
    if V.ndim != 2 or V.shape[0] != V.shape[1] or V.shape[0] == 0:
        return None
    _, rank, problem = _wald_inspect(V)
    if problem is None:
        return None
    k = V.shape[0]
    if problem == "singular":
        return (
            f"the covariance of the {k} tested pre-period coefficients is numerically "
            f"singular (rank {rank} of {k} at the tolerance; fewer clusters than tested "
            "coefficients, or collinear coefficients)"
        )
    return f"the pre-period covariance has {problem}"


def _warn_wald_refusal(vcov: Any) -> Optional[str]:
    """Emit the Wald-refusal ``UserWarning`` when ``vcov`` is refused."""
    reason = _wald_refusal_reason(vcov)
    if reason is not None:
        warnings.warn(
            f"Wald pre-trends test is undefined: {reason}; MDV and power are NaN. "
            "Test fewer pre-periods (pre_periods=), use more clusters, or use "
            "pretest_form='nis'.",
            UserWarning,
            stacklevel=3,
        )
    return reason


def _two_sided_z(alpha: float) -> float:
    """Two-sided normal critical value ``z`` with ``2 * Phi(-z) = alpha``.

    ``norm.isf(alpha / 2)`` is finite for every ``alpha`` in the float64
    normal range, unlike ``norm.ppf(1 - alpha / 2)``, which is ``inf`` once
    ``1 - alpha / 2`` rounds to 1 (``alpha`` below about ``1e-16``).
    """
    return float(stats.norm.isf(float(alpha) / 2.0))


def _wald_power_from_nc(nc: float, critical_value: float, df: int, alpha: float) -> float:
    """Power of the Wald pretest at noncentrality ``nc``.

    ``alpha`` exactly at ``nc == 0`` (the test's size). Otherwise the
    noncentral chi-squared survival function at the critical value; SciPy
    returns NaN there for very large ``nc`` (about ``1e20`` and above), where
    the power is 1 to double precision, so a non-finite value with
    ``nc > critical_value`` is reported as 1. NaN otherwise.
    """
    if np.isnan(nc):
        return float("nan")
    if nc == 0:
        return float(alpha)
    if nc == np.inf:
        return 1.0
    # Far beyond the cutoff the acceptance probability is below float64
    # resolution, so power is 1. Return before SciPy: SciPy 1.10 aborts the
    # process (boost rounding error) at noncentrality about 4.3e9 and above,
    # and later releases return NaN from about 1e20. The noncentral
    # chi-squared is approximately normal there with mean df + nc and
    # variance 2 (df + 2 nc); its lower tail is lighter than the normal's, so
    # 40 standard deviations leave an acceptance probability far below 1e-300.
    # The standard deviation sqrt(2 (df + 2 nc)) is written as
    # 2 sqrt(nc + df / 2) so it does not overflow for nc near the float64 limit.
    if (df + nc - critical_value) > 80.0 * np.sqrt(nc + 0.5 * df):
        return 1.0
    power = float(stats.ncx2.sf(critical_value, df=df, nc=nc))
    if not np.isfinite(power):
        return 1.0 if nc > critical_value else float("nan")
    return power


def _compute_nis_acceptance_prob(
    M: float,
    weights: np.ndarray,
    vcov: np.ndarray,
    z_alpha: float,
) -> float:
    """
    Compute the NIS box acceptance probability ``P(β̂_pre ∈ B_NIS(Σ))``.

    Used by both ``PreTrendsPower._compute_power_nis`` and
    ``PreTrendsPowerResults.power_at()`` to avoid code duplication and
    centralize the analytical-or-MC fallback path.

    Returns
    -------
    accept_prob : float
        Acceptance probability in [0, 1]. Always finite — falls back to
        Monte Carlo (N=20000) if the analytical scipy MVN CDF raises OR
        returns a non-finite value (e.g., on numerically degenerate Σ).
    """
    sigma = np.sqrt(np.maximum(np.diag(vcov), 0))
    delta = M * weights
    upper = z_alpha * sigma - delta
    lower = -z_alpha * sigma - delta

    accept_prob: float
    try:
        if _MVN_CDF_SUPPORTS_RNG:
            accept_prob = float(
                stats.multivariate_normal.cdf(
                    upper,
                    lower_limit=lower,
                    mean=np.zeros(len(weights)),
                    cov=vcov,
                    allow_singular=True,
                    abseps=_NIS_CDF_ABSEPS,
                    rng=np.random.default_rng(0),
                )
            )
        else:
            accept_prob = float(
                stats.multivariate_normal.cdf(
                    upper,
                    lower_limit=lower,
                    mean=np.zeros(len(weights)),
                    cov=vcov,
                    allow_singular=True,
                    abseps=_NIS_CDF_ABSEPS,
                )
            )
    except (ValueError, np.linalg.LinAlgError):
        accept_prob = float("nan")

    # MC fallback on non-finite analytical output. The scipy CDF can return
    # nan on numerically degenerate Σ even when no exception is raised
    # (Genz algorithm internal cancellation); detecting nan and falling
    # back to simulation keeps the downstream MDV solver from silently
    # propagating nan and returning a wrong-but-finite MDV.
    if not np.isfinite(accept_prob):
        rng = np.random.default_rng(0)
        samples = rng.multivariate_normal(mean=np.zeros(len(weights)), cov=vcov, size=20000)
        in_box = np.all((samples >= lower[None, :]) & (samples <= upper[None, :]), axis=1)
        accept_prob = float(in_box.mean())

    return float(np.clip(accept_prob, 0.0, 1.0))


_NS_PER_DAY = 86_400 * 10**9
_NS_PER_UNIT = {
    "W": 7 * _NS_PER_DAY,
    "D": _NS_PER_DAY,
    "h": 3_600 * 10**9,
    "m": 60 * 10**9,
    "s": 10**9,
    "ms": 10**6,
    "us": 10**3,
    "ns": 1,
}


def _elapsed_ns(x: Any) -> Optional[Tuple[str, int]]:
    """``(kind, integer nanoseconds)`` for a datetime or timedelta label.

    ``kind`` is ``"naive"`` / ``"aware"`` for datetimes (pandas, Python or
    ``numpy.datetime64``; aware ones counted from the epoch in UTC),
    ``"date"`` for ``datetime.date`` and ``"delta"`` for timedeltas
    (pandas, Python or ``numpy.timedelta64``); ``None`` for any other label
    (and for ``numpy`` month/year units, which have no fixed length). Ticks are Python integers, so differences are exact and
    unbounded.
    """
    try:
        return _elapsed_ns_unchecked(x)
    except (ValueError, OverflowError, AttributeError):
        # e.g. pandas < 2 cannot hold a Python datetime outside the
        # nanosecond range; the caller's fallback handles the label.
        return None


_PY_EPOCH = datetime.datetime(1970, 1, 1)
_PY_EPOCH_UTC = datetime.datetime(1970, 1, 1, tzinfo=datetime.timezone.utc)


def _timedelta_ns(td: datetime.timedelta) -> int:
    """Exact integer nanoseconds of a Python ``timedelta``."""
    return (td.days * 86_400 + td.seconds) * 10**9 + td.microseconds * 10**3


def _elapsed_ns_unchecked(x: Any) -> Optional[Tuple[str, int]]:
    # Native Python datetimes / timedeltas are converted without pandas, so
    # their range is not bounded by a nanosecond Timestamp (pandas < 2).
    if type(x) is datetime.datetime:
        if x.tzinfo is not None and x.utcoffset() is not None:
            return "aware", _timedelta_ns(x - _PY_EPOCH_UTC)
        return "naive", _timedelta_ns(x - _PY_EPOCH)
    if type(x) is datetime.timedelta:
        return "delta", _timedelta_ns(x)
    if isinstance(x, (np.datetime64, np.timedelta64)):
        if np.isnat(x):
            return None
        kind = "naive" if isinstance(x, np.datetime64) else "delta"
        value: Any = x
    elif isinstance(x, datetime.datetime):
        ts = pd.Timestamp(x)
        kind = "aware" if ts.tzinfo is not None else "naive"
        if ts.tzinfo is not None:
            ts = ts.tz_convert("UTC").tz_localize(None)
        if ts is pd.NaT:
            return None
        value = ts.asm8
    elif isinstance(x, datetime.timedelta):
        td = pd.Timedelta(x)
        if td is pd.NaT:
            return None
        kind = "delta"
        value = td.asm8
    elif isinstance(x, datetime.date):
        return "date", x.toordinal() * _NS_PER_DAY
    else:
        return None
    unit, count = np.datetime_data(value.dtype)
    if unit not in _NS_PER_UNIT:
        return None
    return kind, int(value.view("i8")) * _NS_PER_UNIT[unit] * int(count)


def _are_consecutive_whole_numbers(labels: Iterable[Any]) -> bool:
    """Whether the labels, in the order given, read as n, n + 1, n + 2, ..."""
    labels = list(labels)
    try:
        numbers = [int(label) for label in labels]
    except (TypeError, ValueError, OverflowError):
        return False
    if any(not isinstance(label, str) and label != n for label, n in zip(labels, numbers)):
        return False  # int() truncated a fraction
    return numbers == list(range(numbers[0], numbers[0] + len(numbers)))


def _are_calendar_codes_with_gaps(labels: Iterable[Any]) -> bool:
    """Whether whole numbers read as calendar codes whose differences do not count periods.

    True for 202312, 202401 (89 apart, one month), False for 202401, 202402. Covers the
    codes ``HonestDiD`` reads: months, ISO weeks and quarters of 1800 to 2200, and days.
    """
    from diff_diff.honest_did import _code_positions

    labels = list(labels)
    try:
        codes = [int(label) for label in labels]
    except (TypeError, ValueError, OverflowError):
        return False
    if any(label != code for label, code in zip(labels, codes)):
        return False
    steps = np.diff(codes).tolist()
    readings = [np.diff(np.array(r, dtype=object)) for r in _code_positions(codes)]
    # Days are also read as elapsed nanoseconds.
    return bool(readings) and all(
        steps not in (r.tolist(), (r / _NS_PER_DAY).tolist()) for r in readings
    )


def _coerce_relative_times_from_reference(
    estimated_pre_periods: List[Any],
    reference_period: Any,
    calendar: Optional[List[Any]] = None,
) -> Optional[np.ndarray]:
    """
    Convert ``estimated_pre_periods`` to Roth-style relative-time offsets
    from a numeric / Period / datetime ``reference_period``.

    Returns ``np.ndarray`` of float relative times when conversion succeeds,
    or ``None`` when the labels are genuinely non-numeric / unordered
    (string period IDs, categoricals, etc.). In the ``None`` case, the
    caller's downstream linear-violation weight construction falls back to
    the legacy count-based normalized direction — the reported MDV is then
    NOT in Roth's γ units. We emit a ``UserWarning`` so the user knows
    the γ-unit contract did not hold and can re-fit with numeric labels.

    Supported regimes:

    - Numeric (``int`` / ``float`` / ``np.int64``): direct ``float()``
      coercion gives the correct relative offset. Calendar codes whose
      differences do not count periods (202312, 202401) are subtracted as
      numbers too; the caller warns about the codes that
      ``_are_calendar_codes_with_gaps`` recognizes.
    - Strings: read as numbers only when all periods from the tested ones to
      the reference (``calendar``, in calendar order; default the labels
      given) are consecutive whole numbers, such as years. ``"202312", "202401"`` are one month
      apart, not 89.
    - ``pandas.Period`` / ``pandas.Timestamp`` / ``np.datetime64``: period
      arithmetic returns an offset / ``Timedelta`` that we coerce to a
      float via ``.n`` (for Period frequencies); datetime, date and
      timedelta labels (pandas, Python or numpy) give exact elapsed days
      from integer ticks (not floored to whole days, no nanosecond range
      limit; timezone-aware datetimes are compared in UTC). The result is
      in the frequency's base unit for Period (a ``2M`` grid counts months,
      so offsets are 2, 4, 6 and the MDV is per month), elapsed days for
      labels that arrive as ``pandas.Timestamp`` / ``pandas.Timedelta``
      (what the producer routes yield).
    - Anything else (string period IDs, categoricals with no ordering,
      mixed types): returns ``None`` with a warning.
    """
    # Path 1: datetime / timedelta labels (pandas, Python or numpy) — exact
    # elapsed days from integer ticks. The tick difference is exact in Python
    # integers and has no range limit; it is then rounded once to float64
    # days, so offsets closer than float64 resolution coincide (a nanosecond
    # Timedelta overflows beyond ~292 years; ``Timedelta.total_seconds``
    # drops nanoseconds; ``.days`` floors to whole days). Timezone-aware
    # datetimes are compared in UTC: Python subtracts aware datetimes
    # sharing a tzinfo in wall-clock time, which miscounts elapsed time
    # across a daylight-saving change. Checked before the numeric path,
    # which would read numpy datetime64 / timedelta64 scalars as raw ticks.
    ref_ticks = _elapsed_ns(reference_period)
    if ref_ticks is not None:
        label_ticks = [_elapsed_ns(p) for p in estimated_pre_periods]
        if all(t is not None and t[0] == ref_ticks[0] for t in label_ticks):
            return np.asarray(
                [(t[1] - ref_ticks[1]) / _NS_PER_DAY for t in label_ticks],  # type: ignore[index]
                dtype=float,
            )

    # Path 2a: direct float coercion (numeric scalars, strings that count periods).
    labels = [*estimated_pre_periods, reference_period]
    try:
        if any(isinstance(label, str) for label in labels):
            if not _are_consecutive_whole_numbers(calendar or labels):
                raise ValueError
            ref_int = int(reference_period)
            return np.asarray([int(p) - ref_int for p in estimated_pre_periods], dtype=float)
        ref_float = float(reference_period)
        return np.asarray(
            [float(p) - ref_float for p in estimated_pre_periods],
            dtype=float,
        )
    except (TypeError, ValueError):
        pass

    # Path 2b: pandas.Period labels — offset arithmetic in units of the
    # period frequency.
    try:
        diffs = [p - reference_period for p in estimated_pre_periods]
        floats: List[float] = []
        for d in diffs:
            # pandas.tseries.offsets.* or pandas.Period offset — has `.n`.
            n_attr = getattr(d, "n", None)
            if n_attr is not None:
                floats.append(float(n_attr))
                continue
            # Bare numpy.timedelta64 fallback.
            try:
                floats.append(float(d / np.timedelta64(1, "D")))
                continue
            except (TypeError, ValueError):
                raise TypeError(
                    f"cannot coerce difference {d!r} of type {type(d).__name__} "
                    "to float days/periods"
                )
        return np.asarray(floats, dtype=float)
    except (TypeError, ValueError):
        pass

    # Path 3: genuinely non-numeric labels — warn and fall back to legacy.
    warnings.warn(
        f"PreTrendsPower: reference_period {reference_period!r} (type "
        f"{type(reference_period).__name__}) is not numeric or datetime-like, "
        "so per-period relative times cannot be derived. Linear-violation "
        "weights will use the legacy count-based [n_pre-1, ..., 0]/||·||_2 "
        "direction; the reported MDV is NOT in Roth (2022) γ units. Re-fit "
        "with numeric period labels (int year, pandas.Period, datetime) to "
        "obtain γ-unit MDV.",
        UserWarning,
        stacklevel=3,
    )
    return None


def _extract_event_study_vcov_subblock(
    results: Any,
    pre_periods: List[int],
    ses: np.ndarray,
) -> Tuple[np.ndarray, str]:
    """
    Extract the pre-period sub-block of ``results.event_study_vcov`` when
    available; otherwise fall back to ``diag(ses**2)``.

    This is the canonical Σ_22 routing path for ``compute_pretrends_power``
    when the event-study result type exposes a full event-study covariance
    matrix (CallawaySantAnnaResults fits at ``staggered_results.py:126-128``
    and SunAbrahamResults non-bootstrap fits via the W-matrix construction
    added in PR-B Step 3). A bootstrapped CallawaySantAnna fit carries the
    covariance of its event-study bootstrap draws, whose diagonal is the
    bootstrap SEs squared. Bootstrap SunAbraham fits and replicate-weight
    survey fits clear ``event_study_vcov`` so the analytical VCV is not
    mixed with bootstrap / replicate SE overrides — those cases naturally
    fall through to the diag fallback.

    Parameters
    ----------
    results : event-study results object
        Must have ``event_study_vcov`` and ``event_study_vcov_index``
        attributes (CallawaySantAnnaResults and SunAbrahamResults both
        expose them; either may be None for the bootstrap / replicate
        paths).
    pre_periods : list of int
        Sorted relative-time labels of the pre-period coefficients to
        extract.
    ses : np.ndarray
        Per-period standard errors (used for the ``diag(ses**2)`` fallback
        path; must be in the same order as ``pre_periods``).

    Returns
    -------
    vcov : np.ndarray
        The (n_pre, n_pre) covariance sub-block. Full event_study_vcov
        sub-block when available; diag(ses**2) otherwise.
    source : str
        Provenance label for downstream report-layer tier classification:
        ``"full_pre_period_vcov"`` when the full event-study sub-block
        was used (no off-diagonal information was discarded), or
        ``"diag_fallback"`` when ``event_study_vcov`` was missing /
        cleared (replicate-weight CS or SA paths, bootstrap SA paths, and
        bootstrap CS fits with ``n_bootstrap`` at or below the number of
        event times).
    """
    es_vcov = getattr(results, "event_study_vcov", None)
    es_vcov_index = getattr(results, "event_study_vcov_index", None)
    if es_vcov is None or es_vcov_index is None:
        return np.diag(ses**2), "diag_fallback"

    try:
        indices = [list(es_vcov_index).index(t) for t in pre_periods]
    except ValueError as e:
        # event_study_vcov_index out of sync with the filtered pre_periods.
        # This is a defensive guard — should not happen on the canonical
        # construction paths, but if it does we fail loud rather than
        # silently substituting diag.
        raise ValueError(
            f"event_study_vcov_index is missing one of the pre-period labels "
            f"{pre_periods}; cannot extract sub-block. Available index: "
            f"{list(es_vcov_index)}. Original error: {e}"
        ) from e

    return np.asarray(es_vcov)[np.ix_(indices, indices)], "full_pre_period_vcov"


def _refuse_undefined_survey_df(df_survey: Optional[float], p_values: Any) -> None:
    """Refuse an event study whose survey design supports no inference (#1086).

    With survey degrees of freedom of 0 (also the sentinel of a replicate design
    whose degrees of freedom are undefined) analytical p-values are all NaN. The
    producer keeps the standard errors of such a fit, but they can be rounding
    residue, so an MDV computed from them has no meaning. A bootstrap can still
    give inference; then the p-values are finite and the fit is read.
    """
    if df_survey is None or df_survey != 0:
        return
    if not np.any(np.isfinite(np.asarray(p_values, dtype=float))):
        raise ValueError(
            "PreTrendsPower cannot use this event study: the degrees of freedom of its "
            "survey design are zero or undefined (as many strata as PSUs, or replicate "
            "weights of rank one or less), so its p-values are NaN and its standard errors "
            "support no power calculation. Use a design with more PSUs than strata, or with "
            "more independent replicates."
        )


def _extract_container_vcov_subblock(
    surface: Any,
    pre_periods: List[int],
    ses: np.ndarray,
) -> Tuple[np.ndarray, str]:
    """Container sibling of ``_extract_event_study_vcov_subblock``.

    Reads the unified ``EventStudyResults`` container's ``vcov`` /
    ``vcov_index`` fields instead of the fit-time ``event_study_vcov``
    channel. Deliberately a SEPARATE helper: the fit-time one is shared by
    both the CS and SA branches, and generalizing it would put those paths
    in the blast radius of a container-only change.
    """
    if surface.vcov is None or surface.vcov_index is None:
        return np.diag(ses**2), "diag_fallback"

    index_labels = list(surface.vcov_index.tolist())
    if len(set(index_labels)) != len(index_labels):
        raise ValueError(
            "The event-study container's vcov_index carries duplicate "
            f"labels ({index_labels}); the covariance sub-block is "
            "ambiguous."
        )
    try:
        indices = [index_labels.index(t) for t in pre_periods]
    except ValueError as e:
        raise ValueError(
            f"The event-study container's vcov_index is missing one of the "
            f"pre-period labels {pre_periods}; cannot extract sub-block. "
            f"Available index: {index_labels}. Original error: {e}"
        ) from e

    sub = _validate_vcov_subblock(
        np.asarray(surface.vcov)[np.ix_(indices, indices)], ses, "PreTrendsPower"
    )
    # A placebo event study from diagnose_design: the covariance is the sample
    # covariance of the coefficients across placebo draws, not a fit's own.
    if _is_placebo_surface(surface):
        return sub, "placebo_draws"
    return sub, "full_pre_period_vcov"


def _validate_violation_magnitude(M: Any) -> None:
    """Refuse a violation magnitude that is not a finite number.

    A NaN magnitude makes every comparison in the NIS acceptance region
    false, which would be reported as a rejection probability of one.
    """
    values = np.atleast_1d(np.asarray(M, dtype=float))
    if not np.all(np.isfinite(values)):
        raise ValueError(f"Violation magnitude M must be finite, got {M!r}.")


def _is_placebo_surface(obj: Any) -> bool:
    """Whether ``obj`` is a placebo event study recorded by ``diagnose_design``."""
    from diff_diff.design import _PLACEBO_ESTIMAND
    from diff_diff.results_base import EventStudyResults

    return isinstance(obj, EventStudyResults) and obj.estimand == _PLACEBO_ESTIMAND


def _resolve_planned_input(results: Any) -> Any:
    """Unwrap a ``DesignDiagnosisResults`` to the placebo event study it holds.

    Any other input is returned unchanged. Called once at the top of every
    public method that takes ``results``; the methods pass the resolved object
    to each other, so the size warning below is issued once per public call.
    """
    from diff_diff.design import _is_dates_surface, _resolve_event_study

    surface, diagnosis, label = _resolve_event_study(results)
    if diagnosis is None:
        return results
    if _is_dates_surface(surface):
        # Declared treated units: a failed size check withholds planned power
        # (see PreTrendsPower._counted_guard) instead of warning.
        return surface
    if not diagnosis.size_controlled.get(label, True):
        warnings.warn(
            f"Estimator '{label}' did not pass the size check of the design "
            "diagnosis, so pre-trend power planned from its placebo event study "
            "may be overstated.",
            UserWarning,
            stacklevel=3,
        )
    return surface


def _planned_pre_periods(surface: Any, pre_periods: Optional[List[int]]) -> List[Any]:
    """The pre-periods a planned fit tests, in chronological order, each once."""
    if pre_periods is not None:
        return sorted(set(pre_periods))
    eligible = (
        (~surface.is_reference)
        & np.isfinite(surface.se)
        & (surface.se > 0)
        & (surface.event_time < 0)
    )
    return sorted(surface.event_time[eligible].tolist())


def _planned_withheld_message(tested: List[Any], counted: float, expected: float, n: int) -> str:
    direction = "more" if counted > expected else "less"
    return (
        f"Planned pre-trend power is not reported for a test of "
        f"{len(tested)} pre-period(s) {tested}: in the {n} placebo draws that "
        f"test rejected {counted:.1%} of the time with no violation, against "
        f"{expected:.1%} assumed by the power formula (it rejects {direction} "
        f"often than assumed, so the formula does not describe it). A test of "
        f"fewer pre-periods may agree: see power_by_pre_periods."
    )


def _acceptance_intervals(
    ci_lower: np.ndarray, ci_upper: np.ndarray, weights: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The violation magnitudes each placebo date's pre-trend test accepts.

    ``ci_lower`` / ``ci_upper`` hold, per placebo date (rows) and tested
    pre-period (columns), the reported pointwise interval with no violation.
    A violation ``M * weights`` moves coefficient ``t`` and its interval by
    ``M * weights[t]``; the test (no interval excludes zero) accepts exactly
    when ``ci_lower + M w <= 0 <= ci_upper + M w`` in every column, which is
    an interval of ``M`` per date. Returns its ends ``lo``, ``hi`` and a mask
    of dates whose interval is empty (they reject at every ``M``). A period
    with zero weight does not move: it leaves the interval unchanged when its
    own interval contains zero and empties it otherwise. Ends are infinite
    when every weight is zero.
    """
    weights = np.asarray(weights, dtype=float)
    if not np.all(np.isfinite(weights)):
        raise ValueError(f"Violation weights must be finite, got {weights!r}.")
    lower = np.asarray(ci_lower, dtype=float)
    upper = np.asarray(ci_upper, dtype=float)
    n = lower.shape[0]
    lo = np.full(n, -np.inf)
    hi = np.full(n, np.inf)
    empty = np.zeros(n, dtype=bool)
    for column, w in enumerate(weights):
        a = lower[:, column]
        b = upper[:, column]
        if w > 0:
            lo = np.maximum(lo, -b / w)
            hi = np.minimum(hi, -a / w)
        elif w < 0:
            lo = np.maximum(lo, -a / w)
            hi = np.minimum(hi, -b / w)
        else:
            empty |= (a > 0.0) | (b < 0.0)
    empty |= lo > hi
    return lo, hi, empty


def _counted_share(lo: np.ndarray, hi: np.ndarray, empty: np.ndarray, x: float) -> float:
    """Share of dates rejecting at the violation ``x`` (either sign)."""
    return float(np.mean(empty | (x < lo) | (x > hi)))


def _counted_power(lo: np.ndarray, hi: np.ndarray, empty: np.ndarray, M: float) -> float:
    """Counted planned power at ``M``: the weaker of the two directions."""
    x = abs(float(M))
    return min(_counted_share(lo, hi, empty, x), _counted_share(lo, hi, empty, -x))


def _counted_gap_power(
    lo: np.ndarray, hi: np.ndarray, empty: np.ndarray, left: float, right: float
) -> float:
    """Counted power on the open gap ``(left, right)`` of magnitudes.

    No interval end lies strictly inside the gap, so a date's verdict is the
    same at every magnitude in it and is read from the gap's ends: in the
    positive direction a date rejects iff ``right <= lo`` or ``left >= hi``;
    in the negative direction its interval is ``(-hi, -lo)``. No midpoint is
    computed (one can round onto an end).
    """
    plus = np.mean(empty | (right <= lo) | (left >= hi))
    minus = np.mean(empty | (right <= -hi) | (left >= -lo))
    return float(min(plus, minus))


def _counted_breakpoints(lo: np.ndarray, hi: np.ndarray, empty: np.ndarray) -> np.ndarray:
    """Magnitudes at which counted power can change: 0 and every interval end."""
    ends = np.concatenate([lo[~empty], hi[~empty], -lo[~empty], -hi[~empty]])
    ends = ends[np.isfinite(ends) & (ends >= 0.0)]
    return np.unique(np.concatenate([[0.0], ends]))


def _counted_mdv(lo: np.ndarray, hi: np.ndarray, empty: np.ndarray, target: float) -> float:
    """Exact counted minimum detectable violation.

    The smallest ``M0 >= 0`` such that the weaker-direction share of dates
    rejecting is at least ``target`` at every magnitude above ``M0``. The
    share is a step function that changes only at the interval ends, so it is
    evaluated at each end and on each open gap between consecutive ends (and
    above the last); the MDV is the last end, or right end of a gap, where it
    is below target. ``inf`` when it stays below target above every end
    (possible only when some date accepts at every magnitude, i.e. all
    weights are zero). The counts at every end and gap are read from sorted
    interval ends (``O(n log n)``), with the same closed-end rules as
    ``_counted_power`` and ``_counted_gap_power``.
    """
    points = _counted_breakpoints(lo, hi, empty)
    n_total = len(lo)
    n_empty = int(np.count_nonzero(empty))
    lo_s = np.sort(lo[~empty])
    hi_s = np.sort(hi[~empty])
    neg_lo_s = np.sort(-hi[~empty])  # the negative direction's intervals are [-hi, -lo]
    neg_hi_s = np.sort(-lo[~empty])
    n = lo_s.size

    def at(lower, upper, x):
        # Rejects at x: x < lower or x > upper (closed interval accepts its ends).
        return (n - np.searchsorted(lower, x, "right")) + np.searchsorted(upper, x, "left")

    def gap(lower, upper, left, right):
        # Rejects on (left, right): right <= lower or left >= upper.
        return (n - np.searchsorted(lower, right, "left")) + np.searchsorted(upper, left, "right")

    def share(plus, minus):
        return (n_empty + np.minimum(plus, minus)) / n_total

    rights = np.append(points[1:], np.inf)
    at_points = share(at(lo_s, hi_s, points), at(neg_lo_s, neg_hi_s, points))
    on_gaps = share(gap(lo_s, hi_s, points, rights), gap(neg_lo_s, neg_hi_s, points, rights))
    if on_gaps[-1] < target:
        return float("inf")
    candidates = np.concatenate([points[at_points < target], rights[:-1][on_gaps[:-1] < target]])
    return float(candidates.max()) if candidates.size else 0.0


# Smallest relative width of the gap ``fit`` evaluates by default: far above
# the rounding of a shift applied to an interval (a few floats).
_DEFAULT_GAP_REL = 1e-9


def _counted_default_magnitude(
    lo: np.ndarray, hi: np.ndarray, empty: np.ndarray, mdv: float, fallback: float
) -> float:
    """The magnitude ``fit`` evaluates by default when the counted MDV is finite.

    Power reaches the target on every magnitude above the MDV but not
    necessarily at it, and is constant on each gap between consecutive
    interval ends. The default is the middle of the first gap above the MDV
    whose relative width exceeds ``_DEFAULT_GAP_REL`` (twice the last end
    when there is none), not the next float above the MDV: a shift that close
    to an interval end can round back onto it when it is applied to the
    reported intervals, so the date would accept although the count has it
    rejecting. Ends a few floats apart (from different dates) are skipped for
    the same reason. ``fallback`` is used when the MDV is 0 and no end lies
    above it (power is then the same at every magnitude).
    """
    points = _counted_breakpoints(lo, hi, empty)
    ends = [float(mdv)] + [float(p) for p in points[points > mdv]]
    # Power is at least the target on every gap above the MDV, so take the
    # first gap wide enough that its middle is far from both ends in relative
    # terms (ends a few floats apart, from different dates, are skipped).
    for left, right in zip(ends[:-1], ends[1:]):
        middle = left + (right - left) / 2.0
        # The middle must lie strictly inside (halving can round onto an end
        # for subnormal magnitudes).
        if right - left > _DEFAULT_GAP_REL * right and left < middle < right:
            return middle
    last = ends[-1]
    return 2.0 * last if last > 0.0 else float(fallback)


def _counted_power_above(lo: np.ndarray, hi: np.ndarray, empty: np.ndarray, M: float) -> float:
    """Counted power just above ``M >= 0`` (on the gap that starts at ``M``)."""
    points = _counted_breakpoints(lo, hi, empty)
    larger = points[points > M]
    right = float(larger[0]) if larger.size else np.inf
    return _counted_gap_power(lo, hi, empty, float(M), right)


# =============================================================================
# Results Classes
# =============================================================================


@dataclass
class PreTrendsPowerResults(Diagnostic):
    """
    Results from pre-trends power analysis.

    Attributes
    ----------
    power : float
        Power to detect the specified violation pattern at given alpha.
    mdv : float
        Minimum detectable violation (smallest M detectable at target power).
        For counted planned power (declared treated units, see
        ``planned_intervals``) it is a threshold: power is at or above the
        target for every magnitude strictly above it, and can be below the
        target at the MDV itself.
    violation_magnitude : float
        The magnitude of violation tested (M parameter).
    violation_type : str
        Type of violation pattern ('linear', 'constant', 'last_period', 'custom').
    alpha : float
        Significance level for the pre-trends test.
    target_power : float
        Target power level used for MDV calculation.
    n_pre_periods : int
        Number of pre-treatment periods in the event study.
    test_statistic : float
        Expected test statistic under the specified violation (Wald only;
        NaN for NIS fits).
    critical_value : float
        Critical value for the pre-trends test.
    noncentrality : float
        Non-centrality parameter under the alternative hypothesis (Wald only;
        NaN for NIS fits).
    pre_period_effects : np.ndarray
        Estimated pre-period effects from the event study.
    pre_period_ses : np.ndarray
        Standard errors of pre-period effects.
    vcov : np.ndarray
        Variance-covariance matrix of pre-period effects.
    pretest_form : str
        Pretest acceptance-region form used: ``'nis'`` (no-individually-
        significant box probability — Roth 2022 Section II.A-B, default for new
        fits) or ``'wald'`` (noncentral-chi-squared on the quadratic form
        ``delta' Sigma_22^{-1} delta`` — paper-supported alternative; use it to
        reproduce results computed with the earlier Wald default).
    nis_box_probability : float
        Acceptance probability ``P(beta_hat_pre in B_NIS(Sigma))`` under the
        alternative ``M * weights``. NIS-only; NaN for Wald fits.
    violation_weights : np.ndarray, optional
        The violation-direction vector used at fit time. Populated for all
        violation types on fresh fits. Normalization depends on the type
        so that ``M`` always matches the documented per-pattern contract:

        - ``linear`` threaded with ``relative_times``:
          the signed offsets ``t_ref - t``, NOT L2-normalized, so
          ``δ_t = M·(t_ref - t)`` is Roth's line with ``γ = -M`` and the
          reported MDV equals ``|γ|``. Equal to ``|t|`` when every tested
          period precedes the reference.
        - ``linear`` without ``relative_times`` (legacy):
          ``[n_pre-1, ..., 0]`` L2-normalized.
        - ``constant``: ``[1, ..., 1]`` directly, NOT
          L2-normalized, so ``δ_t = M`` is a true per-period level shift.
        - ``last_period``: ``[0, ..., 0, 1]`` (already unit-norm).
        - ``custom``: user vector L2-normalized to unit norm.

        Results serialized by older library versions may have ``None``
        here; ``power_at()`` falls back to reconstruction in that case
        (raising ``NotImplementedError`` for ``violation_type='custom'``
        with ``violation_weights=None``).
    planned_intervals : tuple of np.ndarray, optional
        Set only for planned power of declared treated units
        (``diagnose_design(treated_units=..., event_study=True)``): the
        acceptance interval of each placebo date's pre-trend test in the
        violation size ``M`` as ``(lower, upper, empty)``. Power is the share
        of dates whose interval does not contain ``M``, in the weaker
        direction, and ``power_at`` reads it exactly. ``critical_value``,
        ``test_statistic`` and ``noncentrality`` are NaN for these results.
        Not included in ``to_dict()``. ``None`` otherwise.
    """

    power: float
    mdv: float
    violation_magnitude: float
    violation_type: str
    alpha: float
    target_power: float
    n_pre_periods: int
    test_statistic: float
    critical_value: float
    noncentrality: float
    pre_period_effects: np.ndarray = field(repr=False)
    pre_period_ses: np.ndarray = field(repr=False)
    vcov: np.ndarray = field(repr=False)
    original_results: Optional[Any] = field(default=None, repr=False)
    pretest_form: Literal["nis", "wald"] = "wald"
    nis_box_probability: float = np.nan
    violation_weights: Optional[np.ndarray] = field(default=None, repr=False)
    # Provenance for downstream tier classification. Populated at fit time
    # from `_extract_pre_period_params`. ``"full_pre_period_vcov"`` when
    # off-diagonal pre-period covariances were used; ``"diag_fallback"``
    # when only per-period SEs were available; ``"placebo_draws"`` when the
    # input was a placebo event study from ``diagnose_design`` (planned
    # power for a design that has not been run; the covariance is the sample
    # covariance of the coefficients across placebo draws); ``"unknown"`` for
    # legacy serialized results pre-PR-B (backwards-compat default). See
    # ``diagnostic_report._infer_cov_source`` for consumer-side use.
    covariance_source: str = "unknown"
    # Planned power of declared treated units (a dates surface of
    # diagnose_design): per placebo date, the interval of violation
    # magnitudes its pre-trend test accepts, as ``(lo, hi, empty)``. Power is
    # the share of dates rejecting, in the weaker direction; None otherwise.
    planned_intervals: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = field(
        default=None, repr=False
    )

    def __repr__(self) -> str:
        if self.planned_intervals is not None:
            # Counted thresholds are exact: print them so they round-trip.
            mdv, m = repr(float(self.mdv)), repr(float(self.violation_magnitude))
        else:
            mdv, m = f"{self.mdv:.4f}", f"{self.violation_magnitude:.4f}"
        return f"PreTrendsPowerResults(power={self.power:.3f}, mdv={mdv}, M={m})"

    @property
    def is_informative(self) -> bool:
        """
        Check if the pre-trends test is informative.

        A pre-trends test is considered informative if the MAX level-scale
        pre-period violation under the MDV is reasonably small relative to
        the per-period standard errors. The `linear`
        MDV is in Roth's γ units (a slope), so comparing the raw ``mdv``
        scalar to the level-scale ``max(pre_period_ses)`` would mix units
        on irregular pre-period grids. The comparable level-scale scalar
        is ``mdv * max(|violation_weights|)`` (the largest pre-period
        deviation under the MDV — see ``max_abs_pre_violation``).
        False when the MDV is NaN (a refused Wald pretest), and when it is 0:
        the target power is then met with no violation (the test's rejection
        rate under parallel trends is at least the target), or, for counted
        power of declared treated units, at every violation above 0, so the
        MDV says nothing about how small a violation the test can detect.
        """
        if self.mdv == 0:
            return False
        max_se = np.max(self.pre_period_ses) if len(self.pre_period_ses) > 0 else 1.0
        return bool(self.max_abs_pre_violation < 2 * max_se)

    def _null_rejection_rate(self) -> float:
        """Rejection rate with no violation: ``alpha`` for Wald, NIS power at 0.

        NaN for a legacy NIS result whose weights cannot be reconstructed.
        """
        if self.pretest_form != "nis":
            return float(self.alpha)
        try:
            return float(self.power_at(0.0))
        except (NotImplementedError, ValueError):
            return float("nan")

    def _zero_mdv_message(self) -> str:
        """Interpretation of an MDV of 0: the target is met with no violation.

        Counted power (declared treated units) is exact and can be below the
        target at 0 itself while meeting it at every magnitude above 0; the
        message then says so instead.
        """
        if self.planned_intervals is not None:
            null_rate = float(self.power_at(0.0))
            if null_rate < self.target_power:
                return (
                    f"Target power {self.target_power:.0%} is reached for every violation "
                    f"strictly above 0; with no violation the test rejects at rate "
                    f"{null_rate:.3g} (counted over the placebo dates). The MDV is 0 and "
                    "does not measure power."
                )
            return (
                f"Target power {self.target_power:.0%} is met with no violation (the test "
                f"rejects at rate {null_rate:.3g} under parallel trends, counted over the "
                "placebo dates); the MDV is 0 and does not measure power."
            )
        if self.pretest_form == "nis":
            null_rate = self._null_rejection_rate()
            if np.isfinite(null_rate):
                rate = f"about {null_rate:.3g}"
            else:
                # Legacy result whose weights cannot be reconstructed.
                rate = f"at least {self.target_power:.3g}"
        else:
            rate = f"{self.alpha:.3g}"
        return (
            f"Target power {self.target_power:.0%} is met with no violation (the test "
            f"rejects at rate {rate} under parallel trends); the MDV is 0 and does not "
            "measure power."
        )

    @property
    def max_abs_pre_violation(self) -> float:
        """
        Largest level-scale pre-period deviation under the MDV.

        Returns ``mdv * max(|violation_weights|)`` — the maximum
        absolute pre-period violation ``δ_t`` when the violation
        magnitude equals the MDV. This is the right level-scale
        scalar for comparing pre-trends sensitivity against
        coefficient-scale quantities (post-treatment ATT, per-period
        SEs, HonestDiD's M bound).

        Why this matters: the linear ``mdv`` reports
        Roth's γ units (a slope on relative time). On a regular grid
        ``[-3, -2, -1]`` the max deviation is ``γ * 3``; on an
        irregular grid ``[-5, -3, -1]`` it is ``γ * 5``. Raw ``mdv``
        alone cannot be compared to level effects without applying
        the weight scale.

        For non-linear violation types under the level-shift
        convention: constant weights ``[1, ..., 1]`` (unnormalized)
        yield ``max_abs_pre_violation = mdv * 1 = mdv`` — raw ``mdv``
        IS the per-period level shift, so level- and γ-scales coincide.
        Last_period ``[0, ..., 0, 1]`` yields ``max_abs_pre_violation
        = mdv`` for the same reason. Custom uses the L2-normalized
        user-supplied weight vector, so ``max_abs_pre_violation``
        depends on the user's direction.

        Backwards-compat: serialized results from older library versions
        without ``violation_weights`` fall back to the raw ``mdv``
        (which under the earlier count-based L2-normalized linear
        convention already had a roughly level-scale magnitude).
        """
        if self.violation_weights is None or len(self.violation_weights) == 0:
            return float(self.mdv)
        if not np.isfinite(self.mdv):
            return float(self.mdv)
        max_w = float(np.max(np.abs(self.violation_weights)))
        return float(self.mdv * max_w)

    @property
    def power_adequate(self) -> bool:
        """Whether power at the tested violation meets the target power.

        ``power >= target_power``, except that for formula-based NIS power a
        power just below the target (within ``_ADEQUACY_BAND``) counts as
        adequate when the tested violation is at least the MDV
        (``abs(violation_magnitude) >= mdv``). Wald power is a closed form with
        no integration error and always uses the direct comparison; the Wald
        MDV search ends on a magnitude whose power meets the target, so a
        Wald fit at its MDV is adequate.
        Power rises with the size of the violation along its direction, so
        at or beyond the MDV the power is at least the target and a shortfall
        inside the band is treated as integration error of the NIS power: an
        NIS fit at the default ``M`` is adequate whenever the MDV is finite. When
        the search returns an infinite MDV, ``fit()`` evaluates the largest
        pre-period standard error instead and the computed power decides, as
        it does everywhere outside the band. Counted planned power (declared
        treated units, ``planned_intervals`` set) always uses the direct
        comparison: it is exact, and at the MDV itself it can be below the
        target (it reaches it on every magnitude above the MDV). False when
        the power is NaN (a Wald pretest refused on a numerically singular or
        invalid covariance).
        """
        if self.power >= self.target_power:
            return True
        if self.pretest_form != "nis" or self.planned_intervals is not None:
            return False
        near = self.power >= self.target_power - _ADEQUACY_BAND
        return bool(near and abs(float(self.violation_magnitude)) >= float(self.mdv))

    def summary(self) -> str:
        """
        Generate formatted summary of pre-trends power analysis.

        Returns
        -------
        str
            Formatted summary.
        """
        counted = self.planned_intervals is not None

        def magnitude(value: float, spec: str = ".4f") -> str:
            # Counted thresholds are exact; print them so they round-trip.
            if counted and np.isfinite(value):
                return repr(float(value))
            return format(value, spec)

        lines = [
            "=" * 70,
            "Pre-Trends Power Analysis Results".center(70),
            "(Roth 2022)".center(70),
            "=" * 70,
            "",
            f"{'Number of pre-periods:':<35} {self.n_pre_periods}",
            f"{'Significance level (alpha):':<35} {self.alpha:.3f}",
            f"{'Target power:':<35} {self.target_power:.1%}",
            f"{'Violation type:':<35} {self.violation_type}",
            f"{'Pretest form:':<35} {self.pretest_form}",
            "",
            "-" * 70,
            "Power Analysis".center(70),
            "-" * 70,
        ]
        refusal = _wald_refusal_reason(self.vcov) if self.pretest_form == "wald" else None
        if refusal is not None:
            lines.extend(
                [
                    f"Wald pretest undefined: {refusal};",
                    "no power or MDV is reported.",
                    "",
                    "=" * 70,
                ]
            )
            return "\n".join(lines)
        lines += [
            f"{'Violation magnitude (M):':<35} {magnitude(self.violation_magnitude)}",
            f"{'Power to detect this violation:':<35} {self.power:.1%}",
            f"{'Minimum detectable violation:':<35} {magnitude(self.mdv)}",
            "",
            f"{'Critical value:':<35} {self.critical_value:.4f}",
        ]
        if counted:
            assert self.planned_intervals is not None
            n_dates = len(self.planned_intervals[0])
            lines[-1:] = [
                f"Planned power counted over {n_dates} placebo dates of the declared set",
                "(each date's reported intervals; weaker direction; includes its",
                "placebo lean).",
            ]
        described = f"violations of magnitude {magnitude(self.violation_magnitude, '.3f')}"
        # Dispatch on pretest_form: NIS reports the MVN box acceptance
        # probability, Wald reports the noncentral-chi-squared noncentrality.
        if self.pretest_form == "nis":
            lines.append(f"{'NIS box probability (accept):':<35} {self.nis_box_probability:.4f}")
        else:
            lines.append(f"{'Test statistic (expected):':<35} {self.test_statistic:.4f}")
            lines.append(f"{'Non-centrality parameter:':<35} {self.noncentrality:.4f}")
        lines.extend(
            [
                "",
                "-" * 70,
                "Interpretation".center(70),
                "-" * 70,
            ]
        )

        if self.mdv == 0:
            lines.append(self._zero_mdv_message())
            lines.extend(["", "=" * 70])
            return "\n".join(lines)

        if self.power_adequate:
            lines.append(f"✓ Power ({self.power:.0%}) meets target ({self.target_power:.0%}).")
            lines.append(f"  The pre-trends test would detect {described}.")
            if counted and np.isfinite(self.mdv):
                lines.append(
                    f"  Power stays at or above {self.target_power:.0%} for every violation "
                    f"strictly above {magnitude(self.mdv)}."
                )
        else:
            lines.append(f"✗ Power ({self.power:.0%}) below target ({self.target_power:.0%}).")
            if counted and np.isfinite(self.mdv):
                lines.append(
                    f"  Power reaches {self.target_power:.0%} for violations strictly above "
                    f"{magnitude(self.mdv)}."
                )
            elif counted:
                lines.append(
                    f"  No finite violation reaches {self.target_power:.0%} power over "
                    f"these placebo dates."
                )
            else:
                lines.append(
                    f"  Would need violations of {self.mdv:.3f} to achieve "
                    f"{self.target_power:.0%} power."
                )

        lines.append("")
        lines.append(f"Minimum detectable violation (MDV): {magnitude(self.mdv)}")
        lines.append("  → Passing pre-trends test does NOT rule out violations up to this size.")

        lines.extend(["", "=" * 70])

        return "\n".join(lines)

    def print_summary(self) -> None:
        """Print summary to stdout."""
        print(self.summary())

    def to_dict(self) -> Dict[str, Any]:
        """Convert results to JSON-serializable dictionary.

        Includes the provenance fields (``violation_weights``,
        ``covariance_source``) so callers that round-trip the result
        through ``to_dict``/``to_dataframe`` (e.g., for serialization
        or downstream transport) preserve the same information the
        reporting layer reads off the dataclass directly.

        ``violation_weights`` is emitted as ``list[float]`` (or ``None``)
        so ``json.dumps(result.to_dict())`` works out of the box. Use
        ``self.violation_weights`` directly on the dataclass when an
        ndarray is needed.
        """
        weights = self.violation_weights
        weights_list: Optional[List[float]]
        if weights is None:
            weights_list = None
        else:
            weights_list = [float(w) for w in np.asarray(weights).ravel()]
        return {
            "power": self.power,
            "mdv": self.mdv,
            "violation_magnitude": self.violation_magnitude,
            "violation_type": self.violation_type,
            "alpha": self.alpha,
            "target_power": self.target_power,
            "n_pre_periods": self.n_pre_periods,
            "test_statistic": self.test_statistic,
            "critical_value": self.critical_value,
            "noncentrality": self.noncentrality,
            "pretest_form": self.pretest_form,
            "nis_box_probability": self.nis_box_probability,
            "violation_weights": weights_list,
            "covariance_source": self.covariance_source,
            "is_informative": self.is_informative,
            "power_adequate": self.power_adequate,
        }

    def to_dataframe(self) -> pd.DataFrame:
        """Convert results to DataFrame.

        ``violation_weights`` is stored as a Python list in the single
        row (pandas-friendly); ``covariance_source`` is a plain string.
        Mirrors ``to_dict``.
        """
        return pd.DataFrame([self.to_dict()])

    def power_at(self, M: float) -> float:
        """
        Compute power to detect a specific violation magnitude.

        Uses the stored fitted ``violation_weights`` and the stored
        ``pretest_form`` to dispatch to the NIS or Wald power computation
        without re-fitting.

        Parameters
        ----------
        M : float
            Violation magnitude to evaluate.

        Returns
        -------
        float
            Power to detect violation of magnitude M. NaN, with a
            ``UserWarning``, for a Wald result whose stored covariance is
            numerically singular or invalid.

        Raises
        ------
        NotImplementedError
            If the result was produced by an older library version (before
            the ``violation_weights`` field was added to ``PreTrendsPowerResults``)
            AND ``violation_type='custom'``. The reconstruction fallback can
            handle ``linear``/``constant``/``last_period`` from stored
            metadata, but custom weights cannot be reconstructed; refit
            ``PreTrendsPower(violation_type='custom', violation_weights=...)``
            with the new ``M`` instead.
        """
        _validate_violation_magnitude(M)
        if self.planned_intervals is not None:
            lo, hi, empty = self.planned_intervals
            return _counted_power(lo, hi, empty, float(M))
        n_pre = self.n_pre_periods

        # Prefer the persisted fitted weights (populated for all violation
        # types on fresh fits after PR-B). Fall back to reconstruction only
        # for old serialized results lacking the field.
        if self.violation_weights is not None:
            weights = np.asarray(self.violation_weights, dtype=float)
        else:
            if self.violation_type == "custom":
                raise NotImplementedError(
                    "PreTrendsPowerResults.power_at() cannot reconstruct "
                    "custom violation weights from an older serialized result "
                    "(violation_weights field is None). Refit "
                    "PreTrendsPower(violation_type='custom', "
                    "violation_weights=...) with the new M instead. "
                    "Fresh fits from the current library version persist "
                    "violation_weights and do not hit this guard."
                )
            # Reconstruction fallback for legacy serialized results.
            # Matches the pre-PR-B count-based linear behavior (no
            # relative_times available on an old result). Only used when
            # violation_weights is None.
            if self.violation_type == "linear":
                weights = np.arange(-n_pre + 1, 1, dtype=float)
                weights = -weights  # [n-1, n-2, ..., 1, 0]
            elif self.violation_type == "constant":
                weights = np.ones(n_pre)
            elif self.violation_type == "last_period":
                weights = np.zeros(n_pre)
                weights[-1] = 1.0
            else:
                raise ValueError(
                    f"Unknown violation_type: {self.violation_type!r}. "
                    f"Expected one of: 'linear', 'constant', 'last_period', 'custom'."
                )
            # Normalize to unit L2 norm — matches the legacy normalize-at-end
            # path in _get_violation_weights for non-relative_times callers.
            norm = np.linalg.norm(weights)
            if norm > 0:
                weights = weights / norm

        # Dispatch on the stored pretest_form. Old serialized results default
        # to pretest_form='wald' (the dataclass default) which preserves the
        # previous power_at numerical output for backwards compat.
        if self.pretest_form == "nis":
            z_alpha = float(
                self.critical_value
                if np.isfinite(self.critical_value)
                else _two_sided_z(self.alpha)
            )
            # Centralized analytical-or-MC fallback (module-level helper).
            accept_prob = _compute_nis_acceptance_prob(M, weights, self.vcov, z_alpha)
            return float(1.0 - accept_prob)

        # Wald path (legacy default, also opt-in for new fits with
        # pretest_form='wald'). Matches the pre-PR-B numerical output.
        vcov_inv, _ = _wald_precision(self.vcov)
        if vcov_inv is None:
            _warn_wald_refusal(self.vcov)
            return float("nan")
        delta = M * weights
        noncentrality = float(delta @ vcov_inv @ delta)
        return _wald_power_from_nc(noncentrality, self.critical_value, n_pre, self.alpha)


@dataclass
class PreTrendsPowerCurve(Diagnostic):
    """
    Power curve across violation magnitudes.

    Attributes
    ----------
    M_values : np.ndarray
        Grid of violation magnitudes tested.
    powers : np.ndarray
        Power at each violation magnitude.
    mdv : float
        Minimum detectable violation.
    alpha : float
        Significance level.
    target_power : float
        Target power level.
    violation_type : str
        Type of violation pattern.
    pretest_form : str
        Pretest acceptance-region form (``'nis'`` or ``'wald'``) used to
        compute the curve. NIS and Wald curves can differ materially under
        correlated Σ_22; persisting the form prevents callers from
        misinterpreting a serialized/plotted curve.
    counted : bool
        Whether the powers are counted over placebo dates (declared treated
        units). Counted power is a step function of ``M`` that jumps at the
        dates' interval ends, so plots show the evaluated points without
        joining them.
    refusal_reason : str, optional
        Set when ``pretest_form='wald'`` and the pre-period covariance is
        numerically singular or invalid: the Wald pretest is undefined,
        ``mdv`` and ``powers`` are NaN, and this is the reason. ``None``
        otherwise.
    """

    M_values: np.ndarray
    powers: np.ndarray
    mdv: float
    alpha: float
    target_power: float
    violation_type: str
    pretest_form: Literal["nis", "wald"] = "wald"
    counted: bool = False
    refusal_reason: Optional[str] = None

    def __repr__(self) -> str:
        mdv = repr(float(self.mdv)) if self.counted else f"{self.mdv:.4f}"
        return f"PreTrendsPowerCurve(n_points={len(self.M_values)}, mdv={mdv})"

    def summary(self) -> str:
        """Return a formatted summary of the power curve."""
        lines = [
            "Pre-Trends Power Curve",
            "=" * 60,
            f"{'Grid points:':<28} {len(self.M_values)}",
            f"{'Violation type:':<28} {self.violation_type}",
            f"{'Pretest form:':<28} {self.pretest_form}",
            f"{'Significance level (alpha):':<28} {self.alpha}",
            f"{'Target power:':<28} {self.target_power}",
        ]
        if self.refusal_reason is not None:
            lines.append("-" * 60)
            lines.append(
                f"Wald pretest undefined: {self.refusal_reason}; " "no power or MDV is reported."
            )
            lines.append("=" * 60)
            return "\n".join(lines)
        lines.extend(
            [
                f"{'Minimum detectable violation:':<28} "
                + (repr(float(self.mdv)) if self.counted else f"{self.mdv:.4f}"),
                "-" * 60,
                f"{'M':>12} {'Power':>10}",
            ]
        )
        # Counted thresholds are exact: print magnitudes without rounding
        # a small one to zero.
        m_spec = ">12.6g" if self.counted else ">12.4f"
        for m, p in zip(self.M_values, self.powers):
            lines.append(f"{format(m, m_spec)} {p:>10.4f}")
        lines.append("=" * 60)
        return "\n".join(lines)

    def to_dataframe(self) -> pd.DataFrame:
        """Convert to DataFrame with M, power, and pretest_form columns.

        A counted curve (declared treated units) also has a ``counted``
        column, so ``plot_pretrends_power`` draws the exported frame as points.
        """
        frame = pd.DataFrame(
            {
                "M": self.M_values,
                "power": self.powers,
                "pretest_form": self.pretest_form,
            }
        )
        if self.counted:
            frame["counted"] = True
        return frame

    def plot(
        self,
        ax=None,
        show_mdv: bool = True,
        show_target: bool = True,
        color: str = "#2563eb",
        mdv_color: str = "#dc2626",
        target_color: str = "#22c55e",
        **kwargs,
    ):
        """
        Plot the power curve.

        Parameters
        ----------
        ax : matplotlib.axes.Axes, optional
            Axes to plot on. If None, creates new figure.
        show_mdv : bool, default=True
            Whether to show vertical line at MDV.
        show_target : bool, default=True
            Whether to show horizontal line at target power.
        color : str
            Color for power curve line.
        mdv_color : str
            Color for MDV vertical line.
        target_color : str
            Color for target power horizontal line.
        **kwargs
            Additional arguments passed to plt.plot(). For a counted curve
            the points are not joined: ``linestyle`` / ``ls`` are ignored.

        Returns
        -------
        ax : matplotlib.axes.Axes
            The axes with the plot.
        """
        try:
            import matplotlib.pyplot as plt
        except ImportError:
            raise ImportError("matplotlib is required for plotting")

        if ax is None:
            fig, ax = plt.subplots(figsize=(10, 6))

        # Plot power curve. Counted power jumps at interval ends: show the
        # evaluated points, not a line that would interpolate across a jump.
        if self.counted:
            # Points only: a line style is ignored (a line would interpolate
            # across a jump); other styling, a marker included, is kept.
            style = {k: v for k, v in kwargs.items() if k not in ("linestyle", "ls")}
            style.setdefault("marker", "o")
            ax.plot(
                self.M_values, self.powers, color=color, linestyle="none", label="Power", **style
            )
        else:
            ax.plot(self.M_values, self.powers, color=color, linewidth=2, label="Power", **kwargs)

        # Target power line
        if show_target:
            ax.axhline(
                y=self.target_power,
                color=target_color,
                linestyle="--",
                linewidth=1.5,
                alpha=0.7,
                label=f"Target power ({self.target_power:.0%})",
            )

        # MDV line
        if show_mdv and self.mdv is not None and np.isfinite(self.mdv):
            ax.axvline(
                x=self.mdv,
                color=mdv_color,
                linestyle=":",
                linewidth=1.5,
                alpha=0.7,
                label=f"MDV = {self.mdv!r}" if self.counted else f"MDV = {self.mdv:.3f}",
            )

        ax.set_xlabel("Violation Magnitude (M)")
        ax.set_ylabel("Power")
        ax.set_title("Pre-Trends Test Power Curve")
        ax.set_ylim(0, 1.05)
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0%}"))
        ax.legend(loc="lower right")
        ax.grid(True, alpha=0.3)

        return ax


# =============================================================================
# Main Class
# =============================================================================


class PreTrendsPower(BaseEstimator):
    """
    Pre-trends power analysis (Roth 2022).

    Computes the power of pre-trends tests to detect violations of parallel
    trends, and the minimum detectable violation (MDV).

    Parameters
    ----------
    alpha : float, default=0.05
        Significance level for the pre-trends test.
    power : float, default=0.80
        Target power level for MDV calculation.
    violation_type : str, default='linear'
        Type of violation pattern to consider:
        - 'linear': Violations follow a linear trend (most common)
        - 'constant': Same violation in all pre-periods
        - 'last_period': Violation only in the last pre-period
        - 'custom': User-specified violation pattern (via violation_weights)
    violation_weights : array-like, optional
        Custom weights for violation pattern. Length must equal number of
        pre-periods. Only used when violation_type='custom'.
    pretest_form : {'nis', 'wald'}, default='nis'
        Pre-trends test acceptance-region form:

        - ``'nis'``: Roth (2022) no-individually-significant pretest (Section
          II.A-B). Acceptance region is ``B_NIS(Σ) = { b : |b_t| <= z_{1-α/2}
          σ_t for all t }``. Power computed via multivariate normal box
          probability. This is the default, matching both the paper's
          primary analysis and the R ``pretrends`` package.
        - ``'wald'``: Noncentral chi-squared on the quadratic form
          ``δ' Σ_22^{-1} δ``. A paper-supported alternative under
          Propositions 1, 3 and 4 (the Wald acceptance region is a convex
          ellipsoid). Proposition 2 (bias amplification under a monotone
          pre-trend) is stated for the NIS box under Assumption 1 and is not
          claimed here. Use this to reproduce results computed with the
          earlier Wald default. A numerically singular or invalid pre-period
          covariance is refused: power and MDV are NaN with a ``UserWarning``
          (no valid Wald pretest exists; ``'nis'`` stays defined).

        .. versionchanged:: 3.4.0
           The default is ``'nis'``; pass ``pretest_form='wald'`` for the
           Wald form.

    Examples
    --------
    Basic usage with TwoWayFixedEffects event-study results:

    >>> from diff_diff import TwoWayFixedEffects
    >>> from diff_diff.pretrends import PreTrendsPower
    >>>
    >>> # Fit event study
    >>> twfe = TwoWayFixedEffects()
    >>> results = twfe.fit(data, outcome='y', treatment='treated',
    ...                    unit='unit', event_study=True,
    ...                    time='period', post_periods=[4, 5, 6, 7])
    >>>
    >>> # Analyze pre-trends power
    >>> pt = PreTrendsPower(alpha=0.05, power=0.80)
    >>> power_results = pt.fit(results)
    >>> print(power_results.summary())
    >>>
    >>> # Get power curve
    >>> curve = pt.power_curve(results)
    >>> curve.plot()

    Notes
    -----
    The pre-trends test is typically a joint test that all pre-period
    coefficients are zero. This test has limited power to detect small
    violations, especially when:

    1. There are few pre-periods
    2. Standard errors are large
    3. The violation pattern is smooth (e.g., linear trend)

    Passing a pre-trends test does NOT mean parallel trends holds. It means
    violations smaller than the MDV cannot be ruled out. For robust inference,
    combine with HonestDiD sensitivity analysis.

    References
    ----------
    Roth, J. (2022). Pretest with Caution: Event-Study Estimates after Testing
        for Parallel Trends. American Economic Review: Insights, 4(3), 305-322.
    """

    def __init__(
        self,
        alpha: float = 0.05,
        power: float = 0.80,
        violation_type: Literal["linear", "constant", "last_period", "custom"] = "linear",
        violation_weights: Optional[np.ndarray] = None,
        pretest_form: Literal["nis", "wald"] = "nis",
    ):
        if not 0 < alpha < 1:
            raise ValueError(f"alpha must be between 0 and 1, got {alpha}")
        if not 0 < power < 1:
            raise ValueError(f"power must be between 0 and 1, got {power}")
        if violation_type not in ["linear", "constant", "last_period", "custom"]:
            raise ValueError(
                f"violation_type must be 'linear', 'constant', 'last_period', or 'custom', "
                f"got '{violation_type}'"
            )
        if violation_type == "custom" and violation_weights is None:
            raise ValueError("violation_weights must be provided when violation_type='custom'")
        if pretest_form not in ("nis", "wald"):
            raise ValueError(f"pretest_form must be 'nis' or 'wald', got '{pretest_form}'")

        self.alpha = alpha
        self.target_power = power
        self.violation_type = violation_type
        self.violation_weights = (
            np.asarray(violation_weights) if violation_weights is not None else None
        )
        self.pretest_form = pretest_form

    # get_params/set_params come from BaseEstimator.
    _PARAM_ATTR_ALIASES = {"power": "target_power"}

    def _get_violation_weights(
        self,
        n_pre: int,
        relative_times: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        Get violation weights based on violation type.

        Parameters
        ----------
        n_pre : int
            Number of pre-treatment periods.
        relative_times : np.ndarray, optional
            Sorted relative-time labels for the pre-period coefficients
            (e.g., ``[-3, -2, -1]`` for a regular grid, ``[-5, -3, -1]``
            for an irregular grid, ``[-3, -2]`` for an anticipation-shifted
            grid with ``anticipation=1``). When provided AND
            ``violation_type='linear'``, weights are the signed offsets
            ``-t`` (= ``t_ref - t``, reference at 0) with NO L2
            normalization, so ``δ_t = M * (t_ref - t)`` and the reported
            MDV is in Roth's γ units (δ_t = γ·t convention, ``γ = -M``). When None,
            falls back to the legacy count-based ``[n_pre-1, ..., 1, 0] /
            ||·||_2`` direction (preserves the pre-PR-B shipped behavior
            for callers that bypass ``fit()`` and call this helper
            directly without relative-time labels).

        Returns
        -------
        np.ndarray
            Violation weights, with per-violation-type normalization
            conventions chosen so the magnitude `M` matches what
            ``REGISTRY.md`` documents for the pattern:

            - ``'linear'`` with ``relative_times``: ``t_ref - t`` (signed),
              NOT L2-normalized (so ``δ_t = M * (t_ref - t)`` and the
              reported MDV is ``|γ|`` in Roth's units).
            - ``'linear'`` without ``relative_times`` (legacy): the
              count-based ``[n_pre-1, ..., 0]`` direction, L2-normalized
              to unit norm (preserves pre-PR-B shipped behavior).
            - ``'constant'``: ``[1, 1, ..., 1]`` directly, NOT
              normalized — ``δ_t = M`` per period (a true level shift,
              matching the documented ``δ_t = c`` convention). PR-B R13
              fix: pre-R13 normalization gave ``δ_t = M/√K``, a silent
              rescaling that the REGISTRY/API did not document.
            - ``'last_period'``: ``[0, ..., 0, 1]`` directly. Already
              unit-norm so the post-normalization output was identical;
              the unconditional early return locks the level-shift
              contract.
            - ``'custom'``: user-supplied ``violation_weights``,
              L2-normalized to unit norm (M is the magnitude along the
              user's direction; downstream
              ``max_abs_pre_violation = M * max(|weights|)`` exposes
              the level-scale max under the MDV).
        """
        if self.violation_type == "custom":
            assert self.violation_weights is not None
            if len(self.violation_weights) != n_pre:
                raise ValueError(
                    f"violation_weights has length {len(self.violation_weights)}, "
                    f"but there are {n_pre} pre-periods"
                )
            weights = self.violation_weights.copy()
        elif self.violation_type == "linear":
            if relative_times is not None:
                # Roth (2022) line δ_t = γ · t with the reference at t = 0.
                # Weights are the SIGNED offsets t_ref - t (= -t), so
                # δ_pre = M * (t_ref - t) is a line through the reference
                # with γ = -M; power and MDV depend on |γ| only. When every
                # tested period precedes the reference (every route's
                # default) the weights equal |t|; with periods on both sides
                # of an interior reference, |t| would describe a V, not a
                # line. NO L2 normalization — keep the γ-unit scale so the
                # reported MDV is in Roth's γ units on irregular and
                # anticipation-shifted grids. Early return; skip the
                # normalize-at-end block below.
                if len(relative_times) != n_pre:
                    raise ValueError(
                        f"relative_times has length {len(relative_times)}, "
                        f"but there are {n_pre} pre-periods"
                    )
                return -np.asarray(relative_times, dtype=float)
            # Backwards-compatible fallback (no relative_times threaded):
            # legacy count-based [n_pre-1, ..., 1, 0] / ||·||_2 direction.
            # Used by callers that bypass fit() (e.g., direct
            # _get_violation_weights() unit tests) or by code paths that
            # don't have access to the actual pre-period labels.
            weights = np.arange(-n_pre + 1, 1, dtype=float)
            weights = -weights  # Now [n-1, n-2, ..., 1, 0]
        elif self.violation_type == "constant":
            # δ_t = M for all pre-periods (level shift). Skip L2
            # normalization so M is exactly the per-period level shift
            # the REGISTRY documents (`δ_t = c`). Pre-PR-B (and the
            # pre-R13 PR-B state) divided by sqrt(K), making `δ_t =
            # M/sqrt(K)` and silently re-scaling reported MDV/power on
            # constant fits by sqrt(K). PR-B R13 fix: skip the norm
            # so the public contract matches the docs.
            return np.ones(n_pre, dtype=float)
        elif self.violation_type == "last_period":
            # Violation only in last pre-period (period -1). Unnormalized
            # `[0, ..., 0, 1]` already has L2 norm 1, so this path was
            # always equivalent to the post-normalization output; keep
            # the early return for symmetry with constant + linear-with-
            # relative_times so the level-shift contract is uniform
            # across all level-pattern violation types.
            weights = np.zeros(n_pre, dtype=float)
            weights[-1] = 1.0
            return weights
        else:
            raise ValueError(f"Unknown violation_type: {self.violation_type}")

        # Normalize to unit norm (if not all zeros). The early-return
        # branches above for linear-with-relative_times, constant, and
        # last_period intentionally skip this normalization to preserve
        # the level-shift contract documented in REGISTRY.md
        # `## PreTrendsPower`. This block only fires for the linear-
        # legacy-fallback path and `violation_type='custom'`.
        norm = np.linalg.norm(weights)
        if norm > 0:
            weights = weights / norm

        return weights

    def _extract_pre_period_params(
        self,
        results: Any,
        pre_periods: Optional[List[int]] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int, Optional[np.ndarray], str]:
        """
        Extract pre-period parameters from results.

        Parameters
        ----------
        results : CallawaySantAnnaResults, SunAbrahamResults, or EventStudyResults
            Results object from event study estimation, or the unified
            event-study container from
            ``CallawaySantAnnaResults.aggregate('event_study')``,
            ``DMLDiDResults.aggregate('event_study')``, or
            ``StackedDiDResults.aggregate('event_study')`` (CS-, DML-, and
            Stacked-sourced containers only; Stacked containers require
            ``kappa_pre >= 2`` so estimated pre-periods exist).
        pre_periods : list of int, optional
            Explicit list of pre-treatment periods. If None, uses results.pre_periods.

        Returns
        -------
        effects : np.ndarray
            Pre-period effect estimates.
        ses : np.ndarray
            Pre-period standard errors.
        vcov : np.ndarray
            Variance-covariance matrix for pre-period effects.
        n_pre : int
            Number of pre-periods.
        relative_times : np.ndarray or None
            Pre-period relative-time labels (Roth's δ_t = γ·t convention),
            or None for callers that bypass the labeled-grid path.
        covariance_source : str
            Provenance label describing which covariance path the
            extraction actually took:

            - ``"full_pre_period_vcov"`` when a full pre-period
              covariance sub-block was used (CS/SA with populated
              ``event_study_vcov``, or an admitted container carrying
              ``vcov`` - the TWFE event-study surface always does;
              StackedDiD persists its
              event-study VCV in every inference mode, so Stacked
              containers always take this tier).
            - ``"diag_fallback"`` when only the per-period standard
              errors were available (bootstrap / replicate-weight CS or
              SA fits).
            - ``"placebo_draws"`` when the container is a placebo event
              study recorded by ``diagnose_design(..., event_study=True)``.

            ``DiagnosticReport`` consumes this label downstream to
            decide whether the power-tier should be conservatively
            downgraded (REPORTING.md "conservative deviation" rule),
            rather than re-inferring covariance provenance from the
            result type (which would diverge from the actual extraction
            path the moment the routing changes — see PR-B Step 3).
        """
        from diff_diff.results_base import EventStudyResults

        if isinstance(results, EventStudyResults):
            return self._extract_container_pre_period_params(results, pre_periods)

        # Try CallawaySantAnnaResults
        try:
            from diff_diff.staggered import CallawaySantAnnaResults

            if isinstance(results, CallawaySantAnnaResults):
                if results.event_study_effects is None:
                    raise ValueError(
                        f"{type(results).__name__} must have "
                        "event_study_effects. Pass the post-fit container "
                        "(compute_pretrends_power(results.aggregate("
                        "'event_study'), ...)) instead."
                    )
                _refuse_undefined_survey_df(
                    _resolve_scalar_df_survey(results),
                    [row["p_value"] for row in results.event_study_effects.values()],
                )

                # Common-reference guard, mirroring the container branch
                # and HonestDiD: multiple distinct cohort base event
                # times = pre-period coefficients normalized against
                # DIFFERENT bases (gapped universal grid, including the
                # overlapped-base layout no reference-only row marks).
                # Provenance-less universal results (pre-3.9 pickles)
                # must not FAIL OPEN: derive from the materialized
                # reference cells; warn fail-safe when absent.
                _ref_e = getattr(results, "reference_event_times", None)
                if _ref_e is None and getattr(results, "base_period", None) == "universal":
                    _gte = getattr(results, "group_time_effects", None) or {}
                    _derived = {t - g for (g, t), _d in _gte.items() if _d.get("is_reference")}
                    if _derived:
                        _ref_e = tuple(sorted(_derived))
                    else:
                        warnings.warn(
                            "This CallawaySantAnna base_period='universal' "
                            "result carries no reference_event_times "
                            "provenance and no materialized reference "
                            "cells, so a common reference period cannot "
                            "be verified (a gapped time grid may mix "
                            "cohort-specific bases). Re-fit with the "
                            "current version to record provenance.",
                            UserWarning,
                            stacklevel=4,
                        )
                if _ref_e is not None and len(set(_ref_e)) > 1:
                    raise ValueError(
                        "PreTrendsPower requires pre-period coefficients "
                        "normalized against one common reference period, "
                        "but this CallawaySantAnna base_period='universal' "
                        "fit selected cohort-specific positional bases at "
                        f"event times {sorted(set(_ref_e))} (gapped time "
                        "grid). The hypothesized violation delta is "
                        "defined relative to one reference, so power/MDV "
                        "over mixed-base coefficients target an "
                        "ill-defined alternative. Re-estimate on a "
                        "consecutive (ungapped) time grid so every "
                        "cohort's base falls at the same event time."
                    )

                # Varying-base interpretation warning (twin of HonestDiD's
                # universal-base warning): the built-in ``linear``
                # violation constructs delta as a slope on RELATIVE TIME,
                # which assumes pre-treatment coefficients are LEVELS
                # against one common reference. With base_period="varying"
                # (the CS default), pre-treatment effects are
                # consecutive-period comparisons - under a linear trend
                # they are constant increments, not values proportional to
                # |event_time| - so linear power/MDV target a different
                # violation shape. Scoped to the LINEAR benchmark: the
                # constant/last_period/custom vectors are user-specified
                # in coefficient space.
                if (
                    getattr(results, "base_period", None) != "universal"
                    and getattr(self, "violation_type", "linear") == "linear"
                ):
                    warnings.warn(
                        "PreTrendsPower on CallawaySantAnna results with "
                        "base_period='varying': pre-treatment coefficients "
                        "are consecutive-period comparisons, but the "
                        "'linear' violation benchmark assumes level "
                        "coefficients against a common reference period, "
                        "so linear power/MDV target a different violation "
                        "shape. Re-run with CallawaySantAnna("
                        "base_period='universal') for Roth-faithful linear "
                        "benchmarks.",
                        UserWarning,
                        stacklevel=4,
                    )

                # Get pre-period effects. Anticipation-aware cutoff per
                # REGISTRY.md §CallawaySantAnna lines 355-395: with
                # ``anticipation=k``, true pre-periods are ``t < -k``;
                # ``t ∈ [-k, -1]`` is the anticipation window and must
                # not be used for pre-trends power. Filter out
                # normalization constraints (the ``is_reference`` row; 4.0,
                # row M-093) and non-finite SEs as well.
                _ant = getattr(results, "anticipation", 0) or 0
                try:
                    _ant = int(_ant)
                except (TypeError, ValueError):
                    _ant = 0
                _pre_cutoff = -_ant
                # ``safe_inference`` treats ``se <= 0`` as undefined
                # inference; filter the same way here so pre-trends
                # power never silently includes rows whose per-period
                # SE collapsed (round-33 P0 CI review on PR #318).
                pre_effects = {
                    t: data
                    for t, data in results.event_study_effects.items()
                    if t < _pre_cutoff
                    and not data.get("is_reference", False)
                    and np.isfinite(data.get("se", np.nan))
                    and float(data.get("se", 0.0)) > 0
                }

                if not pre_effects:
                    raise ValueError("No pre-treatment periods found in event study.")

                # An explicitly requested pre-period subset is honored,
                # never silently ignored (mirrors the container branch).
                if pre_periods is not None:
                    _missing = [t for t in sorted(pre_periods) if t not in pre_effects]
                    if _missing:
                        raise ValueError(
                            f"Requested pre_periods {_missing} are not "
                            f"eligible pre-treatment periods in this event "
                            f"study (eligible: {sorted(pre_effects)})."
                        )
                    pre_effects = {t: pre_effects[t] for t in sorted(pre_periods)}
                    if not pre_effects:
                        raise ValueError(
                            "Pre-trends power analysis requires at least "
                            "one pre-period; the requested pre_periods "
                            "subset is empty."
                        )

                pre_periods = sorted(pre_effects.keys())
                n_pre = len(pre_periods)

                effects = np.array([pre_effects[t]["effect"] for t in pre_periods])
                ses = np.array([pre_effects[t]["se"] for t in pre_periods])

                # Route through full event_study_vcov when available
                # (CS fits at staggered_results.py:126-128; bootstrap CS
                # fits carry the covariance of their bootstrap draws).
                # Replicate-weight CS fits clear it, falling through to diag.
                vcov, covariance_source = _extract_event_study_vcov_subblock(
                    results, pre_periods, ses
                )

                # Roth's linear violation is defined relative to the
                # NORMALIZED ZERO (his omitted period is labeled t=0):
                # delta must vanish at the omitted reference, so relative
                # times are measured FROM it - t - t_ref - not from
                # treatment (the _coerce_relative_times_from_reference
                # precedent).
                # Universal fits carry the anchor as the singleton
                # reference_event_times; varying fits have no common
                # reference (raw labels retained under the varying-base
                # warning; transformation tracked in TODO.md).
                if _ref_e is not None and len(set(_ref_e)) == 1:
                    _anchor = float(next(iter(set(_ref_e))))
                    relative_times = np.asarray(
                        [float(t) - _anchor for t in pre_periods], dtype=float
                    )
                else:
                    relative_times = np.asarray(pre_periods, dtype=float)
                return effects, ses, vcov, n_pre, relative_times, covariance_source
        except ImportError:
            pass

        # Try SunAbrahamResults
        try:
            from diff_diff.sun_abraham import SunAbrahamResults

            if isinstance(results, SunAbrahamResults):
                _refuse_undefined_survey_df(
                    _resolve_scalar_df_survey(results),
                    [row["p_value"] for row in results.event_study_effects.values()],
                )
                # Common-reference guard (mirrors the container route). A
                # SunAbraham fit records more than one base when some cohort
                # was not observed at e = -1 - anticipation and is normalized
                # at its latest observed pre-treatment period instead.
                _sa_ref_e = getattr(results, "reference_event_times", None)
                if _sa_ref_e is not None and len(set(_sa_ref_e)) > 1:
                    raise ValueError(
                        "PreTrendsPower requires pre-period coefficients "
                        "normalized against one common reference period, but "
                        "this SunAbraham fit records DISTINCT normalization "
                        f"bases at event times {sorted(set(_sa_ref_e))}. The "
                        "hypothesized violation delta is defined relative to "
                        "one reference, so power/MDV over mixed-base "
                        "coefficients target an ill-defined alternative. This "
                        "arises when a cohort is not observed at the reference "
                        "relative period (see the fit-time warning naming the "
                        "cohort) - re-estimate on a panel in which every "
                        "cohort is observed at one common pre-treatment "
                        "relative period."
                    )
                # Same anticipation-aware pre-period cutoff as
                # CallawaySantAnna above.
                _ant = getattr(results, "anticipation", 0) or 0
                try:
                    _ant = int(_ant)
                except (TypeError, ValueError):
                    _ant = 0
                _pre_cutoff = -_ant
                # Mirror the ``se > 0`` filter applied on the CS branch.
                pre_effects = {
                    t: data
                    for t, data in results.event_study_effects.items()
                    if t < _pre_cutoff
                    and not data.get("is_reference", False)
                    and np.isfinite(data.get("se", np.nan))
                    and float(data.get("se", 0.0)) > 0
                }

                if not pre_effects:
                    raise ValueError("No pre-treatment periods found in event study.")

                # Honor an explicitly requested pre-period subset (mirrors
                # the CS branch above).
                if pre_periods is not None:
                    _missing = [t for t in sorted(pre_periods) if t not in pre_effects]
                    if _missing:
                        raise ValueError(
                            f"Requested pre_periods {_missing} are not "
                            f"eligible pre-treatment periods in this event "
                            f"study (eligible: {sorted(pre_effects)})."
                        )
                    pre_effects = {t: pre_effects[t] for t in sorted(pre_periods)}
                    if not pre_effects:
                        raise ValueError(
                            "Pre-trends power analysis requires at least "
                            "one pre-period; the requested pre_periods "
                            "subset is empty."
                        )

                pre_periods = sorted(pre_effects.keys())
                n_pre = len(pre_periods)

                effects = np.array([pre_effects[t]["effect"] for t in pre_periods])
                ses = np.array([pre_effects[t]["se"] for t in pre_periods])

                # Route through full event_study_vcov when available
                # (non-bootstrap SA fits: the covariance of the averages, with the
                # variance of the estimated cohort shares unless they are held fixed).
                # Bootstrap SA fits and replicate-weight survey fits clear
                # event_study_vcov, falling through to diag.
                vcov, covariance_source = _extract_event_study_vcov_subblock(
                    results, pre_periods, ses
                )

                # SunAbraham omits its COMMON reference (e = -1 - anticipation,
                # or the one fallback period every cohort shares when no
                # cohort is observed there): anchor Roth's linear violation
                # at that base (see the CS branch for the normalization
                # rationale). The recorded singleton wins; results without the
                # provenance field keep the `reference_period` anchor.
                _sa_ref = (
                    next(iter(set(_sa_ref_e)))
                    if _sa_ref_e is not None and len(set(_sa_ref_e)) == 1
                    else getattr(results, "reference_period", None)
                )
                if _sa_ref is None:
                    _sa_ref = -1 - int(getattr(results, "anticipation", 0) or 0)
                relative_times = np.asarray(
                    [float(t) - float(_sa_ref) for t in pre_periods], dtype=float
                )
                return effects, ses, vcov, n_pre, relative_times, covariance_source
        except ImportError:
            pass

        raise TypeError(
            f"Unsupported results type: {type(results)}. "
            "Expected CallawaySantAnnaResults, "
            "SunAbrahamResults, or an EventStudyResults container (the "
            "TwoWayFixedEffects event-study mode, "
            "CallawaySantAnnaResults.aggregate('event_study'), "
            "DMLDiDResults.aggregate('event_study'), or "
            "StackedDiDResults.aggregate('event_study'))."
        )

    def _extract_calendar_container_pre_period_params(
        self,
        surface: Any,
        pre_periods: Optional[List[int]] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int, Optional[np.ndarray], str]:
        """Calendar-scale container branch (TWFE event-study mode, M-010).

        Reconstructs EXACTLY the inputs the former native per-period-dict
        branch read: the pre-period set from
        the container's authoritative ``post_periods`` partition
        provenance (never a positional split), per-period effects/SEs,
        the pre-period vcov sub-block via the container's explicit
        ``vcov_index``, and - critically - the ``reference_period``
        plumbed through ``_coerce_relative_times_from_reference``, so
        Roth's gamma-unit relative times, the string-label degradation
        warning, and the REGISTRY gamma-unit contract are reproduced
        exactly (the native route is NOT arithmetic-free: it subtracts
        labels from the reference).

        Unlike HonestDiD's calendar route, this one is NOT
        geometry-scoped: power/MDV consume pre-period coefficients and
        ref-relative offsets, which are well-defined for arbitrary
        (non-suffix) declared partitions and non-last references.
        """
        if surface.source != "TwoWayFixedEffects":
            raise TypeError(
                "PreTrendsPower accepts calendar-scale EventStudyResults "
                "containers from the TwoWayFixedEffects event-study mode "
                f"only (got source={surface.source!r})."
            )
        if surface.post_periods is None:
            raise TypeError(
                "PreTrendsPower requires the calendar container's "
                "post_periods partition provenance (present on "
                "producer-built TwoWayFixedEffects event-study surfaces); "
                "a calendar surface without it cannot be partitioned into "
                "pre/post periods - the partition is not recoverable from "
                "event_time positions."
            )

        _all_labels = surface.event_time.tolist()
        if len(set(_all_labels)) != len(_all_labels):
            raise ValueError(
                "The event-study container carries duplicate event_time "
                f"labels ({_all_labels}); each horizon must appear "
                "exactly once."
            )

        _refuse_undefined_survey_df(surface.df_survey, surface.p_value)
        ref_rows = surface.event_time[surface.is_reference].tolist()
        if len(ref_rows) != 1:
            raise ValueError(
                "PreTrendsPower requires exactly one reference row on a "
                f"calendar-scale container (got {sorted(ref_rows)}): "
                "relative times are computed against the single omitted "
                "reference period."
            )
        ref = ref_rows[0]

        post_set = set(surface.post_periods)
        _by_label = {t: i for i, t in enumerate(_all_labels)}
        # The calendar complement rule for the declared pre grid; the
        # eligible set then drops the reference and unusable-inference rows
        # in CHRONOLOGICAL (sorted) order.
        declared_pre = [p for p in _calendar_order(surface) if p not in post_set]
        if len(declared_pre) == 0:
            raise ValueError(
                "No pre-treatment periods found in results. "
                "Pre-trends power analysis requires pre-period coefficients. "
                "If you estimated all periods as post_periods, use the pre_periods "
                "parameter to specify which are actually pre-treatment."
            )
        # R9: the finite-EFFECT conjunct guards hand-built containers
        # carrying a NaN/Inf coefficient beside a finite SE (producer
        # surfaces NaN the whole inference row, so first-party behavior
        # is unchanged; the native/relative routes' SE-only filters are
        # the TODO.md one-contract alignment row).
        eligible_pre = [
            p
            for p in declared_pre
            if not bool(surface.is_reference[_by_label[p]])
            and np.isfinite(surface.att[_by_label[p]])
            and np.isfinite(surface.se[_by_label[p]])
            and surface.se[_by_label[p]] > 0
        ]

        if pre_periods is not None:
            # R8: an explicit selection is VALIDATED, never silently
            # filtered or left in caller order (the relative container
            # route's contract): unknown labels, the reference row,
            # rows with unusable inference, and duplicates all fail
            # loud, and the validated selection is arranged in calendar
            # chronology before effects/weights/VCV construction -
            # positional alternatives (last_period, custom weights)
            # must target the chronological grid, not argument order.
            from diff_diff.results_base import (
                _calendar_match_key,
                _canonical_calendar_label,
            )

            # Matched by exact period (``_calendar_match_key``): numpy
            # selectors and aware timestamps in another zone compare equal
            # to the stored labels but can hash differently.
            requested = [_canonical_calendar_label(t) for t in pre_periods]
            req_keys = [_calendar_match_key(t) for t in requested]
            if len(set(req_keys)) != len(req_keys):
                raise ValueError(
                    f"Requested pre_periods contain duplicate labels "
                    f"({requested}); the pre-period selection is ambiguous."
                )
            elig_keys = {_calendar_match_key(p) for p in eligible_pre}
            missing = [t for t, k in zip(requested, req_keys) if k not in elig_keys]
            if missing:
                raise ValueError(
                    f"Requested pre_periods {missing} are not eligible "
                    f"pre-treatment periods on this event-study surface "
                    f"(eligible: {eligible_pre})."
                )
            _req = set(req_keys)
            estimated_pre_periods = [p for p in eligible_pre if _calendar_match_key(p) in _req]
        else:
            estimated_pre_periods = eligible_pre

        if len(estimated_pre_periods) == 0:
            raise ValueError(
                "No estimated pre-period coefficients found. "
                "The pre-trends test requires at least one estimated "
                "pre-period coefficient (excluding the reference period)."
            )

        n_pre = len(estimated_pre_periods)
        effects = np.array([float(surface.att[_by_label[p]]) for p in estimated_pre_periods])
        ses = np.array([float(surface.se[_by_label[p]]) for p in estimated_pre_periods])

        # Hardened extraction shared with the relative container route:
        # duplicate or incomplete vcov_index fails loud, the sub-block
        # passes _validate_vcov_subblock (allow_singular=True: NIS keeps its
        # documented singular handling; the Wald form refuses a numerically
        # singular block in _wald_precision), and the diagonal fallback is
        # reserved for a vcov-less container.
        vcov, covariance_source = _extract_container_vcov_subblock(
            surface, estimated_pre_periods, ses
        )

        # Gamma-unit plumbing (the native branch's tail, verbatim
        # semantics): numeric/Period/Timestamp labels subtract to Roth
        # relative offsets; string labels degrade to None with the
        # helper's pinned UserWarning (MDV then NOT in gamma units).
        rows = [_by_label[p] for p in estimated_pre_periods]
        first, last = min(*rows, _by_label[ref]), max(*rows, _by_label[ref])
        calendar = _all_labels[first : last + 1]
        if surface._declared_categories is None:
            relative_times = _coerce_relative_times_from_reference(
                estimated_pre_periods, ref, calendar
            )
        else:
            # Label differences are distances only where the labels run with the
            # declared order (not for months 11 < 12 < 1 < 2). Every period between
            # the tested ones and the reference counts, tested or not.
            relative_times = _coerce_relative_times_from_reference(calendar, ref, calendar)
            if relative_times is None:
                pass
            elif np.all(np.diff(relative_times) > 0):
                relative_times = relative_times[np.array(rows) - first]
            else:
                warnings.warn(
                    "PreTrendsPower: the period labels do not increase in the order the "
                    "time column declares, so relative times cannot be read from them. "
                    "Linear-violation weights use the count-based direction and the "
                    "reported MDV is not in Roth (2022) gamma units. Number the periods "
                    "in order to obtain it.",
                    UserWarning,
                    stacklevel=3,
                )
                relative_times = None
        if (
            self.violation_type == "linear"
            and relative_times is not None
            and _are_calendar_codes_with_gaps([*estimated_pre_periods, ref])
        ):
            # Naming the labels also makes Python show the warning for each set of them.
            names = [str(p) for p in [*estimated_pre_periods, ref]]
            shown = ", ".join(names if len(names) <= 6 else [*names[:3], "...", *names[-2:]])
            warnings.warn(
                f"PreTrendsPower: the period labels {shown} look like calendar codes (such "
                "as 202312, 202401 for months), whose differences as numbers do not count "
                "periods. The linear violation uses these differences, so its weights and "
                "the MDV do not describe a trend per period. Fit the event study again "
                "with pandas.Period labels, or number the periods 0, 1, 2, ...",
                UserWarning,
                stacklevel=2,
            )
        return effects, ses, vcov, n_pre, relative_times, covariance_source

    def _extract_container_pre_period_params(
        self,
        surface: Any,
        pre_periods: Optional[List[int]] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int, Optional[np.ndarray], str]:
        """Container branch of ``_extract_pre_period_params``.

        Consumes the unified ``EventStudyResults`` surface produced by
        ``CallawaySantAnnaResults.aggregate('event_study')``,
        ``DMLDiDResults.aggregate('event_study')`` (row M-093 amendment;
        same staggered ATT(g,t) payload and semantics as CS), or
        ``StackedDiDResults.aggregate('event_study')`` (row M-024;
        Stacked containers require ``kappa_pre >= 2`` so estimated
        pre-periods exist). Admission is
        SOURCE-SCOPED: containers from other producers are rejected rather
        than silently admitted - widening is a per-estimator methodology
        decision in each estimator's own ``aggregate()`` migration (row
        M-093). dCDH containers in particular are rejected BY DESIGN:
        their ``l1_first_switch`` placebo rows are a different estimand
        from pre-trend coefficients, and PreTrendsPower has no native dCDH
        branch either.
        """
        # Calendar-scale surfaces (the TWFE event-study mode, row M-010)
        # route into the native-branch reconstruction - the relative-scale
        # arithmetic below (anticipation cutoffs, float(ref) coercion)
        # never applies to calendar labels.
        if surface.time_scale == "calendar":
            return self._extract_calendar_container_pre_period_params(surface, pre_periods)

        if surface.source not in (
            "CallawaySantAnnaResults",
            "StackedDiDResults",
            "DMLDiDResults",
        ):
            raise TypeError(
                "PreTrendsPower accepts EventStudyResults containers "
                "produced by CallawaySantAnnaResults.aggregate("
                "'event_study'), DMLDiDResults.aggregate('event_study'), "
                "StackedDiDResults.aggregate("
                "'event_study'), or the TwoWayFixedEffects event-study "
                "mode (calendar-scale surfaces) only "
                f"(got source={surface.source!r}). For other estimators "
                "pass the native results object where supported "
                "(CallawaySantAnnaResults or "
                "SunAbrahamResults); EfficientDiDResults, "
                "ImputationDiDResults and ContinuousDiDResults containers "
                "are rejected BY DESIGN "
                "(their surfaces carry no joint event-study covariance - "
                "per-horizon SEs only - and ContinuousDiD's binarized "
                "bins additionally carry no reference-period "
                "normalization unless base_period='universal'; see the "
                "REGISTRY EfficientDiD, "
                "ImputationDiD and ContinuousDiD Notes); "
                "TwoStageDiDResults container "
                "is not supported: no normalization is derived "
                "- analytical fits carry the joint Gardner-GMM covariance, "
                "but the pre-period coefficients are stage-1 residual "
                "means, not contrasts against a reference period (see the "
                "REGISTRY TwoStageDiD Note); "
                "HeterogeneousAdoptionDiDEventStudyResults container "
                "is not supported: it has no joint cross-horizon "
                "covariance (per-horizon independent sandwiches only) - its coefficients ARE reference-normalized "
                "(each horizon differences against the F-1 anchor), but "
                "the anchor row itself is omitted from the container (its "
                "coefficient is identically zero and the WAS is not "
                "identified there), so no reference row exists for the "
                "consumer grid (see the REGISTRY "
                "HeterogeneousAdoptionDiD Note)."
            )
        # StackedDiD containers are admitted with the warning below (REGISTRY,
        # row M-024).
        if surface.source != "StackedDiDResults":
            _refuse_undefined_survey_df(surface.df_survey, surface.p_value)
        _producer = surface.source.replace("Results", "")
        if surface.time_scale != "relative":
            raise TypeError(
                "PreTrendsPower requires a relative-time event-study "
                f"container; got time_scale={surface.time_scale!r}."
            )

        # Containers are publicly constructible: duplicate event-time
        # labels would make every label-keyed subset below ambiguous.
        _all_labels = surface.event_time.tolist()
        if len(set(_all_labels)) != len(_all_labels):
            raise ValueError(
                "The event-study container carries duplicate event_time "
                f"labels ({_all_labels}); each horizon must appear "
                "exactly once."
            )

        # Common-reference guard: cohort-level normalization-base
        # provenance (mirrors the fit-time CS branch and HonestDiD). A
        # universal container WITHOUT the field (hand-built - CS-produced
        # containers always record it) cannot be verified: warn
        # fail-safe rather than fail open silently.
        _ref_e = surface.reference_event_times
        if _ref_e is None and surface.base_period == "universal":
            warnings.warn(
                f"This {_producer} event-study container carries no "
                "reference_event_times provenance, so a common reference "
                "period cannot be verified (a universal base on a gapped "
                "time grid may mix cohort-specific bases). Producer-built "
                "containers record it - re-aggregate from the fitted "
                "results object.",
                UserWarning,
                stacklevel=4,
            )
        if _ref_e is not None and len(set(_ref_e)) > 1:
            raise ValueError(
                "PreTrendsPower requires pre-period coefficients "
                "normalized against one common reference period, but "
                f"this {_producer} container records DISTINCT "
                "normalization bases at event times "
                f"{sorted(set(_ref_e))}. The hypothesized violation "
                "delta is defined relative to one reference, so "
                "power/MDV over mixed-base coefficients target an "
                "ill-defined alternative. For CallawaySantAnna and DMLDiD "
                "this arises from base_period='universal' on a gapped time "
                "grid - re-estimate on a consecutive (ungapped) time "
                "grid so every cohort's base falls at the same event "
                "time."
            )

        # Varying-base interpretation warning, mirroring the fit-time CS
        # branch (and HonestDiD's container fail-safe): base_period=None
        # (unknown provenance, e.g. hand-built) cannot be verified, so it
        # warns too. CS-produced containers always carry the real value.
        # Scoped to the LINEAR benchmark (the built-in construction the
        # warning is about); other violation vectors are user-specified
        # in coefficient space.
        if (
            surface.base_period != "universal"
            and getattr(self, "violation_type", "linear") == "linear"
        ):
            provenance_clause = (
                "This container carries no base_period provenance, so the "
                "base-period regime cannot be verified. "
                if surface.base_period is None
                else "With base_period='varying', pre-treatment "
                "coefficients are consecutive-period comparisons, but the "
                "'linear' violation benchmark assumes level coefficients "
                "against a common reference period, so linear power/MDV "
                "target a different violation shape. "
            )
            _bp_producer = {
                "CallawaySantAnnaResults": "CallawaySantAnna",
                "DMLDiDResults": "DMLDiD",
            }.get(surface.source)
            remedy_clause = (
                f"Re-run with {_bp_producer}(base_period='universal') "
                "for Roth-faithful linear benchmarks."
                if _bp_producer is not None
                else "Rebuild the container from the fitted results "
                "object (producer-built containers record the true "
                "regime)."
            )
            warnings.warn(
                f"PreTrendsPower on a {_producer} event-study "
                "container without a universal (common-reference) base. "
                + provenance_clause
                + remedy_clause,
                UserWarning,
                stacklevel=4,
            )

        # Anticipation-aware cutoff, mirroring the fit-time CS branch: with
        # anticipation=k, true pre-periods are t < -k. The container's
        # anticipation provenance field carries the fit's value (None on a
        # hand-built container -> 0).
        _ant = int(surface.anticipation or 0)
        _pre_cutoff = -_ant
        keep = (
            (~surface.is_reference)
            & np.isfinite(surface.se)
            & (surface.se > 0)
            & (surface.event_time < _pre_cutoff)
        )

        # Withheld-inference transparency (row M-024, StackedDiD
        # admission; sibling of the HonestDiD container branch): a
        # retained row with finite se but non-finite p_value means the
        # producer withheld/never computed its per-row inference
        # (StackedDiD's hc2_bm BM-DOF fail-close and replicate-undefined
        # designs both emit this shape). Power/MDV consume only the
        # coefficients and covariance - both valid - so the rows are
        # ADMITTED with a warning (no-silent-failures). Deliberately NO
        # df_survey conjunct: pretrends never reads df_survey, so its
        # output is finite in every df state. Shape-descriptive by
        # design; source-scoped so no CS-path behavior changes.
        if surface.source == "StackedDiDResults":
            _withheld = keep & ~np.isfinite(surface.p_value)
            if bool(np.any(_withheld)):
                warnings.warn(
                    "This container carries non-reference rows whose "
                    "stored per-row inference is withheld/undefined "
                    "(finite se, non-finite p_value) at event times "
                    f"{surface.event_time[_withheld].tolist()}; results "
                    "are computed from the point estimates and "
                    "covariance alone, using this consumer's own "
                    "reference distribution.",
                    UserWarning,
                    stacklevel=4,
                )

        if not keep.any():
            raise ValueError("No pre-treatment periods found in event study.")

        # CHRONOLOGICAL order, not row order: positional violation
        # patterns (last_period assigns weights[-1] to the final entry;
        # user-supplied custom weights are positional too) silently
        # mis-map on a hand-built container whose rows arrive unsorted.
        keep_idx = np.where(keep)[0]
        keep_idx = keep_idx[np.argsort(surface.event_time[keep_idx])]
        pre_list = list(surface.event_time[keep_idx].tolist())
        effects = np.asarray(surface.att[keep_idx], dtype=float)
        ses = np.asarray(surface.se[keep_idx], dtype=float)

        # An explicitly requested pre-period subset is honored, never
        # silently ignored: every requested label must be an eligible
        # pre-period on this surface, and effects/SEs/VCV subset to
        # exactly that (sorted) set.
        if pre_periods is not None:
            from diff_diff.results_base import (
                _calendar_match_key,
                _canonical_calendar_label,
            )

            # Matched by exact period (``_calendar_match_key``): numpy
            # selectors and aware timestamps in another zone compare equal
            # to the stored labels but can hash differently.
            requested = sorted(_canonical_calendar_label(t) for t in pre_periods)
            _pre_keys = {_calendar_match_key(t) for t in pre_list}
            missing = [t for t in requested if _calendar_match_key(t) not in _pre_keys]
            if missing:
                raise ValueError(
                    f"Requested pre_periods {missing} are not eligible "
                    f"pre-treatment periods on this event-study surface "
                    f"(eligible: {pre_list})."
                )
            _req_keys = {_calendar_match_key(t) for t in requested}
            sel = [i for i, t in enumerate(pre_list) if _calendar_match_key(t) in _req_keys]
            pre_list = [pre_list[i] for i in sel]
            effects = effects[sel]
            ses = ses[sel]
            if not pre_list:
                raise ValueError(
                    "Pre-trends power analysis requires at least one "
                    "pre-period; the requested pre_periods subset is empty."
                )

        vcov, covariance_source = _extract_container_vcov_subblock(surface, pre_list, ses)

        # Anchor Roth's linear violation at the omitted reference (see the
        # native CS branch for the normalization rationale): the single
        # marked reference row, else the singleton reference_event_times
        # provenance (a universal fit whose base row was trimmed), else no
        # common reference exists (varying) and raw labels are retained
        # under the varying-base warning.
        _ref_rows = surface.event_time[surface.is_reference].tolist()
        _anchor: Optional[float]
        if len(_ref_rows) == 1:
            _anchor = float(_ref_rows[0])
        elif _ref_e is not None and len(set(_ref_e)) == 1:
            _anchor = float(next(iter(set(_ref_e))))
        else:
            _anchor = None
        if _anchor is not None:
            relative_times = np.asarray([float(t) - _anchor for t in pre_list], dtype=float)
        else:
            relative_times = np.asarray(pre_list, dtype=float)
        return effects, ses, np.asarray(vcov), len(pre_list), relative_times, covariance_source

    def _compute_power(
        self,
        M: float,
        weights: np.ndarray,
        vcov: np.ndarray,
    ) -> Tuple[float, float, float, float]:
        """Dispatch to the configured pretest form (NIS by default)."""
        if self.pretest_form == "nis":
            return self._compute_power_nis(M, weights, vcov)
        return self._compute_power_wald(M, weights, vcov)

    def _compute_power_wald(
        self,
        M: float,
        weights: np.ndarray,
        vcov: np.ndarray,
    ) -> Tuple[float, float, float, float]:
        """
        Compute power to detect violation of magnitude M under the Wald form.

        Wald pre-trends test: H0: delta = 0 vs H1: delta != 0. Under H1 with
        violation delta = M * weights, the test statistic ``delta' V^{-1} delta``
        follows a non-central chi-squared distribution with df=K and
        noncentrality lambda = M^2 * (w' V^{-1} w). Convex (ellipsoid)
        acceptance region, so Propositions 1+3+4 of Roth (2022) all apply.

        Parameters
        ----------
        M : float
            Violation magnitude.
        weights : np.ndarray
            Normalized violation pattern.
        vcov : np.ndarray
            Variance-covariance matrix.

        Returns
        -------
        power : float
            Power to detect this violation.
        noncentrality : float
            Non-centrality parameter.
        test_stat : float
            Expected test statistic under H1.
        critical_value : float
            Critical value for the test.
        """
        n_pre = len(weights)

        # Violation vector: delta = M * weights
        delta = M * weights

        # Critical value from chi-squared distribution (``isf`` stays finite
        # for alpha below 1e-16, where ``ppf(1 - alpha)`` is inf).
        critical_value = float(stats.chi2.isf(self.alpha, df=n_pre))

        # Non-centrality parameter lambda = delta' V^{-1} delta. A numerically
        # singular or invalid covariance has no valid Wald pretest: return NaN
        # (the public entry points warn once; see _wald_precision).
        vcov_inv, _ = _wald_precision(vcov)
        if vcov_inv is None:
            nan = float("nan")
            return nan, nan, nan, critical_value
        noncentrality = float(delta @ vcov_inv @ delta)

        # Power = P(chi2_nc > critical_value); exactly alpha with no violation.
        power = _wald_power_from_nc(noncentrality, critical_value, n_pre, self.alpha)

        # Expected test statistic under H1
        test_stat = n_pre + noncentrality  # Mean of non-central chi2

        return power, noncentrality, test_stat, critical_value

    def _compute_power_nis(
        self,
        M: float,
        weights: np.ndarray,
        vcov: np.ndarray,
    ) -> Tuple[float, float, float, float]:
        """
        Compute power to detect violation of magnitude M under the NIS form.

        NIS (no-individually-significant) pre-trends test: passes iff every
        pre-period coefficient lies within its own ``+/- z_{1-alpha/2} * sigma_t``
        confidence interval. Roth (2022) Section II.A-B; matches the empirical
        convention used in 12 of 12 surveyed papers (Section I.B).

        Under H1 with violation ``delta_pre = M * weights``, the rejection
        probability is computed via the centered change-of-variable
        ``Y = beta_hat_pre - delta_pre ~ N(0, Sigma_22)``:

        .. math::
            \\text{Power} = 1 - P\\bigl(Y_t \\in [-z\\sigma_t - \\delta_t,
                                                 z\\sigma_t - \\delta_t]
                                       \\text{ for all } t\\bigr)

        Implemented via ``scipy.stats.multivariate_normal.cdf`` with
        rectangular bounds (Genz method; supports K up to ~20 cleanly).

        Parameters
        ----------
        M : float
            Violation magnitude.
        weights : np.ndarray
            Violation pattern (Linear: ``t_ref - t`` directly when fit() threads
            ``relative_times``; constant / last_period / custom: unit-normalized).
        vcov : np.ndarray
            Variance-covariance matrix Sigma_22 of the pre-period coefficients.

        Returns
        -------
        power : float
            Probability the NIS test rejects under the alternative.
        noncentrality : float
            ``np.nan``. NIS does not have a noncentrality scalar; the
            equivalent NIS-specific output is ``nis_box_probability`` (the
            acceptance probability ``1 - power``) stored on
            ``PreTrendsPowerResults``.
        test_stat : float
            ``np.nan``. NIS rejects via a rectangular acceptance event,
            not a scalar test statistic.
        critical_value : float
            ``z_{1-alpha/2}``, the per-period normal critical value used
            to define ``B_NIS(Sigma)``.
        """
        z_alpha = _two_sided_z(self.alpha)
        # Centralized analytical-or-MC fallback (module-level helper);
        # handles both exception and non-finite-CDF cases.
        accept_prob = _compute_nis_acceptance_prob(M, weights, vcov, z_alpha)
        power = float(1.0 - accept_prob)
        return power, float("nan"), float("nan"), z_alpha

    def _compute_mdv(
        self,
        weights: np.ndarray,
        vcov: np.ndarray,
    ) -> float:
        """Dispatch to the configured pretest form (NIS by default)."""
        if self.pretest_form == "nis":
            return self._compute_mdv_nis(weights, vcov)
        return self._compute_mdv_wald(weights, vcov)

    def _compute_mdv_wald(
        self,
        weights: np.ndarray,
        vcov: np.ndarray,
    ) -> float:
        """
        Compute minimum detectable violation under the Wald form.

        Find the smallest M such that ``_compute_power_wald(M, weights, vcov)
        >= target_power``. Uses binary search on the noncentrality parameter,
        then converts back to M via ``nc = M^2 * (w' V^{-1} w)``.

        Parameters
        ----------
        weights : np.ndarray
            Normalized violation pattern.
        vcov : np.ndarray
            Variance-covariance matrix.

        Returns
        -------
        mdv : float
            Minimum detectable violation in units of M (interpreted relative
            to the ``weights`` direction; for linear weights threaded with
            ``relative_times``, this is Roth's gamma in MDV units — see
            ``_get_violation_weights``).
        """
        n_pre = len(weights)

        # A numerically singular or invalid covariance has no valid Wald
        # pretest: NaN, checked before the search can return inf.
        vcov_inv, _ = _wald_precision(vcov)
        if vcov_inv is None:
            return float("nan")

        # With no violation the Wald test rejects at rate alpha, so a target
        # power at or below alpha is met at M = 0 (full-rank covariance,
        # checked above).
        if self.target_power <= self.alpha:
            return 0.0

        # Critical value (``isf``: finite at tiny alpha, see _compute_power_wald)
        critical_value = float(stats.chi2.isf(self.alpha, df=n_pre))

        # nc = delta' V^{-1} delta = M^2 * w' V^{-1} w
        w_Vinv_w = float(weights @ vcov_inv @ weights)
        if not w_Vinv_w > 0:
            # All-zero weights: no violation direction, power stays at alpha.
            return np.inf

        def power_minus_target(nc: float) -> float:
            return _wald_power_from_nc(nc, critical_value, n_pre, self.alpha) - self.target_power

        # Bracket the noncentrality: double the upper end, evaluating each
        # endpoint, until power there reaches the target. At a finite cutoff
        # power tends to 1, so only a target out of reach by 2**40 is inf.
        nc_high = 1.0
        while power_minus_target(nc_high) < 0:
            if nc_high >= 2.0**40:
                return np.inf
            nc_high *= 2.0
        try:
            target_nc = float(optimize.brentq(power_minus_target, 0.0, nc_high))
        except (ValueError, RuntimeError):
            # f(0) < 0 <= f(nc_high) holds by construction; bisect.
            lo, hi = 0.0, nc_high
            for _ in range(200):
                mid = 0.5 * (lo + hi)
                if power_minus_target(mid) < 0:
                    lo = mid
                else:
                    hi = mid
            target_nc = hi

        # Convert to M, then make sure the reported MDV meets the target with
        # the same power computation fit() uses: brentq's absolute tolerance
        # can leave the root a hair short. Step up from one ulp, doubling, so
        # the loop ends (power at sqrt(nc_high / wPw) meets the target).
        mdv = float(np.sqrt(target_nc / w_Vinv_w))

        def power_at_m(m: float) -> float:
            delta = m * weights
            return _wald_power_from_nc(
                float(delta @ vcov_inv @ delta), critical_value, n_pre, self.alpha
            )

        step = float(np.spacing(mdv)) if mdv > 0 else float(np.finfo(float).tiny)
        while power_at_m(mdv) < self.target_power:
            mdv += step
            step *= 2.0

        return mdv

    def _compute_mdv_nis(
        self,
        weights: np.ndarray,
        vcov: np.ndarray,
    ) -> float:
        """
        Compute minimum detectable violation under the NIS form.

        Solves ``_compute_power_nis(M, weights, vcov) = target_power`` for M
        via a doubling expansion to bracket the root, then ``brentq`` bisect.
        The search runs on ``m = M / scale``, with ``scale`` the smallest
        ``sigma_t / abs(weights_t)`` over the nonzero weights, so the doubling
        cap (``m = 1024``, the first doubling past 1000) and the root tolerance
        do not depend on the units of the outcome. A target not reached at the
        cap returns ``np.inf``.

        Parameters
        ----------
        weights : np.ndarray
            Violation pattern.
        vcov : np.ndarray
            Variance-covariance matrix Sigma_22.

        Returns
        -------
        mdv : float
            Minimum detectable violation. For linear weights threaded with
            ``relative_times``, this is Roth's gamma at the target power.
        """

        # Standard-error scale of the violation: M = scale * m shifts the
        # most precisely tested coefficient by m of its standard errors.
        sigma = np.sqrt(np.clip(np.diag(vcov), 0.0, None))
        usable = (np.abs(weights) > 0) & (sigma > 0)
        scale = 1.0
        if np.any(usable):
            candidate = float(np.min(sigma[usable] / np.abs(weights[usable])))
            if np.isfinite(candidate) and candidate > 0:
                scale = candidate

        # Each point is integrated once. On SciPy < 1.16 the integration
        # cannot be seeded, so a second evaluation of the same point can land
        # on the other side of the target; the bracket checks below and
        # brentq's own endpoint checks then disagree. Caching keeps them
        # consistent.
        evaluated: Dict[float, float] = {}

        def power_minus_target(m: float) -> float:
            if m not in evaluated:
                power = self._compute_power_nis(scale * m, weights, vcov)[0]
                evaluated[m] = power - self.target_power
            return evaluated[m]

        # Boundary short-circuit: if the NIS size under the null
        # (≈ 1 - (1-α)^K under independence) already meets target_power,
        # the MDV is zero — no violation needed to reject at target rate.
        # NIS size is generally LARGER than α (chi² size), so this case
        # is reachable for small target_power (e.g., target=0.10, α=0.05,
        # K=3 → null size ≈ 0.143 > 0.10).
        if power_minus_target(0.0) >= 0:
            return 0.0

        # Doubling expansion (in standard-error units) to find an upper bound
        # where power >= target, stopping at m = 1024. The cap does not by
        # itself mean "unreachable": power at the final endpoint decides.
        m_high = 1.0
        while power_minus_target(m_high) < 0 and m_high < 1000:
            m_high *= 2

        if power_minus_target(m_high) < 0:
            # Power at the cap still fails to reach target_power.
            # Genuinely unreachable in the practical range.
            return np.inf

        # Bisect on [0, m_high]. The endpoint signs checked above are cached,
        # so brentq sees the same sign change.
        m_root = float(optimize.brentq(power_minus_target, 0.0, m_high))

        return scale * m_root

    def fit(
        self,
        results: Any,
        M: Optional[float] = None,
        pre_periods: Optional[List[int]] = None,
    ) -> PreTrendsPowerResults:
        """
        Compute pre-trends power analysis.

        Parameters
        ----------
        results : CallawaySantAnnaResults, SunAbrahamResults, or EventStudyResults
            Results from an event study estimation, or the unified
            event-study container from
            ``CallawaySantAnnaResults.aggregate('event_study')``,
            ``DMLDiDResults.aggregate('event_study')``, or
            ``StackedDiDResults.aggregate('event_study')`` (Stacked
            containers require ``kappa_pre >= 2``).
            A design that has not been run is also accepted: a
            ``DesignDiagnosisResults`` from ``diagnose_design(...,
            event_study=True)`` that holds one placebo event study, or one
            entry of its ``event_study_results``. The result is then planned
            pre-trend power (``covariance_source == "placebo_draws"``). It is
            reported only when the pre-trend test over the tested pre-periods
            rejected, in the placebo draws, at the rate the formula assumes
            (``ValueError`` with both rates otherwise; see
            :meth:`power_by_pre_periods`), and for ``pretest_form="nis"``
            only. For a diagnosis with declared treated units
            (``treated_units=``) planned power is instead counted over the
            placebo dates: each date's pre-trend test, as its fit reports it,
            accepts a violation on an interval of its size; power is the share
            of dates rejecting, in the weaker direction, and the MDV is exact.
            No formula and no agreement check are used, ``critical_value`` is
            NaN, ``alpha`` must equal the diagnosis ``alpha``, and a candidate
            that failed either size check of the diagnosis is refused
            (``ValueError`` with the cause).
        M : float, optional
            Specific violation magnitude to evaluate. If None, evaluates at
            a default magnitude based on the data. For counted planned power
            (declared treated units) the default lies strictly above the MDV:
            power reaches the target on every magnitude above the MDV but not
            necessarily at it, where an interval end is not an exclusion. It is
            the middle of the first stretch above the MDV, between interval
            ends, that is not negligibly narrow (twice the last end when there
            is none), so applying it to the reported intervals gives the
            counted verdict of every date.
        pre_periods : list of int, optional
            Explicit list of pre-treatment periods to use for power analysis.
            If None, attempts to infer from results.pre_periods. Use this when
            you've estimated an event study with all periods in post_periods
            and need to specify which are actually pre-treatment.

        Returns
        -------
        PreTrendsPowerResults
            Power analysis results including power and MDV.

        Warns
        -----
        UserWarning
            With ``pretest_form='wald'``, when the pre-period covariance is
            numerically singular (smallest correlation eigenvalue below
            ``sqrt(eps)``, e.g. fewer clusters than tested coefficients) or
            invalid: the Wald pretest is undefined and power and MDV are NaN.
        """
        if M is not None:
            _validate_violation_magnitude(M)
        # A design diagnosis is unwrapped to its placebo event study, which is
        # also what the result keeps as original_results.
        results = _resolve_planned_input(results)
        counted = self._counted_guard(results)
        if counted and pre_periods is not None:
            pre_periods = sorted(set(pre_periods))

        # Extract pre-period parameters (now includes relative_times for
        # γ-unit MDV under linear violation_type, plus the covariance-source
        # provenance label for downstream DiagnosticReport / BusinessReport
        # tier classification).
        (
            effects,
            ses,
            vcov,
            n_pre,
            relative_times,
            covariance_source,
        ) = self._extract_pre_period_params(results, pre_periods)

        # Get violation weights. relative_times threaded through so the
        # linear-violation path produces γ-unit MDV per Roth's δ_t = γ·t
        # convention (skip L2 normalization for linear-with-relative_times).
        weights = self._get_violation_weights(n_pre, relative_times=relative_times)

        if counted:
            lo, hi, empty = self._counted_intervals(results, pre_periods, weights, n_pre)
            mdv = _counted_mdv(lo, hi, empty, self.target_power)
            if M is None:
                # Power reaches the target on every magnitude above the MDV,
                # not necessarily at it (an interval end is not an
                # exclusion): evaluate well inside the stretch above it.
                fallback = float(np.max(ses))
                M = (
                    _counted_default_magnitude(lo, hi, empty, mdv, fallback)
                    if np.isfinite(mdv)
                    else fallback
                )
            power = _counted_power(lo, hi, empty, M)
            nan = float("nan")
            return PreTrendsPowerResults(
                power=power,
                mdv=mdv,
                violation_magnitude=M,
                violation_type=self.violation_type,
                alpha=self.alpha,
                target_power=self.target_power,
                n_pre_periods=n_pre,
                test_statistic=nan,
                critical_value=nan,
                noncentrality=nan,
                pre_period_effects=effects,
                pre_period_ses=ses,
                vcov=vcov,
                original_results=results,
                pretest_form=self.pretest_form,
                nis_box_probability=1.0 - power,
                violation_weights=weights,
                covariance_source=covariance_source,
                planned_intervals=(lo, hi, empty),
            )

        # A design that has not been run: report power only if the pre-trend
        # test behaves in the placebo draws as the formula assumes.
        if _is_placebo_surface(results):
            tested = _planned_pre_periods(results, pre_periods)
            counted, expected, n_draws, agrees = self._planned_pretest_check(
                results, tested, weights, vcov
            )
            if not agrees:
                raise ValueError(_planned_withheld_message(tested, counted, expected, n_draws))

        # A Wald pretest on a numerically singular or invalid covariance is
        # undefined: warn once here; MDV and power below come back NaN.
        if self.pretest_form == "wald":
            _warn_wald_refusal(vcov)

        # Compute MDV (dispatches on self.pretest_form)
        mdv = self._compute_mdv(weights, vcov)

        # Default M: use MDV if not specified
        if M is None:
            M = mdv if np.isfinite(mdv) else np.max(ses)

        # Compute power at specified M (dispatches on self.pretest_form)
        power, noncentrality, test_stat, critical_value = self._compute_power(M, weights, vcov)

        # NIS-specific output: the box acceptance probability. Wald fits leave
        # this as NaN; the meaningful Wald-specific scalar is `noncentrality`.
        nis_box_probability = 1.0 - power if self.pretest_form == "nis" else float("nan")

        return PreTrendsPowerResults(
            power=power,
            mdv=mdv,
            violation_magnitude=M,
            violation_type=self.violation_type,
            alpha=self.alpha,
            target_power=self.target_power,
            n_pre_periods=n_pre,
            test_statistic=test_stat,
            critical_value=critical_value,
            noncentrality=noncentrality,
            pre_period_effects=effects,
            pre_period_ses=ses,
            vcov=vcov,
            original_results=results,
            pretest_form=self.pretest_form,
            nis_box_probability=nis_box_probability,
            violation_weights=weights,
            covariance_source=covariance_source,
        )

    def power_at(
        self,
        results: Any,
        M: float,
        pre_periods: Optional[List[int]] = None,
    ) -> float:
        """
        Compute power to detect a specific violation magnitude.

        Parameters
        ----------
        results : results object
            Event study results, or a design-stage input (see :meth:`fit`).
        M : float
            Violation magnitude.
        pre_periods : list of int, optional
            Explicit list of pre-treatment periods. See fit() for details.

        Returns
        -------
        float
            Power to detect violation of magnitude M.

        Warns
        -----
        UserWarning
            With ``pretest_form='wald'``, when the pre-period covariance is
            numerically singular (smallest correlation eigenvalue below
            ``sqrt(eps)``, e.g. fewer clusters than tested coefficients) or
            invalid: the Wald pretest is undefined and power and MDV are NaN.
        """
        with _user_helper("PreTrendsPower.power_at", locals()) as record:
            result = self.fit(results, M=M, pre_periods=pre_periods)
            return record.returned(result.power)

    def power_curve(
        self,
        results: Any,
        M_grid: Optional[List[float]] = None,
        n_points: int = 50,
        pre_periods: Optional[List[int]] = None,
    ) -> PreTrendsPowerCurve:
        """
        Compute power across a range of violation magnitudes.

        Parameters
        ----------
        results : results object
            Event study results, or a design-stage input (see :meth:`fit`).
        M_grid : list of float, optional
            Specific violation magnitudes to evaluate. If None, creates an
            automatic grid from 0 to ``2.5 * MDV``. When the MDV is 0 (the
            target power is met with no violation), infinite or NaN, the grid
            runs to ``2.5`` times the MDV at the conventional 0.80 target;
            when that is not finite and positive either, to ``2.5 *
            (z_{1-alpha/2} + z_{0.80})`` times the smallest ``se_t / |w_t|``,
            and with all-zero weights to ``10 * max(ses)``.
        n_points : int, default=50
            Number of points in automatic grid.
        pre_periods : list of int, optional
            Explicit list of pre-treatment periods. See fit() for details.

        Returns
        -------
        PreTrendsPowerCurve
            Power curve data with plot method. A refused Wald pretest gives
            NaN powers and MDV and sets ``refusal_reason``.

        Warns
        -----
        UserWarning
            With ``pretest_form='wald'``, when the pre-period covariance is
            numerically singular (smallest correlation eigenvalue below
            ``sqrt(eps)``, e.g. fewer clusters than tested coefficients) or
            invalid: the Wald pretest is undefined and power and MDV are NaN.
        """
        results = _resolve_planned_input(results)
        counted = self._counted_guard(results)
        if counted and pre_periods is not None:
            pre_periods = sorted(set(pre_periods))
        # Extract parameters (6-tuple includes relative_times + covariance
        # source; the source label is currently unused on the curve path but
        # the unpack must match the helper's signature).
        _, ses, vcov, n_pre, relative_times, _ = self._extract_pre_period_params(
            results, pre_periods
        )
        weights = self._get_violation_weights(n_pre, relative_times=relative_times)
        if counted:
            lo, hi, empty = self._counted_intervals(results, pre_periods, weights, n_pre)
            mdv = _counted_mdv(lo, hi, empty, self.target_power)
            if M_grid is None:
                # Same rule as the formula paths: 2.5 * MDV, else 2.5 * the
                # counted MDV at the conventional 0.80 target, else
                # 10 * max(ses).
                max_M = 10 * np.max(ses)
                for candidate in (mdv, _counted_mdv(lo, hi, empty, 0.80)):
                    if np.isfinite(candidate) and candidate > 0:
                        max_M = 2.5 * candidate
                        break
                grid = np.linspace(0, max_M, n_points)
            else:
                _validate_violation_magnitude(M_grid)
                grid = np.asarray(M_grid, dtype=float)
            return PreTrendsPowerCurve(
                M_values=grid,
                powers=np.array([_counted_power(lo, hi, empty, float(m)) for m in grid]),
                mdv=mdv,
                alpha=self.alpha,
                target_power=self.target_power,
                violation_type=self.violation_type,
                pretest_form=self.pretest_form,
                counted=True,
            )
        if _is_placebo_surface(results):
            tested = _planned_pre_periods(results, pre_periods)
            counted, expected, n_draws, agrees = self._planned_pretest_check(
                results, tested, weights, vcov
            )
            if not agrees:
                raise ValueError(_planned_withheld_message(tested, counted, expected, n_draws))

        refusal_reason = None
        if self.pretest_form == "wald":
            refusal_reason = _warn_wald_refusal(vcov)

        # Compute MDV
        mdv = self._compute_mdv(weights, vcov)

        # Create M grid if not provided
        if M_grid is None:
            max_M = self._curve_endpoint(mdv, weights, ses, vcov)
            M_grid = np.linspace(0, max_M, n_points)
        else:
            _validate_violation_magnitude(M_grid)
            M_grid = np.asarray(M_grid)

        # Compute power at each M (a refused Wald pretest has none)
        assert M_grid is not None
        if refusal_reason is not None:
            powers = np.full(len(M_grid), np.nan)
        elif self.pretest_form == "wald":
            # One covariance inspection for the whole grid; each point uses
            # the same arithmetic as _compute_power_wald.
            precision, _ = _wald_precision(vcov)
            if precision is None:
                powers = np.full(len(M_grid), np.nan)
            else:
                cv = float(stats.chi2.isf(self.alpha, df=n_pre))
                powers = np.array(
                    [
                        _wald_power_from_nc(
                            float((M * weights) @ precision @ (M * weights)),
                            cv,
                            n_pre,
                            self.alpha,
                        )
                        for M in M_grid
                    ]
                )
        else:
            powers = np.array([self._compute_power(M, weights, vcov)[0] for M in M_grid])

        return PreTrendsPowerCurve(
            M_values=M_grid,
            powers=powers,
            mdv=mdv,
            alpha=self.alpha,
            target_power=self.target_power,
            violation_type=self.violation_type,
            pretest_form=self.pretest_form,
            refusal_reason=refusal_reason,
        )

    def _counted_guard(self, results: Any) -> bool:
        """Whether ``results`` is planned by counting over placebo dates.

        True for a placebo event study of declared treated units. Raises
        ``ValueError`` when planned power is withheld for it (a size check of
        the diagnosis failed), when ``alpha`` differs from the level its
        intervals were built at, or for ``pretest_form="wald"``.
        """
        from diff_diff.design import _is_dates_surface, _size_withheld_message

        if not _is_dates_surface(results):
            return False
        message = _size_withheld_message(results, "pre-trend")
        if message is not None:
            raise ValueError(message)
        level = float(results.alpha)
        if float(self.alpha) != level:
            raise ValueError(
                f"Planned power for declared treated units is counted from the "
                f"placebo fits' intervals at alpha={level!r}; set "
                f"PreTrendsPower(alpha={level!r}) or rerun diagnose_design at the "
                f"level you want (got alpha={float(self.alpha)!r})."
            )
        if self.pretest_form != "nis":
            raise ValueError(
                "Planned pre-trend power (a design-stage input from "
                "diagnose_design) is available for pretest_form='nis' only: for "
                "declared treated units it is counted from each placebo date's "
                "pointwise intervals, which is the NIS test."
            )
        return True

    def _counted_intervals(
        self, surface: Any, pre_periods: Optional[List[Any]], weights: np.ndarray, n_pre: int
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Per placebo date, the violation magnitudes its pre-trend test accepts."""
        from diff_diff.design import _PRETEST_RECORD

        tested = _planned_pre_periods(surface, pre_periods)
        if len(tested) != n_pre or len(weights) != n_pre:
            raise ValueError(
                f"Internal error: {len(tested)} tested pre-periods for {n_pre} "
                f"coefficients and {len(weights)} weights."
            )
        record = getattr(surface, _PRETEST_RECORD, None)
        if record is None or "ci_lower" not in record:
            raise ValueError(
                "This placebo event study of declared treated units carries no "
                "per-date intervals. Pass the object diagnose_design(..., "
                "event_study=True) returned, not a rebuilt copy."
            )
        position = {label: i for i, label in enumerate(record["labels"])}
        missing = [label for label in tested if label not in position]
        if missing:
            raise ValueError(
                f"Pre-periods {missing} are not in this placebo event study's "
                f"per-date record (recorded: {record['labels']})."
            )
        columns = [position[label] for label in tested]
        return _acceptance_intervals(
            record["ci_lower"][:, columns], record["ci_upper"][:, columns], weights
        )

    def _curve_endpoint(
        self, mdv: float, weights: np.ndarray, ses: np.ndarray, vcov: np.ndarray
    ) -> float:
        """Upper end of the automatic power-curve grid, in the violation's units.

        The first finite positive value of: ``2.5 * mdv``; ``2.5`` times the MDV
        at the conventional 0.80 target (same form, alpha and weights), for a
        zero, infinite or NaN MDV; ``2.5 * (z_{1-alpha/2} + z_{0.80})`` times
        the smallest ``se_t / |w_t|`` over the nonzero weights (about the
        80%-power violation of the most informative pre-period on its own).
        ``10 * max(ses)`` is the last resort (all-zero weights).
        """

        def usable(value: float) -> bool:
            return bool(np.isfinite(value) and value > 0)

        if usable(2.5 * mdv):
            return float(2.5 * mdv)
        if self.target_power != 0.80:
            ref = type(self)(**{**self.get_params(), "power": 0.80})
            mdv_ref = ref._compute_mdv(weights, vcov)
            if usable(2.5 * mdv_ref):
                return float(2.5 * mdv_ref)
        w = np.abs(np.asarray(weights, dtype=float))
        se = np.asarray(ses, dtype=float)
        nonzero = w > 0
        if np.any(nonzero):
            per_se = float(np.min(se[nonzero] / w[nonzero]))
            endpoint = 2.5 * (_two_sided_z(self.alpha) + float(stats.norm.isf(0.20))) * per_se
            if usable(endpoint):
                return float(endpoint)
        return float(10 * np.max(ses))

    def _planned_pretest_check(
        self, surface: Any, tested: List[Any], weights: np.ndarray, vcov: np.ndarray
    ) -> Tuple[float, float, int, bool]:
        """Does the pre-trend test over ``tested`` behave as the formula assumes?

        Compares how often the test rejected in the placebo draws (no
        violation is present in any of them) with the rejection probability
        the formula gives at a violation of zero. Returns the counted rate,
        the assumed rate, the number of draws and the verdict.

        Planned power is available for the NIS form only: that is the test
        the placebo record can count, and the one the library's simulation
        checked against direct trend injection.
        """
        from diff_diff.design import _placebo_pretest_rate, _pretest_size_ok

        if self.pretest_form != "nis":
            raise ValueError(
                "Planned pre-trend power (a design-stage input from "
                "diagnose_design) is available for pretest_form='nis' only: the "
                "placebo draws record each coefficient against its own standard "
                "error, which is the NIS test, and the joint Wald form has not "
                "been checked against placebo draws."
            )
        counted, n_draws = _placebo_pretest_rate(surface, tested, self.alpha)
        expected = float(self._compute_power(0.0, weights, vcov)[0])
        return counted, expected, n_draws, _pretest_size_ok(counted, expected, n_draws)

    def power_by_pre_periods(self, results: Any, M: Optional[float] = None) -> pd.DataFrame:
        """
        Planned pre-trend power by number of pre-periods tested.

        For a design that has not been run: one row per ``K``, where the test
        covers the ``K`` pre-period coefficients closest to treatment. Each
        row is :meth:`fit` on those ``K`` coefficients.

        A row describes the same planned data with fewer coefficients tested.
        It is not a design with fewer periods of data.

        The power formula assumes that each coefficient's own test rejects at
        its nominal level when nothing is wrong. Every row is checked against
        the placebo draws: ``placebo_rejection_rate`` is how often the test
        over that row's coefficients rejected in the draws (none of which has
        a violation), and ``power_no_violation`` is the rate the formula
        assumes. Where the two disagree by more than Monte Carlo error the
        row's ``mdv``, ``max_abs_pre_violation`` and ``power`` are NaN, and
        one warning lists the rows concerned. For a diagnosis with declared
        treated units every row is counted over the placebo dates instead (see
        :meth:`fit`): ``power_no_violation`` and ``placebo_rejection_rate``
        both hold the counted rate with no violation and no row is withheld
        for disagreement; a candidate that failed a size check is refused.

        Parameters
        ----------
        results : DesignDiagnosisResults or EventStudyResults
            A design diagnosis run with ``event_study=True`` that holds one
            placebo event study, or one entry of its ``event_study_results``.
            A fitted model is refused: choosing how many pre-periods to test
            after seeing the estimated event study is a choice made on the
            outcome. ``fit(results, pre_periods=...)`` remains available for
            a fitted model.
        M : float, optional
            Violation magnitude at which to report ``power``. ``None`` leaves
            that column NaN.

        Returns
        -------
        pd.DataFrame
            Columns ``n_pre_periods``, ``pre_periods`` (the event times
            tested), ``mdv``, ``max_abs_pre_violation``,
            ``power_no_violation`` (the probability, under the formula, that
            the test rejects when there is no violation: above ``alpha`` and
            growing with ``K``, because the test rejects when any single
            coefficient is significant), ``placebo_rejection_rate`` (the same
            rate counted in the placebo draws), and ``power`` at ``M``.

        Raises
        ------
        TypeError
            If ``results`` is not a design-stage input.
        ValueError
            If ``violation_type="custom"`` (custom weights are positional for
            one fixed set of pre-periods and have no defined subset) or
            ``pretest_form="wald"`` (planned power is available for the NIS
            form only).
        """
        results = _resolve_planned_input(results)
        if not _is_placebo_surface(results):
            raise TypeError(
                "power_by_pre_periods plans a design that has not been run: pass "
                "a DesignDiagnosisResults from diagnose_design(..., "
                "event_study=True) or one entry of its event_study_results. For "
                "a fitted model use fit(results, pre_periods=...)."
            )
        if self.violation_type == "custom":
            raise ValueError(
                "power_by_pre_periods does not support violation_type='custom': "
                "custom weights are positional for one fixed set of pre-periods. "
                "Call fit(results, pre_periods=...) with weights for that set."
            )
        if M is not None:
            _validate_violation_magnitude(M)
        counted_mode = self._counted_guard(results)
        labels = _planned_pre_periods(results, None)
        if not labels:
            raise ValueError("No pre-treatment periods found in event study.")
        rows: List[Dict[str, Any]] = []
        withheld: List[int] = []
        # The extraction repeats its interpretation warnings on every call;
        # issue each distinct one once for the whole table.
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            for k in range(1, len(labels) + 1):
                tested = labels[-k:]
                _, _, vcov, n_pre, relative_times, _ = self._extract_pre_period_params(
                    results, tested
                )
                weights = self._get_violation_weights(n_pre, relative_times=relative_times)
                if counted_mode:
                    lo, hi, empty = self._counted_intervals(results, tested, weights, n_pre)
                    rate = _counted_power(lo, hi, empty, 0.0)
                    mdv = _counted_mdv(lo, hi, empty, self.target_power)
                    rows.append(
                        {
                            "n_pre_periods": n_pre,
                            "pre_periods": tested,
                            "mdv": mdv,
                            "max_abs_pre_violation": (
                                float(mdv * np.max(np.abs(weights))) if np.isfinite(mdv) else mdv
                            ),
                            "power_no_violation": rate,
                            "placebo_rejection_rate": rate,
                            "power": (
                                np.nan if M is None else _counted_power(lo, hi, empty, float(M))
                            ),
                        }
                    )
                    continue
                counted, expected, _, agrees = self._planned_pretest_check(
                    results, tested, weights, vcov
                )
                row: Dict[str, Any] = {
                    "n_pre_periods": n_pre,
                    "pre_periods": tested,
                    "mdv": np.nan,
                    "max_abs_pre_violation": np.nan,
                    "power_no_violation": expected,
                    "placebo_rejection_rate": counted,
                    "power": np.nan,
                }
                if agrees:
                    mdv = self._compute_mdv(weights, vcov)
                    row["mdv"] = mdv
                    row["max_abs_pre_violation"] = (
                        float(mdv * np.max(np.abs(weights))) if np.isfinite(mdv) else mdv
                    )
                    if M is not None:
                        row["power"] = float(self._compute_power(M, weights, vcov)[0])
                else:
                    withheld.append(k)
                rows.append(row)
        seen = set()
        for record in caught:
            key = (record.category, str(record.message))
            if key not in seen:
                seen.add(key)
                warnings.warn(str(record.message), record.category, stacklevel=2)
        if withheld:
            warnings.warn(
                f"Planned pre-trend power is not reported for tests of "
                f"{withheld} pre-period(s): in the placebo draws those tests "
                f"rejected, with no violation, at a rate that differs from the "
                f"one the power formula assumes by more than Monte Carlo error "
                f"(columns placebo_rejection_rate and power_no_violation).",
                UserWarning,
                stacklevel=2,
            )
        return pd.DataFrame(rows)

    def sensitivity_to_honest_did(
        self,
        results: Any,
        pre_periods: Optional[List[int]] = None,
    ) -> Dict[str, Any]:
        """
        Compare pre-trends power analysis with HonestDiD sensitivity.

        This method helps interpret how informative a passing pre-trends
        test is in the context of HonestDiD's relative magnitudes restriction.

        Parameters
        ----------
        results : results object
            Event study results from a fitted model. A design-stage input
            (a ``DesignDiagnosisResults`` or one of its placebo event
            studies) is refused: this method describes a realized estimate.
        pre_periods : list of int, optional
            Explicit list of pre-treatment periods. See fit() for details.

        Returns
        -------
        dict
            Dictionary with:
            - mdv: Minimum detectable violation from pre-trends test
            - honest_M_at_mdv: Corresponding M value for HonestDiD
            - interpretation: Text explaining the relationship
        """
        with _user_helper("PreTrendsPower.sensitivity_to_honest_did", locals()) as record:
            results = _resolve_planned_input(results)
            if _is_placebo_surface(results):
                raise ValueError(
                    "sensitivity_to_honest_did describes a realized event study; a "
                    "placebo event study from diagnose_design has no estimate to "
                    "compare. To plan a sensitivity analysis at the design stage, "
                    "use HonestDiD.power_by_M."
                )
            pt_results = self.fit(results, pre_periods=pre_periods)
            mdv = pt_results.mdv
            # Level-scale scalar for comparison against the level-scale
            # per-period SEs. PR-B Step 4: raw `mdv` for `linear` violations
            # is now Roth's γ units (a slope); the level-scale quantity is
            # `mdv * max(|violation_weights|)`. See PreTrendsPowerResults.
            max_abs_pre_violation = pt_results.max_abs_pre_violation

            # The MDV represents the size of violation the test could detect.
            # In HonestDiD's relative magnitudes framework, M=1 means
            # post-treatment violations can be as large as the max pre-period
            # violation. ``max_abs_pre_violation`` gives us that level-scale
            # number directly.

            max_pre_se = np.max(pt_results.pre_period_ses)

            refusal = _wald_refusal_reason(pt_results.vcov) if self.pretest_form == "wald" else None
            if refusal is not None:
                return record.returned(
                    {
                        "mdv": mdv,
                        "max_abs_pre_violation": float(max_abs_pre_violation),
                        "max_pre_se": max_pre_se,
                        "mdv_in_ses": float("nan"),
                        "interpretation": (
                            f"Wald pretest undefined: {refusal}; no MDV is reported.\n"
                            "  Test fewer pre-periods, use more clusters, or use "
                            "pretest_form='nis' for pre-trend power."
                        ),
                    }
                )

            if mdv == 0:
                return record.returned(
                    {
                        "mdv": mdv,
                        "max_abs_pre_violation": float(max_abs_pre_violation),
                        "max_pre_se": max_pre_se,
                        "mdv_in_ses": float("nan"),
                        "interpretation": (
                            "Minimum Detectable Violation (MDV): 0\n"
                            f"{pt_results._zero_mdv_message()}"
                            + (
                                "\n  Use the conventional target power (0.80) to judge sensitivity."
                                if self.target_power < 0.80
                                and pt_results._null_rejection_rate() < 0.80
                                and np.any(np.asarray(pt_results.violation_weights) != 0)
                                else ""
                            )
                        ),
                    }
                )

            interpretation = []
            interpretation.append(f"Minimum Detectable Violation (MDV): {mdv:.4f}")
            interpretation.append(
                f"Max pre-period level deviation at MDV: {max_abs_pre_violation:.4f}"
            )
            interpretation.append(f"Max pre-period SE: {max_pre_se:.4f}")

            if np.isfinite(max_abs_pre_violation):
                # Ratio of max-level-deviation to max SE — how many SEs the
                # largest pre-period violation under the MDV would be.
                mdv_in_ses = max_abs_pre_violation / max_pre_se if max_pre_se > 0 else np.inf
                interpretation.append(f"Max level deviation / max(SE): {mdv_in_ses:.2f}")

                if mdv_in_ses < 1:
                    interpretation.append("→ Pre-trends test is fairly sensitive to violations.")
                elif mdv_in_ses < 2:
                    interpretation.append("→ Pre-trends test has moderate sensitivity.")
                else:
                    interpretation.append("→ Pre-trends test has low power to detect violations.")
                    interpretation.append(
                        "  Consider using HonestDiD with larger M values for robustness."
                    )
            else:
                interpretation.append(
                    "→ Pre-trends test cannot achieve target power for any violation size."
                )
                interpretation.append("  Use HonestDiD sensitivity analysis for inference.")

            return record.returned(
                {
                    "mdv": mdv,
                    "max_abs_pre_violation": float(max_abs_pre_violation),
                    "max_pre_se": max_pre_se,
                    "mdv_in_ses": (
                        max_abs_pre_violation / max_pre_se
                        if max_pre_se > 0 and np.isfinite(max_abs_pre_violation)
                        else np.inf
                    ),
                    "interpretation": "\n".join(interpretation),
                }
            )


# Target power of the benchmark DiagnosticReport / BusinessReport tier on:
# the tier table promises "80% power to detect a violation of magnitude M".
_TIER_TARGET_POWER = 0.80


def _benchmark_mdv(obj: Any, fallback_alpha: float) -> Tuple[Optional[float], Optional[str]]:
    """MDV at the 0.80 tier target for a stored pre-trends power result.

    Recomputed from the result's own pretest form, ``alpha``, violation
    weights and pre-period covariance, so a result fitted at another target
    power is tiered on the same benchmark as the default report path.
    ``alpha`` falls back to ``fallback_alpha`` (the report's) and
    ``pretest_form`` to ``"wald"`` (the dataclass default) when the object
    does not carry them. Returns ``(mdv, None)``, or ``(None, reason)`` when
    the benchmark cannot be recomputed (missing weights or covariance, or
    any error); it never raises.
    """
    weights = getattr(obj, "violation_weights", None)
    if weights is None:
        return None, "benchmark not recomputable: violation_weights missing"
    vcov = getattr(obj, "vcov", None)
    if vcov is None:
        return None, "benchmark not recomputable: vcov missing"
    alpha = getattr(obj, "alpha", None)
    if alpha is None:
        alpha = fallback_alpha
    form = getattr(obj, "pretest_form", None) or "wald"
    try:
        est = PreTrendsPower(alpha=float(alpha), power=_TIER_TARGET_POWER, pretest_form=form)
        mdv = est._compute_mdv(np.asarray(weights, dtype=float), np.asarray(vcov, dtype=float))
    except Exception as exc:  # noqa: BLE001 - reported, never raised into a report
        return None, f"benchmark not recomputable: {type(exc).__name__}: {exc}"
    return float(mdv), None


# =============================================================================
# Convenience Functions
# =============================================================================


def compute_pretrends_power(
    results: Any,
    M: Optional[float] = None,
    alpha: float = 0.05,
    target_power: float = 0.80,
    violation_type: str = "linear",
    pre_periods: Optional[List[int]] = None,
    violation_weights: Optional[np.ndarray] = None,
    pretest_form: Literal["nis", "wald"] = "nis",
) -> PreTrendsPowerResults:
    """
    Convenience function for pre-trends power analysis.

    Parameters
    ----------
    results : results object
        Event study results (CS / SA), a design-stage input (a
        ``DesignDiagnosisResults`` from ``diagnose_design(...,
        event_study=True)`` holding one placebo event study, or one entry of
        its ``event_study_results``), or the unified event-study
        container from ``CallawaySantAnnaResults.aggregate('event_study')``,
        ``DMLDiDResults.aggregate('event_study')``,
        or ``StackedDiDResults.aggregate('event_study')`` (Stacked
        containers require ``kappa_pre >= 2``).
    M : float, optional
        Violation magnitude to evaluate.
    alpha : float, default=0.05
        Significance level.
    target_power : float, default=0.80
        Target power for MDV calculation.
    violation_type : str, default='linear'
        Type of violation pattern: ``linear`` / ``constant`` / ``last_period``
        / ``custom``. For ``custom``, also pass ``violation_weights``.
    pre_periods : list of int, optional
        Explicit list of pre-treatment periods. If None, attempts to infer
        from results. Use when you've estimated all periods as post_periods.
    violation_weights : np.ndarray, optional
        Custom violation pattern weights. Required when
        ``violation_type='custom'``; ignored for other violation types.
    pretest_form : {'nis', 'wald'}, default='nis'
        Pretest acceptance-region form. ``'nis'`` (default) implements Roth
        (2022) Section II.A-B no-individually-significant box probability via
        ``scipy.stats.multivariate_normal.cdf``; ``'wald'`` is the
        noncentral-chi-squared form, a paper-supported alternative under
        Propositions 1+3+4 (and the earlier default).

    Returns
    -------
    PreTrendsPowerResults
        Power analysis results.

    Examples
    --------
    >>> from diff_diff import TwoWayFixedEffects
    >>> from diff_diff.pretrends import compute_pretrends_power
    >>>
    >>> results = TwoWayFixedEffects().fit(data, ..., event_study=True)
    >>> power_results = compute_pretrends_power(results, pre_periods=[0, 1, 2, 3])
    >>> print(f"MDV: {power_results.mdv:.3f}")
    >>> print(f"Power: {power_results.power:.1%}")
    """
    from diff_diff.fit_ledger import _user_fit

    # One FitLedger entry per call when a ledger is open (no-op otherwise),
    # including a constructor that rejects the arguments.
    params = {
        "alpha": alpha,
        "power": target_power,
        "violation_type": violation_type,
        "violation_weights": violation_weights,
        "pretest_form": pretest_form,
    }
    with _user_fit(
        "compute_pretrends_power",
        buffer=True,
        class_name="PreTrendsPower",
        params=params,
        arguments={"results": results, "M": M, "pre_periods": pre_periods},
    ):
        pt = PreTrendsPower(
            alpha=alpha,
            power=target_power,
            violation_type=violation_type,
            violation_weights=violation_weights,
            pretest_form=pretest_form,
        )
        return pt.fit(results, M=M, pre_periods=pre_periods)


def compute_mdv(
    results: Any,
    alpha: float = 0.05,
    target_power: float = 0.80,
    violation_type: str = "linear",
    pre_periods: Optional[List[int]] = None,
    violation_weights: Optional[np.ndarray] = None,
    pretest_form: Literal["nis", "wald"] = "nis",
) -> float:
    """
    Compute minimum detectable violation.

    Parameters
    ----------
    results : results object
        Event study results (CS / SA), a design-stage input (a
        ``DesignDiagnosisResults`` from ``diagnose_design(...,
        event_study=True)`` holding one placebo event study, or one entry of
        its ``event_study_results``), or the unified event-study
        container from ``CallawaySantAnnaResults.aggregate('event_study')``,
        ``DMLDiDResults.aggregate('event_study')``,
        or ``StackedDiDResults.aggregate('event_study')`` (Stacked
        containers require ``kappa_pre >= 2``).
    alpha : float, default=0.05
        Significance level.
    target_power : float, default=0.80
        Target power for MDV calculation.
    violation_type : str, default='linear'
        Type of violation pattern: ``linear`` / ``constant`` / ``last_period``
        / ``custom``. For ``custom``, also pass ``violation_weights``.
    pre_periods : list of int, optional
        Explicit list of pre-treatment periods. If None, attempts to infer
        from results. Use when you've estimated all periods as post_periods.
    violation_weights : np.ndarray, optional
        Custom violation pattern weights. Required when
        ``violation_type='custom'``; ignored for other violation types.
    pretest_form : {'nis', 'wald'}, default='nis'
        Pretest acceptance-region form. See ``compute_pretrends_power`` and
        ``PreTrendsPower`` for the NIS-vs-Wald discussion.

    Returns
    -------
    float
        Minimum detectable violation.
    """
    from diff_diff.fit_ledger import _user_fit

    # One FitLedger entry per call when a ledger is open (no-op otherwise),
    # including a constructor that rejects the arguments.
    params = {
        "alpha": alpha,
        "power": target_power,
        "violation_type": violation_type,
        "violation_weights": violation_weights,
        "pretest_form": pretest_form,
    }
    with _user_fit(
        "compute_mdv",
        buffer=True,
        class_name="PreTrendsPower",
        params=params,
        arguments={"results": results, "pre_periods": pre_periods},
    ):
        pt = PreTrendsPower(
            alpha=alpha,
            power=target_power,
            violation_type=violation_type,
            violation_weights=violation_weights,
            pretest_form=pretest_form,
        )
        result = pt.fit(results, pre_periods=pre_periods)
    return result.mdv
