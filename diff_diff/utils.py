"""
Utility functions for difference-in-differences estimation.
"""

import hashlib
import inspect
import math
import numbers
import os
import sys
import warnings
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import (
    Any,
    Collection,
    Dict,
    Iterable,
    Iterator,
    List,
    Literal,
    Mapping,
    NamedTuple,
    Optional,
    Sequence,
    Tuple,
    Union,
)

import numpy as np
import pandas as pd
from scipy import sparse, stats

# Import Rust backend if available (from _backend to avoid circular imports)
from diff_diff._backend import (
    HAS_RUST_BACKEND,
    _rust_compute_noise_level,
    _rust_compute_time_weights,
    _rust_demean_map,
    _rust_sc_weight_fw,
    _rust_sc_weight_fw_weighted,
    _rust_sc_weight_fw_weighted_with_convergence,
    _rust_sc_weight_fw_with_convergence,
    _rust_sdid_unit_weights,
)
from diff_diff._working_names import _require_columns
from diff_diff.linalg import (
    _coefficient_units,
    _compute_cr2_bm_vcov_and_dof,
    _detect_rank_deficiency,
    _validate_cluster_k_adjustment_type,
)
from diff_diff.linalg import compute_robust_vcov as _compute_robust_vcov_linalg
from diff_diff.linalg import solve_ols as _solve_ols_linalg
from diff_diff.results_base import _coverage_pct

# Numerical constants for optimization algorithms
_OPTIMIZATION_MAX_ITER = 1000  # Maximum iterations for weight optimization
_OPTIMIZATION_TOL = 1e-8  # Convergence tolerance for optimization
_NUMERICAL_EPS = 1e-10  # Small constant to prevent division by zero

# Cache for critical values to avoid repeated scipy calls
_critical_value_cache: Dict[Tuple[float, Optional[float]], float] = {}


def _get_critical_value(alpha: float, df: Optional[float] = None) -> float:
    """Return cached critical value for (alpha, df) pair.

    ``1 - alpha / 2`` loses digits as ``alpha`` shrinks and rounds to 1 from about
    1e-16, so a very small ``alpha`` uses the upper tail directly.
    """
    alpha = float(alpha)  # a float16 or float32 would round 1 - alpha / 2
    key = (alpha, df)
    if key not in _critical_value_cache:
        dist, args = (stats.norm, ()) if df is None else (stats.t, (df,))
        tail = alpha / 2
        value = dist.isf(tail, *args) if alpha < 1e-8 else dist.ppf(1 - tail, *args)
        # SciPy's t.isf can return -inf in the far tail (alpha = 1e-300)
        value = np.inf if alpha < 1e-8 and value <= 0 else value
        _critical_value_cache[key] = float(value)
    return _critical_value_cache[key]


def validate_binary(arr: np.ndarray, name: str) -> None:
    """
    Validate that an array contains only binary values (0 or 1).

    Parameters
    ----------
    arr : np.ndarray
        Array to validate.
    name : str
        Name of the variable (for error messages).

    Raises
    ------
    ValueError
        If array contains non-binary values.
    """
    unique_values = np.unique(arr[~np.isnan(arr)])
    if not np.all(np.isin(unique_values, [0, 1])):
        raise ValueError(f"{name} must be binary (0 or 1). " f"Found values: {unique_values}")


def validate_covariate_names(
    covariates: Optional[List[str]],
    reserved_names: Iterable[str],
    *,
    estimator: str = "estimator",
) -> None:
    """
    Validate that covariate column names do not collide with reserved
    structural term names (and are not duplicated within ``covariates``).

    Fitted coefficients are stored in a ``name -> value`` dict built by zipping
    a variable-name list -- structural term names PLUS the user covariate column
    names appended verbatim -- with the coefficient vector. A covariate whose
    name equals a reserved structural name (the intercept ``const``, the
    treatment/time indicators, the interaction term, period dummies,
    fixed-effect dummies, or an internal working column) would silently
    overwrite the structural coefficient (Python dict last-write-wins),
    corrupting the result with no error. Duplicate names within ``covariates``
    collapse to a single dict entry the same way.

    The comparison is case-sensitive: column names and dict keys are
    case-sensitive, so e.g. ``Const`` does not actually collide with ``const``
    and is allowed.

    Parameters
    ----------
    covariates : list of str or None
        User-supplied covariate column names. ``None`` or empty is a no-op.
    reserved_names : iterable of str
        Reserved structural term names this estimator builds (estimator-specific).
    estimator : str
        Estimator name, used in the error message.

    Raises
    ------
    ValueError
        If a covariate name collides with a reserved structural name, or if
        ``covariates`` contains duplicate names.
    """
    if not covariates:
        return
    reserved = set(reserved_names)
    collisions = sorted({c for c in covariates if c in reserved})
    if collisions:
        raise ValueError(
            f"{estimator}: covariate name(s) {collisions} collide with reserved "
            f"structural term name(s). These names are used internally for the "
            f"intercept, the treatment/time indicators, the interaction term, "
            f"period dummies, fixed-effect dummies, or internal working columns, "
            f"and a colliding covariate would silently overwrite the structural "
            f"coefficient. Rename the covariate column(s). Reserved names for "
            f"this fit: {sorted(reserved)}."
        )
    seen: set = set()
    duplicates = []
    for c in covariates:
        if c in seen:
            duplicates.append(c)
        seen.add(c)
    if duplicates:
        raise ValueError(
            f"{estimator}: duplicate covariate name(s) {sorted(set(duplicates))} "
            f"in `covariates`. Each covariate maps to one coefficient; duplicates "
            f"collapse to a single entry. Remove the duplicate(s)."
        )


def _covariate_values(column: pd.Series) -> Optional[np.ndarray]:
    """One covariate column as ``float64``, NaN where a value is missing.

    The column's dtype decides. Numbers or booleans in any storage (NumPy,
    nullable ``Float64``/``Int64``/``boolean``, Arrow-backed, Sparse) are
    converted. An ``object`` column is converted when every non-missing value is
    a real number or a boolean and not a boxed ``np.timedelta64``. Any other
    dtype (text, datetime, timedelta, categorical, Arrow decimal) gives ``None``:
    it is not read as a number, even when every value is missing, and a cast
    would turn ``NaT`` into a finite number. An Arrow dictionary column is read
    as the type of its values, and an Arrow ``null`` column, which has no other
    type, as all missing.
    """
    dtype = column.dtype
    kind = getattr(dtype, "kind", "O")
    arrow_type = getattr(dtype, "pyarrow_dtype", None)
    if arrow_type is not None:
        import pyarrow as pa

        if pa.types.is_null(arrow_type):
            return np.full(len(column), np.nan, dtype=np.float64)
        if pa.types.is_dictionary(arrow_type):
            kind = pd.ArrowDtype(arrow_type.value_type).kind
    if kind in "biuf":
        if isinstance(dtype, np.dtype):
            return column.to_numpy().astype(np.float64, copy=False)
        # Nullable and Arrow columns: convert the non-null entries only, since
        # pandas < 2 casts pd.NA before applying na_value and raises.
        null = np.asarray(column.isna(), dtype=bool)
        values = np.full(len(column), np.nan, dtype=np.float64)
        values[~null] = column[~null].to_numpy(dtype=np.float64)
        return values
    if dtype != np.dtype(object):
        return None
    values = column.to_numpy()
    missing = np.asarray(pd.isna(values), dtype=bool)
    if not all(
        isinstance(v, (numbers.Real, np.bool_)) and not isinstance(v, np.timedelta64)
        for v in values[~missing]
    ):
        return None
    return np.where(missing, np.nan, values).astype(np.float64)


def _covariate_matrix(frame: pd.DataFrame) -> np.ndarray:
    """Covariate columns as one ``float64`` matrix, NaN where a value is missing.

    Each column is read by :func:`_covariate_values`, so a ``bool`` column next
    to a ``float64`` one, or nullable and Arrow-backed columns, give one numeric
    matrix (selecting such columns with ``.values`` gives an ``object`` one).
    When a column does not hold numbers, the matrix is returned as pandas gives
    it, so a fit that failed on such covariates still fails.
    """
    if all(isinstance(t, np.dtype) and t == np.float64 for t in frame.dtypes):
        return frame.to_numpy()
    columns = [_covariate_values(column) for _, column in frame.items()]
    if any(values is None for values in columns):
        return frame.to_numpy()
    if not columns:
        return np.empty((len(frame), 0))
    return np.column_stack(columns)


def _float_covariates(data: pd.DataFrame, covariates: Iterable[Any]) -> pd.DataFrame:
    """``data`` with its covariate columns stored so that they read as numbers.

    A covariate that :func:`_covariate_values` reads as numbers is replaced by its
    ``float64`` values, so ``data[covariates].to_numpy()`` is numeric and code
    that writes floats into the columns can. Left as they are: NumPy integer and
    float columns, which already mix into a numeric matrix, columns that do not
    hold numbers, and columns whose values ``float64`` cannot hold exactly (an
    integer above ``2**53``), since a covariate can also be the cluster or
    another label column of the fit and must keep its labels. Returns ``data``
    itself when nothing changes, and a shallow copy otherwise.
    """
    out = data
    for name in dict.fromkeys(covariates):
        column = data[name]
        if isinstance(column.dtype, np.dtype) and column.dtype.kind in "iuf":
            continue
        values = _covariate_values(column)
        if values is None:
            continue
        if getattr(column.dtype, "kind", "O") not in "bf":  # integers, object, dictionary
            observed = ~np.isnan(values)
            given = column.to_numpy(dtype=object)[observed]
            # Compared as Python numbers, which is exact: NumPy would round an
            # integer scalar to float first (np.int64(2**53 + 1) == 2.0**53).
            exact = all(
                (v.item() if isinstance(v, np.generic) else v) == f
                for v, f in zip(given, values[observed].tolist())
            )
            if not exact:
                continue
        if out is data:
            out = data.copy(deep=False)
        out[name] = values
    return out


def validate_design_term_names(
    var_names: Iterable[str],
    *,
    estimator: str = "estimator",
) -> None:
    """
    Raise if the assembled design term-name list contains duplicates.

    Backstop for :func:`validate_covariate_names`: even after the user
    covariates are cleared, a fixed-effect dummy name (``{fe}_{value}``) can
    still collide with a structural term — most notably an event-study
    ``period_{p}`` key when a non-time fixed effect produces matching
    dummy names — or with another dummy. Such a duplicate would silently
    overwrite a coefficient when ``var_names`` is zipped into the result's
    ``coefficients`` dict (Python dict last-write-wins). This checks the FINAL
    name list (structural terms + covariates + fixed-effect dummies) right
    before the dict is built, catching collisions that depend on the data and so
    cannot be known up front.

    Parameters
    ----------
    var_names : iterable of str
        The fully assembled design-matrix column-name list.
    estimator : str
        Estimator name, used in the error message.

    Raises
    ------
    ValueError
        If any name appears more than once.
    """
    seen: set = set()
    duplicates = []
    for name in var_names:
        if name in seen:
            duplicates.append(name)
        seen.add(name)
    if duplicates:
        raise ValueError(
            f"{estimator}: the fitted design has duplicate term name(s) "
            f"{sorted(set(duplicates))} — a covariate or fixed-effect dummy name "
            f"collides with a structural term (intercept, treatment/time "
            f"indicators, the interaction, or period dummies) or with another "
            f"column. This would silently overwrite a coefficient in the result. "
            f"Rename the offending fixed-effect category or covariate column."
        )


def fe_dummy_names(col: pd.Series, prefix: str) -> List[str]:
    """
    Reserved fixed-effect dummy column names for the collision guard, matching
    ``pd.get_dummies(col, prefix=prefix, drop_first=True).columns`` WITHOUT
    materializing the dense ``(n x G)`` dummy matrix.

    The within-transform ``TwoWayFixedEffects`` path is specifically designed to
    avoid expanding high-cardinality fixed-effect dummies (that is its scaling
    contract), so the collision guard must reserve those names without building
    the dummy block. ``pd.get_dummies`` orders categories via
    ``pd.Categorical(col).categories`` — sorted unique values for a plain column,
    the declared category order for a ``Categorical`` — then ``drop_first=True``
    drops the first. This derivation reproduces that exactly (including
    ``Categorical`` columns with a non-default category order) at ``O(G)`` memory.

    Parameters
    ----------
    col : pandas.Series
        The fixed-effect / unit / time column.
    prefix : str
        Dummy-name prefix (the project uses ``fe`` for ``fixed_effects`` and
        ``_fe_{unit}`` / ``_fe_{time}`` for TWFE unit/time dummies).

    Returns
    -------
    list of str
        The kept (post ``drop_first``) dummy column names.
    """
    if isinstance(col.dtype, pd.CategoricalDtype):
        cats = list(col.cat.categories)
    else:
        cats = list(pd.Categorical(col).categories)
    return [f"{prefix}_{c}" for c in cats[1:]]


def build_fe_dummy_blocks(
    data: pd.DataFrame,
    fe_cols: List[str],
    prefixes: Optional[List[str]] = None,
) -> Tuple[List[np.ndarray], List[str]]:
    """Materialize drop-first fixed-effect dummy blocks and their column names.

    Single shared implementation of the ``pd.get_dummies(col, prefix=...,
    drop_first=True)`` design-build used by ``DifferenceInDifferences`` and
    the event-study core (``fixed_effects=``) and the ``TwoWayFixedEffects``
    HC2/HC2-BM full-dummy path, so FE naming, dtype and column order are
    the same on every path. Names match :func:`fe_dummy_names` (the reserved-name collision guard)
    exactly; values are the dense ``float64`` dummy matrix per FE, in
    ``get_dummies`` column order.

    Parameters
    ----------
    data : pandas.DataFrame
        Frame holding the FE columns.
    fe_cols : list of str
        Fixed-effect column names, in design order.
    prefixes : list of str, optional
        Dummy-name prefix per FE column (defaults to the column name itself;
        TWFE passes ``_fe_{col}`` to keep its internal-name convention).

    Returns
    -------
    blocks : list of ndarray
        One dense ``(n, G_j - 1)`` float64 dummy block per FE column.
    names : list of str
        The kept dummy column names across all FEs, in block order.
    """
    if prefixes is not None and len(prefixes) != len(fe_cols):
        raise ValueError(
            f"build_fe_dummy_blocks: prefixes length {len(prefixes)} does not "
            f"match fe_cols length {len(fe_cols)}; zip would silently skip "
            "trailing FE columns."
        )
    blocks: List[np.ndarray] = []
    names: List[str] = []
    for fe, prefix in zip(fe_cols, prefixes or fe_cols):
        dummies = pd.get_dummies(data[fe], prefix=prefix, drop_first=True)
        blocks.append(dummies.values.astype(np.float64))
        names.extend(dummies.columns)
    return blocks, names


def warn_if_not_converged(
    converged: bool,
    method_name: str,
    max_iter: int,
    tol: Optional[float] = None,
    stacklevel: int = 3,
) -> None:
    """Emit a UserWarning when an iterative solver exhausts max_iter without converging.

    Shared helper for axis-B silent-failure fixes (iterative loops that otherwise
    return the current iterate without signaling non-convergence).
    """
    if converged:
        return
    tol_suffix = f" (tol={tol})" if tol is not None else ""
    warnings.warn(
        f"{method_name} did not converge in {max_iter} iterations{tol_suffix}. "
        "Results may be inaccurate.",
        UserWarning,
        stacklevel=stacklevel,
    )


def compute_robust_se(
    X: np.ndarray, residuals: np.ndarray, cluster_ids: Optional[np.ndarray] = None
) -> np.ndarray:
    """
    Compute heteroskedasticity-robust (HC1) or cluster-robust standard errors.

    This function is a thin wrapper around the optimized implementation in
    diff_diff.linalg for backwards compatibility.

    Parameters
    ----------
    X : np.ndarray
        Design matrix of shape (n, k).
    residuals : np.ndarray
        Residuals from regression of shape (n,).
    cluster_ids : np.ndarray, optional
        Cluster identifiers for cluster-robust SEs.

    Returns
    -------
    np.ndarray
        Variance-covariance matrix of shape (k, k).
    """
    return _compute_robust_vcov_linalg(X, residuals, cluster_ids)


def compute_confidence_interval(
    estimate: float, se: float, alpha: float = 0.05, df: Optional[int] = None
) -> Tuple[float, float]:
    """
    Compute confidence interval for an estimate.

    Parameters
    ----------
    estimate : float
        Point estimate.
    se : float
        Standard error.
    alpha : float
        Significance level (default 0.05 for 95% CI).
    df : int, optional
        Degrees of freedom. If None, uses normal distribution.

    Returns
    -------
    tuple
        (lower_bound, upper_bound) of confidence interval.
    """
    critical_value = _get_critical_value(alpha, df)
    lower = estimate - critical_value * se
    upper = estimate + critical_value * se

    return (lower, upper)


def compute_p_value(t_stat: float, df: Optional[int] = None, two_sided: bool = True) -> float:
    """
    Compute p-value for a t-statistic.

    Parameters
    ----------
    t_stat : float
        T-statistic.
    df : int, optional
        Degrees of freedom. If None, uses normal distribution.
    two_sided : bool
        Whether to compute two-sided p-value (default True).

    Returns
    -------
    float
        P-value.
    """
    if df is not None:
        p_value = stats.t.sf(np.abs(t_stat), df)
    else:
        p_value = stats.norm.sf(np.abs(t_stat))

    if two_sided:
        p_value *= 2

    return float(p_value)


def safe_inference(effect, se, alpha=0.05, df=None):
    """Compute t_stat, p_value, conf_int with NaN-safe gating.

    When SE is non-finite, zero, or negative, ALL inference fields
    are set to NaN to prevent misleading statistical output.

    Accepts scalar inputs only (not numpy arrays). All existing inference
    call sites operate on scalars within loops.

    Parameters
    ----------
    effect : float
        Point estimate (treatment effect or coefficient).
    se : float
        Standard error of the estimate.
    alpha : float, optional
        Significance level for confidence interval (default 0.05).
    df : int, optional
        Degrees of freedom. If None, uses normal distribution.

    Returns
    -------
    tuple
        (t_stat, p_value, (ci_lower, ci_upper)). All NaN when SE is
        non-finite, zero, or negative.
    """
    if not (np.isfinite(se) and se > 0):
        return np.nan, np.nan, (np.nan, np.nan)
    if df is not None and not (np.isfinite(df) and df > 0):
        # Undefined degrees of freedom: df <= 0 (e.g., rank-deficient replicate
        # design) OR non-finite (a guard-suppressed / non-physical Bell-McCaffrey
        # Satterthwaite DOF, which `_cr2_bm_dof_inner` returns as NaN for
        # high-leverage nuisance contrasts). All inference fields are NaN so a
        # coefficient whose DOF was declared unreliable never reports finite
        # t/p/CI - preserving the joint-NaN inference contract.
        return np.nan, np.nan, (np.nan, np.nan)
    t_stat = effect / se
    p_value = compute_p_value(t_stat, df=df)
    conf_int = compute_confidence_interval(effect, se, alpha, df=df)
    return t_stat, p_value, conf_int


def safe_inference_batch(effects, ses, alpha=0.05, df=None):
    """Vectorized batch inference for arrays of effects and SEs.

    Parameters
    ----------
    effects : np.ndarray
        Array of point estimates.
    ses : np.ndarray
        Array of standard errors.
    alpha : float, optional
        Significance level (default 0.05).
    df : int, optional
        Degrees of freedom. If None, uses normal distribution.

    Returns
    -------
    t_stats : np.ndarray
    p_values : np.ndarray
    ci_lowers : np.ndarray
    ci_uppers : np.ndarray
    """
    effects = np.asarray(effects, dtype=float)
    ses = np.asarray(ses, dtype=float)
    n = len(effects)

    t_stats = np.full(n, np.nan)
    p_values = np.full(n, np.nan)
    ci_lowers = np.full(n, np.nan)
    ci_uppers = np.full(n, np.nan)

    # Undefined df (e.g., rank-deficient replicate design) → all NaN
    if df is not None and df <= 0:
        return t_stats, p_values, ci_lowers, ci_uppers

    valid = np.isfinite(ses) & (ses > 0)
    if not np.any(valid):
        return t_stats, p_values, ci_lowers, ci_uppers

    t_stats[valid] = effects[valid] / ses[valid]

    if df is not None:
        p_values[valid] = 2.0 * stats.t.sf(np.abs(t_stats[valid]), df)
    else:
        p_values[valid] = 2.0 * stats.norm.sf(np.abs(t_stats[valid]))

    crit = _get_critical_value(alpha, df)
    ci_lowers[valid] = effects[valid] - crit * ses[valid]
    ci_uppers[valid] = effects[valid] + crit * ses[valid]

    return t_stats, p_values, ci_lowers, ci_uppers


#: A standard error at or below this share of the outcome's largest magnitude
#: cannot be told apart from float64 rounding (REGISTRY, "Numerical
#: conventions (all estimators)").
ROUNDING_SE_RTOL = 1e-12

_SCREEN_OFF: "ContextVar[bool]" = ContextVar("diff_diff_rounding_screen_off", default=False)


def stacklevel_outside_package() -> int:
    """The ``stacklevel`` with which the caller's warning names the first line outside this package."""
    level, frame = 2, sys._getframe(2)
    while frame.f_back is not None and frame.f_globals.get("__name__", "").startswith("diff_diff."):
        level, frame = level + 1, frame.f_back
    return level


@contextmanager
def rounding_screen_off() -> Iterator[None]:
    """Screens created inside this block withhold nothing.

    For callers that judge a fit's headline standard error by a rule of their
    own and need the computed value (``diagnose_design``). The fit still keeps
    its outcome scale, so an ``aggregate()`` call after the block is screened.
    """
    token = _SCREEN_OFF.set(True)
    try:
        yield
    finally:
        _SCREEN_OFF.reset(token)


def outcome_scale(parts: Iterable[Any]) -> Optional[float]:
    """The largest finite ``|y|`` over arrays of outcomes, None if there is none."""
    scale = None
    for part in parts:
        values = np.abs(np.asarray(part, dtype=np.float64))
        largest = float(np.max(values, initial=-1.0, where=np.isfinite(values)))
        if largest >= 0 and (scale is None or largest > scale):
            scale = largest
    return scale


def _plain(key: Any) -> str:
    """A label without the type of its numbers: ``(4, 2)``, not ``(np.int64(4), np.int64(2))``."""
    return f"({', '.join(map(str, key))})" if isinstance(key, tuple) else str(key)


#: What a withheld row is: (kind, key), e.g. ``("cell", (2004, 2005))``.
ScreenLabel = Tuple[str, Any]


class RoundingScreen:
    """Withholds inference whose standard error is only rounding residue.

    A positive SE at or below ``ROUNDING_SE_RTOL * scale`` becomes NaN and its
    label is recorded; the point estimate is never touched. Zero and NaN SEs
    pass through unrecorded: a zero variance can be genuine (a full census),
    and ``safe_inference`` already withholds inference for both. ``scale=None``
    disables the screen, and so does :func:`rounding_screen_off`, unless
    ``always`` is set: for rows that a caller of ``rounding_screen_off`` reads
    without judging them. They are withheld there without a warning.

    ``lone`` holds labels whose standard error is withheld for another reason, one
    treated unit or cluster. They become NaN too, but are not recorded: the caller warns.
    """

    _NAMES = {
        "overall": "the overall ATT",
        "cell": "ATT(g,t)",
        "event": "event time",
        "group": "group",
        "event_average": "the event-study average",
        "period": "period",
        "coefficient": "coefficient",
        "quantile": "the effect at quantile",
        "bad_control": "ATT_X(g,t)",
        "ring": "the spillover effect in ring",
    }

    def __init__(
        self,
        scale: Optional[float],
        always: bool = False,
        column: str = "the outcome",
        lone: Iterable[ScreenLabel] = (),
    ) -> None:
        self._column = column  # whose magnitude ``scale`` is
        self._silent = _SCREEN_OFF.get()
        self._lone = frozenset(lone)
        self.scale = None if self._silent and not always else scale
        self.withheld: List[ScreenLabel] = []

    def se(
        self, ses: Any, labels: Sequence[ScreenLabel], units: Union[float, np.ndarray] = 1.0
    ) -> np.ndarray:
        """A copy of ``ses`` with the rounding-level ones set to NaN.

        ``units`` is the size of each estimate's unit in units of the outcome,
        for estimates that are not on the outcome's scale.
        """
        out = np.array(ses, dtype=float)
        if self._lone:
            out[[label in self._lone for label in labels]] = np.nan
        if self.scale is None:
            return out
        with np.errstate(invalid="ignore"):
            hit = (out > 0) & (out <= ROUNDING_SE_RTOL * self.scale * units)
        self.withheld.extend(label for label, h in zip(labels, hit) if h)
        out[hit] = np.nan
        return out

    def rows(self, rows: Dict[Any, Dict[str, Any]], kind: str) -> List[Any]:
        """Screen finished result rows in place; return the withheld keys.

        A row whose p-value is already NaN (undefined df, reference period)
        keeps its SE and is not recorded, unless its label is in ``lone``.
        """
        keys = [
            k for k, row in rows.items() if np.isfinite(row["p_value"]) or (kind, k) in self._lone
        ]
        ses = self.se([float(rows[k]["se"]) for k in keys], [(kind, k) for k in keys])
        withheld = [k for k, se in zip(keys, ses) if np.isnan(se)]
        for k in withheld:
            rows[k].update(se=np.nan, t_stat=np.nan, p_value=np.nan, conf_int=(np.nan, np.nan))
        return withheld

    def scalar(
        self,
        kind: str,
        se: float,
        t_stat: float,
        p_value: float,
        conf_int: Tuple[float, float],
        key: Any = None,
    ) -> Tuple[float, float, float, Tuple[float, float]]:
        """:meth:`rows` for one estimate."""
        row: Dict[str, Any] = {
            "se": se,
            "t_stat": t_stat,
            "p_value": p_value,
            "conf_int": conf_int,
        }
        self.rows({key: row}, kind)
        return row["se"], row["t_stat"], row["p_value"], row["conf_int"]

    def warn(self, estimator: str, kinds: Sequence[str]) -> None:
        """One warning naming the withheld rows of these kinds, if any.

        It points at the first line outside this package, so a fit that another
        helper runs is reported at the user's call of that helper.
        """
        names = [
            self._NAMES[kind] if key is None else f"{self._NAMES[kind]} {_plain(key)}"
            for kind, key in self.withheld
            if kind in kinds
        ]
        if not names or self._silent:
            return
        shown = ", ".join(names[:5]) + (f" and {len(names) - 5} more" if len(names) > 5 else "")
        coefficient = "coefficient" in kinds
        per_unit = " per unit of the regressor's range" if coefficient else ""
        example = (
            "a unit dummy in a fit clustered by unit" if coefficient else "one cluster per arm"
        )
        warnings.warn(
            f"{estimator}: the standard error of {len(names)} estimate(s) is at the rounding "
            f"level of {self._column} (at most {ROUNDING_SE_RTOL:g} of its largest magnitude"
            f"{per_unit}), so SE, t-statistic, p-value and confidence interval are NaN: "
            f"{shown}. The point estimates are unaffected. Usually the model explains "
            f"{self._column} exactly or the variance is zero by construction ({example}); if "
            f"its level is very large relative to its variation, subtract a constant "
            f"from it.",
            RuntimeWarning,
            stacklevel=stacklevel_outside_package(),
        )


_DF_CONVENTIONS = ("residual", "cluster", "normal")


def validate_df_convention(value: str) -> None:
    """Raise ValueError unless ``value`` is a supported df_convention.

    Shared by every estimator constructor and ``set_params`` that carries the
    ``df_convention`` knob. ``LinearRegression`` keeps its own inline check
    (``diff_diff.utils`` imports ``diff_diff.linalg`` at module level, so
    linalg cannot import from here at module scope).
    """
    if value not in _DF_CONVENTIONS:
        raise ValueError(f"df_convention must be one of {_DF_CONVENTIONS}, got {value!r}")


def validate_n_bootstrap(n_bootstrap: Any) -> None:
    """Raise ValueError unless ``n_bootstrap`` is a non-negative integer.

    Shared by every estimator constructor whose ``n_bootstrap`` gates an
    optional bootstrap (promoted from ChangesInChanges' local validator;
    accepts numpy integers, rejects bool/None/float/negative). ``0`` means
    bootstrap off wherever a ``> 0`` gate exists — the zero-default
    estimators (CallawaySantAnna, SunAbraham, EfficientDiD, ImputationDiD,
    TwoStageDiD, WooldridgeDiD, ContinuousDiD, TripleDifference, DMLDiD)
    and every analytical lane. On the DiD/TWFE wild-bootstrap lane 0 never
    meant off (the routing consults only ``inference=``); their fit-level
    floor rejects ``n_bootstrap < 2`` under ``inference="wild_bootstrap"``.
    """
    if isinstance(n_bootstrap, bool) or not isinstance(n_bootstrap, (int, np.integer)):
        raise ValueError(f"n_bootstrap must be a non-negative integer, got '{n_bootstrap}'")
    if n_bootstrap < 0:
        raise ValueError(f"n_bootstrap must be a non-negative integer, got '{n_bootstrap}'")


#: The shared ``cluster`` constructor-argument contract: a column
#: name, ``None`` (the estimator's default clustering - unit auto-cluster where
#: one exists) or ``False`` (explicitly unclustered: the plain heteroskedasticity-
#: robust sandwich on the estimators whose clustering is a choice, an accepted
#: no-op on the by-construction unit-level estimators).
ClusterArg = Union[str, Literal[False], None]


def validate_cluster(cluster: object) -> ClusterArg:
    """Validate the shared ``cluster`` constructor parameter and return it unchanged.

    Accepted values: ``None`` (the estimator's default clustering), ``False``
    (explicitly unclustered - the uniform off-switch) or a column
    name (``str``). Everything else - ``True``, numpy bools, integers or other
    non-``str`` column labels, lists - raises ``ValueError`` with one shared
    message.

    Adopted at ``__init__`` by every estimator exposing ``cluster`` except
    ``StackedDiD`` (own ``'unit'``/``'unit_subexp'`` vocabulary validator) and
    RE-RUN at the top of each ``fit()`` as the direct-mutation defense (the
    :func:`validate_anticipation` pattern); ``BaseEstimator.set_params`` is
    covered through its probe re-init. Callers normalize ``False`` to ``None``
    LOCALLY (``user_cluster = None if self.cluster is False else self.cluster``)
    before any column lookup, so ``False`` never reaches ``data[...]``; the
    stored attribute keeps the raw value so ``get_params`` round-trips.
    """
    if cluster is None or cluster is False:
        return cluster
    if isinstance(cluster, str):
        return cluster
    raise ValueError(
        "cluster must be a column name (str), None (the estimator's default clustering) "
        f"or False (explicitly unclustered), got {cluster!r} (type {type(cluster).__name__})"
    )


def validate_pscore_trim(value: Any) -> float:
    """Validate ``pscore_trim`` and return it coerced to ``float``.

    Shared by every estimator whose ``pscore_trim`` feeds
    ``np.clip(pscore, trim, 1 - trim)`` (TripleDifference, DMLDiD,
    ContinuousDiD, LWDiD, CallawaySantAnna): ``trim=0`` disables the
    overlap guard that keeps the ``1/(1-p)`` IPW/DR weights finite, and
    ``trim >= 0.5`` inverts the clip bounds. The TYPE guard precedes the
    range check (validate_n_bootstrap shape): a bare ``0 < x < 0.5``
    raises an incidental TypeError on None/str/complex, an
    ambiguous-truth error on a multi-element array, and ACCEPTS a
    1-element array. Accepted values must additionally satisfy
    ``1 - trim < 1`` in binary64: a sub-ulp positive trim would round the
    upper clip bound to exactly 1.0, disabling the guard like ``trim=0``.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(
            f"pscore_trim must be a real number in (0, 0.5), got {value!r} "
            f"(type {type(value).__name__})"
        )
    # Coerce BEFORE the range check: an extended-precision np.longdouble can
    # be positive in its own precision yet underflow to 0.0 as binary64,
    # which would silently disable the overlap clip; an out-of-range Python
    # int would raise a raw TypeError/OverflowError from np.isfinite/float.
    try:
        coerced = float(value)
    except OverflowError:
        raise ValueError(f"pscore_trim must be in (0, 0.5), got {value}") from None
    if not np.isfinite(coerced) or not 0 < coerced < 0.5:
        raise ValueError(f"pscore_trim must be in (0, 0.5), got {value}")
    # A trim below half an ulp of 1.0 makes the upper clip bound
    # 1 - trim round to exactly 1.0 in binary64, so np.clip would retain
    # pscore == 1 and 1/(1-p) weights could divide by zero - the same
    # disabled-overlap-guard failure trim=0 is rejected for.
    if 1.0 - coerced == 1.0:
        raise ValueError(
            f"pscore_trim must be in (0, 0.5) and large enough that "
            f"1 - pscore_trim < 1 in float64, got {value}"
        )
    return coerced


# The staggered-only TripleDifference constructor params that genuinely select
# staggered behavior (row M-013). Lives here because TWO independent consumers
# need the same boundary and must not drift apart: TripleDifference.fit(), which
# rejects them in 2x2x2 mode, and the power entry points, which reject a
# staggered-configured estimator at the front door. `bootstrap_weights`, `seed`
# and `cband` are deliberately EXCLUDED - they act only through n_bootstrap > 0,
# which 2x2x2 mode already rejects, so both surfaces accept them as inert.
STAGGERED_DDD_CTOR_PARAMS = (
    "control_group",
    "anticipation",
    "base_period",
    "n_bootstrap",
)


def staggered_ddd_ctor_defaults(estimator: Any) -> Dict[str, Any]:
    """Read :data:`STAGGERED_DDD_CTOR_PARAMS` defaults off ``estimator``'s class.

    Derived from the live ``__init__`` signature rather than hard-coded, so a
    future default change cannot make the two mode-detection boundaries
    disagree — or, worse, reclassify an otherwise-default estimator as
    staggered-configured and reject a legitimate 2x2x2 run.

    Params absent from the signature, or present with no default, are skipped:
    a param with no default has no "non-default value" to detect, and treating
    ``Parameter.empty`` as the default would flag every instance.
    """
    try:
        params = inspect.signature(type(estimator).__init__).parameters
    except (TypeError, ValueError):  # pragma: no cover - exotic callables
        return {}
    return {
        name: params[name].default
        for name in STAGGERED_DDD_CTOR_PARAMS
        if name in params and params[name].default is not inspect.Parameter.empty
    }


def staggered_ddd_ctor_offenders(estimator: Any) -> List[str]:
    """Names in :data:`STAGGERED_DDD_CTOR_PARAMS` set to a non-default value."""
    return [
        name
        for name, default in staggered_ddd_ctor_defaults(estimator).items()
        if getattr(estimator, name, default) != default
    ]


def last_pre_event_time(event_times: Any, anticipation: int) -> int:
    """Last event time before the treatment and its anticipation window.

    ``event_times`` are the event times that occur in the data (NaN for
    never-treated rows). The result is ``-1 - anticipation`` on periods one
    apart, and earlier when that event time does not occur, for example ``-2``
    when periods are two apart. ``-1 - anticipation`` is also the label when
    no event time lies before the window.
    """
    times = np.asarray(event_times, dtype=float)
    pre = times[np.isfinite(times) & (times < -anticipation)]
    return int(pre.max()) if pre.size else -1 - anticipation


def validate_anticipation(anticipation: Any) -> int:
    """Validate ``anticipation`` and return it as a normalized Python ``int``.

    Raises ``ValueError`` unless the value is a non-negative integer; on
    success returns ``int(anticipation)`` so numpy integers are normalized at
    the assignment site (``self.anticipation = validate_anticipation(...)``)
    before any ``-1 - anticipation``-style arithmetic can overflow on an
    unsigned numpy scalar.

    An out-of-domain anticipation window does not fail loudly on its own — it
    silently changes the ESTIMAND. On the staggered DDD engine the value feeds
    both the base-period rule and the comparison-cohort threshold, so
    ``anticipation=-1`` makes the universal base period ``g`` (an
    ALREADY-TREATED period) and relaxes the not-yet-treated threshold to
    ``max(t, base) - 1``, admitting cohorts treated at the evaluation period as
    clean controls. Neither condition is observable in the output.

    ``bool`` is rejected: ``True`` would otherwise coerce to a silent
    one-period window. Numpy integers are accepted, matching
    :func:`validate_n_bootstrap`, whose shape this follows.

    Adopted at ``__init__`` by all ten anticipation-taking estimators
    (CallawaySantAnna, SunAbraham, ImputationDiD, TwoStageDiD, StackedDiD,
    ContinuousDiD, EfficientDiD, WooldridgeDiD, SpilloverDiD, DMLDiD) plus
    ``TripleDifference``, and RE-CHECKED on the fit path on all of them —
    the uniform direct-mutation defense: manual re-assignments on eight,
    EfficientDiD via its ``_validate_params`` re-run, SpilloverDiD via its
    in-fit check, TripleDifference (staggered mode) via the staggered engine.
    """
    if isinstance(anticipation, bool) or not isinstance(anticipation, (int, np.integer)):
        raise ValueError(
            f"anticipation must be a non-negative integer; got "
            f"{anticipation!r} (type {type(anticipation).__name__})."
        )
    if anticipation < 0:
        raise ValueError(f"anticipation must be a non-negative integer; got {anticipation!r}.")
    return int(anticipation)


def resolve_tail_df(
    df_convention: str,
    *,
    residual_df: Optional[float],
    n_clusters: Optional[int],
) -> Optional[float]:
    """Resolve the fallback-level tail df for analytical t/p/CI inference.

    The single implementation of the ``df_convention`` knob's fallback slot
    for the standalone estimators (SunAbraham aggregates, WooldridgeDiD OLS,
    StackedDiD, ImputationDiD pretrends leads, LPDiD, SpilloverDiD).
    Survey/replicate df
    and per-coefficient Bell-McCaffrey DOF keep precedence at the CALL SITE
    under every value — callers consult this helper only when no
    higher-precedence df applies. ``LinearRegression.get_inference`` and
    the event-study core keep their own equivalent inline ladders.

    Branch table:

    - ``"residual"`` — ``residual_df`` (the fit's ``n_eff - K_full``).
    - ``"cluster"`` — ``n_clusters - 1`` when ``n_clusters >= 2``. When
      ``n_clusters`` is not None but ``<= 1`` the cluster df is undefined:
      warn and return ``0``, the fail-closed sentinel ``safe_inference``
      turns into all-NaN inference (the ``df = 0`` twin of the event-study
      core's inline ``_df_cluster_knob_invalid`` path; ``LinearRegression.
      get_inference`` reaches the same observable warn+NaN outcome via an
      early return). Defense-in-depth only: every in-scope clustered solve
      raises "Need at least 2 clusters" at the vcov layer before df
      resolution, and LPDiD's degenerate lanes bypass this helper entirely.
      When ``n_clusters`` is None (unclustered/conley fit) the value is
      inert and falls back to ``residual_df``.
    - ``"normal"`` — ``None`` (deliberate normal-theory z inference at the
      fallback level, on clustered and unclustered fits alike).

    Whenever the residual fallback is what would be returned, a non-finite
    or non-positive ``residual_df`` warns and returns ``None`` (normal
    theory) — mirroring ``get_inference``'s non-positive-df fallback. The
    reachable case is absorbed-FE accounting driving ``n - k - rank`` to
    zero or below while the SE is still finite (a plain ``n <= k``
    saturation NaNs at the vcov layer first and never reaches this guard).

    Never wraps ``safe_inference`` — callers pass the resolved df to their
    own module-level ``safe_inference`` binding so the variance-conventions
    audit instrumentation observes it.
    """
    validate_df_convention(df_convention)

    def _guarded_residual(df: Optional[float]) -> Optional[float]:
        if df is None:
            return None
        if not (np.isfinite(df) and df > 0):
            warnings.warn(
                f"Degrees of freedom is non-positive (df={df}). "
                "Using normal distribution instead of t-distribution for inference.",
                UserWarning,
                stacklevel=3,
            )
            return None
        return float(df)

    if df_convention == "normal":
        return None
    if df_convention == "cluster":
        if n_clusters is None:
            return _guarded_residual(residual_df)
        if n_clusters <= 1:
            warnings.warn(
                "df_convention='cluster' requires at least 2 effective "
                f"clusters; got {n_clusters}. Inference fields will be NaN.",
                UserWarning,
                stacklevel=3,
            )
            return 0.0
        return float(n_clusters - 1)
    return _guarded_residual(residual_df)


# =============================================================================
# Wild Cluster Bootstrap
# =============================================================================


@dataclass
class WildBootstrapResults:
    """
    Results from wild cluster bootstrap inference.

    Attributes
    ----------
    se : float
        Analytical cluster-robust (CR1) standard error of the coefficient. The
        wild bootstrap studentizes the test with this SE; it is not a rescaled
        bootstrap dispersion.
    p_value : float
        Wild cluster bootstrap p-value (two-tailed or equal-tailed).
    t_stat_original : float
        Studentized statistic of the original estimate, ``(coef - null) / se``.
    ci_lower : float
        Lower bound of the confidence interval (by test inversion).
    ci_upper : float
        Upper bound of the confidence interval (by test inversion).
    n_clusters : int
        Number of clusters in the data.
    n_bootstrap : int
        Number of bootstrap replications.
    weight_type : str
        Type of bootstrap weights used ("rademacher", "webb", or "mammen").
    alpha : float
        Significance level used for confidence interval.
    p_val_type : str
        Test shape used ("two-tailed" or "equal-tailed").
    bootstrap_distribution : np.ndarray, optional
        Bootstrap distribution of the studentized statistic ``t*`` evaluated at
        the null (if requested). A draw without variance has a signed infinite
        one; a draw without variance and numerator has none and is left out.

    References
    ----------
    Cameron, A. C., Gelbach, J. B., & Miller, D. L. (2008).
    Bootstrap-Based Improvements for Inference with Clustered Errors.
    The Review of Economics and Statistics, 90(3), 414-427.
    """

    se: float
    p_value: float
    t_stat_original: float
    ci_lower: float
    ci_upper: float
    n_clusters: int
    n_bootstrap: int
    weight_type: str
    alpha: float = 0.05
    p_val_type: str = "two-tailed"
    bootstrap_distribution: Optional[np.ndarray] = field(default=None, repr=False)

    def summary(self) -> str:
        """Generate formatted summary of bootstrap results."""
        lines = [
            "Wild Cluster Bootstrap Results",
            "=" * 40,
            f"Cluster-robust SE:   {self.se:.6f}",
            f"Bootstrap p-value:   {self.p_value:.4f}",
            f"Studentized t-stat:  {self.t_stat_original:.4f}",
            f"CI ({_coverage_pct(self.alpha)}%):           [{self.ci_lower:.6f}, {self.ci_upper:.6f}]",
            f"Number of clusters:  {self.n_clusters}",
            f"Bootstrap reps:      {self.n_bootstrap}",
            f"Weight type:         {self.weight_type}",
            f"Test type:           {self.p_val_type}",
        ]
        return "\n".join(lines)

    def print_summary(self) -> None:
        """Print formatted summary to stdout."""
        print(self.summary())


def _generate_rademacher_weights(n_clusters: int, rng: np.random.Generator) -> np.ndarray:
    """
    Generate Rademacher weights: +1 or -1 with probability 0.5.

    Parameters
    ----------
    n_clusters : int
        Number of clusters.
    rng : np.random.Generator
        Random number generator.

    Returns
    -------
    np.ndarray
        Array of Rademacher weights.
    """
    return np.asarray(rng.choice([-1.0, 1.0], size=n_clusters))


def _generate_webb_weights(n_clusters: int, rng: np.random.Generator) -> np.ndarray:
    """
    Generate Webb's 6-point distribution weights.

    Values: {-sqrt(3/2), -sqrt(2/2), -sqrt(1/2), sqrt(1/2), sqrt(2/2), sqrt(3/2)}
    with equal probabilities (1/6 each), giving E[w]=0 and Var(w)=1.0.

    This distribution is recommended for very few clusters (G < 10) as it
    provides better finite-sample properties than Rademacher weights.

    Parameters
    ----------
    n_clusters : int
        Number of clusters.
    rng : np.random.Generator
        Random number generator.

    Returns
    -------
    np.ndarray
        Array of Webb weights.

    References
    ----------
    Webb, M. D. (2014). Reworking wild bootstrap based inference for
    clustered errors. Queen's Economics Department Working Paper No. 1315.

    Note: Uses equal probabilities (1/6 each) matching R's `did` package,
    which gives unit variance for consistency with other weight distributions.
    """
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
    # Equal probabilities (1/6 each) matching R's did package, giving Var(w) = 1.0
    return np.asarray(rng.choice(values, size=n_clusters))


def _generate_mammen_weights(
    n_clusters: "Union[int, Tuple[int, ...]]", rng: np.random.Generator
) -> np.ndarray:
    """
    Generate Mammen's two-point distribution weights.

    Values: {-(sqrt(5)-1)/2, (sqrt(5)+1)/2}
    with probabilities {(sqrt(5)+1)/(2*sqrt(5)), (sqrt(5)-1)/(2*sqrt(5))}.

    This distribution satisfies E[v]=0, E[v^2]=1, E[v^3]=1, which provides
    asymptotic refinement for skewed error distributions.

    Parameters
    ----------
    n_clusters : int or tuple of int
        Number of clusters, or an output shape. A batched draw of shape
        ``(B, G)`` consumes the generator's variate stream identically to
        ``B`` sequential draws of size ``G`` (``rng.choice`` fills output
        in C order), so batching replicate draws preserves the bootstrap
        law draw-for-draw.
    rng : np.random.Generator
        Random number generator.

    Returns
    -------
    np.ndarray
        Array of Mammen weights.

    References
    ----------
    Mammen, E. (1993). Bootstrap and Wild Bootstrap for High Dimensional
    Linear Models. The Annals of Statistics, 21(1), 255-285.
    """
    sqrt5 = np.sqrt(5)
    # Values from Mammen (1993)
    val1 = -(sqrt5 - 1) / 2  # approximately -0.618
    val2 = (sqrt5 + 1) / 2  # approximately 1.618 (golden ratio)

    # Probability of val1
    p1 = (sqrt5 + 1) / (2 * sqrt5)  # approximately 0.724

    return np.asarray(rng.choice([val1, val2], size=n_clusters, p=[p1, 1 - p1]))


def _wild_weight_matrix(
    n_clusters: int,
    n_bootstrap: int,
    weight_type: str,
    rng: np.random.Generator,
) -> np.ndarray:
    """Build the ``(1 + B, n_clusters)`` matrix of cluster-level bootstrap weights.

    Row 0 is the sample itself: all weights 1. The ``B`` draws follow.

    For Rademacher weights with few clusters all ``2**n_clusters`` sign-vectors
    are enumerated (deterministic) once ``n_bootstrap`` reaches the number of
    possible draws — i.e. when ``2**n_clusters <= n_bootstrap`` (and
    ``n_clusters <= 20``, a guard against pathological memory use). This matches
    the full-enumeration switch of ``fwildclusterboot::boottest`` (verified: for
    ``G=10`` boottest samples at ``B=1023`` and enumerates at ``B=1024``); the
    reported ``n_bootstrap`` is then ``2**n_clusters``. (Only ``2**(n_clusters-1)``
    of those draws have distinct ``|t*|`` — each draw and its all-signs-flipped
    mirror share ``|t*|`` — but the full set is materialized.) Enumeration removes
    RNG dependence in the few-cluster regime where the wild bootstrap matters
    most. Otherwise ``n_bootstrap`` weight vectors are sampled. Webb/Mammen always
    sample: the sign-flip enumeration symmetry is Rademacher-specific (Mammen is
    asymmetric, Webb is a 6-point law).
    """
    if weight_type == "rademacher" and n_clusters <= 20 and 2**n_clusters <= n_bootstrap:
        n_enum = 2**n_clusters
        bits = (np.arange(n_enum)[:, None] >> np.arange(n_clusters)) & 1
        weights = np.ones((1 + n_enum, n_clusters))
        weights[1:][bits == 0] = -1.0
        return weights

    generators = {
        "rademacher": _generate_rademacher_weights,
        "webb": _generate_webb_weights,
        "mammen": _generate_mammen_weights,
    }
    generate = generators[weight_type]
    weights = np.ones((1 + n_bootstrap, n_clusters))
    for b in range(n_bootstrap):
        weights[1 + b] = generate(n_clusters, rng)
    return weights


# Byte budget for one block of clusters in wild_bootstrap_se's r-independent
# precompute pass (divided by a conservative x8 peak-temporary multiplier to size
# the block). Read at CALL time so tests can monkeypatch it.
_WILD_PRECOMPUTE_CHUNK_BYTES = 256 * 1024 * 1024

# Most levels, over all absorbed effects but the largest, that _AbsorbedProjection
# removes directly and _fe_rank_exact counts exactly for three or more effects: the
# cost grows with their cube (about 1 s at 2,000 for the projection, less for the count).
_DIRECT_PROJECTION_MAX_LEVELS = 2_000


class _AbsorbedProjection:
    """Removes absorbed fixed effects from columns of data, to rounding.

    The within transformation of the fit iterates and stops about 1e-10 away. That
    is enough to break exact ties between bootstrap draws, so the wild bootstrap
    projects directly: the effect with the most levels by group means, the dummies of
    the others, net of that one, through the pseudo-inverse of their cross products.
    With more than ``_DIRECT_PROJECTION_MAX_LEVELS`` of those it iterates as well.
    """

    def __init__(self, columns: Sequence[Any]):
        codes = [pd.factorize(np.asarray(c))[0] for c in columns]
        # An effect that is constant within the levels of another one adds nothing.
        finest: List[np.ndarray] = []
        for c in sorted(codes, key=lambda c: -int(c.max())):
            width = int(c.max()) + 1
            if all(len(np.unique(f * width + c)) > f.max() + 1 for f in finest):
                finest.append(c)
        self._codes = codes = finest
        self._warned = False
        self._extra: Optional[np.ndarray] = None
        self._resolved = True
        rest = codes[1:]
        self.direct = sum(int(c.max()) + 1 for c in rest) <= _DIRECT_PROJECTION_MAX_LEVELS
        n = len(codes[0])

        def dummies(c: np.ndarray) -> Any:
            return sparse.csr_matrix((np.ones(n), (np.arange(n), c)))

        self._first = dummies(codes[0])
        self._sizes = np.bincount(codes[0]).astype(float)
        self._rest: Any = sparse.hstack([dummies(c) for c in rest]).tocsr() if rest else None
        if self._rest is None or not self.direct:
            return
        cross = (self._first.T @ self._rest).tocsr()
        gram = (self._rest.T @ self._rest).toarray()
        # In units of each level's row count, so that a very large level does not set
        # the precision of the others.
        unit = 1.0 / np.sqrt(np.diag(gram))
        gram -= (cross.T @ sparse.diags(1.0 / self._sizes) @ cross).toarray()
        values, vectors = np.linalg.eigh(unit[:, None] * gram * unit)
        # Zero ones belong to redundant effects (at least the shared constant). Two
        # effects have one per connected component.
        if len(codes) == 2:
            levels = [int(c.max()) + 1 for c in codes]
            zeros = sum(levels) - _fe_rank_from_codes(codes, levels)
        else:
            zeros = int(np.sum(values <= 1e-10))
        self._half_inverse = unit[:, None] * vectors[:, zeros:] / np.sqrt(values[zeros:])
        if len(codes) > 2:
            # More than two can also be nearly redundant. The products above are squares,
            # so they cannot tell; the dummies themselves can, down to rounding.
            # In blocks, because usually nothing but rounding is left of any of them.
            kept = [np.empty((n, 0))]
            step = max(1, _WILD_PRECOMPUTE_CHUNK_BYTES // (32 * n))  # about four arrays
            for j in range(0, zeros, step):
                block = self._rest @ (unit[:, None] * vectors[:, j : min(j + step, zeros)])
                for _ in range(2):
                    block = self._net_of_rest(self._net_of_first(block))
                block = self._net_of_first(block)
                kept.append(block[:, np.linalg.norm(block, axis=0) > 1e-14 / np.sqrt(zeros)])
            basis, size, _ = np.linalg.svd(np.hstack(kept), full_matrices=False)
            self._extra = basis[:, size > 1e-14]
            self._resolved = not np.any((size > 1e-14) & (size < 1e-9))

    def _net_of_first(self, z: np.ndarray) -> np.ndarray:
        return z - self._first @ ((self._first.T @ z) / self._sizes[:, None])

    def _net_of_rest(self, z: np.ndarray) -> np.ndarray:
        h = self._half_inverse
        return z - self._rest @ (h @ (h.T @ (self._rest.T @ z)))

    def __call__(self, z: np.ndarray) -> np.ndarray:
        """The columns of ``z`` (n, m) net of all absorbed effects.

        Warns once when an effect is left in them.
        """
        before = np.abs(z)
        if self.direct:
            # The second pass removes the rounding of the first.
            for _ in range(2):
                z = self._net_of_first(z)
                if self._rest is not None:
                    z = self._net_of_first(self._net_of_rest(z))
                    if self._extra is not None:
                        z = z - self._extra @ (self._extra.T @ z)
            removed = self._resolved
        else:
            z, removed = self._iterate(z)
        if not self._warned and not (removed and self._is_free(z, before)):
            self._warned = True
            warnings.warn(
                "Wild cluster bootstrap: the absorbed fixed effects could not be removed "
                "accurately, so the results of this fit may be inaccurate.",
                UserWarning,
                stacklevel=2,
            )
        return z

    def _is_free(self, z: np.ndarray, before: np.ndarray) -> bool:
        """Whether the columns sum to zero within every level, up to rounding."""
        tol = 1e-12 if self.direct else 1e-9
        for effect in (self._first, self._rest):
            if effect is not None:
                left = np.abs(effect.T @ z).max(axis=0)
                size = (effect.T @ np.abs(z)).max(axis=0)
                rounding = (effect.T @ before).max(axis=0)
                if np.any(left > np.maximum(tol * size, 1e-14 * rounding)):
                    return False
        return True

    def demean(self, data: pd.DataFrame, variables: List[str], suffix: str = "") -> pd.DataFrame:
        """Direct counterpart of :func:`demean_by_groups`: a copy with the demeaned columns."""
        z = self(data[variables].to_numpy(dtype=np.float64))
        out = data.copy()
        for i, v in enumerate(variables):
            out[f"{v}{suffix}" if suffix else v] = z[:, i]
        return out

    def _iterate(self, z: np.ndarray) -> Tuple[np.ndarray, bool]:
        """Columns after iterative demeaning, and whether it converged."""
        names = [f"x{i}" for i in range(z.shape[1])]
        effects = [f"g{i}" for i in range(len(self._codes))]
        frame = pd.concat(
            [pd.DataFrame(z, columns=names), pd.DataFrame(dict(zip(effects, self._codes)))], axis=1
        )
        # Its own warning lists the internal columns, once per block.
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            frame, _ = demean_by_groups(
                frame, names, effects, inplace=True, rescaled_pass=True, residuals=True
            )
        # A copy: pandas 3 hands out a single column as a read-only view.
        return frame[names].to_numpy(copy=True), not caught


def _wild_absorbed_projection(
    columns: Sequence[Any], cluster_ids: np.ndarray
) -> Optional[_AbsorbedProjection]:
    """The projection a wild bootstrap on demeaned data needs, or None if it needs none.

    A draw multiplies the residuals by cluster weights. Where every level of every
    absorbed effect lies inside one cluster, the weight is constant within the level
    and the product stays free of the effects. Otherwise it brings them back.
    """
    # Positional names: two effects can be the same column.
    names = [str(i) for i in range(len(columns))]
    frame = pd.DataFrame({k: pd.factorize(np.asarray(c))[0] for k, c in zip(names, columns)})
    if (frame < 0).to_numpy().any():
        return None  # A missing key: the fit's own demeaning refuses it, naming the column.
    if len(cluster_nested_fe_dims(frame, names, cluster_ids)) == len(names):
        return None
    return _AbsorbedProjection(columns)


def wild_bootstrap_se(
    X: np.ndarray,
    y: np.ndarray,
    residuals: np.ndarray,
    cluster_ids: np.ndarray,
    coefficient_index: int,
    n_bootstrap: int = 999,
    weight_type: str = "rademacher",
    null_hypothesis: float = 0.0,
    alpha: float = 0.05,
    seed: Optional[int] = None,
    return_distribution: bool = False,
    p_val_type: str = "two-tailed",
    *,
    cluster_k_adjustment: int = 0,
) -> WildBootstrapResults:
    """
    Compute wild cluster bootstrap standard errors and p-values.

    Implements the Wild Cluster Restricted (WCR) bootstrap of Cameron, Gelbach,
    and Miller (2008), matching the defaults of R's ``fwildclusterboot::boottest``
    (Roodman, MacKinnon, Nielsen & Webb 2019): the null ``H0: coefficient =
    null_hypothesis`` is genuinely imposed by re-estimating the model with the
    coefficient's column dropped, the bootstrap DGP resamples the *restricted*
    residuals, and the confidence interval is obtained by **inverting the
    bootstrap test** (the set of null values not rejected at level ``alpha``) so
    that the p-value and CI are mutually consistent (``0 in CI`` iff
    ``p >= alpha``). For Rademacher weights with few clusters all
    ``2**n_clusters`` sign-vectors are enumerated (deterministic) when
    ``2**n_clusters <= n_bootstrap`` (the ``boottest`` full-enumeration trigger —
    it switches to enumeration once ``n_bootstrap`` reaches the number of
    possible draws) and ``n_clusters <= 20`` (a memory guard); the reported
    ``n_bootstrap`` is then ``2**n_clusters``. Otherwise signs are sampled.

    The reported ``se`` is the analytical cluster-robust (CR1) standard error of
    the original estimate — the studentized bootstrap drives the p-value and CI,
    not a re-scaled bootstrap dispersion.

    An SE that is only rounding residue (at most 1e-12 of the largest ``|y|``, per
    unit of the regressor's range) is withheld with a ``RuntimeWarning``: SE,
    t-statistic, p-value and interval are NaN and no distribution is returned.

    ``cluster_k_adjustment`` (keyword-only, default 0) applies the signed
    K_reference count to BOTH the analytical CR1 SE and the bootstrap ``corr``
    factor, keeping
    ``se``, ``t_stat_original`` (= effect/se) and any returned
    ``bootstrap_distribution`` on the corrected scale. The constant cancels in
    the studentized statistic, so p-values are invariant and CI endpoints move
    only within the test-inversion bisection tolerance (~1e-10) — never assert
    exact CI equality across adjustment values.

    Parameters
    ----------
    X : np.ndarray
        Design matrix of shape (n, k). It must hold every regressor of the model,
        fixed effects included. With ``X`` and ``y`` demeaned by a fixed effect
        instead, the draws bring that effect back and the p-value and interval are
        wrong, unless every level of the effect lies inside one cluster (unit
        effects with unit or coarser clusters). ``DifferenceInDifferences(absorb=)`` and
        ``TwoWayFixedEffects`` handle absorbed effects themselves.
    y : np.ndarray
        Outcome vector of shape (n,).
    residuals : np.ndarray
        Retained for backward compatibility and IGNORED by the WCR
        implementation, which recomputes the original fit and the restricted
        (null-imposed) residualization internally from ``X`` and ``y``.
    cluster_ids : np.ndarray
        Cluster identifiers of shape (n,).
    coefficient_index : int
        Index of the coefficient for which to compute bootstrap inference.
        For DiD, this is typically 3 (the treatment*post interaction term).
    n_bootstrap : int, default=999
        Number of bootstrap replications. Odd numbers are recommended for
        exact p-value computation.
    weight_type : str, default="rademacher"
        Type of bootstrap weights:
        - "rademacher": +1 or -1 with equal probability (standard choice)
        - "webb": 6-point distribution (recommended for <10 clusters)
        - "mammen": Two-point distribution with skewness correction
    null_hypothesis : float, default=0.0
        Value of the null hypothesis for p-value computation.
    alpha : float, default=0.05
        Significance level for confidence interval.
    seed : int, optional
        Random seed for reproducibility. If None (default), results
        will vary between runs.
    return_distribution : bool, default=False
        If True, include the bootstrap distribution of the studentized statistic
        ``t*`` (evaluated at the null) in the results.
    p_val_type : str, default="two-tailed"
        Shape of the test (mirrors ``boottest``'s ``p_val_type``):

        - "two-tailed": test on ``|t*|``; two-tailed CI by inversion (the
          interval need not be symmetric about the estimate).
        - "equal-tailed": each tail tested at ``alpha/2``; equal-tailed CI.

    Returns
    -------
    WildBootstrapResults
        Dataclass containing bootstrap SE, p-value, confidence interval,
        and other inference results.

    Raises
    ------
    ValueError
        If weight_type is not recognized or if there are fewer than 2 clusters.

    Warns
    -----
    UserWarning
        If the number of clusters is less than 5, as bootstrap inference
        may be unreliable.

    Examples
    --------
    >>> from diff_diff.utils import wild_bootstrap_se
    >>> results = wild_bootstrap_se(
    ...     X, y, residuals, cluster_ids,
    ...     coefficient_index=3,  # ATT coefficient
    ...     n_bootstrap=999,
    ...     weight_type="rademacher",
    ...     seed=42
    ... )
    >>> print(f"Bootstrap SE: {results.se:.4f}")
    >>> print(f"Bootstrap p-value: {results.p_value:.4f}")

    References
    ----------
    Cameron, A. C., Gelbach, J. B., & Miller, D. L. (2008).
    Bootstrap-Based Improvements for Inference with Clustered Errors.
    The Review of Economics and Statistics, 90(3), 414-427.

    MacKinnon, J. G., & Webb, M. D. (2018). The wild bootstrap for
    few (treated) clusters. The Econometrics Journal, 21(2), 114-135.
    """
    X = np.asarray(X, dtype=np.float64)  # X'X of a small integer type would overflow
    screen = RoundingScreen(outcome_scale([y]))
    results = _wild_bootstrap(
        X,
        y,
        cluster_ids,
        coefficient_index,
        screen,
        ("coefficient", coefficient_index),
        _coefficient_units(X)[[coefficient_index]],
        n_bootstrap=n_bootstrap,
        weight_type=weight_type,
        null_hypothesis=null_hypothesis,
        alpha=alpha,
        seed=seed,
        return_distribution=return_distribution,
        p_val_type=p_val_type,
        cluster_k_adjustment=cluster_k_adjustment,
    )
    screen.warn("wild_bootstrap_se", ("coefficient",))
    return results


def _wild_bootstrap(
    X: np.ndarray,
    y: np.ndarray,
    cluster_ids: np.ndarray,
    coefficient_index: int,
    screen: RoundingScreen,
    label: ScreenLabel,
    units: Union[float, np.ndarray],
    n_bootstrap: int,
    weight_type: str,
    null_hypothesis: float,
    alpha: float,
    seed: Optional[int],
    return_distribution: bool,
    p_val_type: str,
    cluster_k_adjustment: int,
    absorbed: Optional[_AbsorbedProjection] = None,
) -> WildBootstrapResults:
    """:func:`wild_bootstrap_se` with the caller's rounding screen, which the caller warns from.

    ``absorbed`` removes the fixed effects that ``X`` and ``y`` were demeaned by from
    every draw. ``X`` (except an intercept) and ``y`` must already be free of them, through
    the same projection when it is direct.
    """
    # Validate inputs. The adjustment TYPE is checked at entry — before the
    # dropped-coefficient / saturation early returns below — so a non-int
    # cannot be silently absorbed into a degenerate NaN result on those
    # routes (the value/family contract is enforced by solve_ols itself at
    # the clustered vcov call).
    _validate_cluster_k_adjustment_type(cluster_k_adjustment)
    valid_weight_types = ["rademacher", "webb", "mammen"]
    if weight_type not in valid_weight_types:
        raise ValueError(f"weight_type must be one of {valid_weight_types}, got '{weight_type}'")
    valid_p_val_types = ["two-tailed", "equal-tailed"]
    if p_val_type not in valid_p_val_types:
        raise ValueError(f"p_val_type must be one of {valid_p_val_types}, got '{p_val_type}'")

    unique_clusters = np.unique(cluster_ids)
    n_clusters = len(unique_clusters)

    if n_clusters < 2:
        raise ValueError(f"Wild cluster bootstrap requires at least 2 clusters, got {n_clusters}")

    if n_clusters < 5:
        warnings.warn(
            f"Only {n_clusters} clusters detected. Wild cluster bootstrap inference may be "
            "unreliable with fewer than 5 clusters. With Rademacher weights all "
            f"{2 ** n_clusters} sign-vectors are enumerated exactly when "
            f"n_bootstrap >= 2**n_clusters = {2 ** n_clusters}; Webb weights "
            "(weight_type='webb') improve finite-sample behaviour but are sampled, not "
            "enumerated.",
            UserWarning,
        )

    rng = np.random.default_rng(seed)
    n = X.shape[0]

    def _degenerate() -> WildBootstrapResults:
        # All-or-nothing NaN contract (feedback_bootstrap_nan_on_invalid_contract):
        # when the original fit or the bootstrap is degenerate, NaN the entire
        # (se, t_stat, p_value, ci) inference family together rather than mixing
        # analytical and bootstrap quantities on the same coefficient.
        return WildBootstrapResults(
            se=float("nan"),
            p_value=float("nan"),
            t_stat_original=float("nan"),
            ci_lower=float("nan"),
            ci_upper=float("nan"),
            n_clusters=n_clusters,
            n_bootstrap=n_bootstrap,
            weight_type=weight_type,
            alpha=alpha,
            p_val_type=p_val_type,
            bootstrap_distribution=None,
        )

    # Step 1: original fit. Establishes the analytical cluster-robust (CR1) SE
    # that studentizes the test, and the set of identified (kept) columns so the
    # bootstrap stays rank-robust (e.g. an always-treated unit dummy collinear
    # with treated*post on the full-dummy TWFE path: solve_ols drops the nuisance
    # column and reports it as NaN, while the identified ATT is retained).
    # First fit WITHOUT the cluster-robust vcov: this identifies the kept
    # (full-rank) columns and lets us reject a saturated design *before*
    # requesting the cluster sandwich. The shared CR1 small-sample adjustment
    # (n_eff-1)/(n_eff-k) divides by zero on a saturated design (n == rank), so
    # routing the degenerate case here keeps the all-or-nothing NaN contract.
    beta_hat, _, _ = _solve_ols_linalg(X, y, return_vcov=False)
    original_coef = float(beta_hat[coefficient_index])
    if not np.isfinite(original_coef):
        return _degenerate()
    kept = np.isfinite(beta_hat)
    if not bool(kept[coefficient_index]):
        return _degenerate()
    X_eff = X[:, kept]
    j_eff = int(np.sum(kept[:coefficient_index]))  # position of the coef among kept columns
    k_eff = X_eff.shape[1]
    # Fail closed on ALL THREE saturation sides, matching the kernel: the
    # visible n <= k_eff (residuals identically zero), the K_reference side
    # n <= k_eff + adj, and a negative adjustment exceeding the reduced width
    # (k_eff + adj <= 0, where the corr factor below would silently DEFLATE).
    _k_inf_eff = k_eff + cluster_k_adjustment
    if n <= k_eff or n <= _k_inf_eff or _k_inf_eff <= 0:
        return _degenerate()

    # Now the cluster-robust (CR1) vcov is well-defined; it studentizes the test.
    _, resid, vcov_original = _solve_ols_linalg(
        X, y, cluster_ids=cluster_ids, return_vcov=True, cluster_k_adjustment=cluster_k_adjustment
    )
    if vcov_original is None:
        return _degenerate()
    se_a = float(np.sqrt(vcov_original[coefficient_index, coefficient_index]))
    if not np.isfinite(se_a) or se_a <= 0:
        return _degenerate()
    # Before any draw: those of a rounding-level sample can fail in other ways.
    if np.isnan(screen.se([se_a], [label], units)[0]):
        return _degenerate()

    # Projections on the (full-rank) effective design.
    XtX_inv = np.linalg.inv(X_eff.T @ X_eff)
    a_vec = X_eff @ XtX_inv[:, j_eff]  # influence of each obs on beta_j: beta*_j = a_vec . y*
    proj = XtX_inv @ X_eff.T  # (k_eff, n) OLS projection onto coefficients

    # x_j net of the other regressors. The restricted residuals that impose
    # beta_j = r are linear in r: u(r) = resid - (r - beta_hat) * m_xj, with
    # ``resid`` the residuals of the unrestricted fit.
    xj = X_eff[:, j_eff]
    X_reduced = np.delete(X_eff, j_eff, axis=1)
    if X_reduced.shape[1] == 0:
        # Single-regressor design: the reduced model has no regressors
        # (solve_ols cannot fit a zero-column design).
        m_xj = xj
    else:
        _, _, fit_xj_red, _ = _solve_ols_linalg(
            X_reduced, xj, return_vcov=False, return_fitted=True
        )
        m_xj = xj - fit_xj_red

    # CR1 small-sample correction on the K_reference count (k_eff + adj).
    # NOTE: this constant cancels in |t*| vs |t0| (it scales se* and se_a
    # identically), so it affects only the reported SE, not the p-value or
    # CI. Kept for fidelity with the analytical CR1 SE.
    corr = (n_clusters / (n_clusters - 1)) * ((n - 1) / (n - _k_inf_eff))

    # Cluster membership: sparse indicator matrix (G, n) for per-cluster sums.
    cluster_pos = {c: i for i, c in enumerate(unique_clusters)}
    cl_idx = np.array([cluster_pos[c] for c in cluster_ids])
    cluster_indicator = sparse.csr_matrix(
        (np.ones(n), (cl_idx, np.arange(n))), shape=(n_clusters, n)
    )

    # Fixed bootstrap weights, held constant across the whole test inversion so
    # that p(r) is a stable (monotone, step) function amenable to root-finding.
    weights = _wild_weight_matrix(n_clusters, n_bootstrap, weight_type, rng)
    n_boot_eff = int(weights.shape[0]) - 1  # row 0 is the sample itself

    # ---- r-independent precompute for the test inversion --------------------
    # The draw y*(r) = X beta(r) + w * u(r) has X beta(r) in the column space of
    # X with coefficient j equal to r. With d = r - beta_hat, M the residual
    # maker of X and the absorbed effects together, and a = a_vec,
    #     beta_j*(r) - r  = a . (w * u(r))              = n0 - d * n1
    #     scores(r)       = sums by cluster of a * M(w * u(r)) = S0 - d * S1
    #     se*(r)^2 / corr = |S0 - d * S1|^2 = low + q1 * (d - vertex)^2.
    # The last form is a sum of two squares, so a draw's variance keeps its digits
    # even where S0 and d * S1 nearly offset each other.
    # Everything is measured from beta_hat, so each term is of the size of the
    # noise: neither the outcome's level nor the effect enters, and nothing
    # large has to cancel after squaring. The CI inversion calls _t_star
    # ~O(100) times; with these five (B,) vectors each call is O(B).
    # M is symmetric, so the score of cluster h is (w * u) . Q_h with
    # Q_h = M(a restricted to cluster h): linear in the cluster weights, and M is
    # applied once per cluster instead of once per draw.
    # Row 0 is the sample itself (all weights 1), so that the observed statistic and
    # the draws that reproduce it come out of the same arithmetic and tie.
    n0 = weights @ (cluster_indicator @ (resid * a_vec))
    n1 = weights @ (cluster_indicator @ (m_xj * a_vec))
    low, cross, q1, vertex = np.zeros((4, n_boot_eff + 1), dtype=np.float64)
    # Clusters h go in blocks, sized so that ~8 arrays of (n, block) or (B, block)
    # fit the byte budget (module constant, read at call time so tests can
    # monkeypatch it to force several blocks).
    _block = max(1, int(_WILD_PRECOMPUTE_CHUNK_BYTES // (8 * 8 * max(n, n_boot_eff + 1))))
    for _start in range(0, n_clusters, _block):
        _stop = min(_start + _block, n_clusters)
        rows = np.flatnonzero((cl_idx >= _start) & (cl_idx < _stop))
        Q = np.zeros((n, _stop - _start))
        Q[rows, cl_idx[rows] - _start] = a_vec[rows]
        if absorbed is not None:
            Q = absorbed(Q)
        Q -= X_eff @ (proj @ Q)
        S0 = weights @ (cluster_indicator @ (resid[:, None] * Q))  # (B, block)
        S1 = weights @ (cluster_indicator @ (m_xj[:, None] * Q))
        cross_b, q1_b = np.sum(S0 * S1, axis=1), np.sum(S1 * S1, axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            v = cross_b / q1_b
        v = np.where(np.isfinite(v), v, 0.0)
        # Add the block's low + q1 * (d - vertex)^2 to the total, which has the same
        # form. Scaled before squaring: v alone can be too large to square. The new
        # vertex comes from the sums, not from the old one: a block with almost no
        # slope has a huge vertex, and moving it back would lose the digits.
        low += np.sum((S0 - v[:, None] * S1) ** 2, axis=1)
        total = q1 + q1_b
        cross += cross_b
        with np.errstate(divide="ignore", invalid="ignore"):
            weight = np.sqrt(q1 / total) * np.sqrt(q1_b)
            low += np.where(total > 0, weight * (v - vertex), 0.0) ** 2
            vertex = cross / total
        vertex = np.where(np.isfinite(vertex), vertex, 0.0)
        q1 = total

    root_low, root_q1 = np.sqrt(low), np.sqrt(q1)
    size0, size1 = np.abs(a_vec) @ np.abs(resid), np.abs(a_vec) @ np.abs(m_xj)

    def _t_star(r: float) -> Tuple[float, np.ndarray]:
        """Observed statistic and defined draws t*(r) under H0: beta_j = r."""
        d = r - original_coef
        # Norms, not squares: the square of a very large outcome overflows.
        se_star = np.sqrt(corr) * np.hypot(root_low, root_q1 * (d - vertex))  # (B,)
        num = n0 - d * n1
        # A draw without variance (up to rounding) has an infinite statistic: more
        # extreme than any other. Without a numerator as well it has none. Not where
        # the sample itself is only rounding, which is past the screen only inside
        # rounding_screen_off(): the caller there judges the SE.
        tiny = 1e-14 * (size0 + abs(d) * size1)
        if se_star[0] > tiny:
            se_star[se_star <= tiny] = 0.0
            num[(np.abs(num) <= tiny) & (se_star == 0)] = 0.0
        with np.errstate(divide="ignore", invalid="ignore"):
            t = num / se_star
        return float(t[0]), t[1:][~np.isnan(t[1:])]

    t0, t_star_valid = _t_star(null_hypothesis)
    n_valid = len(t_star_valid)
    if n_valid < 2 or not np.isfinite(t0):
        return _degenerate()

    # Strict-inequality tail counts, matching fwildclusterboot/boottest: a
    # bootstrap statistic is counted only if it *exceeds* the observed one. In
    # the fully-enumerated few-cluster case the all-(+1) / all-(-1) sign-vectors
    # reproduce t* = +/- t0 exactly (the observed draw and its mirror); strict
    # ">" excludes those boundary ties, as boottest does. The small relative
    # guard (~1e-9) makes the exclusion robust to floating-point noise from the
    # fast-form path so a true tie never sneaks in as a strict exceedance.
    def _frac_gt(vals: np.ndarray, thresh: float) -> float:
        return float(np.mean(vals > thresh + 1e-9 * max(1.0, abs(thresh))))

    def _frac_lt(vals: np.ndarray, thresh: float) -> float:
        return float(np.mean(vals < thresh - 1e-9 * max(1.0, abs(thresh))))

    # p-value at the test null (two-tailed on |t*|, or equal-tailed).
    if p_val_type == "two-tailed":
        raw_p = _frac_gt(np.abs(t_star_valid), abs(t0))
    else:
        p_low = _frac_lt(t_star_valid, t0)
        p_up = _frac_gt(t_star_valid, t0)
        raw_p = 2.0 * min(p_low, p_up)
    # Floor the reported p-value to avoid an exact zero (a documented departure
    # from boottest, which can report p == 0) — but NEVER let the floor reach
    # the significance level. With very few valid draws 1/(n_valid+1) can exceed
    # alpha, and flooring there would flip a bootstrap-significant result (0
    # outside the inverted CI) to "non-significant", re-creating the very
    # p-vs-CI contradiction this estimator fixes. When the floor would cross
    # alpha we report the raw p-value (which is < alpha in exactly those cases),
    # so the floor never sets the significance verdict against the inverted CI.
    floor = 1.0 / (n_valid + 1)
    p_value = max(raw_p, floor) if floor < alpha else raw_p
    p_value = float(min(1.0, p_value))

    # ---- Confidence interval by test inversion ------------------------------
    # The CI is the set of nulls r not rejected at level alpha. The relevant
    # rejection frequency is monotonically decreasing as r moves away from the
    # point estimate, so each endpoint is found by outward bracketing + plain
    # bisection — robust to the step-function nature of a finite bootstrap
    # (unlike brentq, which assumes a continuous sign change).
    def _reject_two_tailed(r: float) -> float:
        t0_r, t = _t_star(r)
        if t.size < 2:
            return 0.0
        return _frac_gt(np.abs(t), abs(t0_r))

    def _tail_freq(r: float, upper: bool) -> float:
        t0_r, t = _t_star(r)
        if t.size < 2:
            return 0.0
        return _frac_gt(t, t0_r) if upper else _frac_lt(t, t0_r)

    def _bisect(f: Any, level: float, direction: int) -> float:
        # f(center) >= level; search outward (direction -1 lower, +1 upper) for
        # the crossing f(r) = level (f decreasing in |r - center|), then bisect.
        center = original_coef
        scale = se_a if se_a > 0 else 1.0
        step = scale
        hi = center + direction * step
        bracketed = False
        for _ in range(64):
            if f(hi) < level:
                bracketed = True
                break
            step *= 2.0
            hi = center + direction * step
        if not bracketed:
            # The test never rejects arbitrarily far out: the inverted CI is
            # genuinely unbounded on this side. Represent it with a signed
            # infinity (NOT NaN) so the (se, t, p, CI) inference family stays
            # internally consistent — 0 still lies inside an unbounded interval
            # exactly when the test fails to reject it, preserving
            # 0 ∈ CI ⟺ p ≥ alpha.
            return float(direction) * np.inf
        # No coarser than the SE, which can be far smaller than the estimate.
        tol = min(1e-10 * max(1.0, abs(center)), 1e-6 * scale)
        lo = center  # f(lo) >= level, f(hi) < level
        for _ in range(100):
            mid = 0.5 * (lo + hi)
            if f(mid) >= level:
                lo = mid
            else:
                hi = mid
            if abs(hi - lo) <= tol:
                break
        return 0.5 * (lo + hi)

    if p_val_type == "two-tailed":
        ci_lower = _bisect(_reject_two_tailed, alpha, -1)
        ci_upper = _bisect(_reject_two_tailed, alpha, +1)
    else:
        # equal-tailed: lower endpoint where the upper-tail frequency hits
        # alpha/2; upper endpoint where the lower-tail frequency hits alpha/2.
        ci_lower = _bisect(lambda r: _tail_freq(r, True), alpha / 2.0, -1)
        ci_upper = _bisect(lambda r: _tail_freq(r, False), alpha / 2.0, +1)

    return WildBootstrapResults(
        se=se_a,
        p_value=p_value,
        t_stat_original=(original_coef - null_hypothesis) / se_a,
        ci_lower=float(ci_lower),
        ci_upper=float(ci_upper),
        n_clusters=n_clusters,
        n_bootstrap=n_boot_eff,
        weight_type=weight_type,
        alpha=alpha,
        p_val_type=p_val_type,
        bootstrap_distribution=t_star_valid if return_distribution else None,
    )


_PASS_UNIT = " With panel data, pass unit=."
_PASS_UNIT_OR_PERIODS = " Pass unit= or more pre-periods."
_NO_UNIT_ASSUMPTION = (
    "without unit= the test assumes that the errors of the gap between the groups are "
    "independent across periods and equally variable. If the errors of a unit persist over "
    "time, it rejects equal trends far too often (about 1 in 3 samples in a simulation with "
    "autocorrelation 0.7)." + _PASS_UNIT
)


_NO_VARIATION = (
    "the standard error is zero or at the rounding level of the outcome (the outcome has no "
    "variation around the trends of the groups)"
)


class _TrendSample(NamedTuple):
    """The rows a trend check uses: one per unit and period, or per row without units.

    With units the rows are sorted by unit and period.
    """

    y: np.ndarray
    treated: np.ndarray  # bool
    period: np.ndarray  # position among the shared periods
    unit: Optional[np.ndarray]  # integer codes
    labels: List[Any]  # the shared periods in order
    is_panel: bool  # whether at least half of the units of either group are seen repeatedly
    cluster: Optional[np.ndarray]  # integer codes; the units without a coarser level
    level: str = "unit"  # what the clusters are, for the reasons

    def clusters_per_group(self) -> Tuple[int, int]:
        """Number of clusters with treated and with comparison units (one can have both)."""
        assert self.cluster is not None
        treated, control = (len(np.unique(self.cluster[g])) for g in (self.treated, ~self.treated))
        return treated, control


class _TrendFit(NamedTuple):
    """A slope with its inference; ``problem`` says why the SE and df are NaN."""

    slope: float
    se: float
    df: float
    problem: Optional[str] = None


class _GroupChangesWithinUnit(ValueError):
    """The rows of a unit belong to both groups, so the units cannot be followed."""


class _ClusterChangesWithinUnit(ValueError):
    """The rows of a unit belong to several clusters."""


def _trend_sample(
    data: pd.DataFrame,
    outcome: str,
    time: str,
    treatment_group: str,
    unit: Optional[str],
    pre_periods: Optional[List[Any]],
    caller: str,
    cluster: Optional[str] = None,
) -> _TrendSample:
    """Select the rows of a trend check and warn about every row, period or unit left out."""
    columns = {"outcome": outcome, "time": time, "treatment_group": treatment_group, "unit": unit}
    _require_columns(data, {**columns, "cluster": cluster})
    from diff_diff._input_boundary import _outcome_to_float64, readable_keys

    if cluster == unit:
        cluster = None
    names = [c for c in dict.fromkeys([*columns.values(), cluster]) if c is not None]
    data = readable_keys(data, names, owner=caller, unit=unit)[names]
    data = without_unordered_categories(data, time)
    if pre_periods is None:
        all_periods = sorted_periods(data[time])
        pre_periods = all_periods[: len(all_periods) // 2]
    pre = data[data[time].isin(pre_periods) & data[time].notna()]
    labels = sorted_periods(pre[time])
    rows = pd.DataFrame(
        {
            "y": _outcome_to_float64(pre[outcome], owner=caller, name=outcome),
            "group": pre[treatment_group].astype(object).to_numpy(),
            "period": pd.Index(labels).get_indexer(pre[time]),
            "unit": 0 if unit is None else pd.factorize(pre[unit], sort=True)[0],
            "cluster": 0 if cluster is None else pd.factorize(pre[cluster], sort=True)[0],
        }
    )

    def note(message: str) -> None:
        warnings.warn(f"{caller}: {message}", UserWarning, stacklevel=stacklevel_outside_package())

    def without_missing(rows: pd.DataFrame, missing: pd.Series, column: str) -> pd.DataFrame:
        if missing.any():
            note(f"left out {int(missing.sum())} row(s) with a missing value in '{column}'.")
        return rows[~missing]

    rows = without_missing(rows, rows["y"].isna(), outcome)
    rows = without_missing(rows, rows["group"].isna(), treatment_group)
    other = rows.loc[~rows["group"].isin([0, 1]), "group"].unique()
    if len(other):
        raise ValueError(
            f"treatment_group column '{treatment_group}' must hold 0 and 1 (or booleans), "
            f"found {', '.join(repr(value) for value in other[:3])}. Select the two groups first."
        )
    rows["group"] = rows["group"].astype(int)

    if unit is not None:
        rows = without_missing(rows, rows["unit"] < 0, unit)
        cells = rows.groupby("unit")["group"]
        if (cells.max() > cells.min()).any():
            raise _GroupChangesWithinUnit(
                f"treatment_group column '{treatment_group}' changes within a unit of '{unit}'. "
                "It must say whether the unit belongs to the treated group, in every period."
            )
        if cluster is not None:
            rows = without_missing(rows, rows["cluster"] < 0, cluster)
        n_rows = len(rows)
        cells = rows.groupby(["unit", "period"])
        first, last = (cells["cluster"].agg(end).to_numpy() for end in ("min", "max"))
        rows = cells.mean().reset_index()
        if len(rows) < n_rows:
            note(
                f"averaged the outcomes of units with several rows in a period ({n_rows} rows, "
                f"{len(rows)} units and periods)."
            )

    y, treated = rows["y"].to_numpy(), rows["group"].to_numpy() == 1
    period, units = rows["period"].to_numpy(), rows["unit"].to_numpy()
    n_periods, one_group, n_dropped = len(np.unique(period)), set(), 0
    is_panel, used = None, np.arange(len(rows))
    while True:
        by_group = [np.bincount(period[g], minlength=len(labels)) > 0 for g in (treated, ~treated)]
        one_group.update(np.flatnonzero(by_group[0] != by_group[1]))
        keep = (by_group[0] & by_group[1])[period]
        if unit is not None and len(units):
            before = len(np.unique(units))
            times_seen = np.bincount(units, weights=keep)
            if is_panel is None:  # before any unit is left out
                by_group = [times_seen[np.unique(units[g])] for g in (treated, ~treated)]
                is_panel = any(0 < (n > 0).sum() <= 2 * (n >= 2).sum() for n in by_group)
            keep &= times_seen[units] >= 2
            n_dropped += before - len(np.unique(units[keep]))
        if keep.all():
            break
        y, treated, period, units = y[keep], treated[keep], period[keep], units[keep]
        used = used[keep]
    if one_group:
        named = [str(labels[i]) for i in sorted(one_group)]
        shown = ", ".join(named[:5]) + (", ..." if len(named) > 5 else "")
        note(
            f"{len(named)} of {n_periods} periods have outcomes for only one group and are left "
            f"out: {shown}."
        )
    if n_dropped:
        note(
            f"{n_dropped} unit(s) observed in fewer than two of the periods that both groups "
            "share are left out."
        )
    shared, period = np.unique(period, return_inverse=True)
    codes = None if unit is None else np.unique(units, return_inverse=True)[1]
    sample = _TrendSample(
        y, treated, period, codes, [labels[i] for i in shared], bool(is_panel), codes
    )
    if cluster is None:
        return sample
    # Rows are sorted by unit, so a unit's clusters are those of its neighbouring rows.
    first, last = first[used], last[used]
    same_unit = np.diff(units) == 0
    if (first != last).any() or (np.diff(first)[same_unit] != 0).any():
        raise _ClusterChangesWithinUnit(
            f"cluster column '{cluster}' changes within a unit of '{unit}'. Clusters must contain "
            "whole units."
        )
    return sample._replace(
        cluster=np.unique(first, return_inverse=True)[1], level=f"'{cluster}' cluster"
    )


def _usable_trend_unit(
    data: pd.DataFrame,
    outcome: str,
    time: str,
    treatment_group: str,
    unit: Optional[str],
    pre_periods: Optional[List[Any]],
) -> Tuple[Optional[str], str]:
    """``unit`` if the data are a panel, otherwise None and what speaks against a panel.

    They are when the group is constant within units and, in either group, at least half of the
    units are observed in two or more of the periods that both groups have. Whether the panel
    is large enough for a test is left to the check. Repeated cross-sections fail one of the
    two conditions, also when a few IDs occur twice by accident.
    """
    if unit is None:
        return None, ""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            sample = _trend_sample(data, outcome, time, treatment_group, unit, pre_periods, "")
    except _GroupChangesWithinUnit:
        return None, "the group changes within units"
    if sample.is_panel:
        return unit, ""
    return None, "in both groups most units are observed in fewer than two of the shared periods"


def _no_trend(problem: str) -> _TrendFit:
    return _TrendFit(np.nan, np.nan, np.nan, problem)


def _screened_se(se: float, y: np.ndarray, t: np.ndarray) -> float:
    """The SE of a slope on ``t``, or NaN if it is zero or at the rounding level of ``y``."""
    if not se > 0:
        return np.nan
    span = float(t.max() - t.min())
    screen = RoundingScreen(outcome_scale([y]))
    return float(screen.se([se], [("coefficient", None)], units=1.0 / span)[0])


def _checked_fit(slope: float, se: float, df: float, y: np.ndarray, t: np.ndarray) -> _TrendFit:
    """The fit, with NaN inference and the reason if its standard error cannot be used."""
    problem = None
    if not np.isfinite(slope):
        problem = "the outcome has infinite values"
    elif not (np.isfinite(se) and np.isfinite(df)):
        problem = "the degrees of freedom of the standard error are not defined for this design"
    elif np.isnan(_screened_se(se, y, t)):
        problem = _NO_VARIATION
    return (
        _TrendFit(slope, se, df) if problem is None else _TrendFit(slope, np.nan, np.nan, problem)
    )


def _clustered_slope(
    x: np.ndarray, y: np.ndarray, cluster: np.ndarray, with_df: bool = True
) -> Tuple[float, float, float]:
    """First coefficient of OLS on unit-demeaned columns, its CR2 SE by cluster and its df.

    The clusters contain whole units, so the unit effects need no columns of their own.
    """
    bread = x.T @ x
    coefficients = np.linalg.solve(bread, x.T @ y)
    contrast = np.eye(x.shape[1])[:, : int(with_df)]
    if cluster.min() == cluster.max():
        return float(coefficients[0]), np.nan, np.nan
    with warnings.catch_warnings():
        # Undefined degrees of freedom are reported by the caller.
        warnings.simplefilter("ignore")
        vcov, df = _compute_cr2_bm_vcov_and_dof(
            x, cluster, bread, contrast, residuals=y - x @ coefficients
        )
    assert vcov is not None
    return (
        float(coefficients[0]),
        float(np.sqrt(max(vcov[0, 0], 0.0))),
        float(df[0]) if with_df else np.nan,
    )


def _within_unit(x: np.ndarray, unit: np.ndarray) -> np.ndarray:
    """The columns of ``x`` minus their unit means."""
    counts = np.bincount(unit)
    columns = x.reshape(len(x), -1).astype(float)
    means = np.column_stack([np.bincount(unit, weights=c) for c in columns.T]) / counts[:, None]
    return (columns - means[unit]).reshape(x.shape)


def _trend_gap_by_unit(sample: _TrendSample, steps: np.ndarray) -> _TrendFit:
    """``y ~ unit effects + period effects + b * treated * t``, clustered (CR2).

    ``steps`` is the time of each shared period.
    """
    assert sample.unit is not None and sample.cluster is not None
    n_periods, unit, cluster = len(sample.labels), sample.unit, sample.cluster
    if n_periods < 2:
        return _no_trend(
            "no two periods are left in which units of both groups are observed repeatedly. If "
            "each unit is observed only once (repeated cross-sections), leave out unit="
        )
    # Time in units of its average step keeps the columns of similar size.
    step = float(steps[-1] - steps[0]) / (n_periods - 1)
    t = (steps[sample.period] - steps.mean()) / step
    dummies = (sample.period[:, None] == np.arange(1, n_periods)).astype(float)
    x = _within_unit(np.column_stack([sample.treated * t, dummies]), unit)

    def identified(x: np.ndarray) -> bool:
        return _detect_rank_deficiency(x)[0] > _detect_rank_deficiency(x[:, 1:])[0]

    if not identified(x):
        return _no_trend(
            "the units of the two groups do not overlap in time in a way that links their periods, "
            "so the difference in trends is not identified"
        )
    x = np.delete(x, _detect_rank_deficiency(x[:, 1:])[1] + 1, axis=1)
    slope, se, df = _clustered_slope(x, _within_unit(sample.y, unit), cluster)
    n_clusters, problem = cluster.max() + 1, None
    if min(sample.clusters_per_group()) < 2:
        problem = f"a group has fewer than two {sample.level}s"
    elif n_clusters <= 50 and not all(identified(x[cluster != c]) for c in range(n_clusters)):
        problem = f"the difference in trends rests on a single {sample.level}"
    if problem is not None and np.isfinite(slope):
        fit = _TrendFit(slope, np.nan, np.nan, problem)
    else:
        fit = _checked_fit(slope, se, df, sample.y, t)
    return fit._replace(slope=fit.slope / step, se=fit.se / step)


def _line(steps: np.ndarray, values: np.ndarray, y: np.ndarray) -> _TrendFit:
    """Straight line through one value per period, with T - 2 df."""
    n = len(steps)
    if n < 2:
        return _no_trend("fewer than two periods have outcomes for both groups")
    t = steps - steps.mean()
    slope = float(t @ (values - values.mean()) / (t @ t))
    if n < 3 and np.isfinite(slope):
        problem = "two shared periods leave no degrees of freedom." + _PASS_UNIT_OR_PERIODS
        return _TrendFit(slope, np.nan, np.nan, problem)
    residuals = values - values.mean() - slope * t
    se = float(np.sqrt(residuals @ residuals / max(n - 2, 1) / (t @ t)))
    return _checked_fit(slope, se, n - 2, y, t)


def _period_means(sample: _TrendSample) -> Tuple[np.ndarray, np.ndarray]:
    """Mean outcome of the treated and of the comparison group in each shared period."""
    n = len(sample.labels)
    treated, control = (
        np.bincount(sample.period[g], weights=sample.y[g], minlength=n)
        / np.bincount(sample.period[g], minlength=n)
        for g in (sample.treated, ~sample.treated)
    )
    return treated, control


def _trend_gap_by_period(sample: _TrendSample, steps: np.ndarray) -> _TrendFit:
    """Regression of the gap between the group means on time, one observation per period."""
    treated, control = _period_means(sample)
    return _line(steps, treated - control, sample.y)


def _own_trends(sample: _TrendSample, steps: np.ndarray) -> List[Tuple[float, float]]:
    """Slope and SE of the treated and of the comparison group, each fitted on its own."""
    if sample.unit is None or sample.cluster is None:
        fits = [_line(steps, means, sample.y) for means in _period_means(sample)]
        return [(fit.slope, fit.se) for fit in fits]
    if len(steps) < 2:
        return [(np.nan, np.nan)] * 2
    out = []
    for group in (sample.treated, ~sample.treated):
        t, y = steps[sample.period[group]], sample.y[group]
        unit, cluster = (
            np.unique(codes[group], return_inverse=True)[1]
            for codes in (sample.unit, sample.cluster)
        )
        x = _within_unit(t[:, None], unit)
        slope, se, _ = _clustered_slope(x, _within_unit(y, unit), cluster, with_df=False)
        out.append((slope, _screened_se(se, y, t)))
    return out


def _fit_trend_gap(sample: _TrendSample, steps: np.ndarray, caller: str) -> _TrendFit:
    """The difference in trends, with one warning on what limits its inference."""
    fit = (_trend_gap_by_period if sample.unit is None else _trend_gap_by_unit)(sample, steps)
    message = None
    if fit.problem is not None:
        what = "the difference in trends" if np.isnan(fit.slope) else "inference"
        message = f"{what} is NaN: {fit.problem.rstrip('.')}."
    elif sample.unit is None:
        message = _NO_UNIT_ASSUMPTION
    if message is not None:
        warnings.warn(f"{caller}: {message}", UserWarning, stacklevel=stacklevel_outside_package())
    return fit


class _Changes(NamedTuple):
    """Changes between consecutive shared periods."""

    value: np.ndarray
    treated: np.ndarray  # bool
    pair: np.ndarray  # position of the first of the two periods
    unit: np.ndarray
    level: np.ndarray  # largest absolute outcome the change is computed from


def _consecutive_changes(sample: _TrendSample) -> _Changes:
    """Changes of the units, or of the group means without units.

    A change across a period the unit misses is left out: it would compare a longer span
    than the changes of the other units.
    """
    if sample.unit is None:
        n = max(len(sample.labels) - 1, 0)
        value = np.concatenate([np.diff(means) for means in _period_means(sample)])
        treated = np.repeat([True, False], n)
        level = np.full(2 * n, outcome_scale([sample.y]) or 0.0)
        return _Changes(value, treated, np.tile(np.arange(n), 2), np.arange(2 * n), level)
    first = np.flatnonzero((np.diff(sample.unit) == 0) & (np.diff(sample.period) == 1))
    value = sample.y[first + 1] - sample.y[first]
    level = np.maximum(np.abs(sample.y[first]), np.abs(sample.y[first + 1]))
    return _Changes(value, sample.treated[first], sample.period[first], sample.unit[first], level)


def _less_cell_means(value: np.ndarray, cell: np.ndarray, weight: np.ndarray) -> np.ndarray:
    """``value`` minus the weighted mean of its cell."""
    totals = np.bincount(cell, weights=weight * value)[cell]
    return value - totals / np.bincount(cell, weights=weight)[cell]


def _weighted_variance(value: np.ndarray, weight: np.ndarray) -> float:
    """Variance with weights; equal weights give the usual one with ``ddof=1``."""
    share = weight / weight.sum()
    return float(share @ (value - share @ value) ** 2 / (1 - share @ share))


def check_parallel_trends(
    data: pd.DataFrame,
    outcome: str,
    time: str,
    treatment_group: str,
    pre_periods: Optional[List[Any]] = None,
    unit: Optional[str] = None,
    cluster: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Test whether the two groups have the same linear trend before treatment.

    With panel data, pass ``unit``. The difference in trends then comes from a regression
    with unit and period effects, and its standard error is clustered by unit (CR2 with
    Bell-McCaffrey degrees of freedom). Shocks that hit both groups in a period, and level
    differences between units, do not affect the test. If shocks or trends are common to larger
    clusters of units, such as the counties of a state, pass ``cluster`` too: clustered by unit,
    the test then rejects equal trends too often.

    Without ``unit``, the gap between the two group means is regressed on time, with one
    observation per period. This assumes that the errors of the gap are independent across
    periods and equally variable; a warning says so. When the errors of a unit persist over
    time, this test rejects equal trends far too often.

    The test sees linear differences only. A large p-value does not show that the trends are
    equal: see :func:`equivalence_test_trends`.

    Parameters
    ----------
    data : pd.DataFrame
        Panel data, or repeated cross-sections (without ``unit``).
    outcome : str
        Name of outcome variable column.
    time : str
        Name of time period column: numbers, or an ordered categorical, whose declared steps
        are then the time scale.
    treatment_group : str
        Name of treatment group indicator column (0/1 or boolean). With ``unit`` it must be
        constant within a unit.
    pre_periods : list, optional
        List of pre-treatment time periods. If None, uses the first half of the periods.
    unit : str, optional
        Name of the unit identifier column. Pass it for panel data only. Several rows of a
        unit in one period are averaged.
    cluster : str, optional
        Name of the column to cluster the standard errors by, instead of by unit. Use the
        clusters of your main fit. It needs ``unit``, and every unit must belong to one cluster.

    Returns
    -------
    dict
        Dictionary containing:

        - trend_difference: Difference between the trends (treated minus comparison) per unit
          of time
        - trend_difference_se, t_statistic, p_value, degrees_of_freedom: Its inference
        - treated_trend, control_trend: Slope of each group, fitted on its own. Their
          difference is ``trend_difference`` on balanced panels and without ``unit``; it can
          differ from it on unbalanced panels
        - treated_trend_se, control_trend_se: Their standard errors (NaN at rounding level)
        - parallel_trends_plausible: Whether the p-value is above 0.05, None if it is NaN

    Notes
    -----
    Rows with a missing outcome, group, unit or cluster, periods that only one group has, and
    units seen in fewer than two of the shared periods are left out, with a warning.

    The inference is NaN, with a warning that gives the reason, when a group has fewer than
    two units (with ``cluster``: units in fewer than two clusters), when the result rests on a
    single unit or cluster, when the outcome has no variation around the trends, and without
    ``unit`` when the groups share fewer than three periods.
    """
    caller = "check_parallel_trends"
    if cluster is not None and unit is None:
        raise ValueError(
            f"{caller}: cluster= needs unit=. Without unit= the test uses one gap between the "
            "group means per period, which leaves no clusters to follow."
        )
    sample = _trend_sample(data, outcome, time, treatment_group, unit, pre_periods, caller, cluster)
    column = data[time]
    labels = pd.Index(sample.labels)
    if is_ordered_categorical(column):
        steps = column.cat.categories.get_indexer(labels).astype(float)
    elif len(labels) == 0 or pd.api.types.is_numeric_dtype(labels):
        # Counted from the first period: large labels (Unix seconds) would lose digits below.
        values = labels.tolist()
        steps = np.array([float(value - values[0]) for value in values])
    else:
        raise TypeError(
            f"{caller}: time column '{time}' must be numeric or an ordered categorical, because "
            "a slope needs a time scale. Number the periods first."
        )
    fit = _fit_trend_gap(sample, steps, caller)
    (treated_slope, treated_se), (control_slope, control_se) = _own_trends(sample, steps)
    t_stat, p_value, _ = safe_inference(fit.slope, fit.se, df=fit.df)
    return {
        "treated_trend": treated_slope,
        "treated_trend_se": treated_se,
        "control_trend": control_slope,
        "control_trend_se": control_se,
        "trend_difference": fit.slope,
        "trend_difference_se": fit.se,
        "t_statistic": t_stat,
        "p_value": p_value,
        "degrees_of_freedom": fit.df,
        "parallel_trends_plausible": bool(p_value > 0.05) if not np.isnan(p_value) else None,
    }


def _label_distances(
    values: np.ndarray, labels: np.ndarray, share: np.ndarray, tie: float
) -> Tuple[np.ndarray, np.ndarray]:
    """Wasserstein and Kolmogorov-Smirnov distance for each row of group labels.

    ``values`` is sorted and ``labels`` has one column per value. ``share`` is the treated
    share in the stratum of each value, the same for every row. A treated value weighs
    ``1 - share`` and a comparison value ``share``, so both groups have the same total weight
    in every stratum. Neighbouring values closer than ``tie`` count as equal, unless they
    form a chain that spans more than ``tie``; there only equal values do.
    """
    # The two weights of a value add up to 1, so the difference between the cumulative
    # weights of the groups is the running sum of label - share.
    gap = np.cumsum(labels, axis=1) - np.cumsum(share)
    np.abs(gap, out=gap)
    gap /= share @ (1 - share)
    spacing = np.diff(values)
    last_of_tie = np.append(spacing > tie, True)
    end = np.flatnonzero(last_of_tie)
    start = np.append(0, end[:-1] + 1)
    in_long_chain = np.repeat(values[end] - values[start] > tie, end - start + 1)
    last_of_tie |= in_long_chain & np.append(spacing > 0, True)
    return gap[:, :-1] @ spacing, gap[:, last_of_tie].max(axis=1)


def _shuffle_p_values(
    changes: _Changes,
    value: np.ndarray,
    share: np.ndarray,
    strata: List[np.ndarray],
    n_permutations: int,
    rng: np.random.Generator,
    tie: float,
) -> Tuple[float, float]:
    """P-values of both distances from shuffling the group label over the units of a stratum.

    ``value`` holds the adjusted changes, ``share`` the treated share in the stratum of each
    change, and ``strata`` the unit codes of each stratum.
    """
    order = np.argsort(value, kind="stable")
    value, unit, share = value[order], changes.unit[order], share[order]
    treated = np.zeros(unit.max() + 1, dtype=bool)
    treated[changes.unit[changes.treated]] = True
    observed = _label_distances(value, treated[unit][None, :], share, tie)
    slack = (tie + 1e-10 * np.std(value), 1e-10)
    counts = np.zeros(2)
    chunk = max(1, 4_000_000 // len(value))
    for start in range(0, n_permutations, chunk):
        labels = np.tile(treated, (min(chunk, n_permutations - start), 1))
        for members in strata:
            labels[:, members] = rng.permuted(labels[:, members], axis=1)
        for i, distances in enumerate(_label_distances(value, labels[:, unit], share, tie)):
            counts[i] += np.sum(distances >= observed[i] - slack[i])
    wasserstein_p, ks_p = (1 + counts) / (n_permutations + 1)
    return float(wasserstein_p), float(ks_p)


def check_parallel_trends_robust(
    data: pd.DataFrame,
    outcome: str,
    time: str,
    treatment_group: str,
    unit: Optional[str] = None,
    pre_periods: Optional[List[Any]] = None,
    n_permutations: int = 1000,
    seed: Optional[int] = None,
    wasserstein_threshold: float = 0.2,
) -> Dict[str, Any]:
    """
    Compare the distributions of the groups' outcome changes before treatment.

    With ``unit``, takes the changes of each unit between consecutive periods that both
    groups share, subtracts the mean change of each pair of periods, and compares the two
    groups by the Wasserstein (earth mover's) and the Kolmogorov-Smirnov distance. The
    p-values come from shuffling the group labels over whole units, so several changes of one
    unit are not treated as independent. Units are compared with units observed in the same
    periods, so an uneven exit of units does not count as a difference.

    Parameters
    ----------
    data : pd.DataFrame
        Panel data with repeated observations over time.
    outcome : str
        Name of outcome variable column.
    time : str
        Name of time period column.
    treatment_group : str
        Name of treatment group indicator column (0/1 or boolean). With ``unit`` it must be
        constant within a unit.
    unit : str, optional
        Name of the unit identifier column. Without it there are no p-values: the function
        then only describes the changes in the group means.
    pre_periods : list, optional
        List of pre-treatment time periods. If None, uses first half of periods.
    n_permutations : int, default=1000
        Number of shuffles for the p-values, at least 19.
    seed : int, optional
        Random seed for reproducibility.
    wasserstein_threshold : float, default=0.2
        Threshold for normalized Wasserstein distance. Values below this
        threshold (combined with p > 0.05) suggest parallel trends are plausible.

    Returns
    -------
    dict
        Dictionary containing:

        - wasserstein_distance: Wasserstein distance between the adjusted changes
        - wasserstein_normalized: The same, divided by the standard deviation of the changes
        - wasserstein_p_value: Permutation p-value
        - ks_statistic: Kolmogorov-Smirnov distance
        - ks_p_value: Permutation p-value
        - mean_difference: Difference in the mean adjusted change
        - variance_ratio: Ratio of the variances of the adjusted changes (NaN if those of the
          comparison group do not vary)
        - n_treated, n_control: Number of changes used
        - treated_changes, control_changes: The changes used, before the adjustment
        - parallel_trends_plausible: Boolean assessment, None without a p-value

        Without ``unit``, the changes are those of the group means and are not adjusted.

    Examples
    --------
    >>> results = check_parallel_trends_robust(
    ...     data, outcome='sales', time='year',
    ...     treatment_group='treated', unit='firm_id',
    ...     pre_periods=[2018, 2019, 2020]
    ... )
    >>> print(f"Wasserstein distance: {results['wasserstein_distance']:.4f}")
    >>> print(f"P-value: {results['wasserstein_p_value']:.4f}")

    Notes
    -----
    The null hypothesis is that the group labels are exchangeable among units observed in the
    same periods. The test therefore also rejects when only the spread of the changes differs
    between the groups. A large p-value does not show that trends are parallel.

    Labels are shuffled only among units observed in the same shared periods. Units whose set
    of periods occurs in only one group are left out, with a warning that gives their number.
    Among the units observed in the same periods, the changes of the treated and of the
    comparison units get the same total weight: ``n_t * n_c / (n_t + n_c)`` for each pair of
    periods, with ``n_t`` treated and ``n_c`` comparison units. The distances, the mean difference
    and the variance ratio use these weights. If all units are observed in the same periods,
    every change weighs the same within its group.

    The p-values are NaN and ``parallel_trends_plausible`` is None, with a warning, without
    ``unit``, with fewer than two units per group, with fewer than 19 shuffles (the 5% level
    cannot be reached), with fewer than 40 distinct ways to assign the labels (a minimum chosen
    here: a test at the 5% level is not reliable with fewer), and when the changes do not vary.
    """
    caller = "check_parallel_trends_robust"
    if isinstance(n_permutations, bool) or not isinstance(n_permutations, (int, np.integer)):
        raise ValueError(f"n_permutations must be an integer of at least 1, got {n_permutations!r}")
    if n_permutations < 1:
        raise ValueError(f"n_permutations must be an integer of at least 1, got {n_permutations!r}")

    sample = _trend_sample(data, outcome, time, treatment_group, unit, pre_periods, caller)
    changes = _consecutive_changes(sample)
    value, strata = changes.value, []
    # Treated share among the comparable units, per change; one stratum unless unit is given.
    share = np.full(len(value), changes.treated.sum() / max(len(value), 1))

    def note(message: str) -> None:
        warnings.warn(f"{caller}: {message}", UserWarning, stacklevel=stacklevel_outside_package())

    if sample.unit is not None and len(value):
        # Units are comparable when they are observed in the same shared periods.
        n_units = sample.unit.max() + 1
        seen = np.zeros((n_units, len(sample.labels)), dtype=bool)
        seen[sample.unit, sample.period] = True
        used = np.unique(changes.unit)
        if len(used) < n_units:
            note(f"{n_units - len(used)} unit(s) without two consecutive periods are left out.")
        treated = np.zeros(n_units, dtype=bool)
        treated[sample.unit[sample.treated]] = True
        pattern = np.unique(seen[used], axis=0, return_inverse=True)[1].ravel()
        ends = np.cumsum(np.bincount(pattern))[:-1]
        by_pattern = np.split(used[np.argsort(pattern, kind="stable")], ends)
        strata = [s for s in by_pattern if treated[s].any() and not treated[s].all()]
        n_alone = len(used) - sum(len(s) for s in strata)
        if n_alone:
            note(
                f"{n_alone} of {len(used)} units are left out because the other group has no "
                "unit observed in the same periods."
            )
            kept = np.isin(changes.unit, np.concatenate([*strata, []]))
            changes = _Changes(*(part[kept] for part in changes))
        by_unit = np.zeros(n_units)
        for s in strata:
            by_unit[s] = treated[s].mean()
        share = by_unit[changes.unit]
        # The weight a change has on average over the shuffles, so the means do not depend on
        # the labels.
        value = _less_cell_means(changes.value, changes.pair, share * (1 - share))

    in_treated, in_control = value[changes.treated], value[~changes.treated]
    result = {
        "wasserstein_distance": np.nan,
        "wasserstein_normalized": np.nan,
        "wasserstein_p_value": np.nan,
        "ks_statistic": np.nan,
        "ks_p_value": np.nan,
        "mean_difference": np.nan,
        "variance_ratio": np.nan,
        "n_treated": len(in_treated),
        "n_control": len(in_control),
        "treated_changes": changes.value[changes.treated],
        "control_changes": changes.value[~changes.treated],
        "parallel_trends_plausible": None,
    }
    finite = bool(np.isfinite(value).all())
    tie = ROUNDING_SE_RTOL * (outcome_scale([changes.level]) or 0.0)
    enough = min(len(in_treated), len(in_control)) >= 2
    if enough and finite:
        order = np.argsort(value, kind="stable")
        distances = _label_distances(
            value[order], changes.treated[order][None, :], share[order], tie
        )
        spread = np.sqrt(_weighted_variance(value, share * (1 - share)))
        w_treated, w_control = (1 - share)[changes.treated], share[~changes.treated]
        var_control = _weighted_variance(in_control, w_control)
        control_varies = np.sqrt(var_control) > tie
        result.update(
            wasserstein_distance=float(distances[0][0]),
            wasserstein_normalized=float(distances[0][0] / spread) if spread > tie else np.nan,
            ks_statistic=float(distances[1][0]),
            mean_difference=float(
                np.average(in_treated, weights=w_treated)
                - np.average(in_control, weights=w_control)
            ),
            variance_ratio=(
                _weighted_variance(in_treated, w_treated) / var_control
                if control_varies
                else np.nan
            ),
        )
    if not enough:
        result["error"] = "Insufficient data for comparison"

    ways = 1
    for s in strata:
        ways *= math.comb(len(s), int(treated[s].sum()))
        if ways >= 40:
            break
    problem = None
    if unit is None:
        problem = (
            "without unit= the changes of the group means are not independent, so only the "
            "distances are reported. With panel data, pass unit="
        )
    elif min(sum(treated[s].sum() for s in strata), sum((~treated[s]).sum() for s in strata)) < 2:
        problem = (
            "fewer than two units per group have a change between consecutive shared periods and "
            "a counterpart observed in the same periods"
        )
    elif n_permutations < 19:
        problem = "the 5% level cannot be reached with fewer than 19 permutations"
    elif ways < 40:
        problem = (
            f"there are only {ways} ways to assign the group labels to the units, too few for a "
            "reliable test at the 5% level (this check requires 40)"
        )
    elif not finite:
        problem = "the outcome has infinite values"
    elif not result["wasserstein_normalized"] >= 0:
        problem = "the changes do not vary beyond the rounding level of the outcome"
    if problem is not None:
        note(f"the p-values are NaN: {problem}.")
        return result

    wasserstein_p, ks_p = _shuffle_p_values(
        changes, value, share, strata, int(n_permutations), np.random.default_rng(seed), tie
    )
    plausible = wasserstein_p > 0.05 and result["wasserstein_normalized"] < wasserstein_threshold
    result.update(
        wasserstein_p_value=wasserstein_p,
        ks_p_value=ks_p,
        parallel_trends_plausible=bool(plausible),
    )
    return result


def _greater_than_zero(estimate: float, se: float, df: float) -> Tuple[float, float]:
    """t-statistic and one-sided p-value against ``estimate <= 0``."""
    t_stat, p_value, _ = safe_inference(estimate, se, df=df)
    return t_stat, p_value / 2 if t_stat > 0 else 1 - p_value / 2


def equivalence_test_trends(
    data: pd.DataFrame,
    outcome: str,
    time: str,
    treatment_group: str,
    unit: Optional[str] = None,
    pre_periods: Optional[List[Any]] = None,
    equivalence_margin: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Perform equivalence testing (TOST) for parallel trends.

    Tests whether the difference between the groups' linear trends is smaller than a margin,
    with two one-sided tests. The difference and its standard error are those of
    :func:`check_parallel_trends`, measured per period step: the time of a period is its
    position among the periods that both groups share.

    Parameters
    ----------
    data : pd.DataFrame
        Panel data, or repeated cross-sections (without ``unit``).
    outcome : str
        Name of outcome variable column.
    time : str
        Name of time period column.
    treatment_group : str
        Name of treatment group indicator column (0/1 or boolean). With ``unit`` it must be
        constant within a unit.
    unit : str, optional
        Name of the unit identifier column. Pass it for panel data only. Without it, the test
        assumes that the errors of the gap between the group means are independent across
        periods and equally variable; a warning says so.
    pre_periods : list, optional
        List of pre-treatment time periods. If None, uses first half of periods.
    equivalence_margin : float, optional
        The largest difference in trends per period step that counts as negligible. Choose it
        from the application, before looking at the result. If None and ``unit`` is given,
        uses 0.5 standard deviations of the units' one-step changes within group and pair of
        periods. Without ``unit`` there is no default, and no verdict until you give one.

    Returns
    -------
    dict
        Dictionary containing:

        - mean_difference: Difference in trends (treated minus comparison) per period step
        - se_difference, degrees_of_freedom: Its standard error and degrees of freedom
        - equivalence_margin: The margin used
        - lower_t_stat, upper_t_stat: The two one-sided test statistics
        - lower_p_value: P-value for lower bound test
        - upper_p_value: P-value for upper bound test
        - tost_p_value: Maximum of the two p-values
        - equivalent: Boolean indicating equivalence at alpha=0.05, None without a p-value
        - error: Why there is no test, only present when the data are insufficient

    Notes
    -----
    See :func:`check_parallel_trends` for the rows that are left out and the cases in which
    the inference is NaN.
    """
    caller = "equivalence_test_trends"
    margin = equivalence_margin
    if margin is not None and not (
        isinstance(margin, numbers.Real) and np.isfinite(margin) and margin > 0
    ):
        raise ValueError(f"equivalence_margin must be a finite positive number, got {margin!r}")
    sample = _trend_sample(data, outcome, time, treatment_group, unit, pre_periods, caller)
    fit = _fit_trend_gap(sample, np.arange(len(sample.labels), dtype=float), caller)
    changes = _consecutive_changes(sample)
    if margin is None and unit is not None:
        cell = 2 * changes.pair + changes.treated
        df = len(cell) - len(np.unique(cell))
        deviations = _less_cell_means(changes.value, cell, np.ones(len(cell)))
        spread = np.sqrt(deviations @ deviations / df) if df > 0 else np.nan
        if spread > ROUNDING_SE_RTOL * (outcome_scale([changes.level]) or 0.0):
            margin = 0.5 * float(spread)
    result = {
        "mean_difference": fit.slope,
        "se_difference": fit.se,
        "equivalence_margin": np.nan if margin is None else margin,
        "lower_t_stat": np.nan,
        "upper_t_stat": np.nan,
        "lower_p_value": np.nan,
        "upper_p_value": np.nan,
        "tost_p_value": np.nan,
        "degrees_of_freedom": fit.df,
        "equivalent": None,
    }
    if fit.problem is not None:
        if min(changes.treated.sum(), (~changes.treated).sum()) < 2:
            result["error"] = "Insufficient data (need at least 2 observations per group)"
        elif fit.problem == _NO_VARIATION:
            result["error"] = "Zero variance in both groups - cannot perform t-test"
        return result
    if margin is None:
        warnings.warn(
            f"{caller}: there is no verdict without a margin, and the data give no default here. "
            "Pass equivalence_margin= (the largest difference in trends per period that counts "
            "as negligible).",
            UserWarning,
            stacklevel=stacklevel_outside_package(),
        )
        return result

    # H0: difference <= -margin, and H0: difference >= margin
    t_lower, p_lower = _greater_than_zero(fit.slope + margin, fit.se, fit.df)
    t_upper, p_upper = _greater_than_zero(margin - fit.slope, fit.se, fit.df)
    t_upper = -t_upper
    result.update(
        lower_t_stat=t_lower,
        upper_t_stat=t_upper,
        lower_p_value=p_lower,
        upper_p_value=p_upper,
        tost_p_value=max(p_lower, p_upper),
        equivalent=max(p_lower, p_upper) < 0.05,
    )
    return result


# compute_synthetic_weights and _compute_synthetic_weights_numpy removed in the
# silent-failures audit post-cleanup (finding #22). The one caller
# (`diff_diff.prep.rank_control_units`) solves the uncentered problem exactly
# via `_sc_weight_nnls` — a ranking heuristic,
# NOT the canonical SDID/R `synthdid::sc.weight.fw` two-pass procedure
# (intercept=True, 100-iter -> sparsify -> 10000-iter). Canonical SDID unit
# weights go through `compute_sdid_unit_weights` (see `_sc_weight_fw_numpy`
# below and REGISTRY.md SDID section).


def _project_simplex(v: np.ndarray) -> np.ndarray:
    """
    Project vector onto probability simplex (sum to 1, non-negative).

    Uses the algorithm from Duchi et al. (2008).

    Parameters
    ----------
    v : np.ndarray
        Vector to project.

    Returns
    -------
    np.ndarray
        Projected vector on the simplex.
    """
    n = len(v)
    if n == 0:
        return v

    # Sort in descending order
    u = np.sort(v)[::-1]

    # Find the threshold
    cssv = np.cumsum(u)
    rho = np.where(u > (cssv - 1) / np.arange(1, n + 1))[0]

    if len(rho) == 0:
        # All elements are negative or zero
        rho_val = 0
    else:
        rho_val = rho[-1]

    theta = (cssv[rho_val] - 1) / (rho_val + 1)

    return np.asarray(np.maximum(v - theta, 0))


# =============================================================================
# SDID Weight Optimization (Frank-Wolfe, matching R's synthdid)
# =============================================================================


def _sum_normalize(v: np.ndarray) -> np.ndarray:
    """Normalize vector to sum to 1. Fallback to uniform if sum is zero.

    Matches R's synthdid ``sum_normalize()`` helper.
    """
    s = np.sum(v)
    if s > 0:
        return v / s
    return np.ones(len(v)) / len(v)


def _compute_noise_level(Y_pre_control: np.ndarray) -> float:
    """Compute noise level from first-differences of control outcomes.

    Matches R's ``sd(apply(Y[1:N0, 1:T0], 1, diff))`` which computes
    first-differences across time for each control unit, then takes the
    pooled standard deviation.

    Parameters
    ----------
    Y_pre_control : np.ndarray
        Control unit pre-treatment outcomes, shape (n_pre, n_control).

    Returns
    -------
    float
        Noise level (standard deviation of first-differences).
    """
    if HAS_RUST_BACKEND:
        return float(_rust_compute_noise_level(np.ascontiguousarray(Y_pre_control)))
    return _compute_noise_level_numpy(Y_pre_control)


def _compute_noise_level_numpy(Y_pre_control: np.ndarray) -> float:
    """Pure NumPy implementation of noise level computation."""
    if Y_pre_control.shape[0] < 2:
        return 0.0
    # R: apply(Y[1:N0, 1:T0], 1, diff) computes diff per row (unit).
    # Our matrix is (T, N) so diff along axis=0 gives (T-1, N).
    first_diffs = np.diff(Y_pre_control, axis=0)  # (T_pre-1, N_co)
    if first_diffs.size <= 1:
        return 0.0
    return float(np.std(first_diffs, ddof=1))


def _compute_regularization(
    Y_pre_control: np.ndarray,
    n_treated: int,
    n_post: int,
) -> tuple:
    """Compute auto-regularization parameters matching R's synthdid.

    Parameters
    ----------
    Y_pre_control : np.ndarray
        Control unit pre-treatment outcomes, shape (n_pre, n_control).
    n_treated : int
        Number of treated units.
    n_post : int
        Number of post-treatment periods.

    Returns
    -------
    tuple
        (zeta_omega, zeta_lambda) regularization parameters.
    """
    sigma = _compute_noise_level(Y_pre_control)
    eta_omega = (n_treated * n_post) ** 0.25
    eta_lambda = 1e-6
    return eta_omega * sigma, eta_lambda * sigma


def _fw_step(
    A: np.ndarray,
    x: np.ndarray,
    b: np.ndarray,
    eta: float,
) -> np.ndarray:
    """Single Frank-Wolfe step on the simplex.

    Matches R's ``fw.step()`` in synthdid's ``sc.weight.fw()``.

    Parameters
    ----------
    A : np.ndarray
        Matrix of shape (N, T0).
    x : np.ndarray
        Current weight vector of shape (T0,).
    b : np.ndarray
        Target vector of shape (N,).
    eta : float
        Regularization strength (N * zeta^2).

    Returns
    -------
    np.ndarray
        Updated weight vector on the simplex.
    """
    Ax = A @ x
    half_grad = A.T @ (Ax - b) + eta * x
    i = int(np.argmin(half_grad))
    d_x = -x.copy()
    d_x[i] += 1.0
    if np.allclose(d_x, 0.0):
        return x.copy()
    d_err = A[:, i] - Ax
    denom = d_err @ d_err + eta * (d_x @ d_x)
    if denom <= 0:
        return x.copy()
    step = -(half_grad @ d_x) / denom
    step = float(np.clip(step, 0.0, 1.0))
    return x + step * d_x


def _sc_weight_fw(
    Y: np.ndarray,
    zeta: float,
    intercept: bool = True,
    init_weights: Optional[np.ndarray] = None,
    min_decrease: float = 1e-5,
    max_iter: int = 10000,
    return_convergence: bool = False,
    reg_weights: Optional[np.ndarray] = None,
):
    """Compute synthetic control weights via Frank-Wolfe optimization.

    Matches R's ``sc.weight.fw()`` from the synthdid package. Solves::

        min_{lambda on simplex}  zeta^2 * ||lambda||^2
            + (1/N) * ||A_centered @ lambda - b_centered||^2

    With ``reg_weights`` set, solves the weighted-regularization variant
    used by SDID survey-bootstrap (PR #352)::

        min_{lambda on simplex}  zeta^2 * sum_j reg_weights[j] * lambda[j]^2
            + (1/N) * ||A_centered @ lambda - b_centered||^2

    Parameters
    ----------
    Y : np.ndarray
        Matrix of shape (N, T0+1). Last column is the target (post-period
        mean or treated pre-period mean depending on context).
    zeta : float
        Regularization strength.
    intercept : bool, default True
        If True, column-center Y before optimization.
    init_weights : np.ndarray, optional
        Initial weights. If None, starts with uniform weights.
    min_decrease : float, default 1e-5
        Convergence criterion: stop when objective decreases by less than
        ``min_decrease**2``. R uses ``1e-5 * noise_level``; the caller
        should pass the data-dependent value for best results.
    max_iter : int, default 10000
        Maximum number of iterations. Matches R's default.
    return_convergence : bool, default False
        If True, returns a tuple ``(weights, converged)`` where
        ``converged`` is ``True`` iff the min-decrease criterion fired
        rather than ``max_iter`` being reached. Dispatches to the Rust
        ``sc_weight_fw_with_convergence`` entry point when available, and
        to ``_sc_weight_fw_numpy(return_convergence=True)`` otherwise. Used
        by SDID bootstrap to surface per-draw FW non-convergence
        explicitly instead of relying on ``warnings.catch_warnings`` (the
        default Rust FW entry point is silent on non-convergence).
    reg_weights : np.ndarray, optional
        Per-coordinate regularization weights of shape ``(T0,)``. When
        set, switches to the weighted-regularization Rust kernel
        (``sc_weight_fw_weighted`` / ``_with_convergence``) which solves
        the SDID survey-bootstrap objective with ``ζ²·Σ rw·ω²`` in place
        of the uniform ``ζ²·||ω||²``. The caller is responsible for any
        column-scaling of ``Y`` to match the loss form. Default ``None``
        delegates to the unweighted kernel — preserves the legacy ABI for
        all existing callers.

    Returns
    -------
    np.ndarray or Tuple[np.ndarray, bool]
        Weights of shape (T0,) on the simplex; with
        ``return_convergence=True``, additionally the convergence flag.
    """
    Y_c = np.ascontiguousarray(Y, dtype=np.float64)
    init_c = (
        np.ascontiguousarray(init_weights, dtype=np.float64) if init_weights is not None else None
    )
    rw_c = np.ascontiguousarray(reg_weights, dtype=np.float64) if reg_weights is not None else None

    if rw_c is not None:
        # Validate reg_weights shape at the dispatcher so Rust and NumPy
        # backends share a single failure surface. The Rust
        # ``sc_weight_fw_weighted_internal`` silently falls back to the
        # unweighted kernel on a length mismatch, while the NumPy
        # implementation raises — dispatching without a shared upstream
        # check would let callers get the wrong objective on the Rust
        # path with no error (PR #355 R5 P2).
        expected_t0 = Y_c.shape[1] - 1
        if rw_c.shape != (expected_t0,):
            raise ValueError(
                f"reg_weights shape {rw_c.shape} does not match expected "
                f"({expected_t0},) — must equal Y.shape[1] - 1"
            )

    if HAS_RUST_BACKEND:
        if reg_weights is not None:
            if return_convergence:
                weights, converged = _rust_sc_weight_fw_weighted_with_convergence(
                    Y_c,
                    zeta,
                    intercept,
                    init_c,
                    min_decrease,
                    max_iter,
                    rw_c,
                )
                return np.asarray(weights), converged
            return np.asarray(
                _rust_sc_weight_fw_weighted(
                    Y_c,
                    zeta,
                    intercept,
                    init_c,
                    min_decrease,
                    max_iter,
                    rw_c,
                )
            )
        if return_convergence:
            weights, converged = _rust_sc_weight_fw_with_convergence(
                Y_c,
                zeta,
                intercept,
                init_c,
                min_decrease,
                max_iter,
            )
            return np.asarray(weights), converged
        return np.asarray(
            _rust_sc_weight_fw(
                Y_c,
                zeta,
                intercept,
                init_c,
                min_decrease,
                max_iter,
            )
        )
    return _sc_weight_fw_numpy(
        Y,
        zeta,
        intercept,
        init_weights,
        min_decrease,
        max_iter,
        return_convergence=return_convergence,
        reg_weights=reg_weights,
    )


def _sc_weight_fw_numpy(
    Y: np.ndarray,
    zeta: float,
    intercept: bool = True,
    init_weights: Optional[np.ndarray] = None,
    min_decrease: float = 1e-5,
    max_iter: int = 10000,
    return_convergence: bool = False,
    reg_weights: Optional[np.ndarray] = None,
):
    """Pure NumPy implementation of Frank-Wolfe SC weight solver.

    When ``return_convergence=True``, returns a tuple ``(weights, converged)``
    and suppresses the default ``warn_if_not_converged`` side effect — the
    caller is responsible for deciding how to surface non-convergence.

    With ``reg_weights`` set, solves the weighted-regularization variant
    (matches the Rust ``sc_weight_fw_weighted`` kernel; PR #352). The loss
    term is unchanged; only the regularization becomes
    ``ζ²·Σ_j reg_weights[j]·lam[j]²`` and the FW step uses the diag(rw)-
    weighted simplex direction norm.
    """
    T0 = Y.shape[1] - 1
    N = Y.shape[0]

    if T0 <= 0:
        lam_trivial = np.ones(max(T0, 1))
        if return_convergence:
            return lam_trivial, True
        return lam_trivial

    # Column-center if using intercept (matches R's intercept=TRUE default)
    if intercept:
        Y = Y - Y.mean(axis=0)

    A = Y[:, :T0]
    b = Y[:, T0]
    eta = N * zeta**2

    if init_weights is not None:
        lam = init_weights.copy()
    else:
        lam = np.ones(T0) / T0

    if reg_weights is not None:
        rw = np.asarray(reg_weights, dtype=np.float64)
        if rw.shape != (T0,):
            raise ValueError(
                f"reg_weights shape {rw.shape} does not match expected "
                f"({T0},) — must equal A.shape[1]"
            )
    else:
        rw = None

    vals = np.full(max_iter, np.nan)
    converged = False
    for t in range(max_iter):
        if rw is None:
            lam = _fw_step(A, lam, b, eta)
            err = Y @ np.append(lam, -1.0)
            vals[t] = zeta**2 * np.sum(lam**2) + np.sum(err**2) / N
        else:
            # Weighted FW step with diag(rw) regularization. Mirrors the
            # Rust sc_weight_fw_*_weighted derivation in rust/src/weights.rs.
            ax_minus_b = A @ lam - b
            half_grad = A.T @ ax_minus_b + eta * rw * lam
            i = int(np.argmin(half_grad))
            d = -lam.copy()
            d[i] += 1.0
            d_x_w_norm_sq = float(np.sum(rw * d * d))
            if d_x_w_norm_sq < 1e-24:
                err = ax_minus_b
                vals[t] = zeta**2 * float(np.sum(rw * lam * lam)) + float(np.sum(err**2)) / N
                if t >= 1 and vals[t - 1] - vals[t] < min_decrease**2:
                    converged = True
                    break
                continue
            d_err_sq = float(np.sum((A @ d) ** 2))
            denom = d_err_sq + eta * d_x_w_norm_sq
            if denom <= 0.0:
                err = ax_minus_b
                vals[t] = zeta**2 * float(np.sum(rw * lam * lam)) + float(np.sum(err**2)) / N
                if t >= 1 and vals[t - 1] - vals[t] < min_decrease**2:
                    converged = True
                    break
                continue
            hg_dot_dx = float(half_grad @ d)
            step = float(np.clip(-hg_dot_dx / denom, 0.0, 1.0))
            lam = lam + step * d
            err = A @ lam - b
            vals[t] = zeta**2 * float(np.sum(rw * lam * lam)) + float(np.sum(err**2)) / N
        if t >= 1 and vals[t - 1] - vals[t] < min_decrease**2:
            converged = True
            break
    if return_convergence:
        return lam, converged
    warn_if_not_converged(converged, "Frank-Wolfe SC weight solver", max_iter, min_decrease)

    return lam


def _sc_weight_nnls(
    Y: np.ndarray, zeta: float = 0.0, return_convergence: bool = False
) -> Union[np.ndarray, Tuple[np.ndarray, bool]]:
    """Solve the uncentered (``intercept=False``) SC weight problem exactly.

    The problem is :func:`_sc_weight_fw`'s with ``intercept=False``::

        min_{w on simplex}  zeta^2 * ||w||^2 + (1/N) * ||A @ w - b||^2

    with ``A = Y[:, :-1]`` (donor columns) and ``b = Y[:, -1]`` (the target). On the
    simplex ``A @ w - b = (A - b 1') @ w``, so with ``Z = [A - b 1'; sqrt(N) zeta I]``
    the objective is ``||Z @ w||^2 / N``. Each donor column of ``Z`` is first scaled to
    unit norm, ``B = Z D`` with ``D = diag(1 / ||Z_j||)`` and ``w = D v``, so the simplex
    constraint becomes ``c' v = 1`` with ``c = D 1``, and one non-negative least squares
    solves it::

        u = argmin_{u >= 0} || [B / s; c' / max(c)] @ u - [0; 1] ||,    w = D u / (c' u).

    For ``u = kappa v`` with ``c' v = 1`` the NNLS objective is ``kappa^2 a + (kappa - 1)^2``
    with ``a = ||B @ v||^2 / s^2``; its least value over ``kappa``, ``a / (1 + a)``,
    increases with ``a``, so ``v`` is the constrained optimum for any scale ``s > 0``
    (``s``, the RMS of ``B``, keeps the two blocks comparable). The per-donor scaling is
    what makes the solve robust to heterogeneous donor magnitudes: a donor 1e16 times
    the others' scale cannot push them below the active set's tolerance, and finite
    inputs anywhere in the normal float64 range (column norms and their reciprocals
    between about 1e-300 and 1e300) give the same weights; subnormal or near-overflow
    data, whose column norms or reciprocals leave that range, fails closed (uniform
    weights flagged ``converged=False``). Lawson-Hanson's active set
    (:func:`_nnls_lawson_hanson`) terminates in finitely many steps, so there is no
    iteration budget to tune; a solve that nonetheless exhausts the step guard (50
    steps per donor, never reached in practice) returns its current feasible iterate
    flagged ``converged=False`` so the caller's fail-closed path can handle it. A
    non-finite ``Z`` (finite inputs whose difference overflows) fails closed the same
    way. Where the optimum is not unique (``zeta = 0`` with ``b`` inside the donors'
    convex hull), the solve returns a vertex of the optimal face, the same one under
    every SciPy version; a donor identical to the target gets weight 1 (the first such
    donor by position).

    Parameters
    ----------
    Y : np.ndarray
        Matrix of shape (N, J+1). Last column is the target.
    zeta : float, default 0.0
        Regularization strength, as in :func:`_sc_weight_fw`.
    return_convergence : bool, default False
        If True, return ``(weights, converged)``.

    Returns
    -------
    np.ndarray or (np.ndarray, bool)
        Weights of shape (J,) on the simplex, plus the convergence flag when
        ``return_convergence`` is True.
    """
    Y = np.asarray(Y, dtype=np.float64)
    n, J = Y.shape[0], Y.shape[1] - 1
    uniform = np.full(J, 1.0 / J)

    def _out(w: np.ndarray, ok: bool) -> Union[np.ndarray, Tuple[np.ndarray, bool]]:
        return (w, ok) if return_convergence else w

    Z = Y[:, :J] - Y[:, J:]
    if not np.isfinite(Z).all():
        return _out(uniform, False)
    # Overflow-safe column norms (max-normalize each column before squaring).
    amax = np.max(np.abs(Z), axis=0) if n else np.zeros(J)
    with np.errstate(divide="ignore", invalid="ignore"):
        col = amax * np.sqrt(np.sum((Z / np.where(amax > 0, amax, 1.0)) ** 2, axis=0))
    col = np.where(amax > 0, col, 0.0)
    r = float(np.sqrt(n) * zeta) if zeta > 0 else 0.0
    if r > 0:
        col = np.hypot(col, r)
    elif (col == 0.0).any():
        # A donor identical to the target: the exact optimum has zero loss on it alone.
        w = np.zeros(J)
        w[int(np.argmax(col == 0.0))] = 1.0
        return _out(w, True)
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        D = 1.0 / col
        B = Z * D  # unit-norm (fitting part <= 1) columns
        s = float(np.sqrt(np.mean(B**2))) if B.size else 1.0
        if not s > 0.0:
            s = 1.0  # every fitting entry is zero (ridge-only problem)
        ridge = r * D / s  # [B / s; ridge I] is [Z; sqrt(N) zeta I] D / s
        c_row = D / float(D.max())
    # Subnormal or near-overflow data: a column norm or its reciprocal left the float64
    # range (col = inf, D = inf or D = 0), so the conditioned problem is not the stated
    # one. Fail closed rather than solve a different problem and call it converged.
    if not (
        np.isfinite(col).all()
        and (col > 0.0).all()
        and np.isfinite(D).all()
        and (D > 0.0).all()
        and np.isfinite(B).all()
        and np.isfinite(s)
        and np.isfinite(ridge).all()
        and np.isfinite(c_row).all()
    ):
        return _out(uniform, False)
    # The constraint row c = D 1 may be scaled by any positive constant (it rescales u,
    # and w = D u / (c' u) is normalized back), so scale it to a unit maximum: that keeps
    # the two blocks comparable whatever the data's magnitude.
    M = np.vstack([B / s, c_row])
    target = np.zeros(M.shape[0])
    target[-1] = 1.0
    # Pivot on the gradient in the ORIGINAL (un-equilibrated) units, grad_j * ||Z_j||: the
    # equilibration conditions the tolerance test and the passive-set solves, but which
    # optimal vertex an exact-fit tie returns is a convention, and this one keeps the
    # vertex the un-scaled reduction returned (the entering order is formulation-free).
    u, converged = _nnls_lawson_hanson(M, target, max_iter=50 * J, ridge=ridge, pivot_scale=col)
    v = D * u
    total = float(v.sum())
    w = v / total if total > 0.0 else uniform
    if not np.isfinite(w).all():
        w, converged = uniform, False
    return _out(w, converged)


def _nnls_lawson_hanson(
    M: np.ndarray,
    d: np.ndarray,
    max_iter: int,
    ridge: Union[float, np.ndarray] = 0.0,
    pivot_scale: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, bool]:
    """Solve ``min ||M @ u - d||^2 + ||diag(ridge) u||^2`` s.t. ``u >= 0`` (Lawson-Hanson).

    ``ridge`` (a scalar or one value per column) is the Tikhonov problem of stacking
    ``diag(ridge)`` under ``M`` with zeros under ``d``; it is applied inside each
    passive-set least squares (sized to the passive set) and in the gradient
    (``- ridge^2 u``), never as a dense ``n x n`` block. ``pivot_scale`` (one positive
    value per column, default 1) multiplies the gradient ONLY in the choice of the
    entering column; the entering TEST stays on the gradient itself (per-column
    tolerance), so it changes which optimal vertex a tie returns, not optimality.

    Lawson and Hanson (1974, ch. 23), with their guard against an entering column that
    rounding leaves without positive weight. Implemented here rather than calling
    ``scipy.optimize.nnls``: where the optimum is not unique, the vertex an active set
    returns depends on its pivoting, and SciPy's implementation has changed across
    releases, so synthetic control weights at a tie, and every placebo refit at one,
    moved with the SciPy version. Each least-squares step is one ``np.linalg.lstsq`` on
    the passive columns (the ridge-regularized normal equations where the ridge
    dominates, see below). The entering tolerance is per column, so columns of different
    scale are each tested against their own rounding level. Returns ``(u, converged)``:
    the active set terminates in finitely many steps, so ``converged`` is True in
    practice; after ``max_iter`` inner steps (a guard, not a tuning knob) it returns the
    current feasible iterate with ``converged=False`` instead of a truncated solve
    presented as the optimum.
    """
    m, n = M.shape
    rv = np.broadcast_to(np.asarray(ridge, dtype=np.float64), (n,))
    ps = np.ones(n) if pivot_scale is None else np.asarray(pivot_scale, dtype=np.float64)
    if not (np.isfinite(M).all() and np.isfinite(d).all() and np.isfinite(rv).all()):
        # NaN comparisons are False, so a non-finite problem would otherwise return the
        # zero iterate as "converged". Fail closed.
        return np.zeros(n), False
    tol = 10.0 * max(m, n) * np.finfo(np.float64).eps * (np.abs(M).sum(axis=0) + rv)

    def _passive_lstsq(mask: np.ndarray) -> np.ndarray:
        Mp = M[:, mask]
        rp = rv[mask]
        if not (rp > 0.0).any():
            return np.linalg.lstsq(Mp, d, rcond=None)[0]
        p = Mp.shape[1]
        if (rp >= np.sqrt(np.sum(Mp**2, axis=0))).all():
            # Ridge-dominated: the solution is O(1/ridge^2) and an SVD of the stacked
            # [Mp; diag(rp)] loses it (its information sits in O(1/ridge) entries of U,
            # computed to O(eps) absolute). The ridge makes the Gram matrix well
            # conditioned there, so the regularized normal equations are exact to a
            # few eps.
            G = Mp.T @ Mp
            G[np.diag_indices(p)] += rp**2
            return np.linalg.solve(G, Mp.T @ d)
        return np.linalg.lstsq(
            np.vstack([Mp, np.diag(rp)]), np.concatenate([d, np.zeros(p)]), rcond=None
        )[0]

    u = np.zeros(n)
    passive = np.zeros(n, dtype=bool)
    grad = M.T @ d
    n_iter = 0
    while True:
        entering = ~passive & (grad > tol)
        if not entering.any():
            return u, True
        t = int(np.argmax(np.where(entering, grad * ps, -np.inf)))
        passive[t] = True
        z = np.zeros(n)
        z[passive] = _passive_lstsq(passive)
        if z[t] <= 0.0:
            # Rounding left the entering column no weight: skip it until u moves.
            passive[t] = False
            grad[t] = 0.0
            continue
        while True:
            n_iter += 1
            if n_iter > max_iter:
                return u, False
            if (z[passive] > 0.0).all():
                break
            # Move toward z until the first passive coefficient reaches zero; drop it.
            leaving = passive & (z <= 0.0)
            ratio = u[leaving] / (u[leaving] - z[leaving])
            q = np.flatnonzero(leaving)[np.argmin(ratio)]
            u = u + ratio.min() * (z - u)
            u[q] = 0.0
            passive &= u > 0.0
            u[~passive] = 0.0
            z = np.zeros(n)
            z[passive] = _passive_lstsq(passive)
        u = z
        grad = M.T @ (d - M @ u) - rv**2 * u


def _sparsify(v: np.ndarray) -> np.ndarray:
    """Sparsify weight vector by zeroing out small entries.

    Matches R's synthdid ``sparsify_function``:
    ``v[v <= max(v)/4] = 0; v = v / sum(v)``

    Parameters
    ----------
    v : np.ndarray
        Weight vector.

    Returns
    -------
    np.ndarray
        Sparsified weight vector summing to 1.
    """
    v = v.copy()
    max_v = np.max(v)
    if max_v <= 0:
        return np.ones(len(v)) / len(v)
    v[v <= max_v / 4] = 0.0
    return _sum_normalize(v)


def compute_time_weights(
    Y_pre_control: np.ndarray,
    Y_post_control: np.ndarray,
    zeta_lambda: float,
    intercept: bool = True,
    min_decrease: float = 1e-5,
    max_iter_pre_sparsify: int = 100,
    max_iter: int = 10000,
    init_weights: Optional[np.ndarray] = None,
    return_convergence: bool = False,
):
    """Compute SDID time weights via Frank-Wolfe optimization.

    Matches R's ``synthdid::sc.weight.fw(Yc[1:N0, ], zeta=zeta.lambda,
    intercept=TRUE)`` where ``Yc`` is the collapsed-form matrix. Uses
    two-pass optimization with sparsification (same as unit weights),
    matching R's default ``sparsify=sparsify_function``.

    Parameters
    ----------
    Y_pre_control : np.ndarray
        Control outcomes in pre-treatment periods, shape (n_pre, n_control).
    Y_post_control : np.ndarray
        Control outcomes in post-treatment periods, shape (n_post, n_control).
    zeta_lambda : float
        Regularization parameter for time weights.
    intercept : bool, default True
        If True, column-center the optimization matrix.
    min_decrease : float, default 1e-5
        Convergence criterion for Frank-Wolfe. R uses ``1e-5 * noise_level``.
    max_iter_pre_sparsify : int, default 100
        Iterations for first pass (before sparsification).
    max_iter : int, default 10000
        Maximum iterations for second pass (after sparsification).
        Matches R's default.
    init_weights : np.ndarray, optional
        Warm-start weights for the first Frank-Wolfe pass, shape ``(n_pre,)``.
        If None (default), the solver starts from uniform, matching the
        top-level ``synthdid_estimate(update.lambda=TRUE)`` path. When
        provided, the Rust fast-path is skipped in favor of the Python
        two-pass dispatcher so the first-pass init can be threaded
        through; this matches R's ``synthdid::bootstrap_sample`` shape
        (which passes ``weights$lambda`` as FW init per draw). Used by
        ``SyntheticDiD._bootstrap_se`` on the refit loop.
    return_convergence : bool, default False
        If True, returns a tuple ``(weights, converged)`` where ``converged``
        is the AND of the first-pass and second-pass convergence flags from
        the underlying ``_sc_weight_fw`` calls (True iff the min-decrease
        criterion fired on BOTH passes; False if either hit ``max_iter``).
        Setting this flag also forces the Python two-pass dispatcher even
        when ``init_weights`` is None, because the Rust top-level fast-path
        is silent on non-convergence. Used by SDID bootstrap to surface
        per-draw FW non-convergence explicitly; standalone callers can
        leave this at the default to preserve the legacy ABI.

    Returns
    -------
    np.ndarray or Tuple[np.ndarray, bool]
        Time weights of shape (n_pre,) on the simplex. With
        ``return_convergence=True``, additionally the two-pass convergence
        flag (as described above).
    """
    if Y_post_control.shape[0] == 0:
        raise ValueError(
            "Y_post_control has no rows. At least one post-treatment period "
            "is required for time weight computation."
        )

    # When the caller asks for convergence tracking, skip the Rust top-level
    # fast-path even if init_weights is None — that entry point bypasses the
    # Python two-pass dispatcher and is silent on FW non-convergence.
    if HAS_RUST_BACKEND and init_weights is None and not return_convergence:
        return np.asarray(
            _rust_compute_time_weights(
                np.ascontiguousarray(Y_pre_control, dtype=np.float64),
                np.ascontiguousarray(Y_post_control, dtype=np.float64),
                zeta_lambda,
                intercept,
                min_decrease,
                max_iter_pre_sparsify,
                max_iter,
            )
        )

    n_pre = Y_pre_control.shape[0]

    if n_pre <= 1:
        lam_trivial = np.ones(n_pre)
        if return_convergence:
            return lam_trivial, True
        return lam_trivial

    # Build collapsed form: (N_co, T_pre + 1), last col = per-control post mean
    post_means = np.mean(Y_post_control, axis=0)  # (N_co,)
    Y_time = np.column_stack([Y_pre_control.T, post_means])  # (N_co, T_pre+1)

    # First pass: limited iterations (matching R's max.iter.pre.sparsify).
    # init_weights is either None (uniform start) or the caller-supplied
    # warm-start; the inner _sc_weight_fw still dispatches to Rust for the
    # 100-iter run, so we only pay a Python-level dispatch overhead.
    if return_convergence:
        lam, conv1 = _sc_weight_fw(
            Y_time,
            zeta=zeta_lambda,
            intercept=intercept,
            init_weights=init_weights,
            min_decrease=min_decrease,
            max_iter=max_iter_pre_sparsify,
            return_convergence=True,
        )
    else:
        lam = _sc_weight_fw(
            Y_time,
            zeta=zeta_lambda,
            intercept=intercept,
            init_weights=init_weights,
            min_decrease=min_decrease,
            max_iter=max_iter_pre_sparsify,
        )

    # Sparsify: zero out small weights, renormalize (R's sparsify_function)
    lam = _sparsify(lam)

    # Second pass: from sparsified initialization (matching R's max.iter)
    if return_convergence:
        lam, conv2 = _sc_weight_fw(
            Y_time,
            zeta=zeta_lambda,
            intercept=intercept,
            init_weights=lam,
            min_decrease=min_decrease,
            max_iter=max_iter,
            return_convergence=True,
        )
        return lam, bool(conv1 and conv2)

    lam = _sc_weight_fw(
        Y_time,
        zeta=zeta_lambda,
        intercept=intercept,
        init_weights=lam,
        min_decrease=min_decrease,
        max_iter=max_iter,
    )

    return lam


def compute_sdid_unit_weights(
    Y_pre_control: np.ndarray,
    Y_pre_treated_mean: np.ndarray,
    zeta_omega: float,
    intercept: bool = True,
    min_decrease: float = 1e-5,
    max_iter_pre_sparsify: int = 100,
    max_iter: int = 10000,
    init_weights: Optional[np.ndarray] = None,
    return_convergence: bool = False,
):
    """Compute SDID unit weights via Frank-Wolfe with two-pass sparsification.

    Matches R's ``synthdid::sc.weight.fw(t(Yc[, 1:T0]), zeta=zeta.omega,
    intercept=TRUE)`` followed by the sparsify/re-optimize pass.

    Parameters
    ----------
    Y_pre_control : np.ndarray
        Control outcomes in pre-treatment periods, shape (n_pre, n_control).
    Y_pre_treated_mean : np.ndarray
        Mean treated outcomes in pre-treatment periods, shape (n_pre,).
    zeta_omega : float
        Regularization parameter for unit weights.
    intercept : bool, default True
        If True, column-center the optimization matrix.
    min_decrease : float, default 1e-5
        Convergence criterion for Frank-Wolfe. R uses ``1e-5 * noise_level``.
    max_iter_pre_sparsify : int, default 100
        Iterations for first pass (before sparsification).
    max_iter : int, default 10000
        Iterations for second pass (after sparsification). Matches R's default.
    init_weights : np.ndarray, optional
        Warm-start weights for the first Frank-Wolfe pass, shape
        ``(n_control,)``. If None (default), the solver starts from
        uniform — matching the top-level ``synthdid_estimate(update.omega=TRUE)``
        path. When provided, the Rust fast-path is skipped in favor of the
        Python two-pass dispatcher so the first-pass init can be threaded
        through; this matches R's ``synthdid::bootstrap_sample`` shape
        (which passes ``sum_normalize(weights$omega[...])`` as FW init per
        draw). Used by ``SyntheticDiD._bootstrap_se`` on the refit loop.
    return_convergence : bool, default False
        If True, returns a tuple ``(weights, converged)`` where ``converged``
        is the AND of the first-pass and second-pass convergence flags from
        the underlying ``_sc_weight_fw`` calls (True iff the min-decrease
        criterion fired on BOTH passes; False if either hit ``max_iter``).
        Setting this flag also forces the Python two-pass dispatcher even
        when ``init_weights`` is None, because the Rust top-level fast-path
        is silent on non-convergence. Used by SDID bootstrap to surface
        per-draw FW non-convergence explicitly; standalone callers can
        leave this at the default to preserve the legacy ABI.

    Returns
    -------
    np.ndarray or Tuple[np.ndarray, bool]
        Unit weights of shape (n_control,) on the simplex. With
        ``return_convergence=True``, additionally the two-pass convergence
        flag (as described above).
    """
    n_control = Y_pre_control.shape[1]

    if n_control == 0:
        empty = np.asarray([])
        if return_convergence:
            return empty, True
        return empty
    if n_control == 1:
        singleton = np.asarray([1.0])
        if return_convergence:
            return singleton, True
        return singleton

    # When the caller asks for convergence tracking, skip the Rust top-level
    # fast-path even if init_weights is None — that entry point bypasses the
    # Python two-pass dispatcher and is silent on FW non-convergence.
    if HAS_RUST_BACKEND and init_weights is None and not return_convergence:
        return np.asarray(
            _rust_sdid_unit_weights(
                np.ascontiguousarray(Y_pre_control, dtype=np.float64),
                np.ascontiguousarray(Y_pre_treated_mean, dtype=np.float64),
                zeta_omega,
                intercept,
                min_decrease,
                max_iter_pre_sparsify,
                max_iter,
            )
        )

    # Build collapsed form: (T_pre, N_co + 1), last col = treated pre means
    Y_unit = np.column_stack([Y_pre_control, Y_pre_treated_mean.reshape(-1, 1)])

    # First pass: limited iterations. init_weights is either None (uniform
    # start) or the caller-supplied warm-start; the inner _sc_weight_fw
    # still dispatches to Rust for the 100-iter run, so we only pay a
    # Python-level dispatch overhead.
    if return_convergence:
        omega, conv1 = _sc_weight_fw(
            Y_unit,
            zeta=zeta_omega,
            intercept=intercept,
            init_weights=init_weights,
            max_iter=max_iter_pre_sparsify,
            min_decrease=min_decrease,
            return_convergence=True,
        )
    else:
        omega = _sc_weight_fw(
            Y_unit,
            zeta=zeta_omega,
            intercept=intercept,
            init_weights=init_weights,
            max_iter=max_iter_pre_sparsify,
            min_decrease=min_decrease,
        )

    # Sparsify: zero out weights <= max/4, renormalize
    omega = _sparsify(omega)

    # Second pass: from sparsified initialization
    if return_convergence:
        omega, conv2 = _sc_weight_fw(
            Y_unit,
            zeta=zeta_omega,
            intercept=intercept,
            init_weights=omega,
            max_iter=max_iter,
            min_decrease=min_decrease,
            return_convergence=True,
        )
        return omega, bool(conv1 and conv2)

    omega = _sc_weight_fw(
        Y_unit,
        zeta=zeta_omega,
        intercept=intercept,
        init_weights=omega,
        max_iter=max_iter,
        min_decrease=min_decrease,
    )

    return omega


# =============================================================================
# Survey-weighted SDID FW helpers (PR #352 — internal, called from
# SyntheticDiD._bootstrap_se on per-draw survey-weighted refits)
# =============================================================================


def compute_sdid_unit_weights_survey(
    Y_pre_control: np.ndarray,
    Y_pre_treated_mean: np.ndarray,
    rw_control: np.ndarray,
    zeta_omega: float,
    intercept: bool = True,
    min_decrease: float = 1e-5,
    max_iter_pre_sparsify: int = 100,
    max_iter: int = 10000,
    init_weights: Optional[np.ndarray] = None,
    return_convergence: bool = False,
):
    """Survey-weighted SDID unit weights via two-pass weighted Frank-Wolfe.

    Solves the weighted-FW objective::

        min_{ω on simplex}
            Σ_t (Σ_i rw_control[i]·ω[i]·Y_pre_control[t,i] - Y_pre_treated_mean[t])²
            + ζ²·Σ_i rw_control[i]·ω[i]²

    Implementation: pre-scales each control column of Y_unit by
    ``rw_control`` (so the loss term picks up the per-control linear
    combination) and passes ``rw_control`` as ``reg_weights`` to
    ``_sc_weight_fw`` (so the regularization picks up the per-ω scaling).
    Two-pass sparsify-refit structure mirrors ``compute_sdid_unit_weights``.

    The returned ω is on the standard simplex. The caller (typically
    ``SyntheticDiD._bootstrap_se``) is responsible for composing
    ``ω_eff = rw_control·ω / Σ(rw_control·ω)`` for the downstream SDID
    estimator, which expects a normalized weight vector.

    Parameters
    ----------
    Y_pre_control : np.ndarray
        Control outcomes in pre-treatment periods, shape (n_pre, n_control).
    Y_pre_treated_mean : np.ndarray
        Mean treated outcomes in pre-treatment periods, shape (n_pre,).
    rw_control : np.ndarray
        Per-control survey weights, shape (n_control,). Must be non-negative.
        For pweight-only bootstrap this is the constant survey weight per
        control unit; for Rao-Wu bootstrap this is the per-draw rescaled
        weight (``generate_rao_wu_weights`` output sliced to control units).
    zeta_omega : float
        Regularization parameter (already normalized by Y_scale).
    intercept : bool, default True
        Column-center the optimization matrix.
    min_decrease : float, default 1e-5
        Convergence criterion.
    max_iter_pre_sparsify : int, default 100
        First-pass iteration cap before sparsification.
    max_iter : int, default 10000
        Second-pass iteration cap.
    init_weights : np.ndarray, optional
        Warm-start weights for the first pass; shape (n_control,).
    return_convergence : bool, default False
        If True, returns ``(ω, converged)`` where converged is the AND of
        both passes' convergence flags.

    Returns
    -------
    np.ndarray or Tuple[np.ndarray, bool]
        ω on the simplex (NOT ω_eff).
    """
    n_control = Y_pre_control.shape[1]

    if rw_control.shape != (n_control,):
        raise ValueError(
            f"rw_control shape {rw_control.shape} does not match expected " f"({n_control},)"
        )

    if n_control == 0:
        empty = np.asarray([])
        return (empty, True) if return_convergence else empty
    if n_control == 1:
        singleton = np.asarray([1.0])
        return (singleton, True) if return_convergence else singleton

    # Build the column-scaled Y matrix: each control column j is multiplied by
    # rw_control[j], so A·ω in the loss equals Σ_j rw_j·ω_j·Y_j,pre.
    rw = np.ascontiguousarray(rw_control, dtype=np.float64)
    Y_scaled = np.column_stack(
        [
            Y_pre_control * rw[np.newaxis, :],
            Y_pre_treated_mean.reshape(-1, 1),
        ]
    )

    if return_convergence:
        omega, conv1 = _sc_weight_fw(
            Y_scaled,
            zeta=zeta_omega,
            intercept=intercept,
            init_weights=init_weights,
            max_iter=max_iter_pre_sparsify,
            min_decrease=min_decrease,
            return_convergence=True,
            reg_weights=rw,
        )
    else:
        omega = _sc_weight_fw(
            Y_scaled,
            zeta=zeta_omega,
            intercept=intercept,
            init_weights=init_weights,
            max_iter=max_iter_pre_sparsify,
            min_decrease=min_decrease,
            reg_weights=rw,
        )

    omega = _sparsify(omega)

    if return_convergence:
        omega, conv2 = _sc_weight_fw(
            Y_scaled,
            zeta=zeta_omega,
            intercept=intercept,
            init_weights=omega,
            max_iter=max_iter,
            min_decrease=min_decrease,
            return_convergence=True,
            reg_weights=rw,
        )
        return omega, bool(conv1 and conv2)

    return _sc_weight_fw(
        Y_scaled,
        zeta=zeta_omega,
        intercept=intercept,
        init_weights=omega,
        max_iter=max_iter,
        min_decrease=min_decrease,
        reg_weights=rw,
    )


def compute_time_weights_survey(
    Y_pre_control: np.ndarray,
    Y_post_control: np.ndarray,
    rw_control: np.ndarray,
    zeta_lambda: float,
    intercept: bool = True,
    min_decrease: float = 1e-5,
    max_iter_pre_sparsify: int = 100,
    max_iter: int = 10000,
    init_weights: Optional[np.ndarray] = None,
    return_convergence: bool = False,
):
    """Survey-weighted SDID time weights via two-pass row-weighted FW.

    Solves the WLS-style time-weight objective::

        min_{λ on simplex}
            Σ_u rw_control[u]·(Σ_t λ[t]·Y_u,pre-centered[t] - Y_u,post_mean-centered)²
            + ζ²·||λ||²

    Regularization stays uniform on λ (rw is per-control, λ is per-period —
    no alignment for per-λ reg weighting). The loss term uses WLS-style
    row weights; when ``intercept=True``, the column-centering step is
    *also* survey-weighted (weighted mean across controls, weights
    ``rw_control``) so the centered loss minimizes
    ``Σ_u rw_u·(A_u·λ - b_u)²`` on the rw-centered matrix — equivalent
    to the stated weighted objective. The Rust kernel then sees the
    weighted-centered + sqrt(rw)-row-scaled matrix with
    ``intercept=False`` (no additional unweighted centering).

    The returned λ is on the standard simplex.

    Parameters
    ----------
    Y_pre_control : np.ndarray
        Shape (n_pre, n_control).
    Y_post_control : np.ndarray
        Shape (n_post, n_control).
    rw_control : np.ndarray
        Shape (n_control,), non-negative.
    zeta_lambda : float
        Regularization parameter (already normalized by Y_scale).
    Other parameters mirror ``compute_time_weights``.

    Returns
    -------
    np.ndarray or Tuple[np.ndarray, bool]
        λ on the simplex.
    """
    n_pre = Y_pre_control.shape[0]
    n_control = Y_pre_control.shape[1]

    if rw_control.shape != (n_control,):
        raise ValueError(
            f"rw_control shape {rw_control.shape} does not match expected " f"({n_control},)"
        )

    if Y_post_control.shape[0] == 0:
        raise ValueError(
            "Y_post_control has no rows. At least one post-treatment period "
            "is required for time weight computation."
        )

    if n_pre <= 1:
        lam_trivial = np.ones(n_pre)
        return (lam_trivial, True) if return_convergence else lam_trivial

    # Build collapsed form like compute_time_weights: (N_co, T_pre+1)
    post_means = np.mean(Y_post_control, axis=0)
    Y_time = np.column_stack([Y_pre_control.T, post_means])  # (N_co, T_pre+1)

    # Column-center the (N_co, T_pre+1) matrix using the SURVEY-WEIGHTED
    # mean across control units when ``intercept=True``. Plain
    # ``intercept=True`` inside the FW kernel would use an unweighted
    # column mean which does not correspond to the stated weighted-loss
    # objective once ``rw_control`` varies. Perform the weighted
    # centering here and pass ``intercept=False`` below so the kernel
    # does not re-center on the row-scaled matrix.
    rw_sum = float(np.sum(rw_control))
    if intercept and rw_sum > 0:
        col_weighted_means = (Y_time * rw_control[:, np.newaxis]).sum(axis=0) / rw_sum
        Y_time = Y_time - col_weighted_means[np.newaxis, :]

    # Row-scale by sqrt(rw): after weighted centering (if any), each
    # control unit's contribution to the loss is weighted by
    # ``rw_control[u]`` via the sqrt(rw) row scaling, which reproduces
    # ``||diag(sqrt(rw))·(A·λ - b)||²`` = ``Σ_u rw_u·(A_u·λ - b_u)²``.
    # Reg on λ stays uniform (no reg_weights).
    sqrt_rw = np.sqrt(np.maximum(rw_control, 0.0))
    Y_weighted = Y_time * sqrt_rw[:, np.newaxis]

    if return_convergence:
        lam, conv1 = _sc_weight_fw(
            Y_weighted,
            zeta=zeta_lambda,
            intercept=False,  # weighted centering already applied above
            init_weights=init_weights,
            min_decrease=min_decrease,
            max_iter=max_iter_pre_sparsify,
            return_convergence=True,
        )
    else:
        lam = _sc_weight_fw(
            Y_weighted,
            zeta=zeta_lambda,
            intercept=False,  # weighted centering already applied above
            init_weights=init_weights,
            min_decrease=min_decrease,
            max_iter=max_iter_pre_sparsify,
        )

    lam = _sparsify(lam)

    if return_convergence:
        lam, conv2 = _sc_weight_fw(
            Y_weighted,
            zeta=zeta_lambda,
            intercept=False,  # weighted centering already applied above
            init_weights=lam,
            min_decrease=min_decrease,
            max_iter=max_iter,
            return_convergence=True,
        )
        return lam, bool(conv1 and conv2)

    return _sc_weight_fw(
        Y_weighted,
        zeta=zeta_lambda,
        intercept=False,  # weighted centering already applied above
        init_weights=lam,
        min_decrease=min_decrease,
        max_iter=max_iter,
    )


def compute_sdid_estimator(
    Y_pre_control: np.ndarray,
    Y_post_control: np.ndarray,
    Y_pre_treated: np.ndarray,
    Y_post_treated: np.ndarray,
    unit_weights: np.ndarray,
    time_weights: np.ndarray,
) -> float:
    """
    Compute the Synthetic DiD estimator.

    Parameters
    ----------
    Y_pre_control : np.ndarray
        Control outcomes in pre-treatment periods, shape (n_pre, n_control).
    Y_post_control : np.ndarray
        Control outcomes in post-treatment periods, shape (n_post, n_control).
    Y_pre_treated : np.ndarray
        Treated unit outcomes in pre-treatment periods, shape (n_pre,).
    Y_post_treated : np.ndarray
        Treated unit outcomes in post-treatment periods, shape (n_post,).
    unit_weights : np.ndarray
        Weights for control units, shape (n_control,).
    time_weights : np.ndarray
        Weights for pre-treatment periods, shape (n_pre,).

    Returns
    -------
    float
        The synthetic DiD treatment effect estimate.

    Notes
    -----
    The SDID estimator is:

        τ̂ = (Ȳ_treated,post - Σ_t λ_t * Y_treated,t)
            - Σ_j ω_j * (Ȳ_j,post - Σ_t λ_t * Y_j,t)

    Where:
    - ω_j are unit weights
    - λ_t are time weights
    - Ȳ denotes average over post periods
    """
    # Weighted pre-treatment averages
    weighted_pre_control = time_weights @ Y_pre_control  # shape: (n_control,)
    weighted_pre_treated = time_weights @ Y_pre_treated  # scalar

    # Post-treatment averages
    mean_post_control = np.mean(Y_post_control, axis=0)  # shape: (n_control,)
    mean_post_treated = np.mean(Y_post_treated)  # scalar

    # DiD for treated: post - weighted pre
    did_treated = mean_post_treated - weighted_pre_treated

    # Weighted DiD for controls: sum over j of omega_j * (post_j - weighted_pre_j)
    did_control = unit_weights @ (mean_post_control - weighted_pre_control)

    # SDID estimator
    tau = did_treated - did_control

    return float(tau)


def demean_by_group(
    data: pd.DataFrame,
    variables: List[str],
    group_var: str,
    inplace: bool = False,
    suffix: str = "",
    weights: Optional[np.ndarray] = None,
) -> Tuple[pd.DataFrame, int]:
    """
    Demean variables by a grouping variable (one-way within transformation).

    For each variable, computes: x_ig - mean(x_g) where g is the group.
    When weights are provided, uses weighted group means:
    mean_g = sum(w_i * x_i) / sum(w_i) for i in group g.

    Parameters
    ----------
    data : pd.DataFrame
        DataFrame containing the variables to demean.
    variables : list of str
        Column names to demean.
    group_var : str
        Column name for the grouping variable.
    inplace : bool, default False
        If True, modifies the original columns. If False, leaves original
        columns unchanged (demeaning is still applied to return value).
    suffix : str, default ""
        Suffix to add to demeaned column names (only used when inplace=False
        and you want to keep both original and demeaned columns).
    weights : np.ndarray, optional
        Observation weights for weighted group means.

    Returns
    -------
    data : pd.DataFrame
        DataFrame with demeaned variables.
    n_effects : int
        Raw level count (``nunique - 1``). **NOT a valid degrees-of-freedom
        adjustment** on weighted fits — it counts levels carried only by
        zero-weight rows; for df adjustments use :func:`absorbed_fe_rank`.

    Examples
    --------
    >>> df, n_fe = demean_by_group(df, ['y', 'x1', 'x2'], 'unit')
    >>> # df['y'], df['x1'], df['x2'] are now demeaned by unit
    """
    if not inplace:
        data = data.copy()

    # Count fixed effects (categories - 1 for identification)
    n_effects = data[group_var].nunique() - 1

    if weights is not None:
        # Weighted demeaning: weighted_mean_g = sum(w*x) / sum(w) per group
        groups = data[group_var].values
        w = np.asarray(weights, dtype=np.float64)
        # Cache weight sums per group (invariant across variables)
        w_sum = pd.Series(w).groupby(groups).transform("sum").values
        for var in variables:
            col_name = var if not suffix else f"{var}{suffix}"
            x = data[var].values.astype(np.float64)
            wx = pd.Series(w * x).groupby(groups).transform("sum").values
            # Guard zero-total-weight groups (survey subpopulation / zero-weight
            # domain padding) so those rows pass through unchanged and stay inert
            # in WLS. For positive-weight groups this is bit-identical to wx/w_sum.
            weighted_means = np.divide(
                wx, w_sum, out=np.zeros_like(wx, dtype=np.float64), where=w_sum > 0
            )
            data[col_name] = x - weighted_means
    else:
        # Cache the groupby object for efficiency
        grouper = data.groupby(group_var, sort=False)
        for var in variables:
            col_name = var if not suffix else f"{var}{suffix}"
            group_means = grouper[var].transform("mean")
            data[col_name] = data[var] - group_means

    return data, n_effects


def _demean_map_numpy(
    x_cols: List[np.ndarray],
    codes_list: List[np.ndarray],
    n_groups_list: List[int],
    weights: Optional[np.ndarray],
    tol: float,
    max_iter: int,
) -> Tuple[List[np.ndarray], List[int]]:
    """Canonical numpy MAP engine over pre-factorized group codes.

    The reference implementation for the demeaning contract (python-canonical
    policy): the Rust kernel mirrors this exactly (sweep order, row-order
    bincount accumulation, ``max|x - x_old| < tol`` convergence per column)
    and equivalence tests compare against THIS function directly.

    Returns (demeaned columns, iterations per column; -1 = not converged).
    """
    demeaned: List[np.ndarray] = []
    iters: List[int] = []
    if weights is not None:
        w = np.asarray(weights, dtype=np.float64)
        # Cache per-group weight sums once (invariant across variables/iterations).
        w_sums = [
            np.bincount(codes, weights=w, minlength=n_g)
            for codes, n_g in zip(codes_list, n_groups_list)
        ]
        for x0 in x_cols:
            x = np.asarray(x0, dtype=np.float64).copy()
            it_out = -1
            for _iter in range(max_iter):
                x_old = x.copy()
                for codes, n_g, w_sum in zip(codes_list, n_groups_list, w_sums):
                    wx_sum = np.bincount(codes, weights=w * x, minlength=n_g)
                    # Guard zero-total-weight groups (survey subpopulation /
                    # zero-weight domain padding): leave such rows unchanged
                    # (mean 0) so they remain inert in the downstream WLS
                    # instead of poisoning the design with NaN/Inf.
                    means = np.divide(wx_sum, w_sum, out=np.zeros_like(wx_sum), where=w_sum > 0)
                    x = x - means[codes]
                if np.max(np.abs(x - x_old)) < tol:
                    it_out = _iter + 1
                    break
            demeaned.append(x)
            iters.append(it_out)
    else:
        counts = [
            np.bincount(codes, minlength=n_g).astype(np.float64)
            for codes, n_g in zip(codes_list, n_groups_list)
        ]
        for x0 in x_cols:
            x = np.asarray(x0, dtype=np.float64).copy()
            it_out = -1
            for _iter in range(max_iter):
                x_old = x.copy()
                for codes, n_g, cnt in zip(codes_list, n_groups_list, counts):
                    means = np.bincount(codes, weights=x, minlength=n_g) / cnt
                    x = x - means[codes]
                if np.max(np.abs(x - x_old)) < tol:
                    it_out = _iter + 1
                    break
            demeaned.append(x)
            iters.append(it_out)
    return demeaned, iters


# Opt-in column-block width for Rust demean_map kernel calls (None = single
# dispatch, the default). The kernel holds an owned copy of its input block
# plus the result, and chunking caps those transients at the block width while
# leaving per-column results bit-identical: every column's MAP loop is fully
# independent (no cross-column arithmetic), so partitioning changes neither
# values nor iteration counts. Measured on the 2.4M x 130 firm-panel workload
# (2026-07): dispatch-level transients shrink as designed, but the fit's peak
# RSS is dominated by the downstream solver phase, so end-to-end peak dropped
# only ~5-12% while wall-clock rose ~2-7% - hence OFF by default; the env
# knob remains for memory-constrained runs (a block width near the machine's
# core count measured best: each chunk is one full parallel wave). Peak-RSS
# measurements need repeated runs under matched machine state - macOS memory
# compression deflates single-run ru_maxrss readings under ambient pressure.
_DEMEAN_MAP_CHUNK_COLS: Optional[int] = None


def _resolve_demean_chunk_cols() -> Optional[int]:
    """Opt-in chunk width for the Rust kernel dispatch (None = unchunked).

    ``DIFF_DIFF_DEMEAN_CHUNK_COLS`` (positive integer) enables chunking;
    invalid or non-positive values fall back silently to the module default,
    mirroring ``DIFF_DIFF_BACKEND``'s convention. Unlike the backend switch
    this is read PER CALL, not at import - deliberate, so benchmarks and tests
    can A/B chunked vs unchunked dispatch within one process/build.
    """
    raw = os.environ.get("DIFF_DIFF_DEMEAN_CHUNK_COLS")
    if raw is None:
        return _DEMEAN_MAP_CHUNK_COLS
    try:
        value = int(raw)
    except ValueError:
        return _DEMEAN_MAP_CHUNK_COLS
    return value if value > 0 else _DEMEAN_MAP_CHUNK_COLS


def _demean_map_rust(
    x_cols: List[np.ndarray],
    codes_list: List[np.ndarray],
    n_groups_list: List[int],
    weights: Optional[np.ndarray],
    tol: float,
    max_iter: int,
) -> Optional[Tuple[List[np.ndarray], List[int]]]:
    """Marshal to the Rust ``demean_map`` kernel in column chunks.

    Returns None to signal "use the canonical numpy engine" (kernel absent,
    degenerate shapes, or a deliberate kernel-side validation error). Dtypes
    are coerced explicitly BEFORE the call - never rely on exception handling
    for dtype mismatches.

    Variables are dispatched in blocks of ``_resolve_demean_chunk_cols()``
    columns to bound peak memory (see ``_DEMEAN_MAP_CHUNK_COLS``); the codes
    matrix and weights are built once and shared across chunks. Chunking is
    exact partitioning - per-column outputs and iteration counts are identical
    to a single-call dispatch.
    """
    if _rust_demean_map is None:
        return None
    if not x_cols or x_cols[0].shape[0] == 0:
        return None
    codes_mat = np.ascontiguousarray(np.column_stack(codes_list), dtype=np.int64)
    w = None if weights is None else np.ascontiguousarray(weights, dtype=np.float64)
    n_groups = [int(g) for g in n_groups_list]
    k = len(x_cols)
    chunk = _resolve_demean_chunk_cols()
    if chunk is None:
        chunk = k  # default: single dispatch, no partitioning
    # Balanced partition into ceil(k / chunk) near-equal blocks. A naive
    # fixed-stride split leaves a small remainder block (e.g. 130 columns at
    # width 32 -> 4x32 + 2); that tail runs nearly serial across the rayon
    # pool, and one slow-converging column in it stalls the whole dispatch.
    n_chunks = -(-k // chunk)
    bounds = [round(i * k / n_chunks) for i in range(n_chunks + 1)]
    demeaned: List[np.ndarray] = []
    iters_all: List[int] = []
    for start, stop in zip(bounds, bounds[1:]):
        x_mat = np.ascontiguousarray(np.column_stack(x_cols[start:stop]), dtype=np.float64)
        try:
            out, iters = _rust_demean_map(
                x_mat,
                codes_mat,
                n_groups,
                w,
                float(tol),
                int(max_iter),
            )
        except ValueError as e:
            if "demean_map" in str(e):
                # deliberate kernel-side validation marker -> numpy fallback
                # (kernel validation is chunk-invariant, so this fires on the
                # first chunk; the whole call falls back, same contract as an
                # unchunked dispatch)
                return None
            raise
        # F-order result: per-column views are contiguous, no extra copy
        demeaned.extend(out[:, j] for j in range(out.shape[1]))
        iters_all.extend(int(i) for i in iters)
    return demeaned, iters_all


# Stopping tolerance of the rescaled second pass of demean_by_groups. Its
# columns have size 1, so this is relative to each column's size.
_RESCALED_TOL = 1e-12


# Limits of _FixedEffectSystem, relative to the size of what it works on: the residual at
# which the first solve ends, and how far a repeat solve may still move an accepted result
# (a demeaned column, or the effects themselves).
_FE_SYSTEM_TOL = 1e-13
_FE_SYSTEM_COLUMN_LIMIT = 1e-9
_FE_SYSTEM_EFFECT_LIMIT = 1e-7
# Largest ratio of two positive weights. Beyond it, a part of the data that is almost
# unlinked can pass the check while its effects are wrong.
_FE_SYSTEM_WEIGHT_RATIO = 1e9
# Largest ratio of two nonzero values of a column. Beyond it, removing the large ones can cost
# the small ones their digits, in the solver or in what callers do with its result.
_FE_SYSTEM_VALUE_RATIO = 1e9


def _inverse(total: np.ndarray) -> np.ndarray:
    """``1 / total``, and 0 for levels without weight."""
    return np.divide(1.0, total, out=np.zeros_like(total), where=total > 0)


def _similar_in_size(column: np.ndarray, weights: Optional[np.ndarray]) -> bool:
    """Are the nonzero values in rows with weight within ``_FE_SYSTEM_VALUE_RATIO``?

    Otherwise the fit is left to the projections and their warning. Every row counts: which
    ones matter depends on the estimator.
    """
    size = np.abs(np.asarray(column, dtype=np.float64))
    size = size[size > 0] if weights is None else size[(size > 0) & (np.asarray(weights) > 0)]
    return size.size == 0 or bool(size.max() / _FE_SYSTEM_VALUE_RATIO <= size.min())


class _FixedEffectSystem:
    """Finishes the removal of fixed effects where alternating projections gave up.

    One effect is eliminated by (weighted) group means and the others are solved for by
    conjugate gradients. Where units overlap in a long chain, the projections need a number
    of rounds that grows with the square of its length, this only with the length. The
    matrix is never formed: its entries would be small differences of large weights.

    A small residual does not show that the result is close: on a long chain it can hide a
    large error. A result is therefore accepted only if solving again, on what is really left
    of the data, hardly moves it. Otherwise the methods return None.
    """

    def __init__(
        self,
        codes: List[np.ndarray],
        n_groups: List[int],
        weights: Optional[np.ndarray],
        max_iter: int,
        *,
        eliminate: Optional[int] = None,
    ):
        n = len(codes[0])
        w = np.ones(n) if weights is None else np.asarray(weights, dtype=np.float64)
        seen = w > 0
        self._seen = seen
        self.solvable = bool(seen.any())
        if self.solvable:
            w = w[seen]
            self.solvable = bool(w.max() <= _FE_SYSTEM_WEIGHT_RATIO * w.min())
        if not self.solvable:
            return
        self._w = w / w.max()
        first = int(np.argmax(n_groups)) if eliminate is None else eliminate
        rest = [d for d in range(len(codes)) if d != first]
        self._single = len(rest) == 1

        def dummies(d: int) -> Any:
            return sparse.csr_matrix((np.ones(n), (np.arange(n), codes[d])), shape=(n, n_groups[d]))

        self._codes = codes[first][seen]
        self._n_first = n_groups[first]
        rest_all = sparse.hstack([dummies(d) for d in rest]).tocsr()
        self._unseen = (codes[first][~seen], rest_all[~seen])
        self._rest: Any = rest_all[seen]
        self._rest_t: Any = self._rest.T.tocsr()
        # The heaviest row of every level of the first effect.
        order = np.argsort(self._w, kind="stable")
        self._heaviest = np.zeros(self._n_first, dtype=np.intp)
        self._heaviest[self._codes[order]] = order
        self._first_weight = np.bincount(self._codes, weights=self._w, minlength=self._n_first)
        self._first_inverse = _inverse(self._first_weight)
        present = self._first_weight > 0

        # Rows of a first level that sits in one place (a unit seen in one period) say nothing
        # about the other effects.
        links = np.zeros(self._n_first, dtype=bool)
        for d in rest:
            here = codes[d][seen]
            links[self._codes[here != here[self._heaviest[self._codes]]]] = True
        self._link_w = self._w * links[self._codes]
        # Diagonal of the matrix solved with: the weight that links a level to others. Without
        # it, heavy rows that link nothing would hide the light ones that do.
        light = self._link_w.copy()
        light[self._heaviest[present]] = 0
        others = np.bincount(self._codes, weights=light, minlength=self._n_first)[self._codes]
        others += np.where(light > 0, self._w[self._heaviest[self._codes]] - light, 0)
        link_weight = self._rest_t @ (self._link_w * others * self._first_inverse[self._codes])
        self._root = np.sqrt(link_weight)
        self._unit = _inverse(self._root)

        self._rest_weight = self._rest_t @ self._w
        # Shifting all levels of an effect within a part that it and the first one connect
        # changes no fitted value. Labels of those parts, over all levels solved for.
        parts: List[np.ndarray] = []
        for d in rest:
            part = _untreated_graph_components(
                self._codes, codes[d][seen], n_groups[first], n_groups[d]
            )[1]
            parts.append(part + (parts[-1].max() + 1 if parts else 0))
        self._part = np.concatenate(parts)
        # Unconnected blocks of the data have nothing to do with each other: each is scaled,
        # solved and checked on its own, so that large numbers in one hide nothing in another.
        first_block, self._level_block = _untreated_graph_components(
            np.repeat(self._codes, len(rest)), self._rest.indices, self._n_first, len(self._part)
        )
        self._first_block, self._block = first_block, first_block[self._codes]
        self._n_blocks = int(max(first_block.max(), self._level_block.max())) + 1
        self._null = self._redundant([codes[d][seen] for d in rest], [n_groups[d] for d in rest])
        self._cap = max(max_iter, 2 * self._rest.shape[1])

    def _redundant(self, codes: List[np.ndarray], n_groups: List[int]) -> Any:
        """Directions that fit nothing when several effects are solved for, or None.

        Next to the parts of each effect: what two effects have in common within a part that
        they connect (year next to state by year). Returned as a sparse matrix and the
        inverse of its cross products. Not looked for above 1,000 directions.
        """
        if len(codes) == 1:
            return None
        n_levels = len(self._part)
        start = np.cumsum([0] + n_groups)
        directions: List[Any] = []

        def add(entries: np.ndarray, level: np.ndarray, part: np.ndarray) -> None:
            block = sparse.csr_matrix((entries, (level, part)), shape=(n_levels, part.max() + 1))
            length = np.sqrt(np.asarray(block.multiply(block).sum(axis=0)).ravel())
            block = (block @ sparse.diags(_inverse(length))).tocsc()
            directions.append(block[:, length > 0])

        add(self._root, np.arange(n_levels), self._part)
        for a in range(len(codes)):
            for b in range(a + 1, len(codes)):
                if sum(d.shape[1] for d in directions) > 1000:
                    return None
                parts = _untreated_graph_components(codes[a], codes[b], n_groups[a], n_groups[b])
                levels = [start[a] + np.arange(n_groups[a]), start[b] + np.arange(n_groups[b])]
                sign = np.repeat([1.0, -1.0], [n_groups[a], n_groups[b]])
                level, part = np.concatenate(levels), np.concatenate(parts)
                add(sign * self._root[level], level, part)
        null = sparse.hstack(directions).tocsc()
        if null.shape[1] > 1000:
            return None
        cross = (null.T @ null).toarray()
        return null, np.linalg.pinv(cross, rcond=1e-10, hermitian=True)

    def _split(self, z: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Means of ``z`` over the levels of the first effect, and ``z`` net of them.

        Taken relative to the heaviest row: what is left there is tiny next to ``z`` when its
        weight dominates, and would be lost in rounding.
        """
        # 0 for levels without a row
        start = np.where(self._first_weight > 0, z[self._heaviest], 0.0)
        z = z - start[self._codes]
        total = np.bincount(self._codes, weights=self._w * z, minlength=self._n_first)
        means = self._first_inverse * total
        return start + means, z - means[self._codes]

    def _centered(self, effects: np.ndarray, weight: np.ndarray) -> np.ndarray:
        """``effects`` with weighted mean zero in every connected part."""
        total = np.bincount(self._part, weights=weight)
        mean = _inverse(total) * np.bincount(self._part, weights=weight * effects)
        return effects - mean[self._part]

    def _row_sums(self, x: np.ndarray) -> np.ndarray:
        """Totals over the rows of every block."""
        return np.bincount(self._block, weights=x, minlength=self._n_blocks)

    def _row_max(self, x: np.ndarray) -> np.ndarray:
        """Largest absolute value in the rows of every block."""
        largest = np.zeros(self._n_blocks)
        np.maximum.at(largest, self._block, np.abs(x))
        return largest

    def _solve(self, z: np.ndarray, target: Any = None) -> Tuple[np.ndarray, bool]:
        """Conjugate gradients for the effects left in ``z``, which is net of the first one.

        Every block takes its own steps, until its residual is at most ``target`` (one or one per block; None: a
        millionth of its initial one) or its direction fits nothing, which is how redundant
        levels show up. With several effects to solve for, unknown redundant directions grow
        out of rounding; a block then stops at the first direction that fits next to nothing.
        That step is still taken, so that the caller sees how far it moves the result.
        Returns the effects and whether all blocks ended, a first solve at its target.
        """

        def level_sums(x: np.ndarray) -> np.ndarray:
            return np.bincount(self._level_block, weights=x, minlength=self._n_blocks)

        def ratio(a: np.ndarray, b: np.ndarray, where: np.ndarray) -> np.ndarray:
            quotient = np.divide(a, b, out=np.zeros_like(a), where=where)
            return quotient[self._level_block]

        x = np.zeros(self._rest.shape[1])
        # Rounding leaves a little in the directions that fit nothing. No step can remove it,
        # and it would grow with every one.
        left = self._unit**2 * (self._rest_t @ (self._link_w * z))
        left = self._root * self._centered(left, self._root**2)
        if self._null is not None:
            null, cross_inverse = self._null
            for _ in range(2):
                left = left - null @ (cross_inverse @ (null.T @ left))
        size = level_sums(left * left)
        goal = 1e-12 * size if target is None else np.zeros(self._n_blocks) + target**2
        active = size > goal
        direction = left.copy()
        flat = (1e-28, 1e-28) if self._single else (1e-24, 1e-15)
        missed = False
        for _ in range(self._cap):
            if not active.any():
                break
            fitted = self._rest @ (self._unit * direction)
            rows = self._split(fitted)[1]
            curvature = self._row_sums(self._link_w * rows * rows)
            whole = self._row_sums(self._link_w * fitted * fitted)
            active &= curvature > flat[0] * whole
            last = active & (curvature <= flat[1] * whole)
            step = ratio(size, curvature, active)
            x += step * direction
            left -= step * self._unit * (self._rest_t @ (self._link_w * rows))
            previous, size = size, np.where(active, level_sums(left * left), size)
            active &= size > goal
            missed |= target is not None and bool((active & last).any())
            active &= ~last
            direction = np.where(
                active[self._level_block], left + ratio(size, previous, active) * direction, 0.0
            )
        return self._unit * x, not (missed or active.any())

    def remove(self, column: np.ndarray) -> Optional[np.ndarray]:
        """``column`` net of all effects, or None. Zero-weight rows lose the fitted effects."""
        if not self.solvable:
            return None
        column = np.asarray(column, dtype=np.float64)
        z = column[self._seen]
        if not np.isfinite(z).all():
            return None
        first, left = self._split(z)
        # In units of what each block has left in the rows that link levels. The others are
        # done, and neither their values nor those of the raw column may set a scale.
        size = self._row_max((self._link_w > 0) * left)
        size[size < 1e-200] = 0  # its inverse could overflow
        z = left * _inverse(size)[self._block]
        norm = np.sqrt(self._row_sums(self._link_w * z * z))
        z = z * _inverse(norm)[self._block]
        size = size * norm
        moved = np.zeros(self._n_first)
        rest = np.zeros(len(self._part))
        accepted = not size.any()
        if not accepted:
            effects, ended = self._solve(z, _FE_SYSTEM_TOL)
            if not ended:
                return None
            for attempt in range(4):
                if 1e-15 * np.max(np.abs(effects)) > _FE_SYSTEM_COLUMN_LIMIT:
                    return None  # a redundant direction took over and costs the digits
                means, shift = self._split(self._rest @ effects)
                z = self._split(z - shift)[1]
                rest += effects
                moved -= means
                movement = float(np.sqrt(np.max(self._row_sums(self._link_w * shift * shift))))
                accepted = attempt > 0 and ended and movement <= _FE_SYSTEM_COLUMN_LIMIT
                if accepted or attempt == 3:
                    break
                effects, ended = self._solve(z)
        if not accepted:
            return None
        out = column.copy()
        row_size = size[self._block]
        out[self._seen] = np.where(row_size > 0, z * row_size, left)
        first = first + moved * size[self._first_block]
        rest *= size[self._level_block]
        unseen_first, unseen_rest = self._unseen
        out[~self._seen] -= first[unseen_first] + unseen_rest @ rest
        return out

    def effects(self, column: np.ndarray) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        """The effects themselves (two only): the eliminated one and the other, or None.

        Accepted on the effects, in units of the largest value that the first one leaves in
        each block: callers add them up for rows that are not in the data, and small errors in
        the fitted rows accumulate along a chain. The effects of the other one have (weighted)
        mean zero in every block and the eliminated ones carry the level, so that the level of
        one unit costs no other one its digits.
        """
        column = np.asarray(column, dtype=np.float64)
        if not self.solvable or not np.isfinite(column).all():
            return None
        rows = self._rest.indices
        # Only rows that link levels: the others are fitted exactly, whatever their size.
        links = self._link_w > 0
        # Without the unit means, so that a constant in the column costs no digits below.
        whole = self._split(self._split(column)[1])[1]
        size = self._row_max(links * whole)
        size[size < 1e-200] = 0  # its inverse could overflow
        whole = whole * _inverse(size)[self._block]
        norms = np.sqrt(self._row_sums(self._link_w * whole * whole))
        found, ended = self._solve(whole, _FE_SYSTEM_TOL * norms)
        if not ended:
            return None
        found = self._centered(found, self._rest_weight)
        for _ in range(3):
            # Twice: the rounding of a mean has the same sign in all rows of its level, and
            # what it leaves would add up along a chain.
            z = self._split(self._split(whole - found[rows])[1])[1]
            step, ended = self._solve(z)
            step = self._centered(step, self._rest_weight)
            found = found + step
            if ended and np.max(np.abs(step)) <= _FE_SYSTEM_EFFECT_LIMIT:
                found = found * size[self._level_block]
                return self._split(column - found[rows])[0], found
        return None


def _run_map(
    x_cols: List[np.ndarray],
    codes_list: List[np.ndarray],
    n_groups_list: List[int],
    weights: Optional[np.ndarray],
    tol: float,
    max_iter: int,
) -> Tuple[List[np.ndarray], List[int]]:
    """One MAP dispatch: the Rust kernel when available, else the numpy engine.

    The Rust kernel has the same sweep order, accumulation order and
    convergence criterion (rayon-parallel across columns); its None means
    "use the canonical numpy engine".
    """
    result = None
    if HAS_RUST_BACKEND and _rust_demean_map is not None:
        result = _demean_map_rust(x_cols, codes_list, n_groups_list, weights, tol, max_iter)
    if result is None:
        result = _demean_map_numpy(x_cols, codes_list, n_groups_list, weights, tol, max_iter)
    return result


def is_ordered_categorical(column: Any) -> bool:
    """Whether a column declares the order of its labels (``Jan < Feb < Mar``)."""
    dtype = getattr(column, "dtype", None)
    return isinstance(dtype, pd.CategoricalDtype) and bool(dtype.ordered)


def sorted_periods(column: pd.Series) -> List[Any]:
    """The distinct labels of a time column in calendar order.

    An ordered categorical (``Jan < Feb < Mar``) states the order itself; categories without
    rows are left out, and missing labels are refused: rows without a period would
    otherwise drop out unnoticed. Any other column is sorted by value, so names sort
    alphabetically.
    """
    if is_ordered_categorical(column):
        n_missing = int(column.isna().sum())
        if n_missing:
            raise ValueError(
                f"time column '{column.name}' has {n_missing} missing value(s). "
                "Drop or fill these rows first."
            )
        return list(column.cat.remove_unused_categories().cat.categories)
    return sorted(column.unique())


def without_unordered_categories(data: pd.DataFrame, time: str) -> pd.DataFrame:
    """``data`` with the plain labels of ``time`` if it is an unordered categorical.

    pandas sorts a categorical by its categories, in whatever order they are listed. An
    unordered one states no order, so its periods sort by value like those of any column.
    """
    column = data[time]
    if not isinstance(column.dtype, pd.CategoricalDtype) or is_ordered_categorical(column):
        return data
    data = data.copy()
    data[time] = column.astype(object).infer_objects()
    return data


def absorbed_fe_rank(
    data: pd.DataFrame,
    group_vars: List[str],
    *,
    has_intercept_col: bool,
    weights: Optional[np.ndarray] = None,
    lower_bound: bool = False,
) -> int:
    """Degrees of freedom absorbed by a set of fixed-effect dimensions.

    Returns the rank of the absorbed FE dummy space, minus one when the caller's
    design matrix already carries its own intercept column (so the shared
    constant is not counted twice).

    The rank INCLUDING an implicit intercept is::

        one effect:   levels
        two effects:  sum(levels) - C     C = connected components of the bipartite
                                          level graph (Abowd-Creecy-Kramarz)
        more:         an effect contained in another one adds nothing and is dropped;
                      if more than two are left, the rank of their dummies is computed

    So redundant levels count once: on a disconnected panel, for nested effects
    (``["state", "state_year"]``, or a state effect besides unit effects), and for effects
    that overlap without containing each other (``["unit", "state_year", "industry_year"]``).

    With more than two effects left, and more than 2,000 levels in those besides the
    largest within one connected part of the data, the result is an upper bound: ``sum(levels)`` minus the pairwise components
    along the best tree connecting the effects. ``lower_bound=True`` gives the largest
    rank of any two effects instead.

    Parameters
    ----------
    data : DataFrame
        The frame the design is built from. Must be pre-transform: after an
        in-place demean the group columns may hold demeaned floats.
    group_vars : list of str
        Absorbed FE columns.
    has_intercept_col : bool
        True when the caller's ``X`` already contains an intercept column.
    weights : ndarray, optional
        Observation weights. Levels and connectivity are evaluated over
        POSITIVE-weight rows only, per the REGISTRY guarantee that zero-weight
        padding is inference-invariant on the generic HC1/classical paths.
    lower_bound : bool, default False
        For callers that subtract the rank: where it is not computed exactly, err on the
        low side, so that the standard error is never too small because of it.

    Returns
    -------
    int
        Absorbed degrees of freedom for the caller's df adjustment.
    """
    if not group_vars:
        return 0

    codes_list, levels, _ = _factorize_fe_codes(data, group_vars, weights)
    rank = _fe_rank_from_codes(codes_list, levels, lower_bound=lower_bound)
    if rank == 0:
        return 0
    return rank - 1 if has_intercept_col else rank


def absorbed_fe_bound_leaves_no_df(
    data: pd.DataFrame, group_vars: List[str], weights: Optional[np.ndarray], df: int
) -> bool:
    """Whether a residual df is used up only as far as we know, and warn if so.

    Above the level limit :func:`absorbed_fe_rank` is an upper bound, so a non-positive
    ``df`` does not show that the fit is saturated. The normal distribution, the usual
    fallback, would then understate the p-value: callers report NaN inference instead.
    """
    if df > 0 or len(group_vars) < 3:
        return False
    codes_list, levels, _ = _factorize_fe_codes(data, group_vars, weights)
    if sum(levels) == 0 or _fe_rank_exact(codes_list, levels) is not None:
        return False
    warnings.warn(
        f"The absorbed fixed effects {list(group_vars)} have too many levels to count their "
        "degrees of freedom exactly, and the upper bound used instead leaves no residual degrees "
        "of freedom. The t-statistic, p-value and confidence interval will be NaN.",
        UserWarning,
        stacklevel=3,
    )
    return True


def _factorize_fe_codes(
    data: pd.DataFrame,
    group_vars: List[str],
    weights: Optional[np.ndarray],
) -> Tuple[List[np.ndarray], List[int], Optional[np.ndarray]]:
    """Shared factorization for the absorbed-FE helpers.

    Applies the positive-weight row filter (REGISTRY zero-weight-padding
    guarantee), validates against NaN group keys, and returns per-dim
    integer codes with level counts plus the positive-row mask (None when no
    filtering applied) so callers can align companion arrays (cluster ids).
    """
    frame = data
    mask: Optional[np.ndarray] = None
    if weights is not None:
        w = np.asarray(weights, dtype=np.float64)
        if w.shape[0] != len(data):
            raise ValueError(f"weights length ({w.shape[0]}) must match data rows ({len(data)})")
        positive = w > 0
        if not positive.any():
            return [np.empty(0, dtype=np.intp) for _ in group_vars], [0] * len(group_vars), positive
        if not positive.all():
            frame = data.loc[positive]
            mask = positive

    codes_list = []
    for g in group_vars:
        codes = pd.factorize(frame[g].values, sort=False)[0]
        if codes.size and codes.min() < 0:
            # pd.factorize assigns NaN keys code -1; a negative index would
            # otherwise surface as a cryptic sparse-graph error downstream.
            raise ValueError(
                f"Absorbed fixed-effect column '{g}' contains NaN group keys; "
                "drop or impute those rows before fitting."
            )
        codes_list.append(codes)
    levels = [int(c.max()) + 1 if c.size else 0 for c in codes_list]
    return codes_list, levels, mask


def _fe_components(left: np.ndarray, right: np.ndarray, n_left: int, n_right: int) -> int:
    """Connected components of the graph that joins the levels of two effects."""
    from scipy.sparse.csgraph import connected_components

    total = n_left + n_right
    adjacency = sparse.coo_matrix(
        (np.ones(left.shape[0], dtype=np.int8), (left, right + n_left)), shape=(total, total)
    )
    # Weak connectivity of the directed one-way bipartite graph equals
    # undirected connectivity, and skips materializing A + A.T (~2.4x).
    return int(connected_components(adjacency, directed=True, connection="weak")[0])


# The rank of the dummies is an exact question, which a floating-point cut-off cannot
# answer for nearly redundant effects. Elimination modulo a prime never finds too much, and
# too little only if the prime divides certain determinants of the design. Any one of them
# has few prime factors of this size, against some 270,000 primes to draw from. So the larger
# count from two primes is used, drawn with a seed from the data: the result is reproducible,
# and no design is singular for a prime known in advance.
# Below 2 ** 23, sums of 64 products are exact in float64, so BLAS can do the work.
_RANK_BLOCK = 64


def _draw_prime(rng: np.random.Generator) -> int:
    """A random prime between ``2 ** 22`` and ``2 ** 23``."""
    divisors = np.arange(3, 2_897, 2)  # up to the root of 2 ** 23
    while True:
        candidate = 2 * int(rng.integers(2**21, 2**22)) + 1
        if (candidate % divisors).all():
            return candidate


def _mod_prime(a: np.ndarray, prime: int) -> np.ndarray:
    """``a % prime``, much faster. Exact for integers up to ``64 * prime ** 2``:
    the quotient is at least ``1 / prime`` below the next integer, more than its rounding.
    """
    return a - prime * np.floor(a / prime)


def _rank_mod_prime(a: np.ndarray, prime: int) -> int:
    """Rank of a square float64 matrix of integers in ``[0, prime)``. Overwrites it."""
    n = a.shape[0]
    rank = 0
    for start in range(0, n, _RANK_BLOCK):
        stop = min(start + _RANK_BLOCK, n)
        active = a[rank:]
        lower = np.zeros((n - rank, stop - start))
        k = 0
        for j in range(start, stop):
            nonzero = np.flatnonzero(active[k:, j])
            if not len(nonzero):
                continue
            pivot = k + nonzero[0]
            if pivot != k:
                active[[k, pivot], start:] = active[[pivot, k], start:]
                lower[[k, pivot]] = lower[[pivot, k]]
            inverse = pow(int(active[k, j]), -1, prime)
            factor = _mod_prime(active[k + 1 :, j] * inverse, prime)
            lower[k + 1 :, k] = factor
            block = active[k + 1 :, j:stop]
            block[:] = _mod_prime(block - np.outer(factor, active[k, j:stop]), prime)
            k += 1
        # The same row operations on the columns after the block.
        rest = active[:, stop:]
        for i in range(1, k):
            rest[i] = _mod_prime(rest[i] - lower[i, :i] @ rest[:i], prime)
        rest[k:] = _mod_prime(rest[k:] - lower[k:, :k] @ rest[:k], prime)
        rank += k
    return rank


def _fe_rank_exact(codes_list: List[np.ndarray], levels: List[int]) -> Optional[int]:
    """Rank of the FE dummy span including the shared constant.

    None when three or more effects are left after dropping the contained ones and, in one
    connected part of the data, those besides the largest have more than
    ``_DIRECT_PROJECTION_MAX_LEVELS`` levels.
    """
    from scipy.sparse.csgraph import connected_components

    kept: List[int] = []
    components = 0
    for i in sorted(range(len(levels)), key=lambda i: -levels[i]):
        found = [_fe_components(codes_list[j], codes_list[i], levels[j], levels[i]) for j in kept]
        # As many components as levels: every level of i is a union of levels of j.
        if levels[i] not in found:
            kept.append(i)
            components = sum(found)
    if len(kept) <= 2:
        return sum(levels[i] for i in kept) - components

    # One row per distinct combination of levels has the same rank.
    n_effects = len(kept)
    offsets = np.cumsum([0] + [levels[i] for i in kept])
    cells = pd.DataFrame({e: codes_list[i] + offsets[e] for e, i in enumerate(kept)})
    columns = cells.drop_duplicates().to_numpy()
    # Connected parts have separate ranks. In each, the effect with the most levels there
    # is removed by its cell counts, which leaves a matrix over the levels of the others.
    pairs = np.repeat(columns[:, 0], n_effects - 1), columns[:, 1:].ravel()
    graph = sparse.csr_matrix((np.ones(len(pairs[0])), pairs), shape=(offsets[-1], offsets[-1]))
    n_parts, part = connected_components(graph, directed=False)
    effect = np.repeat(np.arange(n_effects), np.diff(offsets))
    counts = np.bincount(part * n_effects + effect, minlength=n_parts * n_effects)
    counts = counts.reshape(n_parts, n_effects)
    first = effect == counts.argmax(axis=1)[part]
    n_first = counts.max(axis=1)
    n_others = counts.sum(axis=1) - n_first
    if n_others.max() > _DIRECT_PROJECTION_MAX_LEVELS:
        return None
    n = len(columns)
    dummies = sparse.csr_matrix(
        (np.ones(n * n_effects, dtype=np.int64), columns.ravel(), np.arange(n + 1) * n_effects),
        shape=(n, offsets[-1]),
    )
    gram = (dummies.T @ dummies).tocsr()
    by_part = np.argsort(part, kind="stable")
    firsts, others = by_part[first[by_part]], by_part[~first[by_part]]
    sizes = gram.diagonal()[firsts]
    cross, gram = gram[others][:, firsts], gram[others][:, others]
    ends = np.cumsum(n_first), np.cumsum(n_others)
    rng = np.random.default_rng(list(hashlib.sha256(columns.tobytes()).digest()))
    ranks = [_fe_rank_modular(cross, gram, sizes, ends, _draw_prime(rng)) for _ in range(2)]
    return len(firsts) + max(ranks)


def _fe_rank_modular(
    cross: Any, gram: Any, sizes: np.ndarray, ends: Tuple[np.ndarray, np.ndarray], prime: int
) -> int:
    """What the other effects add to the rank of the removed one, modulo ``prime``.

    ``ends`` holds the last removed and the last other level of each connected part.
    """
    end_first, end_others = ends
    distinct, position = np.unique(sizes, return_inverse=True)
    if not (distinct % prime).all():  # over four million cells in one level
        return 0
    inverse = np.array([pow(int(v), -1, prime) for v in distinct], dtype=np.int64)[position]
    rank = p = f = o = 0
    while p < len(end_first):
        # As many whole parts as fit in 100 levels, at least one.
        p = max(p + 1, int(np.searchsorted(end_others, o + 100, side="right")))
        f_end, o_end = int(end_first[p - 1]), int(end_others[p - 1])
        x = cross[o:o_end, f:f_end]
        scaled = x @ sparse.diags(inverse[f:f_end], dtype=np.int64)
        scaled.data %= prime
        net = (gram[o:o_end, o:o_end] - scaled @ x.T).toarray() % prime
        rank += _rank_mod_prime(net.astype(np.float64), prime)
        f, o = f_end, o_end
    return rank


def _fe_rank_added(codes_list: List[np.ndarray], levels: List[int], inside: List[int]) -> int:
    """Upper bound on the rank the other effects add to those in ``inside``.

    An effect adds at most its levels minus the components it forms with any one
    effect already there. Taking the largest such number next (Prim's algorithm for a
    maximum spanning tree) gives the smallest total, whatever the order of the effects.
    """
    tree = list(inside)
    todo = [i for i in range(len(levels)) if i not in tree]
    best = {i: 0 for i in todo}
    joined = tree
    added = 0
    while todo:
        for i in todo:
            for j in joined:
                found = _fe_components(codes_list[j], codes_list[i], levels[j], levels[i])
                best[i] = max(best[i], found)
        nearest = max(todo, key=lambda i: best[i])
        added += levels[nearest] - best[nearest]
        todo.remove(nearest)
        joined = [nearest]
    return added


def _fe_rank_from_codes(
    codes_list: List[np.ndarray], levels: List[int], *, lower_bound: bool = False
) -> int:
    """Rank of the FE dummy span INCLUDING the shared constant.

    Exact, except above the level limit of :func:`_fe_rank_exact`. There it is an upper
    bound, or with ``lower_bound`` the largest rank of any two of the effects.
    """
    if sum(levels) == 0:
        return 0
    rank = _fe_rank_exact(codes_list, levels)
    if rank is not None:
        return rank
    if lower_bound:
        return max(
            levels[i]
            + levels[j]
            - _fe_components(codes_list[i], codes_list[j], levels[i], levels[j])
            for i in range(len(levels))
            for j in range(i)
        )
    largest = int(np.argmax(levels))
    return levels[largest] + _fe_rank_added(codes_list, levels, [largest])


def _factorize_cluster_codes(
    cluster_ids: np.ndarray,
    n_rows: int,
    mask: Optional[np.ndarray],
) -> np.ndarray:
    """Factorize the cluster array over the same positive-weight rows."""
    cids = np.asarray(cluster_ids)
    if cids.shape[0] != n_rows:
        raise ValueError(f"cluster_ids length ({cids.shape[0]}) must match data rows ({n_rows})")
    if mask is not None:
        cids = cids[mask]
    ccodes = pd.factorize(cids, sort=False)[0]
    if ccodes.size and ccodes.min() < 0:
        # "missing values" is the established cluster-validation contract
        # phrase (tests match on it); keep it in the message.
        raise ValueError(
            "cluster_ids contain missing values (NaN keys); drop or impute "
            "those rows before fitting."
        )
    return ccodes


def _nested_dims_from_codes(
    group_vars: List[str],
    codes_list: List[np.ndarray],
    levels: List[int],
    ccodes: np.ndarray,
) -> List[str]:
    """Dims whose every level maps to exactly one cluster id (O(n) scatter)."""
    nested = []
    for g, codes, n_levels in zip(group_vars, codes_list, levels):
        if n_levels == 0:
            continue
        lo = np.full(n_levels, np.iinfo(np.int64).max, dtype=np.int64)
        hi = np.full(n_levels, -1, dtype=np.int64)
        np.minimum.at(lo, codes, ccodes)
        np.maximum.at(hi, codes, ccodes)
        present = hi >= 0
        if np.array_equal(lo[present], hi[present]):
            nested.append(g)
    return nested


def cluster_nested_fe_dims(
    data: pd.DataFrame,
    group_vars: List[str],
    cluster_ids: np.ndarray,
    *,
    weights: Optional[np.ndarray] = None,
) -> List[str]:
    """Absorbed FE dims nested in the cluster partition.

    A dim ``g`` is nested iff every level of ``g`` maps to exactly one
    cluster id — the reghdfe/fixest ``ssc(K.fixef = "nested")`` condition
    under which the dim's parameters are dropped from the clustered CR1
    count. Evaluated over POSITIVE-weight rows only, mirroring
    :func:`absorbed_fe_rank`. A coarser cluster (e.g. unit FE clustered by
    state) is nested; a finer or crossing cluster is not.
    """
    if not group_vars:
        return []
    codes_list, levels, mask = _factorize_fe_codes(data, group_vars, weights)
    if sum(levels) == 0:
        return []
    ccodes = _factorize_cluster_codes(cluster_ids, len(data), mask)
    return _nested_dims_from_codes(group_vars, codes_list, levels, ccodes)


def absorbed_fe_cr1_k_increment(
    data: pd.DataFrame,
    group_vars: List[str],
    cluster_ids: np.ndarray,
    *,
    has_intercept_col: bool,
    weights: Optional[np.ndarray] = None,
) -> int:
    """The clustered-CR1 ``k`` increment for absorbed fixed effects.

    Implements the K_reference bracket::

        increment = (0 if has_intercept_col else 1)
                  + rank(all absorbed dims, incl. constant)
                  - max(rank(cluster-nested dims, incl. constant), 1)

    The ``+1`` term is the rank of the ABSORBED constant, so it exists only
    when an FE set is absorbed; with no absorbed dims — or an EMPTY effective
    support (all rows zero-weight) — the increment is 0. The ``max(..., 1)``
    floor is load-bearing for the zero-nested-dim case: with no absorbed dim
    nested in the cluster the conditioning set is the shared constant alone
    (rank 1). Verified against Stata reghdfe 3.2.9 (via jwdid, ~1e-15) and
    R fixest 0.14.2 (~1e-12); see the absorbed-FE degrees-of-freedom Note in
    the Methodology Registry, *TwoWayFixedEffects* section.

    Both ranks are exact, except above the level limit of :func:`absorbed_fe_rank`. There
    the increment is an upper bound on what the other effects add to the nested ones; it
    stays exactly 0 (plus the constant) when every effect is nested.
    """
    if not group_vars:
        return 0
    codes_list, levels, mask = _factorize_fe_codes(data, group_vars, weights)
    if sum(levels) == 0:
        # Empty effective support: nothing absorbed, increment 0 (guarded so
        # the max(..., 1) floor cannot drive the formula to -1).
        return 0
    ccodes = _factorize_cluster_codes(cluster_ids, len(data), mask)
    nested_names = _nested_dims_from_codes(group_vars, codes_list, levels, ccodes)
    constant = 0 if has_intercept_col else 1
    nested = [i for i, g in enumerate(group_vars) if g in nested_names]
    if len(nested) == len(group_vars):
        return constant
    full_rank = _fe_rank_exact(codes_list, levels)
    if full_rank is None:
        if nested:
            return constant + _fe_rank_added(codes_list, levels, nested)
        largest = int(np.argmax(levels))
        added = _fe_rank_added(codes_list, levels, [largest])
        return constant + levels[largest] + added - 1
    nested_rank = _fe_rank_from_codes([codes_list[i] for i in nested], [levels[i] for i in nested])
    return constant + full_rank - max(nested_rank, 1)


def demean_by_groups(
    data: pd.DataFrame,
    variables: List[str],
    group_vars: List[str],
    inplace: bool = False,
    suffix: str = "",
    weights: Optional[np.ndarray] = None,
    max_iter: int = 10_000,
    tol: float = 1e-10,
    *,
    rescaled_pass: bool = False,
    residuals: bool = False,
) -> Tuple[pd.DataFrame, int]:
    """N-way within transformation via the method of alternating projections (MAP).

    Removes ``len(group_vars)`` absorbed fixed-effect dimensions by repeatedly
    demeaning each variable by each group in ``group_vars`` order until the
    iterate stops changing (``max|x - x_old| < tol``) or ``max_iter`` is reached.
    This converges to the exact (W)LS Frisch-Waugh-Lovell residualization onto the
    combined column space of all ``group_vars`` dummies, for both balanced and
    unbalanced panels and for both unweighted and survey-weighted designs (it is
    the algorithm used by R ``fixest`` / ``reghdfe`` / ``lfe``).

    Single-pass sequential demeaning (one sweep) is only the one-iteration
    approximation of this projection; it is exact only when the FE subspaces are
    orthogonal (balanced fully-crossed panels). For ``len(group_vars) == 1`` the
    projection is exact in one pass, so this delegates to :func:`demean_by_group`
    (byte-identical to the prior one-way behavior).

    Parameters
    ----------
    data : pd.DataFrame
        DataFrame containing the variables to demean.
    variables : list of str
        Column names to demean.
    group_vars : list of str
        Grouping (fixed-effect) columns to absorb. Must be non-empty.
    inplace : bool, default False
        If True, writes the demeaned values onto ``data`` (the caller must own it)
        and returns it. If False, attaches them as a consolidated block via
        ``pd.concat`` and returns a new frame (the input is not mutated).
    suffix : str, default ""
        Demeaned column naming. Empty overwrites the source columns; a non-empty
        suffix writes to ``f"{var}{suffix}"`` columns (originals preserved).
    weights : np.ndarray, optional
        Observation weights. When provided, uses weighted group means
        ``sum(w*x)/sum(w)`` per group and converges to the WLS-FWL residual.
    max_iter : int, default 10_000
        Maximum number of alternating-projection iterations per variable
        (matching the R ``fixest`` ``fixef.iter`` / ``pyfixest``
        ``fixef_maxiter`` defaults; correlated FE incidence can genuinely
        require hundreds of iterations). If any finite column runs out of them,
        :class:`_FixedEffectSystem` finishes all columns of the call, unless
        nonzero values of one differ by a factor of more than 1e9. Emits a
        single ``UserWarning`` per call listing any variable that neither
        brings to the projection; it keeps the last iterate.
    tol : float, default 1e-10
        Convergence tolerance on the max absolute change across the iterate.
    rescaled_pass : bool, default False
        Keyword-only. For ``len(group_vars) >= 2``, repeat the projections on
        the first-pass residuals rescaled to size 1 (each column divided by
        its max absolute value over the positive-weight rows), to a tolerance
        of 1e-12, and rebuild each column as the first-pass residual plus its
        size times the change made by the second pass. ``tol`` is absolute,
        so with one pass the result depends on a column's units and level: a
        small covariate stops far from the projection, which can hide that it
        is tied to the treatment or move the estimate. The second pass makes
        the stop relative to each column's size; it still bounds the last
        step, not the distance to the projection. Zero-weight rows enter the
        second pass as 0, so they are never divided and are demeaned with the
        group means of the positive-weight rows, as with one pass. When the
        second pass runs, only its convergence counts, for the warning and
        for the solver that takes over after ``max_iter``. Without positive
        weights it is skipped. A single grouping variable is exact in one pass
        and ignores this flag.
    residuals : bool, default False
        Keyword-only. The columns come from a fit whose own columns were
        demeaned before: tiny values are rounding, not data, and do not keep
        :class:`_FixedEffectSystem` from finishing them.

    Returns
    -------
    data : pd.DataFrame
        DataFrame with demeaned variables.
    n_effects : int
        Raw level count ``sum_d (nunique_d - 1)`` over ``group_vars``.
        **NOT a valid degrees-of-freedom adjustment**: it over-counts the
        absorbed dummy-space rank on disconnected or nested/hierarchical
        dimensions and counts levels carried only by zero-weight rows. No
        library caller consumes it as df any more — for df adjustments use
        :func:`absorbed_fe_rank`, which computes the component-aware rank
        over positive-weight rows.

    Raises
    ------
    ValueError
        If ``group_vars`` is empty, or if any absorbed group column contains
        NaN (checked for every ``len(group_vars)``, one-way included) —
        pandas groupby silently drops NaN keys and ``pd.factorize`` codes
        them ``-1``, which would silently mis-index the group means, so
        missing group keys must be dropped or imputed by the caller.

    Notes
    -----
    For ``len(group_vars) >= 2`` each dimension is factorized once and the MAP
    sweeps compute group means via ``np.bincount`` (two O(n) passes per
    dimension). Plain bincount summation is not compensated the way pandas'
    grouped mean is, so results agree with a pandas ``groupby`` implementation
    to ~1e-10 order (drift compounds across iterations), not bit-for-bit. See
    ``docs/methodology/REGISTRY.md`` "Absorbed Fixed Effects with Survey
    Weights".

    Examples
    --------
    >>> df, n_fe = demean_by_groups(df, ['y', 'x'], ['unit', 'period'])
    """
    if not group_vars:
        raise ValueError("demean_by_groups requires at least one grouping variable.")

    # NaN group keys are rejected for EVERY N (one-way included): pandas
    # groupby silently drops NaN keys (NaN-poisoning the affected rows
    # unweighted, passing them through un-demeaned weighted) and
    # pd.factorize codes them -1, which would mis-index the last group's
    # mean in the bincount sweeps below.
    for g in group_vars:
        if pd.isna(data[g].values).any():
            raise ValueError(
                f"demean_by_groups: absorbed group column '{g}' contains NaN. "
                "Drop or impute missing group keys before absorbing this "
                "dimension."
            )

    # One dimension: the within projection is exact in a single pass. Delegate so
    # the one-way callers stay byte-identical to demean_by_group (for valid,
    # NaN-free group keys).
    if len(group_vars) == 1:
        return demean_by_group(
            data,
            variables,
            group_vars[0],
            inplace=inplace,
            suffix=suffix,
            weights=weights,
        )

    # N >= 2: method of alternating projections. Per-variable independent
    # convergence (outer loop = variable, inner = iterations), same sweep order
    # over group_vars as within_transform's historical unit-then-time loop.
    #
    # Each absorbed dimension is factorized ONCE; every MAP sweep is then two
    # O(n) passes (np.bincount group-sum + fancy-index gather) with no group
    # re-hashing — pandas groupby.transform rebuilt its hash table on every
    # (iteration x variable x dimension) call. Same precompute pattern as
    # survey._PsuScaffolding. Bincount accumulation is not compensated the way
    # pandas' grouped mean is: results agree with the prior implementation to
    # ~1e-10 order, not bit-for-bit (see REGISTRY "Absorbed Fixed Effects").
    target_cols = [var if not suffix else f"{var}{suffix}" for var in variables]
    codes_list: List[np.ndarray] = []
    n_groups_list: List[int] = []
    for g in group_vars:
        # NaN keys already rejected above, so codes are all >= 0 here.
        codes, uniques = pd.factorize(data[g].values, sort=False)
        codes_list.append(codes.astype(np.intp, copy=False))
        n_groups_list.append(len(uniques))
    n_effects = sum(n_g - 1 for n_g in n_groups_list)

    x_cols = [data[var].values for var in variables]
    demeaned_values, _iters = _run_map(x_cols, codes_list, n_groups_list, weights, tol, max_iter)

    # Second pass on columns of size 1 (see ``rescaled_pass``). Skipped when no
    # row has positive weight: the first pass then warns as without it.
    seen = None if weights is None else np.asarray(weights, dtype=np.float64) > 0
    if rescaled_pass and demeaned_values and (seen is None or bool(seen.any())):
        # In blocks of columns, updated in place, so that the scaled and refined
        # copies of only one block are held at a time. Columns are independent:
        # the block width changes no value. Both engines return fresh float64
        # arrays, so the update cannot reach the caller's data.
        width = _resolve_demean_chunk_cols() or max(8, os.cpu_count() or 1)
        iters_2: List[int] = []
        for start in range(0, len(demeaned_values), width):
            block = demeaned_values[start : start + width]
            scales: List[float] = []
            scaled: List[np.ndarray] = []
            for v in block:
                on_seen = v if seen is None else v[seen]
                size = float(np.max(np.abs(on_seen))) if on_seen.size else 0.0
                size = size if size > 0 and np.isfinite(size) else 1.0
                if seen is None:
                    z = v / size
                else:
                    # Zero-weight rows are never divided: a large value there
                    # cannot overflow, and they do not move the group means.
                    z = np.zeros_like(v)
                    z[seen] = v[seen] / size
                scales.append(size)
                scaled.append(z)
            refined, iters_block = _run_map(
                scaled, codes_list, n_groups_list, weights, _RESCALED_TOL, max_iter
            )
            iters_2.extend(iters_block)
            # The projection is linear: the first-pass residual plus what the
            # second pass removed, in the column's units, for every row.
            for v, size, r, z in zip(block, scales, refined, scaled):
                v += size * (r - z)
        iters_last, label, tol_last = iters_2, ", rescaled pass", _RESCALED_TOL
    else:
        iters_last, label, tol_last = _iters, "", tol

    unfinished = [it < 0 for it in iters_last]
    gave_up = any(unfinished)
    # Scanned only when needed: most calls converge.
    finite = [gave_up and bool(np.isfinite(x).all()) for x in demeaned_values]
    if any(late and ok for late, ok in zip(unfinished, finite)) and (
        residuals or all(_similar_in_size(x0, weights) for x0, ok in zip(x_cols, finite) if ok)
    ):
        # All columns, not only the late ones: ``tol`` is absolute, so a column in small
        # units can count as converged while it is as far off as they are.
        system = _FixedEffectSystem(codes_list, n_groups_list, weights, max_iter)
        # Weights that rule the solver out say nothing about the columns that converged.
        for j in range(len(demeaned_values)) if system.solvable else ():
            finished = system.remove(x_cols[j]) if finite[j] else None
            unfinished[j] = finished is None
            if finished is not None:
                demeaned_values[j] = finished
    if any(unfinished):
        names = [v for v, late in zip(variables, unfinished) if late]
        warn_if_not_converged(
            False,
            f"demean_by_groups alternating projection{label} (variables: {names})",
            max_iter,
            tol_last,
        )

    if inplace:
        for col, vals in zip(target_cols, demeaned_values):
            data[col] = vals
        return data, n_effects

    # Non-inplace: attach the demeaned columns as a single consolidated block via
    # pd.concat (no defensive copy — the demean above is read-only). Mirrors the
    # within_transform attach contract: a colliding target name (suffix="" or a
    # re-demean) is dropped first so concat replaces rather than duplicates.
    new_block = pd.DataFrame(dict(zip(target_cols, demeaned_values)), index=data.index)
    collisions = [c for c in target_cols if c in data.columns]
    if collisions:
        data = data.drop(columns=collisions)
    return pd.concat([data, new_block], axis=1), n_effects


def _untreated_graph_components(
    unit_codes: np.ndarray, time_codes: np.ndarray, n_units: int, n_times: int
) -> Tuple[np.ndarray, np.ndarray]:
    """Component labels of units and of periods in the graph whose edges are the given rows."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    n_nodes = n_units + n_times
    graph = coo_matrix(
        (np.ones(len(unit_codes)), (unit_codes, n_units + time_codes)), shape=(n_nodes, n_nodes)
    )
    labels = connected_components(graph, directed=False)[1]
    return labels[:n_units], labels[n_units:]


def _linked_through_untreated(
    unit_vals: np.ndarray,
    time_vals: np.ndarray,
    untreated: np.ndarray,
    weights: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Per row: do untreated rows link the row's unit to its period?

    The untreated rows identify ``alpha_i + beta_t`` only when unit ``i`` and
    period ``t`` are in the same connected component of the graph that joins
    each unit to the periods where it is untreated. Across components the sum
    carries an arbitrary constant. Zero-weight rows do not link, as in
    :func:`_iterative_fe_solve`. Being linked is necessary with or without
    covariates.

    All arguments cover the same rows; returns a boolean array of that length.
    """
    unit_codes, units = pd.factorize(unit_vals)
    time_codes, times = pd.factorize(time_vals)
    edge = np.asarray(untreated, dtype=bool)
    if weights is not None:
        edge = edge & (np.asarray(weights, dtype=np.float64) > 0)
    unit_comp, time_comp = _untreated_graph_components(
        unit_codes[edge], time_codes[edge], len(units), len(times)
    )
    return unit_comp[unit_codes] == time_comp[time_codes]


def _identified_fe_levels(
    unit_codes: np.ndarray, time_codes: np.ndarray, n_units: int, n_times: int
) -> Tuple[np.ndarray, np.ndarray]:
    """Unit and period dummies that give the untreated two-way design full rank.

    ``unit_codes`` / ``time_codes`` are those of the untreated rows with
    positive weight. Returns ``(keep_units, keep_times)``: False for a level
    with no such row, and for the first period of each connected component,
    whose effect the component's unit effects absorb. With no rows at all,
    every level but the first period is kept.
    """
    keep_units = np.ones(n_units, dtype=bool)
    keep_times = np.ones(n_times, dtype=bool)
    keep_times[:1] = False
    if len(unit_codes) == 0:
        return keep_units, keep_times
    keep_units[:] = np.bincount(unit_codes, minlength=n_units) > 0
    keep_times[:] = np.bincount(time_codes, minlength=n_times) > 0
    _, time_comp = _untreated_graph_components(unit_codes, time_codes, n_units, n_times)
    observed = np.flatnonzero(keep_times)
    _, first = np.unique(time_comp[observed], return_index=True)
    keep_times[observed[first]] = False
    return keep_units, keep_times


def _covariates_net_of_effects(
    X: np.ndarray,
    unit_codes: np.ndarray,
    time_codes: np.ndarray,
    n_units: int,
    n_times: int,
    base: np.ndarray,
    weights: Optional[np.ndarray] = None,
    *,
    method_name: str,
) -> np.ndarray:
    """Covariates for a variance design that also holds the unit and period dummies.

    The normal equations of that design square the level of a covariate, so they lose a
    variation far below it. Here each column gives up its unit and period effects, estimated on
    the rows ``base`` (untreated, with positive weight) and subtracted from all rows, and is then
    divided by its largest value there. The dummies span what is subtracted, so the fitted
    values stay the same for every row whose unit and period ``base`` links, whatever the
    precision of the effects.

    ``X``, the codes, ``base`` and ``weights`` cover the same rows.
    """
    X = np.array(X, dtype=np.float64)
    if not base.any():
        return X
    unit, time = unit_codes[base], time_codes[base]
    w = None if weights is None else np.asarray(weights, dtype=np.float64)[base]
    counts = np.maximum(np.bincount(unit, minlength=n_units), 1)
    for k in range(X.shape[1]):
        x = (
            X[:, k]
            - (np.bincount(unit, weights=X[base, k], minlength=n_units) / counts)[unit_codes]
        )
        size = np.abs(x[base]).max()
        if size > 0:  # the solver's tolerance is absolute
            x = x / size
            effects = _iterative_fe_solve(
                x[base], unit, time, n_units, n_times, weights=w, method_name=method_name
            )
            # NaN: a unit or period without such a row, which has no dummy either.
            alpha, beta = (np.nan_to_num(e, nan=0.0) for e in effects)
            x = x - (alpha[unit_codes] + beta[time_codes])
            size = np.abs(x[base]).max()
        X[:, k] = x / size if size > 0 else x
    return X


def _unlinked_cells_message(
    unit_vals: np.ndarray,
    time_vals: np.ndarray,
    unlinked: np.ndarray,
    missing_units: Iterable[Any],
    missing_periods: Iterable[Any],
) -> Optional[str]:
    """Rank-condition message part for treated rows (``unlinked``) that the
    missing-unit and missing-period parts do not already cover; None if none."""
    rest = (
        unlinked
        & ~pd.Series(unit_vals).isin(list(missing_units)).to_numpy()
        & ~pd.Series(time_vals).isin(list(missing_periods)).to_numpy()
    )
    if not rest.any():
        return None
    units = sorted(pd.Series(unit_vals[rest]).unique().tolist())
    return (
        f"{int(rest.sum())} treated observation(s) of {len(units)} unit(s) are in periods "
        f"that untreated observations do not link to their unit (units: {units[:5]}"
        f"{'...' if len(units) > 5 else ''})"
    )


def _warn_replicates_lost_cells(
    n_lost: int, rows: List[str], n_lost_rows: np.ndarray, resolved_survey: Any
) -> None:
    """Warn about replicates that could not impute cells the estimates use.

    ``n_lost`` replicates averaged fewer treated cells than the estimate.
    ``n_lost_rows`` counts, for each of the labelled ``rows``, the replicates
    that had no observation left to average; those rows have a NaN standard error.
    """
    emptied = [
        f"{row} ({int(n)} of {resolved_survey.n_replicates})"
        for row, n in zip(rows, n_lost_rows)
        if n
    ]
    if emptied:
        warnings.warn(
            "Some replicates have no observation from which to estimate: "
            f"{', '.join(emptied)}. The standard error is not estimable and is NaN. "
            "A replicate uses a treated observation only if the untreated observations it "
            "keeps link it and are known to cover its covariates.",
            UserWarning,
            stacklevel=3,
        )
    if n_lost:
        warnings.warn(
            f"{n_lost} of {resolved_survey.n_replicates} replicates could not impute some "
            "treated observations that the estimate uses, because the untreated "
            "observations they keep do not link them or do not cover their covariates. "
            "Those replicates average the "
            "remaining treated observations, so the standard error can be too small or "
            "too large.",
            UserWarning,
            stacklevel=3,
        )


def _iterative_fe_solve(
    y: np.ndarray,
    unit_codes: np.ndarray,
    time_codes: np.ndarray,
    n_units: int,
    n_times: int,
    weights: Optional[np.ndarray] = None,
    max_iter: int = 10_000,
    tol: float = 1e-10,
    *,
    method_name: str,
) -> Tuple[np.ndarray, np.ndarray]:
    """Two-way Gauss-Seidel FE solver on integer-coded factors via bincount.

    Estimates ``y = alpha_i + beta_t + u`` by alternating projections
    (beta from ``y - alpha``, alpha from ``y - beta_new``), the same
    recursion as the historical per-estimator pandas loops in ImputationDiD
    and TwoStageDiD but with each factor coded once and each sweep two O(n)
    ``np.bincount`` passes (same engine family as ``_demean_map_numpy``;
    same accumulation-order caveat vs pandas' compensated grouped mean, see
    REGISTRY "Absorbed Fixed Effects"). SpilloverDiD's
    ``_iterative_fe_subset`` is a thin wrapper over this function (its
    Omega_0-specific gates stay local; the recursion lives here).

    Zero-weight convention (per the SpilloverDiD REGISTRY contract, whose
    ``_iterative_fe_subset`` wrapper routes through here): rows with ``weights == 0`` are
    outside the WLS estimating sample, so any unit/period whose rows ALL
    carry zero weight has no identifying contribution and surfaces as
    ``NaN`` FE — never a silent finite ``0.0``. The iteration itself runs
    on the positive-weight subset, which also keeps a zero-total-weight
    group from NaN-poisoning the convergence check (the historical pandas
    loops divided 0/0 there and could never converge).

    Parameters
    ----------
    y : ndarray of shape (n,)
        Outcome values (float64).
    unit_codes, time_codes : ndarray of shape (n,)
        Non-negative integer factor codes (``pd.factorize`` output).
    n_units, n_times : int
        Number of factor levels (lengths of the factorize uniques).
    weights : ndarray of shape (n,), optional
        Survey weights; weighted group means ``sum(w*x)/sum(w)``.
    max_iter, tol : convergence budget. The iteration ends when no effect moves by more than
        ``tol``, or by less where the outcome is small: ``1e-13`` of its largest deviation
        from a unit mean, but not less than what rounding of ``y`` allows. When the budget is
        exhausted, :class:`_FixedEffectSystem` computes the effects (period effects average
        zero), unless nonzero outcomes differ by a factor of more than 1e9. If that gives up
        too, warns via ``warn_if_not_converged`` (labelled ``method_name``). Coming to within
        ``tol`` is no reason to be silent: across a weak link, effects move slowly to the end.
    method_name : str
        Caller label for the non-convergence warning (keyword-only).

    Returns
    -------
    unit_fe_arr : ndarray of shape (n_units,)
        Unit FE indexed by code; NaN for codes absent from the
        (positive-weight) estimating sample.
    time_fe_arr : ndarray of shape (n_times,)
        Time FE indexed by code; NaN likewise.
    """
    if weights is not None:
        w_arr = np.asarray(weights, dtype=np.float64)
        keep = w_arr > 0
        y_sub = y[keep]
        unit_sub = unit_codes[keep]
        time_sub = time_codes[keep]
        w_sub: Optional[np.ndarray] = w_arr[keep]
    else:
        y_sub = y
        unit_sub = unit_codes
        time_sub = time_codes
        w_sub = None

    # Per-group denominators are invariant across iterations.
    if w_sub is None:
        unit_denoms = np.bincount(unit_sub, minlength=n_units).astype(np.float64)
        time_denoms = np.bincount(time_sub, minlength=n_times).astype(np.float64)
    else:
        unit_denoms = np.bincount(unit_sub, weights=w_sub, minlength=n_units)
        time_denoms = np.bincount(time_sub, weights=w_sub, minlength=n_times)
    unit_seen = unit_denoms > 0
    time_seen = time_denoms > 0
    unit_safe = np.maximum(unit_denoms, 1e-300)
    time_safe = np.maximum(time_denoms, 1e-300)

    # ``tol`` alone would be coarse for an outcome in small units. It can only become stricter:
    # a bound relative to ``y`` itself would be looser at a high level.
    wx = y_sub if w_sub is None else w_sub * y_sub
    unit_means = np.bincount(unit_sub, weights=wx, minlength=n_units) / unit_safe
    variation = float(np.max(np.abs(y_sub - unit_means[unit_sub]), initial=0.0))
    strict_tol = tol
    if np.isfinite(variation):
        rounding = 4 * float(np.finfo(np.float64).eps) * float(np.max(np.abs(y_sub), initial=0.0))
        strict_tol = min(tol, max(1e-13 * variation, rounding))

    alpha = np.zeros(n_units)
    beta = np.zeros(n_times)
    converged = False
    for _ in range(max_iter):
        resid = y_sub - alpha[unit_sub]
        wx = resid if w_sub is None else w_sub * resid
        beta_new = np.where(
            time_seen, np.bincount(time_sub, weights=wx, minlength=n_times) / time_safe, 0.0
        )

        resid = y_sub - beta_new[time_sub]
        wx = resid if w_sub is None else w_sub * resid
        alpha_new = np.where(
            unit_seen, np.bincount(unit_sub, weights=wx, minlength=n_units) / unit_safe, 0.0
        )

        max_change = max(
            float(np.max(np.abs(alpha_new - alpha))),
            float(np.max(np.abs(beta_new - beta))),
        )
        alpha = alpha_new
        beta = beta_new
        if max_change <= strict_tol:
            converged = True
            break
    if not converged and np.isfinite(y_sub).all() and _similar_in_size(y_sub, None):
        # Units are eliminated whatever the number of periods. Only sums of the two effects
        # are identified: here the units carry the level, in the iteration the periods.
        found = _FixedEffectSystem(
            [unit_sub, time_sub], [n_units, n_times], w_sub, max_iter, eliminate=0
        ).effects(y_sub)
        if found is not None:
            alpha, beta = found
            converged = True
    warn_if_not_converged(converged, method_name, max_iter, strict_tol)

    unit_fe_arr = np.where(unit_seen, alpha, np.nan)
    time_fe_arr = np.where(time_seen, beta, np.nan)
    return unit_fe_arr, time_fe_arr


class _PreNorm(NamedTuple):
    """Norms of a regressor before demeaning (:func:`pre_demean_norms`)."""

    centered: float
    raw: float


def pre_demean_norms(
    data: pd.DataFrame,
    regressors: List[str],
    weights: Optional[np.ndarray] = None,
    *,
    centered: Collection[str] = (),
) -> Dict[str, _PreNorm]:
    """L2 norms of regressor columns BEFORE demeaning, for
    :func:`snap_absorbed_regressors` (capture before an in-place demean
    overwrites the source values).

    When ``weights`` is given, norms are ``||sqrt(w) * x||`` — the same
    effective-sample scaling ``solve_ols`` applies in WLS, so the snap
    decision is made on the sample the solver actually sees (zero-weight
    domain rows, which the weighted demean leaves inert by design, must not
    mask a regressor that is FE-spanned on the positive-weight sample).

    Each value is a ``_PreNorm(centered, raw)``: ``raw`` is the norm above;
    ``centered`` is the same norm of ``x`` minus its (weighted) mean over the
    positive-weight rows. It is computed only for the columns named in
    ``centered`` (those that will be in ``centered_floor``); for the others, and
    for a column constant on those rows, ``centered = raw``. With no positive
    weight both are 0.
    """
    sw = None if weights is None else np.sqrt(np.asarray(weights, dtype=np.float64))
    pos = w_pos = None
    if weights is not None and centered:
        pos = np.asarray(weights, dtype=np.float64) > 0
        w_pos = np.asarray(weights, dtype=np.float64)[pos]
    out: Dict[str, _PreNorm] = {}
    for v in regressors:
        x = data[v].to_numpy(dtype=np.float64)
        raw = float(np.linalg.norm(x if sw is None else sw * x))
        if v not in centered:
            out[v] = _PreNorm(centered=raw, raw=raw)
            continue
        on_pos = x if pos is None else x[pos]
        if on_pos.size == 0:
            out[v] = _PreNorm(centered=0.0, raw=raw)
            continue
        if np.ptp(on_pos) == 0:
            out[v] = _PreNorm(centered=raw, raw=raw)
            continue
        if w_pos is None:
            mean = float(np.mean(x))
        else:
            mean = float(np.sum(w_pos * on_pos) / np.sum(w_pos))
        dev = x - mean
        out[v] = _PreNorm(centered=float(np.linalg.norm(dev if sw is None else sw * dev)), raw=raw)
    return out


def _fe_span_residual_norm(
    x_eff: np.ndarray,
    group_codes: List[np.ndarray],
    n_groups: List[int],
    sqrt_w: Optional[np.ndarray],
) -> float:
    """Exact residual norm of an (effective-sample) column projected onto the
    absorbed-FE span, via sparse LSMR.

    The MAP demean's per-iteration stopping rule bounds the last STEP, not the
    distance to the limit, so a truncated iterate of an exactly-spanned column
    can carry a structured residual orders of magnitude above the convergence
    tolerance (slow-convergence regimes: unbalanced, correlated FE incidence).
    A Krylov solve on the sparse FE incidence decides span membership exactly
    (up to fp), and because ``x_eff`` is the ALREADY-DEMEANED column (nearly
    orthogonal to the span), LSMR converges in a handful of iterations.

    Returns the achieved residual norm ``||x_eff - A @ sol||`` — an upper
    bound on the true projection residual, so an unconverged LSMR errs toward
    KEEPING the column (the pre-guard status quo), never toward over-snapping.
    """
    from scipy.sparse import csr_matrix, hstack
    from scipy.sparse.linalg import lsmr

    n = x_eff.shape[0]
    rows = np.arange(n)
    ones = np.ones(n) if sqrt_w is None else sqrt_w
    blocks = [
        csr_matrix((ones, (rows, codes)), shape=(n, n_g))
        for codes, n_g in zip(group_codes, n_groups)
    ]
    a_mat = hstack(blocks, format="csr")
    sol = lsmr(a_mat, x_eff, atol=1e-13, btol=1e-13)[0]
    return float(np.linalg.norm(x_eff - a_mat @ sol))


def snap_absorbed_regressors(
    demeaned: pd.DataFrame,
    regressors: List[str],
    pre_norms: Mapping[str, Union[_PreNorm, float]],
    absorbed_desc: str,
    group_vars: List[str],
    rank_deficient_action: str = "warn",
    suffix: str = "",
    display_names: Optional[Dict[str, str]] = None,
    rel_tol: float = 1e-10,
    weights: Optional[np.ndarray] = None,
    screen_tol: float = 1e-3,
    stacklevel: int = 3,
    *,
    centered_floor: Collection[str] = (),
) -> List[str]:
    """Zero out regressors that were absorbed (spanned) by the fixed effects.

    A regressor lying exactly in the span of the absorbed FE dummies demeans
    to numerical junk rather than exact zero. Such a column must not reach the
    solver: column equilibration re-inflates it to unit norm, it passes the
    rank check as linearly independent, and its arbitrary direction perturbs
    the OTHER coefficients (measured up to ~3e-3 on ATT with a garbage
    ~1e14-scale coefficient reported for the spanned column itself). Snapping
    it to exact zero makes the downstream rank-deficiency handling drop it
    deterministically (coefficient NaN) — the documented contract for
    FE-collinear regressors. See ``docs/methodology/REGISTRY.md`` "Absorbed
    Fixed Effects".

    Detection is TWO-STAGE, because MAP truncation bounds the last iteration
    step, not the distance to the limit — a spanned column in a
    slow-convergence regime (unbalanced, correlated FE incidence) can stop
    with a structured residual far above ``rel_tol``:

    1. fast path: relative demeaned norm ``<= rel_tol`` snaps immediately
       (covers exactly-converged spanned columns);
    2. candidates with relative norm in ``(rel_tol, screen_tol]`` get an
       exact span-membership confirmation via sparse LSMR on the FE incidence
       (:func:`_fe_span_residual_norm`) and snap iff the true projection
       residual is ``<= rel_tol`` — genuinely identified low-within-variation
       regressors keep their (real) residual and are left untouched.

    Parameters
    ----------
    demeaned : pd.DataFrame
        Frame holding the demeaned columns AND the ``group_vars`` columns
        (modified in place).
    regressors : list of str
        SOURCE names of the regressors (never the outcome — an outcome spanned
        by the FEs is a zero-residual-variance situation, not a collinearity).
    pre_norms : mapping
        Pre-demean norms per source name (:func:`pre_demean_norms`). A bare
        float is taken as both the centered and the raw norm.
    absorbed_desc : str
        Human description of the absorbed dimensions, for the warning.
    group_vars : list of str
        The absorbed FE columns (present in ``demeaned``), needed to build
        the sparse incidence for the stage-2 confirmation.
    rank_deficient_action : str, default "warn"
        The owning estimator's contract: ``"warn"`` emits the cause-specific
        ``UserWarning`` here; ``"silent"`` and ``"error"`` defer entirely to
        the downstream rank machinery (silent drop / raise respectively).
    suffix : str, default ""
        Demeaned column naming (``f"{var}{suffix}"``).
    display_names : dict, optional
        Source name -> user-facing name for the warning message.
    rel_tol : float, default 1e-10
        Snap threshold on the (confirmed) relative projection residual.
    weights : np.ndarray, optional
        WLS observation weights. When given, BOTH norms must be
        ``sqrt(w)``-weighted (pass the same weights to
        :func:`pre_demean_norms`) so the snap decision matches the effective
        sample ``solve_ols`` sees — zero-weight rows, which the weighted
        demean leaves inert by design, must not mask an FE-spanned regressor
        on the positive-weight sample.
    screen_tol : float, default 1e-3
        Stage-2 screening bound. Spanned columns whose MAP truncation
        residual exceeds this are outside the guard — but at that point the
        demeaning of every other column is equally unconverged and the
        non-convergence warning contract applies.
    centered_floor : collection of str, default ()
        Keyword-only. Source names judged against the CENTERED norm with a
        rounding floor. For these columns the (weighted) demeaned norm is
        snapped when it is ``<= max(rel_tol * centered, 16 * eps * raw)``,
        where ``centered`` is the weighted norm of the column minus its
        weighted mean and ``raw`` the weighted norm of the column itself
        (:func:`pre_demean_norms`), and the stage-2 screen uses
        ``screen_tol * centered``. A large level then does not make real
        variation look like rounding, while variation within 16 machine
        epsilons of the raw norm (what rounding a large level leaves behind)
        still counts as absorbed. Every other column keeps the rule above,
        relative to ``raw``.

    Returns
    -------
    list of str
        Source names of the snapped regressors (empty if none).
    """
    sw = None if weights is None else np.sqrt(np.asarray(weights, dtype=np.float64))
    snapped: List[str] = []
    span_cache: Optional[Tuple[List[np.ndarray], List[int]]] = None
    floored = set(centered_floor)
    eps = float(np.finfo(np.float64).eps)
    for var in regressors:
        norms = pre_norms.get(var, 0.0)
        if isinstance(norms, _PreNorm):
            raw, centered = norms.raw, norms.centered
        else:
            raw = centered = float(norms)
        pre = raw
        if pre <= 0.0:
            continue  # all-zero input column: rank handling covers it as-is
        if var in floored:
            threshold = max(rel_tol * centered, 16 * eps * raw)
            screen = screen_tol * centered
        else:
            threshold = rel_tol * pre
            screen = screen_tol * pre
        col = f"{var}{suffix}" if suffix else var
        vals = demeaned[col].to_numpy(dtype=np.float64)
        eff = vals if sw is None else sw * vals
        eff_norm = float(np.linalg.norm(eff))
        if eff_norm <= threshold:
            demeaned[col] = np.zeros(len(vals), dtype=np.float64)
            snapped.append(var)
            continue
        if eff_norm <= screen:
            # Stage 2: MAP truncation may mask an exactly-spanned column;
            # confirm with an exact projection on the FE incidence.
            if span_cache is None:
                codes_l: List[np.ndarray] = []
                sizes_l: List[int] = []
                for g in group_vars:
                    codes_g, uniques_g = pd.factorize(demeaned[g].values, sort=False)
                    codes_l.append(codes_g.astype(np.intp, copy=False))
                    sizes_l.append(len(uniques_g))
                span_cache = (codes_l, sizes_l)
            resid = _fe_span_residual_norm(eff, span_cache[0], span_cache[1], sw)
            if resid <= threshold:
                demeaned[col] = np.zeros(len(vals), dtype=np.float64)
                snapped.append(var)
    if snapped and rank_deficient_action == "warn":
        shown = [display_names.get(v, v) if display_names else v for v in snapped]
        rules = []
        if any(v not in floored for v in snapped):
            rules.append(f"relative projection residual <= {rel_tol:g}")
        if any(v in floored for v in snapped):
            shown_floored = [
                display_names.get(v, v) if display_names else v for v in snapped if v in floored
            ]
            rules.append(
                f"for {shown_floored}: projection residual <= the larger of {rel_tol:g} "
                "of the norm of the column minus its mean and 16 machine epsilons of "
                "the norm of the column"
            )
        warnings.warn(
            f"Regressor(s) {shown} are collinear with the absorbed fixed "
            f"effects ({absorbed_desc}): their within-transformed values are "
            f"numerically zero ({'; '.join(rules)}), "
            "so their coefficients are not identified and will be reported "
            "as NaN.",
            UserWarning,
            stacklevel=stacklevel,
        )
    return snapped


def within_transform(
    data: pd.DataFrame,
    variables: List[str],
    unit: str,
    time: str,
    inplace: bool = False,
    suffix: str = "_demeaned",
    weights: Optional[np.ndarray] = None,
    max_iter: int = 10_000,
    tol: float = 1e-8,
    *,
    rescaled_pass: bool = False,
) -> pd.DataFrame:
    """
    Apply two-way within transformation to remove unit and time fixed effects.

    Computed via the method of alternating projections (a thin two-way wrapper
    over :func:`demean_by_groups` with ``group_vars=[unit, time]``): each variable
    is demeaned by unit, then by time, iterated until convergence. This is the
    exact (weighted) Frisch-Waugh-Lovell residualization for both balanced and
    unbalanced panels. The closed-form additive expression ``y_it - y_i. - y_.t +
    y_..`` is the balanced fully-crossed special case (it equals the converged
    iterate only when the unit and time FE subspaces are orthogonal). When weights
    are provided, weighted group means are used at each step.

    This is the standard fixed effects transformation for panel data that
    removes both unit-specific and time-specific effects.

    Parameters
    ----------
    data : pd.DataFrame
        Panel data containing the variables to transform.
    variables : list of str
        Column names to transform.
    unit : str
        Column name for unit identifier.
    time : str
        Column name for time period identifier.
    inplace : bool, default False
        Controls how the demeaned columns are attached. If False (default), they
        are concatenated onto the input as a single block and a new frame is
        returned; the input frame is not mutated (no defensive deep copy is taken
        — the demean is read-only and ``concat`` does not mutate its inputs). If
        True, they are written onto the passed frame in place (the caller must own
        it) and that frame is returned. Independent of ``suffix``.
    suffix : str, default "_demeaned"
        Column naming, independent of ``inplace``. A non-empty suffix writes the
        demeaned values to new ``f"{var}{suffix}"`` columns (originals preserved);
        ``suffix=""`` overwrites the source columns. Assigning to an existing
        column name overwrites it rather than appending a duplicate label.
    weights : np.ndarray, optional
        Observation weights for weighted group means.
    max_iter : int, default 10_000
        Maximum number of alternating-projection iterations. Applies to BOTH the
        weighted and unweighted paths (both now iterate via the method of
        alternating projections, exact for unbalanced panels). Emits a
        ``UserWarning`` per call when any variable fails to converge within this
        budget and the solver that then takes over gives up too. Balanced panels converge in ~2 iterations; correlated FE
        incidence (contiguous unit lifetimes) can require hundreds. The default
        matches ``fixest``'s ``fixef.iter`` / ``pyfixest``'s ``fixef_maxiter``.
    tol : float, default 1e-8
        Convergence tolerance on the max absolute change across the iterate.
    rescaled_pass : bool, default False
        Keyword-only. Repeat the projections on columns rescaled to size 1,
        until the last iteration moves them by less than 1e-12. The stop is then
        relative to each column's size instead of absolute, so a column's units
        do not decide when it stops. It bounds the last step, not the distance
        to the projection. When ``max_iter`` runs out first, another solver
        finishes the job; if it gives up too, a ``UserWarning`` is emitted and
        the result can be far from the projection. See :func:`demean_by_groups`.

    Returns
    -------
    pd.DataFrame
        DataFrame with within-transformed variables.

    Notes
    -----
    The within transformation removes variation that is constant within units
    (unit fixed effects) and constant within time periods (time fixed effects).
    The resulting estimates are equivalent to including unit and time dummies
    but is computationally more efficient for large panels.

    Examples
    --------
    >>> df = within_transform(df, ['y', 'x'], 'unit_id', 'year')
    >>> # df now has 'y_demeaned' and 'x_demeaned' columns
    """
    # Two-way (unit + time) within transformation is the N-way method of
    # alternating projections specialized to two FE dimensions. Delegate to the
    # shared engine so there is one MAP implementation (same per-variable
    # convergence, unit-then-time sweep order; agrees with the historical
    # pandas-groupby loop to ~1e-10 order — see the engine's Notes). ``tol`` is
    # forwarded explicitly (within_transform's default is 1e-8, not
    # demean_by_groups' 1e-10) to preserve the historical convergence budget.
    return demean_by_groups(
        data,
        variables,
        [unit, time],
        inplace=inplace,
        suffix=suffix,
        weights=weights,
        max_iter=max_iter,
        tol=tol,
        rescaled_pass=rescaled_pass,
    )[0]
