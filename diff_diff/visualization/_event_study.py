"""Event study visualization functions."""

import textwrap
import warnings
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Set, Tuple, Union

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from diff_diff.chaisemartin_dhaultfoeuille_results import (
        ChaisemartinDHaultfoeuilleResults,
    )
    from diff_diff.honest_did import HonestDiDResults
    from diff_diff.imputation import ImputationDiDResults
    from diff_diff.lwdid_results import LWDiDResults
    from diff_diff.results_base import EventStudyResults
    from diff_diff.stacked_did import StackedDiDResults
    from diff_diff.staggered import CallawaySantAnnaResults
    from diff_diff.sun_abraham import SunAbrahamResults
    from diff_diff.two_stage import TwoStageDiDResults
    from diff_diff.wooldridge_results import WooldridgeDiDResults

# Type alias for results that can be plotted
PlottableResults = Union[
    "CallawaySantAnnaResults",
    "SunAbrahamResults",
    "ImputationDiDResults",
    "LWDiDResults",
    "TwoStageDiDResults",
    "StackedDiDResults",
    "ChaisemartinDHaultfoeuilleResults",
    "WooldridgeDiDResults",
    "EventStudyResults",
    pd.DataFrame,
]


def _resolve_plot_selectors(
    keys: Any, reference_period: Any, *period_lists: Any
) -> Tuple[Any, ...]:
    """Map caller selectors onto the stored period labels by exact period.

    Timezone-aware timestamps of one instant compare equal across zones but
    can hash differently (the repeated hour of a daylight-saving fall-back
    given in UTC vs the local zone), so a dict lookup on the raw selector can
    miss the stored label. Each selector that names a stored period by
    ``_calendar_match_key`` is replaced with that stored label; any other
    selector is returned unchanged. Returns ``(reference_period, *lists)``.
    """
    from diff_diff.results_base import _calendar_match_key

    by_key: Dict[Any, Any] = {}
    for k in keys:
        try:
            by_key.setdefault(_calendar_match_key(k), k)
        except (TypeError, ValueError):
            continue

    def one(sel: Any) -> Any:
        if sel is None:
            return sel
        try:
            return by_key.get(_calendar_match_key(sel), sel)
        except (TypeError, ValueError):
            return sel

    lists = tuple(None if lst is None else [one(x) for x in lst] for lst in period_lists)
    return (one(reference_period),) + lists


def _fitted_references(results: Any) -> Set[Any]:
    """The periods whose effect is 0 by construction of the fit, not an estimate."""
    from diff_diff.results_base import EventStudyResults

    if isinstance(results, EventStudyResults):
        return set(results.event_time[results.is_reference].tolist())
    if hasattr(results, "placebo_event_study") and hasattr(results, "L_max"):
        return {0}  # dCDH: the last period before the switch
    rows = results.event_study_effects.items()
    marked = {p for p, row in rows if row.get("is_reference", False)}
    recorded = getattr(results, "reference_period", None)
    return marked if recorded is None else marked | {recorded}


def plot_event_study(
    results: Optional[PlottableResults] = None,
    *,
    effects: Optional[Dict[Any, float]] = None,
    se: Optional[Dict[Any, float]] = None,
    periods: Optional[List[Any]] = None,
    reference_period: Optional[Any] = None,
    pre_periods: Optional[List[Any]] = None,
    post_periods: Optional[List[Any]] = None,
    alpha: float = 0.05,
    figsize: Tuple[float, float] = (10, 6),
    title: str = "Event Study",
    xlabel: str = "Period Relative to Treatment",
    ylabel: str = "Treatment Effect",
    color: str = "#2563eb",
    marker: str = "o",
    markersize: int = 8,
    linewidth: float = 1.5,
    capsize: int = 4,
    show_zero_line: bool = True,
    show_reference_line: bool = True,
    shade_pre: bool = True,
    shade_color: str = "#f0f0f0",
    ax: Optional[Any] = None,
    show: bool = True,
    use_cband: bool = True,
    backend: str = "matplotlib",
) -> Any:
    """
    Create an event study plot showing treatment effects over time.

    This function creates a coefficient plot with point estimates and
    confidence intervals for each time period, commonly used to visualize
    dynamic treatment effects and assess pre-trends.

    Parameters
    ----------
    results : EventStudyResults, results object, or DataFrame, optional
        A unified
        :class:`~diff_diff.results_base.EventStudyResults` container (from
        any producer's ``aggregate('event_study')`` or
        ``build_event_study_surface``), a results object that carries an
        event study (for example from SunAbraham, StackedDiD or
        ChaisemartinDHaultfoeuille), an ``LWDiDResults`` (including the
        reference periods from its event-study table), a
        :class:`~diff_diff.WooldridgeDiDResults` on which
        ``aggregate('event_study')`` has been called (it is converted to
        the unified container, so its stored intervals are drawn as-is;
        an un-aggregated fit raises ``ValueError``), or a DataFrame with
        columns 'period', 'effect', 'se' (and optionally 'conf_int_lower',
        'conf_int_upper'). If None, must provide effects and se directly.
    effects : dict, optional
        Dictionary mapping periods to effect estimates. Used if results is None.
    se : dict, optional
        Dictionary mapping periods to standard errors. Used if results is None.
    periods : list, optional
        List of periods to plot. If None, uses all periods from results.
    reference_period : any, optional
        The reference period to highlight. When explicitly provided, its effect
        is subtracted from all effects and it is drawn without an interval.
        Naming the period that the fit used as its reference shifts nothing
        and keeps the intervals. Naming any other period of a fit, or in
        user-supplied numbers one with a positive standard error, draws no
        intervals and gives a ``UserWarning``: its effect is an estimate, and
        the interval of a difference needs the covariance of the two. If None, it is inferred from results where
        possible and only marked (hollow marker, no normalization).
        ChainedDiD containers preserve their fitted structural references:
        selecting an existing reference retains stored intervals; selecting
        another period raises rather than reconstructing inference.
    pre_periods : list, optional
        List of pre-treatment periods. Used for shading.
    post_periods : list, optional
        List of post-treatment periods. Used for shading.
    alpha : float, default=0.05
        Significance level for confidence intervals computed from the SE
        (dict inputs, and DataFrame rows without a band or with
        ``use_cband=False``). The intervals
        stored in an ``EventStudyResults`` container or a results object are
        drawn as they are, at the level of the fit - bootstrap/t-based
        intervals cannot be re-leveled from the SE - and a ``UserWarning``
        names the mismatch when it differs from ``alpha``. An estimate whose
        stored interval is NaN is drawn without one.
    figsize : tuple, default=(10, 6)
        Figure size (width, height) in inches.
    title : str, default="Event Study"
        Plot title.
    xlabel : str, default="Period Relative to Treatment"
        X-axis label.
    ylabel : str, default="Treatment Effect"
        Y-axis label.
    color : str, default="#2563eb"
        Color for points and error bars.
    marker : str, default="o"
        Marker style for point estimates.
    markersize : int, default=8
        Size of markers.
    linewidth : float, default=1.5
        Width of error bar lines.
    capsize : int, default=4
        Size of error bar caps.
    show_zero_line : bool, default=True
        Whether to show a horizontal line at y=0.
    show_reference_line : bool, default=True
        Whether to show a vertical line at the reference period.
    shade_pre : bool, default=True
        Whether to shade the pre-treatment region.
    shade_color : str, default="#f0f0f0"
        Color for pre-treatment shading.
    ax : matplotlib.axes.Axes, optional
        Axes to plot on. If None, creates new figure.
    show : bool, default=True
        Whether to call plt.show() at the end.
    use_cband : bool, default=True
        Whether to use simultaneous confidence band CIs when available.
        When False, pointwise CIs are used: the stored ones, or for input
        without stored intervals those computed from the SE at ``alpha``.
    backend : str, default="matplotlib"
        Plotting backend: ``"matplotlib"`` for static plots or
        ``"plotly"`` for interactive plots.

    Returns
    -------
    matplotlib.axes.Axes or plotly.graph_objects.Figure
        The axes object (matplotlib) or figure (plotly) containing the plot.

    Examples
    --------
    Using with TwoWayFixedEffects event-study results:

    >>> from diff_diff import TwoWayFixedEffects, plot_event_study
    >>> twfe = TwoWayFixedEffects()
    >>> results = twfe.fit(data, outcome='y', treatment='treated',
    ...                    unit='unit', event_study=True,
    ...                    time='period', post_periods=[3, 4, 5])
    >>> plot_event_study(results)

    Using with a DataFrame:

    >>> df = pd.DataFrame({
    ...     'period': [-2, -1, 0, 1, 2],
    ...     'effect': [0.1, 0.05, 0.0, 0.5, 0.6],
    ...     'se': [0.1, 0.1, 0.0, 0.15, 0.15]
    ... })
    >>> plot_event_study(df, reference_period=0)

    Using with manual effects:

    >>> effects = {-2: 0.1, -1: 0.05, 0: 0.0, 1: 0.5, 2: 0.6}
    >>> se = {-2: 0.1, -1: 0.1, 0: 0.0, 1: 0.15, 2: 0.15}
    >>> plot_event_study(effects=effects, se=se, reference_period=0)

    Notes
    -----
    Event study plots are a standard visualization in difference-in-differences
    analysis. They show:

    1. **Pre-treatment periods**: Effects should be close to zero if parallel
       trends holds. Large pre-treatment effects suggest the assumption may
       be violated.

    2. **Reference period**: Usually the last pre-treatment period (t=-1).
       When explicitly specified via ``reference_period``, effects are normalized
       to zero at this period. When auto-inferred, shown with hollow marker only.

    3. **Post-treatment periods**: The treatment effects of interest. These
       show how the outcome evolved after treatment.

    The confidence intervals help assess statistical significance. Effects
    whose CIs don't include zero are typically considered significant.
    """
    from scipy import stats as scipy_stats

    from diff_diff.results_base import EventStudyResults

    # Track if reference_period was explicitly provided by user
    reference_period_explicit = reference_period is not None

    # WooldridgeDiDResults stores its event-study dict keyed ``att`` (not
    # ``effect``) and returns ITSELF from ``aggregate("event_study")``, so
    # convert it to the unified container here - BEFORE extraction and the
    # stored-alpha guard - and let it take the EventStudyResults route end
    # to end (stored intervals preserved, including the NaN intervals of a
    # ``weights="cohort_share"`` aggregation, so no misleading error bars
    # are recomputed from its conditional-on-shares SE). An un-aggregated
    # fit raises the surface builder's ValueError naming the call to make.
    if results is not None:
        from diff_diff.wooldridge_results import WooldridgeDiDResults as _WooldridgeResults

        if isinstance(results, _WooldridgeResults):
            from diff_diff.results_base import build_event_study_surface

            results = build_event_study_surface(results)

    # Extract data from results if provided
    interval_owner = results
    ci_lower_override = None
    ci_upper_override = None
    reference_marks: Optional[Set[Any]] = None
    undefined_inference: Set[Any] = set()
    if results is not None:
        from diff_diff.lwdid_results import LWDiDResults as _LWDiDResults

        if isinstance(results, _LWDiDResults) and results.event_study_effects is not None:
            # LWDiD stores reference periods separately from the estimates.
            # Use its table for plotting, but name the fit in any alpha warning.
            results = results.aggregate("event_study")

        (
            effects,
            se,
            periods,
            pre_periods,
            post_periods,
            reference_period,
            reference_inferred,
            ci_lower_override,
            ci_upper_override,
            pw_lower_override,
            pw_upper_override,
            reference_marks,
        ) = _extract_plot_data(results, periods, pre_periods, post_periods, reference_period)
        # Rows whose STORED inference is undefined (a NaN stored pointwise
        # interval on a route that carries one). Their
        # inference was disabled by the producer (e.g. WooldridgeDiD
        # ``weights="cohort_share"``, whose conditional-on-shares SE stays
        # finite while t/p/CI fail closed to NaN), so no interval may be
        # reconstructed for them from the SE on any later path.
        if pw_lower_override is not None and pw_upper_override is not None:
            undefined_inference = {
                p
                for p, lo in pw_lower_override.items()
                if not (np.isfinite(lo) and np.isfinite(pw_upper_override.get(p, np.nan)))
            }
        # If reference was inferred from results, it was NOT explicitly provided.
        # None: the results mark several references and the caller named one.
        if reference_inferred or reference_period is None:
            reference_period_explicit = False
        if (
            isinstance(results, EventStudyResults)
            and results.source == "ChainedDiD"
            and reference_period_explicit
        ):
            # Chained targets have fitted cohort references; plotting cannot refit their inference.
            if reference_period not in results.reference_periods:
                raise ValueError(
                    "ChainedDiD event studies retain their fitted reference periods; "
                    "plotting cannot renormalise their inference."
                )
            reference_period_explicit = False
        # Channel selection: the band channel when the user wants
        # simultaneous bands; otherwise the POINTWISE channel - the
        # producer's stored intervals (NaN preserved). An input without
        # stored intervals (a DataFrame, a hand-built surface) has none:
        # its intervals are computed from the SE downstream.
        if not use_cband:
            ci_lower_override = pw_lower_override
            ci_upper_override = pw_upper_override
    elif effects is None or se is None:
        raise ValueError("Must provide either 'results' or both 'effects' and 'se'")

    # Ensure effects and se are dicts
    if not isinstance(effects, dict):
        raise TypeError("effects must be a dictionary mapping periods to values")
    if not isinstance(se, dict):
        raise TypeError("se must be a dictionary mapping periods to values")

    # Selectors match stored labels by exact period (instant for aware
    # timestamps), as in the fit. The results routes resolve them in
    # ``_extract_plot_data`` before inferring the pre/post partition; this
    # covers the ``effects=`` / ``se=`` dict route (idempotent otherwise).
    reference_period, periods, pre_periods = _resolve_plot_selectors(
        effects.keys(), reference_period, periods, pre_periods
    )

    # Get periods to plot
    if periods is None:
        periods = sorted(effects.keys())

    # Compute confidence intervals
    critical_value = scipy_stats.norm.ppf(1 - alpha / 2)

    # Normalize to the reference period ONLY if the user named it. An inferred reference just
    # gets the hollow marker, because it may not be an identifying constraint (e.g.
    # CallawaySantAnna with base_period="varying"). REGISTRY "Event Study Plotting".
    if reference_period is not None and reference_period in effects and reference_period_explicit:
        ref_effect = effects[reference_period]
        # A constraint has no sampling error. For a fit its records say which period that is
        # (an effect of 0 without an SE can still be an estimate); for numbers, a period
        # without an SE or with 0.
        if results is None or isinstance(results, pd.DataFrame):
            ref_se = se.get(reference_period)
            constraint = ref_se is None or bool(pd.isna(ref_se)) or not ref_se > 0
        else:
            constraint = reference_period in _fitted_references(results)
        if np.isfinite(ref_effect):
            effects = {p: e - ref_effect for p, e in effects.items()}
            se = {**se, reference_period: np.nan}
            if constraint:
                # Subtracting a constant moves the stored intervals with the effects.
                if ci_lower_override is not None and ci_upper_override is not None:
                    ci_lower_override, ci_upper_override = (
                        {**{p: v - ref_effect for p, v in ends.items()}, reference_period: np.nan}
                        for ends in (ci_lower_override, ci_upper_override)
                    )
            else:
                # Var(b_p - b_ref) needs their covariance. The SEs of b_p alone can give
                # intervals that are far too narrow, so none are drawn.
                se = {p: np.nan for p in se}
                ci_lower_override = None
                ci_upper_override = None
                warnings.warn(
                    f"plot_event_study(reference_period={reference_period}): the effect of "
                    "this period is itself an estimate. The effects are shown relative to it "
                    "without confidence intervals, because the interval of a difference needs "
                    "the covariance of the two estimates. For intervals, omit "
                    "reference_period, or refit with this period as the reference if the "
                    "estimator allows it.",
                    UserWarning,
                    stacklevel=2,
                )

    # Stored intervals are at the FIT's level - bootstrap-percentile /
    # survey-t / Bell-McCaffrey intervals cannot be reconstructed from the SE
    # at another level - so ``alpha`` does not apply to them. Warn instead of
    # silently relabeling coverage. (A DataFrame carries no level.)
    if ci_lower_override is not None and not isinstance(results, pd.DataFrame):
        from diff_diff.results_base import _coverage_pct

        stored_alpha = getattr(interval_owner, "alpha", None)
        if stored_alpha is not None and not np.isclose(float(stored_alpha), alpha, atol=0):
            owner, remedy = (
                ("an EventStudyResults container", "Re-aggregate from a fit")
                if isinstance(interval_owner, EventStudyResults)
                else (f"a {type(interval_owner).__name__} object", "Fit the estimator")
            )
            warnings.warn(
                f"plot_event_study(alpha={alpha}) does not apply to {owner}: "
                "the stored intervals "
                f"drawn here are at the fit's alpha={stored_alpha} "
                f"({_coverage_pct(stored_alpha)}% coverage). "
                f"{remedy} at the desired level to "
                "change the plotted coverage.",
                UserWarning,
                stacklevel=2,
            )

    plot_data = []
    skipped = False  # a period without an estimate since the last plotted one
    for period in periods:
        effect = effects.get(period, np.nan)
        std_err = se.get(period, np.nan)

        # Skip entries with NaN effect, but allow NaN SE (will plot without error bars)
        if np.isnan(effect):
            skipped = True
            continue

        # Use cband CI overrides when available, otherwise compute pointwise
        if reference_marks is not None and period in reference_marks:
            # Several reference rows: each is a constraint, never an interval.
            ci_lower = np.nan
            ci_upper = np.nan
        elif ci_lower_override is not None and period in ci_lower_override:
            ci_lower = ci_lower_override[period]
            assert ci_upper_override is not None
            ci_upper = ci_upper_override[period]
        elif period in undefined_inference:
            # The producer's stored inference for this row is undefined (a
            # finite SE with a NaN stored interval). No channel may rebuild
            # an interval for it from the SE - including the band channel
            # when the result carries no band.
            ci_lower = np.nan
            ci_upper = np.nan
        elif np.isfinite(std_err) and (
            std_err > 0 or (period == reference_period and effect == 0.0 and std_err == 0.0)
        ):
            # A zero/negative-SE row has all-NaN stored inference
            # (safe_inference), and effect +/- z*0 would draw a finite
            # zero-width interval for it - the prohibited partial-NaN
            # pattern (plot_group_effects twin). The one retention: an
            # auto-inferred reference row (effect exactly 0, se 0) keeps
            # its degenerate constraint bar per the REGISTRY Event Study
            # Plotting contract; the effect == 0.0 conjunct stops the
            # unconditional -1 reference fallback from retaining a
            # genuinely estimated zero-SE row.
            ci_lower = effect - critical_value * std_err
            ci_upper = effect + critical_value * std_err
        else:
            ci_lower = np.nan
            ci_upper = np.nan

        plot_data.append(
            {
                "period": period,
                "effect": effect,
                "se": std_err,
                "ci_lower": ci_lower,
                "ci_upper": ci_upper,
                # Row-aligned marks (multi-reference containers) hollow
                # every normalization anchor; the scalar covers the
                # single-reference routes.
                "is_reference": period == reference_period
                or (reference_marks is not None and period in reference_marks),
                "after_gap": skipped,
            }
        )
        skipped = False

    if not plot_data:
        raise ValueError("No valid data to plot")

    df = pd.DataFrame(plot_data)
    if isinstance(df["period"].dtype, pd.DatetimeTZDtype):
        # Keep the labels themselves: pandas < 2 reads the repeated hour of
        # a daylight-saving fall-back (zoneinfo / dateutil zones) back from a
        # timezone-aware column with the earlier hour's instant.
        df["period"] = pd.Series([row["period"] for row in plot_data], dtype=object)

    if backend == "plotly":
        return _render_event_study_plotly(
            df,
            reference_period=reference_period,
            pre_periods=pre_periods,
            title=title,
            xlabel=xlabel,
            ylabel=ylabel,
            color=color,
            marker=marker,
            markersize=markersize,
            shade_pre=shade_pre,
            shade_color=shade_color,
            show_zero_line=show_zero_line,
            show_reference_line=show_reference_line,
            show=show,
        )

    return _render_event_study_mpl(
        df,
        reference_period=reference_period,
        pre_periods=pre_periods,
        figsize=figsize,
        title=title,
        xlabel=xlabel,
        ylabel=ylabel,
        color=color,
        marker=marker,
        markersize=markersize,
        linewidth=linewidth,
        capsize=capsize,
        shade_pre=shade_pre,
        shade_color=shade_color,
        show_zero_line=show_zero_line,
        show_reference_line=show_reference_line,
        ax=ax,
        show=show,
    )


def _pre_shading_runs(pre_x: List[int]) -> List[Tuple[int, int]]:
    """Contiguous runs of pre-period x-positions, as (start, end) pairs.

    The pre-period set need not be contiguous: a calendar surface with
    non-suffix ``post_periods`` provenance (legal on the TWFE event-study
    mode) interleaves post periods between pre
    periods, and a single min-to-max span would shade those post periods
    as pre-treatment. One span per contiguous run keeps the shading
    truthful on every partition shape.
    """
    runs: List[Tuple[int, int]] = []
    for x in sorted(pre_x):
        if runs and x == runs[-1][1] + 1:
            runs[-1] = (runs[-1][0], x)
        else:
            runs.append((x, x))
    return runs


def _render_event_study_mpl(
    df,
    *,
    reference_period,
    pre_periods,
    figsize,
    title,
    xlabel,
    ylabel,
    color,
    marker,
    markersize,
    linewidth,
    capsize,
    shade_pre,
    shade_color,
    show_zero_line,
    show_reference_line,
    ax,
    show,
):
    """Render event study plot with matplotlib."""
    from diff_diff.visualization._common import _require_matplotlib

    plt = _require_matplotlib()

    # Create figure if needed
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.get_figure()

    # Convert periods to numeric for plotting
    period_to_x = {p: i for i, p in enumerate(df["period"])}
    x_vals = [period_to_x[p] for p in df["period"]]

    # Shade pre-treatment region - one span per CONTIGUOUS run of pre
    # positions (a single min-to-max span would shade interleaved post
    # periods as pre on non-suffix partitions).
    if shade_pre and pre_periods is not None:
        pre_x = [period_to_x[p] for p in pre_periods if p in period_to_x]
        for run_start, run_end in _pre_shading_runs(pre_x):
            ax.axvspan(run_start - 0.5, run_end + 0.5, color=shade_color, alpha=0.5, zorder=0)

    # Draw horizontal zero line
    if show_zero_line:
        ax.axhline(y=0, color="gray", linestyle="--", linewidth=1, zorder=1)

    # Draw vertical reference line
    if show_reference_line and reference_period is not None:
        if reference_period in period_to_x:
            ref_x = period_to_x[reference_period]
            ax.axvline(x=ref_x, color="gray", linestyle=":", linewidth=1, zorder=1)

    # Plot error bars (only for entries with finite CI). Bars are drawn
    # ENDPOINT-BASED - anchored at the interval midpoint with symmetric
    # yerr, so the segment is exactly [ci_lower, ci_upper]. Centering on
    # the estimate breaks on stored percentile/bootstrap intervals, which
    # need not contain it (negative yerr -> matplotlib ValueError).
    has_ci = df["ci_lower"].notna() & df["ci_upper"].notna()
    if has_ci.any():
        df_with_ci = df[has_ci]
        x_with_ci = [period_to_x[p] for p in df_with_ci["period"]]
        ci_mid = (df_with_ci["ci_lower"] + df_with_ci["ci_upper"]) / 2.0
        ci_half = (df_with_ci["ci_upper"] - df_with_ci["ci_lower"]).abs() / 2.0
        ax.errorbar(
            x_with_ci,
            ci_mid,
            yerr=ci_half,
            fmt="none",
            color=color,
            capsize=capsize,
            linewidth=linewidth,
            capthick=linewidth,
            zorder=2,
        )

    # Plot point estimates
    for i, row in df.iterrows():
        x = period_to_x[row["period"]]
        if row["is_reference"]:
            # Hollow marker for reference period
            ax.plot(
                x,
                row["effect"],
                marker=marker,
                markersize=markersize,
                markerfacecolor="white",
                markeredgecolor=color,
                markeredgewidth=2,
                zorder=3,
            )
        else:
            ax.plot(x, row["effect"], marker=marker, markersize=markersize, color=color, zorder=3)

    # Set labels and title
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)

    # Set x-axis ticks
    ax.set_xticks(x_vals)
    ax.set_xticklabels([str(p) for p in df["period"]])

    # Add grid
    ax.grid(True, alpha=0.3, axis="y")

    # Tight layout
    fig.tight_layout()

    if show:
        plt.show()

    return ax


def _render_event_study_plotly(
    df,
    *,
    reference_period,
    pre_periods,
    title,
    xlabel,
    ylabel,
    color,
    marker,
    markersize,
    shade_pre,
    shade_color,
    show_zero_line,
    show_reference_line,
    show,
):
    """Render event study plot with plotly."""
    from diff_diff.visualization._common import (
        _add_plotly_intervals,
        _color_to_rgba,
        _mpl_marker_to_plotly_symbol,
        _plotly_default_layout,
        _require_plotly,
    )

    go = _require_plotly()

    fig = go.Figure()

    periods = df["period"].tolist()
    effects = df["effect"].tolist()
    ci_lower = df["ci_lower"].tolist()
    ci_upper = df["ci_upper"].tolist()
    is_ref = df["is_reference"].tolist()

    # Map periods to ordinal x positions (matching matplotlib renderer).
    # This ensures string, timestamp, and other non-numeric periods work correctly.
    period_to_x = {p: i for i, p in enumerate(periods)}
    x_vals = list(range(len(periods)))
    tick_labels = [str(p) for p in periods]

    # Shade pre-treatment region - one vrect per CONTIGUOUS run of pre
    # positions (mirrors the matplotlib renderer; a single min-to-max
    # vrect would shade interleaved post periods as pre on non-suffix
    # partitions).
    if shade_pre and pre_periods is not None:
        pre_x = [period_to_x[p] for p in pre_periods if p in period_to_x]
        for run_start, run_end in _pre_shading_runs(pre_x):
            fig.add_vrect(
                x0=run_start - 0.5,
                x1=run_end + 0.5,
                fillcolor=_color_to_rgba(shade_color, 0.5),
                line_width=0,
                layer="below",
            )

    # Zero line
    if show_zero_line:
        fig.add_hline(y=0, line_dash="dash", line_color="gray", line_width=1)

    # Reference line
    if show_reference_line and reference_period is not None and reference_period in period_to_x:
        fig.add_vline(
            x=period_to_x[reference_period], line_dash="dot", line_color="gray", line_width=1
        )

    # CI band (filled area), with a gap at a row that has no interval and between two rows
    # with a period left out because it has no estimate
    band = []
    for x, lower, upper, after_gap in zip(x_vals, ci_lower, ci_upper, df["after_gap"]):
        if after_gap:
            band.append((x, np.nan, np.nan))
        band.append((x, lower, upper))
    _add_plotly_intervals(fig, *zip(*band), color=color)

    # Point estimates — separate reference vs non-reference.
    # Attach original period labels via customdata + hovertemplate so hover
    # shows real periods instead of ordinal positions.
    non_ref_x = [period_to_x[p] for p, r in zip(periods, is_ref) if not r]
    non_ref_e = [e for e, r in zip(effects, is_ref) if not r]
    non_ref_labels = [str(p) for p, r in zip(periods, is_ref) if not r]
    ref_x = [period_to_x[p] for p, r in zip(periods, is_ref) if r]
    ref_e = [e for e, r in zip(effects, is_ref) if r]
    ref_labels = [str(p) for p, r in zip(periods, is_ref) if r]

    hover_tpl = "Period: %{customdata}<br>Effect: %{y:.4f}<extra></extra>"

    symbol = _mpl_marker_to_plotly_symbol(marker)

    if non_ref_x:
        fig.add_trace(
            go.Scatter(
                x=non_ref_x,
                y=non_ref_e,
                mode="markers",
                marker=dict(color=color, size=markersize, symbol=symbol),
                name="Effect",
                customdata=non_ref_labels,
                hovertemplate=hover_tpl,
            )
        )

    if ref_x:
        fig.add_trace(
            go.Scatter(
                x=ref_x,
                y=ref_e,
                mode="markers",
                marker=dict(
                    color="white",
                    size=markersize,
                    symbol=symbol,
                    line=dict(color=color, width=2),
                ),
                name="Reference",
                customdata=ref_labels,
                hovertemplate=hover_tpl,
            )
        )

    # Set tick labels to show original period values
    fig.update_xaxes(tickvals=x_vals, ticktext=tick_labels)

    _plotly_default_layout(fig, title=title, xlabel=xlabel, ylabel=ylabel)

    if show:
        fig.show()

    return fig


def _stored_interval(entry: Dict[str, Any]) -> Optional[Tuple[float, float]]:
    """The pointwise interval stored in a row of an ``event_study_effects`` dict.

    None for a row that stores none (a hand-built surface: its interval comes from
    the SE) and for a reference row (a constraint, not an estimate). ``(nan, nan)``
    unless both endpoints are finite: the producer withheld the interval."""
    if entry.get("is_reference", False):
        return None
    try:
        lower, upper = entry["conf_int"]
    except (KeyError, TypeError, ValueError):
        return None
    try:
        lower, upper = float(lower), float(upper)
    except (TypeError, ValueError):
        return np.nan, np.nan
    return (lower, upper) if np.isfinite(lower) and np.isfinite(upper) else (np.nan, np.nan)


def _stored_interval_channels(
    rows: Dict[Any, Dict[str, Any]],
) -> Tuple[Optional[Dict], Optional[Dict], Optional[Dict], Optional[Dict]]:
    """Band and pointwise channels of an ``event_study_effects`` dict.

    Returns ``(band_lower, band_upper, pointwise_lower, pointwise_upper)`` with the
    rule of the ``EventStudyResults`` route: the band channel is the simultaneous
    band where finite, else the stored pointwise interval. A row in neither channel
    stores no interval."""
    pointwise: Dict[Any, Tuple[float, float]] = {}
    for period, entry in rows.items():
        interval = _stored_interval(entry)
        if interval is not None:
            pointwise[period] = interval
    band = dict(pointwise)
    for period, entry in rows.items():
        cband = entry.get("cband_conf_int")
        if cband is not None and np.isfinite(cband[0]) and np.isfinite(cband[1]):
            band[period] = (float(cband[0]), float(cband[1]))

    def _side(channel: Dict[Any, Tuple[float, float]], i: int) -> Optional[Dict]:
        return {period: ci[i] for period, ci in channel.items()} or None

    return _side(band, 0), _side(band, 1), _side(pointwise, 0), _side(pointwise, 1)


def _several_reference_marks(ref_rows: List[Any], reference_period: Optional[Any]) -> Set[Any]:
    """Labels of the reference rows of a table that has more than one.

    Such a table cannot be measured from a period that is not one of them.
    """
    if reference_period is not None and reference_period not in ref_rows:
        raise ValueError(
            "Cannot renormalize an event study with "
            f"multiple reference rows ({sorted(ref_rows)}) around "
            f"reference_period={reference_period!r}: each reference "
            "row is a normalization constraint under its own base, "
            "so re-basing to a different period is not defined. "
            "Plot without reference_period=, or re-estimate with a "
            "single common reference."
        )
    return set(ref_rows)


def _extract_plot_data(
    results: PlottableResults,
    periods: Optional[List[Any]],
    pre_periods: Optional[List[Any]],
    post_periods: Optional[List[Any]],
    reference_period: Optional[Any],
) -> Tuple[
    Dict,
    Dict,
    List,
    List,
    List,
    Any,
    bool,
    Optional[Dict],
    Optional[Dict],
    Optional[Dict],
    Optional[Dict],
    Optional[Set[Any]],
]:
    """
    Extract plotting data from various result types.

    Returns
    -------
    effects : dict
        Mapping of period to effect estimate.
    se : dict
        Mapping of period to standard error.
    periods : list
        Ordered list of periods to plot.
    pre_periods : list
        Pre-treatment periods.
    post_periods : list
        Post-treatment periods.
    reference_period : any
        The reference period (explicit or inferred).
    reference_inferred : bool
        True if reference_period was auto-detected from results
        rather than explicitly provided by the user.
    ci_lower_override : dict or None
        BAND-channel lower bounds (simultaneous bands, falling back
        per-row to a stored pointwise interval where the producer carries
        one), if available. Selected by the caller when ``use_cband=True``.
    ci_upper_override : dict or None
        Band-channel upper bounds.
    pw_lower_override : dict or None
        POINTWISE-channel lower bounds: the producer's STORED intervals
        (NaN preserved - a stored NaN means undefined inference and must
        not be recomputed from the SE). Selected when ``use_cband=False``.
        None for input routes that carry no stored intervals.
    pw_upper_override : dict or None
        Pointwise-channel upper bounds.
    reference_marks : set or None
        Row-aligned reference marking for surfaces with MULTIPLE
        reference rows (the CS gapped-grid universal case): every listed
        period renders hollow even though the scalar ``reference_period``
        cannot name them all. None on every single/zero-reference route.
    """
    # Unified EventStudyResults container (any producer - unlike HonestDiD /
    # PreTrendsPower there is NO source scoping here: plotting is
    # label-faithful for every producer, convention and time scale).
    from diff_diff.results_base import EventStudyResults

    if isinstance(results, EventStudyResults):
        surface = results
        keys = list(surface.event_time.tolist())
        # Selectors match the stored labels by exact period before any
        # lookup or pre/post partition below.
        reference_period, periods, pre_periods, post_periods = _resolve_plot_selectors(
            keys, reference_period, periods, pre_periods, post_periods
        )
        effects = {k: float(a) for k, a in zip(keys, surface.att)}
        se = {k: float(s) for k, s in zip(keys, surface.se)}

        # Interval channels. The container carries the producer's ACTUAL
        # inference (bootstrap-percentile, survey-t, Bell-McCaffrey
        # intervals differ from att +/- z*se), so both channels cover
        # EVERY row and preserve stored NaN (undefined inference must not
        # be recomputed from a finite SE - e.g. a zero-SE row):
        # - band channel: the simultaneous band where finite, else the
        #   stored pointwise interval (use_cband=True selection);
        # - pointwise channel: the stored intervals verbatim
        #   (use_cband=False selection).
        band_lo: Dict[Any, float] = {}
        band_hi: Dict[Any, float] = {}
        pw_lo: Dict[Any, float] = {}
        pw_hi: Dict[Any, float] = {}
        for i, k in enumerate(keys):
            ci_lo = float(surface.conf_int_lower[i])
            ci_hi = float(surface.conf_int_upper[i])
            pw_lo[k], pw_hi[k] = ci_lo, ci_hi
            cb_lo = float(surface.cband_lower[i]) if surface.cband_lower is not None else np.nan
            cb_hi = float(surface.cband_upper[i]) if surface.cband_upper is not None else np.nan
            if np.isfinite(cb_lo) and np.isfinite(cb_hi):
                band_lo[k], band_hi[k] = cb_lo, cb_hi
            else:
                band_lo[k], band_hi[k] = ci_lo, ci_hi
        ci_lower_override: Optional[Dict[Any, float]] = band_lo
        ci_upper_override: Optional[Dict[Any, float]] = band_hi
        pw_lower_override: Optional[Dict[Any, float]] = pw_lo
        pw_upper_override: Optional[Dict[Any, float]] = pw_hi

        if periods is None:
            periods = keys

        # The renderer hollows rows by a per-row is_reference flag; the
        # scalar reference_period is the single-reference convenience (it
        # also drives the optional vertical reference line and explicit
        # normalization). Exactly one is_reference row -> that label.
        # MULTIPLE reference rows (legal on the container - the CS
        # gapped-grid universal case carries one per cohort's positional
        # base) are carried ROW-ALIGNED through ``reference_marks`` so
        # every normalization anchor renders hollow - never silently
        # dropped, never presented as a filled estimate. Explicitly
        # renormalizing such a surface around a period that is NOT one of
        # its reference rows fails closed: each anchor is a constraint
        # under its own cohort base, so no single shift represents them
        # faithfully.
        reference_inferred = False
        reference_marks: Optional[Set[Any]] = None
        ref_rows = surface.event_time[surface.is_reference].tolist()
        if len(ref_rows) > 1:
            reference_marks = _several_reference_marks(ref_rows, reference_period)
            reference_period = None  # each row is marked; nothing to measure anew
        elif reference_period is None and len(ref_rows) == 1:
            reference_period = ref_rows[0]
            reference_inferred = True

        if pre_periods is None or post_periods is None:
            if surface.time_scale == "relative":
                # Anticipation-aware split: with anticipation=k the window
                # [e=-k, -1] carries anticipated TREATMENT effects
                # (REGISTRY contract; HonestDiD/pretrends apply the same
                # boundary), so pre-shading covers e < -k only.
                from diff_diff.results_base import event_time_post_start

                _post_start = event_time_post_start(surface)
                derived_pre = [p for p in periods if p < _post_start]
                derived_post = [p for p in periods if p >= _post_start]
            elif surface.post_periods is not None:
                # Calendar labels with the AUTHORITATIVE partition
                # provenance (row M-092 amendment #5, threaded by the
                # calendar-surface builder behind the TWFE event-study
                # producer): the declared post set may be an arbitrary
                # subset (non-suffix splits are legal), so the positional
                # fallback below would mislabel it - always prefer the
                # provenance. Pre = non-reference complement.
                _post_set = set(surface.post_periods)
                derived_post = [p for p in periods if p in _post_set]
                derived_pre = [
                    p
                    for p in periods
                    if p not in _post_set
                    and p != reference_period
                    and (reference_marks is None or p not in reference_marks)
                ]
            else:
                # Calendar labels (possibly str/Timestamp) WITHOUT
                # partition provenance: numeric `p < 0` is undefined -
                # split POSITIONALLY around the reference row (rows before
                # it in event_time order are pre); with no reference row,
                # all rows are post.
                if reference_period is not None and reference_period in keys:
                    ref_pos = keys.index(reference_period)
                    derived_pre = [p for p in periods if p in keys and keys.index(p) < ref_pos]
                    derived_post = [p for p in periods if p in keys and keys.index(p) > ref_pos]
                else:
                    derived_pre = []
                    derived_post = [p for p in periods]
            if pre_periods is None:
                pre_periods = derived_pre
            if post_periods is None:
                post_periods = derived_post

        return (
            effects,
            se,
            periods,
            pre_periods,
            post_periods,
            reference_period,
            reference_inferred,
            ci_lower_override,
            ci_upper_override,
            pw_lower_override,
            pw_upper_override,
            reference_marks,
        )

    # Handle DataFrame input
    if isinstance(results, pd.DataFrame):
        if "period" not in results.columns:
            raise ValueError("DataFrame must have 'period' column")
        if "effect" not in results.columns:
            raise ValueError("DataFrame must have 'effect' column")
        if "se" not in results.columns:
            raise ValueError("DataFrame must have 'se' column")

        # Period labels read by position: on pandas < 2, iterating a
        # timezone-aware column gives the repeated hour of a daylight-saving
        # fall-back (zoneinfo / dateutil zones) the earlier hour's instant,
        # which would merge the two hours into one key.
        period_col = results["period"]
        labels = [period_col.iloc[i] for i in range(len(period_col))]
        effects = dict(zip(labels, results["effect"].tolist()))
        se = dict(zip(labels, results["se"].tolist()))
        reference_period, periods, pre_periods, post_periods = _resolve_plot_selectors(
            effects.keys(), reference_period, periods, pre_periods, post_periods
        )

        if periods is None:
            periods = list(labels)

        # Extract simultaneous confidence bands if present and finite
        ci_lower_override = None
        ci_upper_override = None
        if "cband_lower" in results.columns and "cband_upper" in results.columns:
            finite_mask = (
                results["cband_lower"].notna() & results["cband_upper"].notna()
            ).to_numpy()
            if finite_mask.any():
                lowers = results["cband_lower"].tolist()
                uppers = results["cband_upper"].tolist()
                ci_lower_override = {
                    labels[i]: lowers[i] for i in range(len(labels)) if finite_mask[i]
                }
                ci_upper_override = {
                    labels[i]: uppers[i] for i in range(len(labels)) if finite_mask[i]
                }

        # DataFrame input: reference_period was already set by caller, never inferred here
        return (
            effects,
            se,
            periods,
            pre_periods,
            post_periods,
            reference_period,
            False,
            ci_lower_override,
            ci_upper_override,
            None,
            None,
            None,
        )

    # Handle ChaisemartinDHaultfoeuilleResults (dCDH event study)
    # Must come before the generic event_study_effects branch because
    # dCDH results also have event_study_effects but additionally have
    # placebo_event_study with negative horizon keys.
    if hasattr(results, "placebo_event_study") and hasattr(results, "L_max"):
        placebos = results.placebo_event_study or {}
        horizons = results.event_study_effects or {}
        effects = {h: entry["effect"] for h, entry in placebos.items()}
        se_dict: Dict = {h: entry["se"] for h, entry in placebos.items()}

        # Reference period at 0
        effects[0] = 0.0
        se_dict[0] = float("nan")

        effects.update({h: entry["effect"] for h, entry in horizons.items()})
        se_dict.update({h: entry["se"] for h, entry in horizons.items()})

        if periods is None:
            periods = sorted(effects.keys())
        if pre_periods is None:
            pre_periods = [p for p in periods if p < 0]
        if post_periods is None:
            post_periods = [p for p in periods if p > 0]

        return (
            effects,
            se_dict,
            periods,
            pre_periods,
            post_periods,
            0 if reference_period is None else reference_period,
            reference_period is None,  # inferred
            *_stored_interval_channels({**placebos, **horizons}),
            None,
        )

    # Any other results object that carries an ``event_study_effects`` dict
    if hasattr(results, "event_study_effects") and results.event_study_effects is not None:
        effects = {p: row["effect"] for p, row in results.event_study_effects.items()}
        se = {p: row["se"] for p, row in results.event_study_effects.items()}

        if periods is None:
            periods = sorted(effects.keys())

        # Track if reference_period was explicitly provided vs auto-inferred
        reference_inferred = False

        # Several rows marked ``is_reference`` (ImputationDiD cohorts without a
        # common event time): mark each of them, as on the container route.
        ref_rows = [
            p for p, row in results.event_study_effects.items() if row.get("is_reference", False)
        ]
        reference_marks = None
        if len(ref_rows) > 1:
            reference_marks = _several_reference_marks(ref_rows, reference_period)
            reference_period = None  # each row is marked; nothing to measure anew

        # Reference period is typically -1 for event study.
        if reference_period is None and reference_marks is None:
            reference_inferred = True  # We're about to infer it
            # Prefer an explicit `reference_period` attribute on the result
            # (Wave C ``SpilloverDiDResults`` sets this directly), else the
            # row marked ``is_reference`` (the explicit normalization-row
            # marker every materializing producer writes since 4.0, ledger
            # row M-093 item 8a - the zero-count sentinel is retired, so a
            # zero count is a genuine empty horizon and never a marker).
            explicit_ref = getattr(results, "reference_period", None)
            if explicit_ref is not None:
                reference_period = int(explicit_ref)
            else:
                for period, effect_data in results.event_study_effects.items():
                    if effect_data.get("is_reference", False):
                        reference_period = period
                        break
                # Fallback to -1 if no marker found (backward compatibility).
                if reference_period is None:
                    reference_period = -1

        # Anticipation-aware split, mirroring the container branch: with
        # anticipation=k the window [e=-k, -1] carries anticipated
        # treatment effects, so pre-shading covers e < -k only.
        from diff_diff.results_base import event_time_post_start

        _post_start = event_time_post_start(results)
        if pre_periods is None:
            pre_periods = [p for p in periods if p < _post_start]

        if post_periods is None:
            post_periods = [p for p in periods if p >= _post_start]

        return (
            effects,
            se,
            periods,
            pre_periods,
            post_periods,
            reference_period,
            reference_inferred,
            *_stored_interval_channels(results.event_study_effects),
            reference_marks,
        )

    raise TypeError(
        f"Cannot extract plot data from {type(results).__name__}. "
        "Expected CallawaySantAnnaResults, "
        "SunAbrahamResults, ImputationDiDResults, "
        "ChaisemartinDHaultfoeuilleResults, WooldridgeDiDResults, "
        "EventStudyResults, or DataFrame. "
        "For a result that stores no event-study surface (DMLDiD, "
        "EfficientDiD, every CallawaySantAnna fit, and ANALYTICAL "
        "ImputationDiD / TwoStageDiD / ContinuousDiD fits), plot the "
        "post-fit container: plot_event_study(results.aggregate("
        "'event_study'))."
    )


def _honest_raw_route_periods(
    periods: Optional[List[Any]],
    effects_dict: Dict[Any, float],
    se_dict: Dict[Any, float],
    anchor_period: Optional[Any],
) -> List[Any]:
    """Period roster for the raw (non-container) honest-plot routes.

    Mirrors the container route's ``_retained`` semantics: rows with
    undefined inference (non-finite or zero SE) carry no honest interval
    and would otherwise be painted with a zero-width original CI plus the
    aggregate honest interval (or KeyError on per-period bounds), so they
    are excluded up front; the reference row is kept as a
    normalization-only anchor. ``anchor_period`` is the VERIFIED anchor
    (result metadata or the producer's constraint-row signature, resolved
    by the caller) - a bare ``reference_period=`` label is never passed
    through, so it cannot promote an estimated zero-SE row past the gate,
    even one with effect exactly 0.0.
    """

    def _defined(p: Any) -> bool:
        s = se_dict.get(p, float("nan"))
        return bool(np.isfinite(s) and float(s) > 0)

    def _is_anchor(p: Any) -> bool:
        return anchor_period is not None and p == anchor_period

    if periods is None:
        retained = [p for p in sorted(effects_dict.keys()) if _defined(p) or _is_anchor(p)]
    else:
        _bad = [p for p in periods if p in se_dict and not _defined(p) and not _is_anchor(p)]
        if _bad:
            raise ValueError(
                f"Requested periods {_bad} have undefined inference "
                "(non-finite or zero SE) on this event-study surface: "
                "HonestDiD excludes such rows from the sensitivity "
                "analysis and they carry no honest interval."
            )
        retained = list(periods)
    # The reference row is a normalization anchor, not an estimate: with no
    # defined ESTIMATED period retained - an all-undefined surface, or an
    # explicit periods=[reference] selection - raise rather than render a
    # meaningless anchor-only figure (REGISTRY all-undefined rejection;
    # applies to BOTH the implicit and explicit selection branches).
    if not any(_defined(p) for p in retained):
        raise ValueError(
            "No valid data to plot: no retained period on this "
            "event-study surface carries defined inference (non-finite "
            "or zero SE everywhere, or only the reference anchor was "
            "selected)."
        )
    return retained


def _m_text(m: float) -> str:
    """``M`` with two decimals, or more when rounding would change it (0.004 is not 0.00)."""
    return f"{m:.2f}" if float(f"{m:.2f}") == m else repr(float(m))


def _honest_target(honest_results: Any, n_periods: int) -> Dict[str, Any]:
    """The one robust interval of a HonestDiD fit, placed to the right of the periods."""
    name = str(getattr(honest_results, "target_label", None) or "Average effect")
    # A custom weight vector can be long: then only the hover text lists it.
    short = name if len(name) <= 40 else name.split(" (")[0][:40]
    lower, upper = float(honest_results.ci_lb), float(honest_results.ci_ub)
    legend = f"Honest CI, {short} (M={_m_text(honest_results.M)})"
    drawn = bool(np.isfinite(lower) and np.isfinite(upper))
    if not drawn:
        legend += f": [{lower:.4g}, {upper:.4g}], not drawn"
    return {
        # The label is wider than a period label, so the gap grows with their number.
        "x": n_periods + 0.1 * n_periods,
        "name": name,
        "tick": textwrap.wrap(short, 15, break_on_hyphens=False),
        "legend": legend,
        "estimate": float(getattr(honest_results, "original_estimate", np.nan)),
        "interval": (lower, upper) if drawn else None,
    }


def plot_honest_event_study(
    honest_results: "HonestDiDResults",
    *,
    periods: Optional[List[Any]] = None,
    reference_period: Optional[Any] = None,
    figsize: Tuple[float, float] = (10, 6),
    title: str = "Event Study with Honest Confidence Intervals",
    xlabel: str = "Period Relative to Treatment",
    ylabel: str = "Treatment Effect",
    original_color: str = "#6b7280",
    honest_color: str = "#2563eb",
    marker: str = "o",
    markersize: int = 8,
    capsize: int = 4,
    ax: Optional[Any] = None,
    show: bool = True,
    backend: str = "matplotlib",
) -> Any:
    """
    Create event study plot with the Honest DiD confidence interval.

    Shows the standard confidence interval of each period (assuming parallel
    trends) and, to the right of the periods, the robust confidence interval of
    the target of the ``HonestDiD`` fit, which allows for bounded violations.

    Parameters
    ----------
    honest_results : HonestDiDResults
        Results from ``HonestDiD.fit()``.
    periods : list, optional
        Periods to plot. If None, uses all periods with defined inference
        (non-container routes exclude zero/non-finite-SE rows, which are not
        part of the sensitivity analysis; explicitly requesting one raises
        ValueError). The selection does not change the target.
    reference_period : any, optional
        Reference period to show as hollow marker. If None, inferred from
        the results object where possible (a ``reference_period``
        attribute, the container's reference marks, or a
        normalization-constraint row on fit-time dict surfaces).
    figsize : tuple, default=(10, 6)
        Figure size.
    title : str
        Plot title.
    xlabel : str
        X-axis label.
    ylabel : str
        Y-axis label.
    original_color : str
        Color for original (standard) confidence intervals, and for the period
        estimates when the robust interval is drawn at its target.
    honest_color : str
        Color for honest (robust) confidence intervals and their estimates.
    marker : str
        Marker style.
    markersize : int
        Marker size.
    capsize : int
        Error bar cap size.
    ax : matplotlib.axes.Axes, optional
        Axes to plot on.
    show : bool, default=True
        Whether to call plt.show().
    backend : str, default="matplotlib"
        Plotting backend: ``"matplotlib"`` or ``"plotly"``.

    Returns
    -------
    matplotlib.axes.Axes or plotly.graph_objects.Figure
        The axes object (matplotlib) or figure (plotly).

    Notes
    -----
    ``HonestDiD.fit()`` returns one robust interval, for one target: by default
    the average effect over the post-treatment periods, or the combination of
    them that ``l_vec`` gives. It is not an interval of any single period, so it is
    drawn once, behind a dotted line and labeled with ``target_label``, with the
    estimate of that target (``original_estimate``). The periods have only the standard
    intervals stored by the estimator, at its own ``alpha`` (a ``UserWarning`` names a
    level that differs from the one of ``HonestDiD``); a withheld one is not drawn. For a robust interval of one period, fit ``HonestDiD`` with
    an ``l_vec`` that selects it. An interval that is not finite is not drawn, and
    the legend says so.

    If ``honest_results.event_study_bounds`` is set (``HonestDiD.fit()`` leaves it
    empty), it maps periods to ``{"ci_lb": ..., "ci_ub": ...}``: these intervals
    are drawn at their periods, and the target is not drawn.

    With the target, both backends place the periods at equal distances, in calendar
    order or in the order of ``periods``.
    """
    from scipy import stats as scipy_stats

    # Get original results for standard CIs
    original_results = honest_results.original_results
    if original_results is None:
        raise ValueError("HonestDiDResults must have original_results to plot event study")

    # Extract data from original results
    from diff_diff.results_base import EventStudyResults as _ESR
    from diff_diff.results_base import _calendar_order

    stored_ci_lower: Optional[Dict[Any, float]] = None
    stored_ci_upper: Optional[Dict[Any, float]] = None
    if isinstance(original_results, _ESR):
        # Unified container route (HonestDiD.fit stored the container the
        # user passed): non-reference rows carry the estimates, and the
        # container's STORED intervals are the producer's actual inference
        # (bootstrap-percentile / survey-t / Bell-McCaffrey - NOT
        # att +/- z*se); NaN stored bounds mean undefined inference and
        # are preserved rather than recomputed from a finite SE.
        keys = list(original_results.event_time.tolist())
        # Rows plotted: the rows HonestDiD retained (non-reference, finite
        # positive SE) PLUS reference rows, which render as
        # normalization-only anchors (stored att=0.0, NaN inference - no
        # standard or honest interval). Undefined NON-reference rows were
        # absent from beta_hat, so painting them with the aggregate honest
        # interval would show sensitivity inference that was never
        # computed, and per-period bounds are keyed on the retained set.
        _retained = [
            i
            for i, (r, s) in enumerate(zip(original_results.is_reference, original_results.se))
            if r or (np.isfinite(s) and float(s) > 0)
        ]
        effects_dict = {keys[i]: float(original_results.att[i]) for i in _retained}
        se_dict = {keys[i]: float(original_results.se[i]) for i in _retained}
        stored_ci_lower = {keys[i]: float(original_results.conf_int_lower[i]) for i in _retained}
        stored_ci_upper = {keys[i]: float(original_results.conf_int_upper[i]) for i in _retained}
        # Infer the container's single reference for the hollow-marker
        # contract when the caller passed none (multi-reference containers
        # cannot reach HonestDiD - the common-reference guard rejects
        # them - so the single-scalar convention suffices here).
        _ref_labels = [keys[i] for i, r in enumerate(original_results.is_reference) if r]
        reference_period, periods = _resolve_plot_selectors(keys, reference_period, periods)
        if reference_period is None and len(_ref_labels) == 1:
            reference_period = _ref_labels[0]
        # Verified anchor: the container's own is_reference metadata, not
        # the caller's label.
        _anchor_period = reference_period if reference_period in _ref_labels else None
        if periods is None:
            periods = [k for k in _calendar_order(original_results) if k in effects_dict]
        else:
            _missing = [p for p in periods if p not in effects_dict]
            if _missing:
                raise ValueError(
                    f"Requested periods {_missing} are not retained by "
                    "HonestDiD on this event-study container: rows with "
                    "undefined inference (non-finite or zero SE) are "
                    "excluded from the sensitivity analysis and carry no "
                    "honest interval."
                )
    elif hasattr(original_results, "event_study_effects"):
        # CallawaySantAnnaResults (fit-time dict surface)
        effects_dict = {
            t: data["effect"] for t, data in original_results.event_study_effects.items()
        }
        se_dict = {t: data["se"] for t, data in original_results.event_study_effects.items()}
        if reference_period is None:
            reference_period = getattr(original_results, "reference_period", None)
        if reference_period is None:
            # HonestDiD's own reference signature (honest_did.py): a
            # normalization-constraint row - the producer's explicit
            # ``is_reference`` key (4.0, row M-093; the zero-count sentinel
            # is retired) with effect exactly 0.0 and NaN SE - NOT any row
            # whose inference happens to be undefined. No signature match
            # (e.g. a marker-less varying-base surface) means no inferred
            # reference - deliberately no -1 fallback here.
            for t, data in original_results.event_study_effects.items():
                if (
                    data.get("is_reference", False)
                    and data["effect"] == 0.0
                    and not np.isfinite(data["se"])
                ):
                    reference_period = t
                    break
        # Verified anchor: the resolved reference (attribute, signature
        # match, or caller label) counts only if its row carries the
        # producers' constraint signature - the ``is_reference`` key, effect
        # exactly 0.0, and no defined SE (NaN for CS, 0.0 for the
        # Imputation/TwoStage/Stacked-style markers). An estimated row
        # (no key) is never an anchor, even at effect 0, se 0.
        _anchor_period = None
        _ref_data = original_results.event_study_effects.get(reference_period)
        if (
            _ref_data is not None
            and _ref_data.get("is_reference", False)
            and _ref_data["effect"] == 0.0
            and not (np.isfinite(_ref_data["se"]) and float(_ref_data["se"]) > 0)
        ):
            _anchor_period = reference_period
        periods = _honest_raw_route_periods(periods, effects_dict, se_dict, _anchor_period)
        # The producer's own intervals (bootstrap, survey-t; NaN where it withheld them).
        stored = {
            t: data["conf_int"]
            for t, data in original_results.event_study_effects.items()
            if data.get("conf_int") is not None
        }
        if stored:
            stored_ci_lower = {t: float(ci[0]) for t, ci in stored.items()}
            stored_ci_upper = {t: float(ci[1]) for t, ci in stored.items()}
    else:
        raise TypeError("Cannot extract event study data from original_results")

    # Original CIs: the STORED intervals (NaN preserved); z-reconstruction from the SE
    # only for a row that stores none (a hand-built dict surface).
    alpha_val = honest_results.alpha
    if stored_ci_lower is not None:
        container_alpha = getattr(original_results, "alpha", None)
        if container_alpha is not None and not np.isclose(
            float(container_alpha), alpha_val, atol=0
        ):
            # Stored intervals cannot be re-leveled from the SE; label the
            # mismatch instead of silently mixing coverage levels.
            owner, remedy = (
                ("container's", "Re-aggregate the container")
                if isinstance(original_results, _ESR)
                else ("fit's", "Fit the estimator")
            )
            warnings.warn(
                "plot_honest_event_study: the original confidence intervals "
                f"drawn are the {owner} stored intervals at "
                f"alpha={container_alpha}, while the HonestDiD intervals "
                f"are at alpha={alpha_val}. {remedy} at "
                "the HonestDiD level for matching coverage.",
                UserWarning,
                stacklevel=2,
            )
    z = scipy_stats.norm.ppf(1 - alpha_val / 2)

    effects = [effects_dict[p] for p in periods]
    original_ci_lower, original_ci_upper = [], []
    for p in periods:
        if stored_ci_lower is not None and stored_ci_upper is not None and p in stored_ci_lower:
            lower, upper = stored_ci_lower[p], stored_ci_upper[p]
            if not (np.isfinite(lower) and np.isfinite(upper)):
                lower = upper = np.nan
        else:
            lower, upper = effects_dict[p] - z * se_dict[p], effects_dict[p] + z * se_dict[p]
        original_ci_lower.append(lower)
        original_ci_upper.append(upper)

    # Robust intervals: per period where the caller supplied them, else the one
    # interval of the fit at its own target - never repeated over the periods.
    honest_ci_lower = [np.nan] * len(periods)
    honest_ci_upper = [np.nan] * len(periods)
    honest_note = None
    target = None
    if honest_results.event_study_bounds:
        undrawn = 0
        for i, p in enumerate(periods):
            if p not in honest_results.event_study_bounds:
                continue
            row = honest_results.event_study_bounds[p]
            if np.isfinite(row["ci_lb"]) and np.isfinite(row["ci_ub"]):
                honest_ci_lower[i], honest_ci_upper[i] = row["ci_lb"], row["ci_ub"]
            elif p != _anchor_period:
                undrawn += 1
        if undrawn:
            honest_note = f"Honest CI not finite at {undrawn} period(s), not drawn"
        elif not np.isfinite(honest_ci_lower).any():
            honest_note = "No honest CI for the plotted periods"
    else:
        target = _honest_target(honest_results, len(periods))

    if backend == "plotly":
        labels = None
        if target is not None or getattr(original_results, "_declared_categories", None):
            # Drawn at positions, as matplotlib does: the target has no place among the
            # labels, and plotly would sort them again.
            labels, periods = list(periods), list(range(len(periods)))
            reference_period = (
                labels.index(reference_period) if reference_period in labels else None
            )
        return _render_honest_event_study_plotly(
            labels=labels,
            periods=periods,
            effects=effects,
            original_ci_lower=original_ci_lower,
            original_ci_upper=original_ci_upper,
            honest_ci_lower=honest_ci_lower,
            honest_ci_upper=honest_ci_upper,
            honest_M=honest_results.M,
            honest_note=honest_note,
            target=target,
            reference_period=reference_period,
            title=title,
            xlabel=xlabel,
            ylabel=ylabel,
            original_color=original_color,
            honest_color=honest_color,
            marker=marker,
            markersize=markersize,
            show=show,
        )

    return _render_honest_event_study_mpl(
        periods=periods,
        effects=effects,
        original_ci_lower=original_ci_lower,
        original_ci_upper=original_ci_upper,
        honest_ci_lower=honest_ci_lower,
        honest_ci_upper=honest_ci_upper,
        honest_M=honest_results.M,
        honest_note=honest_note,
        target=target,
        reference_period=reference_period,
        figsize=figsize,
        title=title,
        xlabel=xlabel,
        ylabel=ylabel,
        original_color=original_color,
        honest_color=honest_color,
        marker=marker,
        markersize=markersize,
        capsize=capsize,
        ax=ax,
        show=show,
    )


def _render_honest_event_study_mpl(
    *,
    periods,
    effects,
    original_ci_lower,
    original_ci_upper,
    honest_ci_lower,
    honest_ci_upper,
    honest_M,
    honest_note,
    target,
    reference_period,
    figsize,
    title,
    xlabel,
    ylabel,
    original_color,
    honest_color,
    marker,
    markersize,
    capsize,
    ax,
    show,
):
    """Render honest event study plot with matplotlib."""
    from diff_diff.visualization._common import _require_matplotlib

    plt = _require_matplotlib()

    # Create figure
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.get_figure()

    x_vals = list(range(len(periods)))

    # Zero line
    ax.axhline(y=0, color="gray", linestyle="--", linewidth=1, alpha=0.5)

    # Interval bars are drawn ENDPOINT-BASED (midpoint anchor, symmetric
    # yerr) so each segment is exactly [lower, upper]: stored percentile/
    # bootstrap intervals - and honest bounds - need not contain the point
    # estimate, and estimate-centered yerr goes negative there.

    # Plot original CIs (thinner, background)
    if np.isfinite(original_ci_lower).any():
        mid_orig = [(lo + hi) / 2.0 for lo, hi in zip(original_ci_lower, original_ci_upper)]
        half_orig = [abs(hi - lo) / 2.0 for lo, hi in zip(original_ci_lower, original_ci_upper)]
        ax.errorbar(
            x_vals,
            mid_orig,
            yerr=half_orig,
            fmt="none",
            color=original_color,
            capsize=capsize - 1,
            linewidth=1,
            alpha=0.6,
            label="Standard CI",
        )

    # Plot honest CIs (thicker, foreground): per period, or once at the target
    honest_label = f"Honest CI (M={_m_text(honest_M)})"
    honest_x = x_vals
    if target is not None:
        honest_label = target["legend"]
        honest_x = [target["x"]]
        lower, upper = target["interval"] or (np.nan, np.nan)
        honest_ci_lower, honest_ci_upper = [lower], [upper]
        ax.axvline((len(periods) - 1 + target["x"]) / 2, color="gray", linestyle=":", linewidth=1)
        if np.isfinite(target["estimate"]):
            ax.plot(
                target["x"],
                target["estimate"],
                marker=marker,
                markersize=markersize,
                color=honest_color,
                zorder=3,
            )
    if np.isfinite(honest_ci_lower).any():
        mid_honest = [(lo + hi) / 2.0 for lo, hi in zip(honest_ci_lower, honest_ci_upper)]
        half_honest = [abs(hi - lo) / 2.0 for lo, hi in zip(honest_ci_lower, honest_ci_upper)]
        ax.errorbar(
            honest_x,
            mid_honest,
            yerr=half_honest,
            fmt="none",
            color=honest_color,
            capsize=capsize,
            linewidth=2,
            label=honest_label,
        )
    elif target is not None:
        honest_note = honest_label
    if honest_note:
        # legend text only
        ax.errorbar([], [], yerr=[], fmt="none", ecolor="none", label=honest_note)
    point_color = honest_color if target is None else original_color

    # Plot point estimates
    for i, (x, effect, period) in enumerate(zip(x_vals, effects, periods)):
        is_ref = period == reference_period
        if is_ref:
            ax.plot(
                x,
                effect,
                marker=marker,
                markersize=markersize,
                markerfacecolor="white",
                markeredgecolor=point_color,
                markeredgewidth=2,
                zorder=3,
            )
        else:
            ax.plot(x, effect, marker=marker, markersize=markersize, color=point_color, zorder=3)

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ticks, tick_labels = x_vals, [str(p) for p in periods]
    if target is not None:
        ticks, tick_labels = ticks + [target["x"]], tick_labels + ["\n".join(target["tick"])]
    ax.set_xticks(ticks)
    tick_texts = ax.set_xticklabels(tick_labels)
    # About 8 characters fit side by side per inch of figure width
    if sum(len(str(p)) + 1 for p in periods) > 8 * fig.get_figwidth():
        for text in tick_texts[: len(periods)]:
            text.set(rotation=45, ha="right", rotation_mode="anchor")
    ax.legend(loc="best")
    ax.grid(True, alpha=0.3, axis="y")

    fig.tight_layout()

    if show:
        plt.show()

    return ax


def _render_honest_event_study_plotly(
    *,
    labels,
    periods,
    effects,
    original_ci_lower,
    original_ci_upper,
    honest_ci_lower,
    honest_ci_upper,
    honest_M,
    honest_note,
    target,
    reference_period,
    title,
    xlabel,
    ylabel,
    original_color,
    honest_color,
    marker,
    markersize,
    show,
):
    """Render honest event study plot with plotly."""
    from diff_diff.visualization._common import (
        _add_plotly_intervals,
        _mpl_marker_to_plotly_symbol,
        _plotly_default_layout,
        _require_plotly,
    )

    go = _require_plotly()

    fig = go.Figure()

    # Zero line
    fig.add_hline(y=0, line_dash="dash", line_color="gray", line_width=1, opacity=0.5)

    # CI bands, with a gap at a period that has no interval
    _add_plotly_intervals(
        fig,
        periods,
        original_ci_lower,
        original_ci_upper,
        color=original_color,
        name="Standard CI",
        group="standard",
    )
    _add_plotly_intervals(
        fig,
        periods,
        honest_ci_lower,
        honest_ci_upper,
        color=honest_color,
        name=f"Honest CI (M={_m_text(honest_M)})",
        group="honest",
    )

    # Point estimates
    point_color = honest_color if target is None else original_color
    is_ref = [p == reference_period for p in periods]
    non_ref_p = [p for p, r in zip(periods, is_ref) if not r]
    non_ref_e = [e for e, r in zip(effects, is_ref) if not r]
    ref_p = [p for p, r in zip(periods, is_ref) if r]
    ref_e = [e for e, r in zip(effects, is_ref) if r]

    symbol = _mpl_marker_to_plotly_symbol(marker)

    if non_ref_p:
        fig.add_trace(
            go.Scatter(
                x=non_ref_p,
                y=non_ref_e,
                mode="markers",
                marker=dict(color=point_color, size=markersize, symbol=symbol),
                name="Effect",
            )
        )

    if ref_p:
        fig.add_trace(
            go.Scatter(
                x=ref_p,
                y=ref_e,
                mode="markers",
                marker=dict(
                    color="white",
                    size=markersize,
                    symbol=symbol,
                    line=dict(color=point_color, width=2),
                ),
                name="Reference",
            )
        )

    _plotly_default_layout(fig, title=title, xlabel=xlabel, ylabel=ylabel)
    ticks, tick_labels = list(periods), []
    if labels is not None:
        # ``periods`` are positions: show the labels on the ticks and on hover.
        tick_labels = [str(p) for p in labels]
        fig.for_each_trace(
            lambda t: t.update(
                customdata=[str(labels[x]) for x in t.x],
                hovertemplate="Period: %{customdata}<br>Effect: %{y:.4f}<extra></extra>",
            ),
            selector=dict(mode="markers"),
        )
    if target is not None:
        x = target["x"]
        ticks.append(x)
        tick_labels.append("<br>".join(target["tick"]))
        fig.add_vline(
            x=(len(periods) - 1 + x) / 2, line_dash="dot", line_color="gray", line_width=1
        )
        if target["interval"] is None:
            honest_note = target["legend"]
        else:
            fig.add_trace(
                go.Scatter(
                    x=[x, x],
                    y=list(target["interval"]),
                    mode="lines+markers",
                    line=dict(color=honest_color, width=2),
                    marker=dict(
                        symbol="line-ew", size=markersize, line=dict(color=honest_color, width=2)
                    ),
                    name="<br>".join(textwrap.wrap(target["legend"], 32)),
                    text=[target["name"]] * 2,
                    hovertemplate="%{text}<br>Honest CI bound: %{y:.4f}<extra></extra>",
                )
            )
        if np.isfinite(target["estimate"]):
            fig.add_trace(
                go.Scatter(
                    x=[x],
                    y=[target["estimate"]],
                    mode="markers",
                    marker=dict(color=honest_color, size=markersize, symbol=symbol),
                    name="Target estimate",
                    text=[target["name"]],
                    hovertemplate="%{text}<br>Estimate: %{y:.4f}<extra></extra>",
                )
            )
    if honest_note:
        # legend text only
        fig.add_trace(
            go.Scatter(
                x=[None],
                y=[None],
                mode="lines",
                line=dict(color="rgba(0,0,0,0)"),
                name="<br>".join(textwrap.wrap(honest_note, 32)),
            )
        )
    if labels is not None:
        fig.update_xaxes(tickmode="array", tickvals=ticks, ticktext=tick_labels)

    if show:
        fig.show()

    return fig
