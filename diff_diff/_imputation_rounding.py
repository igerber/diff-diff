"""Standard errors at rounding level in ImputationDiD and TwoStageDiD.

REGISTRY.md, "Numerical conventions (all estimators)", Note "standard errors at rounding
level", states the rule.
"""

from typing import Any, Collection, Dict, Mapping, Optional

import numpy as np

from diff_diff.utils import RoundingScreen, ScreenLabel, outcome_scale


def imputation_screen(
    fit: Mapping[str, Any], effect: str, default_cols: Mapping[str, str]
) -> RoundingScreen:
    """The screen of one call, for the working frame of a fit or of its aggregation kit.

    Its scale is the largest outcome among the untreated rows and the treated rows with an
    imputed effect (the working column ``effect``), without the rows of weight zero.
    """
    df, columns = fit["df"], fit.get("working_cols") or default_cols
    used = fit["omega_0_mask"].to_numpy(dtype=bool) | np.isfinite(
        df[columns[effect]].to_numpy(dtype=float)
    )
    if fit["survey_weights"] is not None:
        used = used & (np.asarray(fit["survey_weights"]) > 0)
    return RoundingScreen(outcome_scale([df[fit["outcome"]].to_numpy(dtype=float)[used]]))


def screen_events(
    screen: RoundingScreen, rows: Dict[int, Dict[str, Any]], first: Optional[int] = None
) -> None:
    """Screen event-study rows in place, from event time ``first`` on.

    The earlier ones of ImputationDiD are judged where they are estimated.
    """
    screen.rows({h: row for h, row in rows.items() if first is None or h >= first}, "event")


def finish_fit(
    screen: RoundingScreen, results: Any, estimator: str, first: Optional[int] = None
) -> None:
    """Withhold in the results of a fit what they hold, and warn about it (``first`` as above)."""
    results.se, results.t_stat, results.p_value, results.conf_int = screen.scalar(
        "overall", results.se, results.t_stat, results.p_value, results.conf_int
    )
    if ("overall", None) in screen.withheld:
        results._headline_se_withheld = True
    kinds = ["overall"]
    if results.event_study_effects:
        kinds.append("event")
        screen_events(screen, results.event_study_effects, first)
    if results.group_effects:
        kinds.append("group")
        screen.rows(results.group_effects, "group")
    if results.bootstrap_results is not None:
        clear_bootstrap(results.bootstrap_results, screen.withheld)
    screen.warn(estimator, kinds)


def clear_bootstrap(results: Any, withheld: Collection[ScreenLabel]) -> None:
    """Remove the withheld inference from ``bootstrap_results``; the draws are of the overall ATT."""
    nan = float("nan")
    if ("overall", None) in withheld:
        results.overall_att_se = results.overall_att_p_value = nan
        results.overall_att_ci = (nan, nan)
        results.bootstrap_distribution = None
    for kind, prefix in (("event", "event_study"), ("group", "group")):
        for field, value in (("ses", nan), ("cis", (nan, nan)), ("p_values", nan)):
            stored = getattr(results, f"{prefix}_{field}") or {}
            for key in stored:
                if (kind, key) in withheld:
                    stored[key] = value
