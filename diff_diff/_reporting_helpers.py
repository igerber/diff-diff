"""Shared helpers for BusinessReport and DiagnosticReport.

This module hosts per-estimator dispatch logic that both BR and DR
consume. It lives in its own module rather than in ``business_report``
or ``diagnostic_report`` to avoid a circular-import risk: BR already
imports from DR (for ``DiagnosticReportResults``), so placing shared
helpers here keeps the dependency graph tidy if DR ever needs to
reference a BR symbol.

Current contents:

- ``describe_target_parameter(results)`` — returns the
  ``target_parameter`` block documenting what scalar the headline
  represents. Introduced for BR/DR gap #6 (target-parameter
  clarity); see ``docs/methodology/REPORTING.md`` and per-estimator
  entries in ``docs/methodology/REGISTRY.md`` for the canonical
  wording.
- ``check_design_reconciliation`` / ``describe_design_reconciliation`` /
  ``render_design_reconciliation`` / ``design_reconciliation_lines`` — the
  ``design_reconciliation`` block (an analysis reconciled against a
  ``DesignLock``) and its wording; see ``docs/methodology/REPORTING.md``
  "Design reconciliation".
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from diff_diff.results_base import Diagnostic


def results_design(results: Any) -> Optional[str]:
    """The fitted DESIGN of a results container that serves two designs from one class.

    Scoped to ``TripleDifferenceResults`` (4.0, row M-014: ``"2x2x2"`` or
    ``"staggered"``); ``None`` for every other class. Scoped on purpose - the
    HAD containers carry an unrelated ``design`` field (their dose-support
    mode), which must not leak into the report schemas' ``design`` key.
    """
    if type(results).__name__ != "TripleDifferenceResults":
        return None
    return getattr(results, "design", None)


def check_precomputed_pretrends_power(precomputed: Dict[str, Any], owner: str) -> None:
    """
    Refuse a planned pre-trends power result in ``precomputed=``.

    A ``PreTrendsPowerResults`` computed from a placebo event study
    (``covariance_source == "placebo_draws"``) describes a design that had
    not been run. A report describes one fitted model, so the two cannot be
    combined.
    """
    supplied = precomputed.get("pretrends_power")
    if supplied is None:
        return
    if getattr(supplied, "covariance_source", None) == "placebo_draws":
        raise ValueError(
            f"{owner}: precomputed['pretrends_power'] was computed from a "
            f"placebo event study of diagnose_design (a planned design, not "
            f"the fit being reported). Pass pre-trends power computed from the "
            f"fitted results, or omit the key."
        )


def check_design_reconciliation(reconciliation: Any, results: Any, owner: str) -> None:
    """
    Refuse a ``design_reconciliation=`` input the report cannot stand behind.

    It must be a ``DesignReconciliationResults`` made for the very results
    object being reported (``DesignLock.fit``, or ``reconcile(results=...)``).
    Without that the report could not tell which fit the status describes.
    """
    if reconciliation is None:
        return
    from diff_diff.design import DesignReconciliationResults

    if not isinstance(reconciliation, DesignReconciliationResults):
        raise TypeError(
            f"design_reconciliation= must be a DesignReconciliationResults (from "
            f"DesignLock.fit or DesignLock.reconcile); got "
            f"{type(reconciliation).__name__}."
        )
    if reconciliation.results is not results:
        raise ValueError(
            f"design_reconciliation= was not made for the results passed to "
            f"{owner}. Use DesignLock.fit() and report its .results, or pass "
            f"results= to DesignLock.reconcile()."
        )


def describe_design_reconciliation(reconciliation: Any) -> Optional[Dict[str, Any]]:
    """
    The ``design_reconciliation`` block of both report schemas.

    ``None`` when no reconciliation was passed. ``status`` is the reconcile
    vocabulary (``"match"`` / ``"deviates"``), not a check-section status.
    """
    if reconciliation is None:
        return None
    by_status: Dict[str, List[Dict[str, Any]]] = {"match": [], "deviates": [], "not_checked": []}
    for check in reconciliation.checks:
        by_status[check["status"]].append(check)
    return {
        "status": reconciliation.status,
        "declared": bool(reconciliation.declared),
        "choices_status": reconciliation.choices_status,
        "design_status": reconciliation.design_status,
        "label": reconciliation.label,
        "lock_sha256": reconciliation.lock_sha256,
        "n_checks": len(reconciliation.checks),
        "n_match": len(by_status["match"]),
        "n_deviates": len(by_status["deviates"]),
        "n_not_checked": len(by_status["not_checked"]),
        "deviations": [
            {"item": check["item"], "locked": check["locked"], "realized": check["realized"]}
            for check in by_status["deviates"]
        ],
        "design_differences": reconciliation._design_differences(),
        "not_checked": [check["item"] for check in by_status["not_checked"]],
    }


# Later keys of the block: one that an older version saved has none of them.
_LATER_KEYS = ("choices_status", "design_status", "design_differences")


def same_design_reconciliation(block: Dict[str, Any], supplied: Dict[str, Any]) -> bool:
    """Whether two blocks describe one reconciliation.

    ``supplied`` may come from a report that an older version saved, without
    the later keys; only then are those left out of the comparison.
    """
    if not any(key in supplied for key in _LATER_KEYS):
        block = {key: value for key, value in block.items() if key not in _LATER_KEYS}
    return block == supplied


_DESIGN_NAMES = {
    "data_sha256": "the rows of the diagnosed periods",
    "n_units": "units",
    "is_balanced": "balanced panel",
    "n_treated": "treated units",
    "n_cohorts": "adoption cohorts",
    "n_post_by_cohort": "post-periods by cohort",
    "treated_units": "which units are treated",
    "n_pre": "pre-periods",
}


def _listed(names: List[str], limit: Optional[int]) -> str:
    if limit is None or len(names) <= limit:
        return ", ".join(names)
    return ", ".join(names[:limit]) + f" and {len(names) - limit} more"


def design_difference_text(records: List[Dict[str, Any]], limit: Optional[int] = None) -> str:
    """
    Sentences on the records of ``DesignReconciliationResults._design_differences``.

    The one wording that the ledger report, ``BusinessReport`` and
    ``DiagnosticReport`` share. An item whose check ended in a text instead
    of a value (a column that cannot be read, another calendar, a cohort that
    the fit left out) is not called a difference of the data.
    """

    def shown(value: Any) -> str:
        if isinstance(value, bool):
            return "yes" if value else "no"
        if isinstance(value, list):
            return ", ".join(map(str, value)) or "none"
        return str(value)

    def name(record: Dict[str, Any]) -> str:
        found = _DESIGN_NAMES.get(record["item"])
        if found is None:
            from diff_diff._ledger_report import code

            found = code(record["item"], 300)
        if "locked" not in record:
            return found
        between = ";" if isinstance(record["locked"], list) else ","
        realized, locked = shown(record["realized"]), shown(record["locked"])
        return f"{found} ({realized}{between} diagnosed {locked})"

    differ = [name(record) for record in records if not record.get("explained")]
    explained = [name(record) for record in records if record.get("explained")]
    sentences = []
    if differ:
        sentences.append(f"Its data differ from the diagnosed panel in: {_listed(differ, limit)}.")
    if explained:
        sentences.append(
            "Not matching the lock for a reason that `DesignLock.reconcile` gives: "
            f"{_listed(explained, limit)}."
        )
    return " ".join(sentences)


def render_design_reconciliation(block: Dict[str, Any]) -> str:
    """
    The sentence both reports use for a ``design_reconciliation`` block.

    It states the status, how many checks were run, whether the
    configuration was fitted from the lock or declared, and that the lock
    does not record when it was made. It does not grade a deviation. When the
    data or the design deviate it says whether the locked analysis was run,
    and names the differences; a block saved by an older version, which does
    not tell the two apart, keeps the older sentence.
    """
    label = block["label"]
    closing = ""
    if block["n_not_checked"] == 1:
        closing = " 1 check was not run."
    elif block["n_not_checked"] > 1:
        closing = f" {block['n_not_checked']} checks were not run."
    closing += " The lock does not record when it was made."
    differences = block.get("design_differences")
    if differences:
        design = {record["item"] for record in differences}
        choices = [row["item"] for row in block["deviations"] if row["item"] not in design]
        if choices and block["declared"]:
            sentence = (
                f"As declared to reconcile(), the analysis deviates from the choices of "
                f"design lock '{label}' in: {_listed(choices, 3)}."
            )
        elif choices:
            sentence = (
                f"The analysis was fitted from design lock '{label}' but deviates from its "
                f"choices in: {_listed(choices, 3)}."
            )
        elif block["declared"]:
            sentence = (
                f"As declared to reconcile(), the analysis uses the estimator, settings and "
                f"columns of design lock '{label}'."
            )
        else:
            sentence = (
                f"The analysis was fitted from design lock '{label}' with the locked "
                f"estimator, settings and columns."
            )
        return f"{sentence} {design_difference_text(differences, 3)}{closing}"
    n_run = block["n_match"] + block["n_deviates"]
    if block["status"] == "match":
        outcome = f"agrees with it on all {n_run} checks that were run"
        declared_outcome = f"agrees with design lock '{label}' on all {n_run} checks that were run"
    else:
        items = [deviation["item"] for deviation in block["deviations"]]
        listed = _listed(items, 3)
        outcome = f"deviates from it on {len(items)} of {n_run} checks that were run: {listed}"
        declared_outcome = (
            f"deviates from design lock '{label}' on {len(items)} of {n_run} checks "
            f"that were run: {listed}"
        )
    if block["declared"]:
        sentence = f"As declared to reconcile(), the analysis {declared_outcome}."
    else:
        sentence = f"The analysis was fitted from design lock '{label}' and {outcome}."
    return sentence + closing


def design_reconciliation_lines(block: Dict[str, Any]) -> List[str]:
    """The body of the ``## Design Reconciliation`` section of a full report."""
    parts = []
    if "choices_status" in block:
        parts = [
            f"- analysis choices: `{block['choices_status']}`",
            f"- data and design: `{block['design_status']}`",
        ]
    lines = [
        render_design_reconciliation(block),
        "",
        f"- status: `{block['status']}`",
        *parts,
        "- configuration: "
        + ("declared to reconcile()" if block["declared"] else "fitted from the lock"),
        f"- checks: {block['n_match']} match, {block['n_deviates']} deviate, "
        f"{block['n_not_checked']} not checked",
        f"- lock sha256: `{block['lock_sha256']}`",
    ]
    for deviation in block["deviations"]:
        lines.append(
            f"- deviates: `{deviation['item']}` (locked `{deviation['locked']}`, "
            f"realized `{deviation['realized']}`)"
        )
    if block["not_checked"]:
        lines.append("- not checked: " + ", ".join(f"`{item}`" for item in block["not_checked"]))
    return lines


def is_staggered_ddd(results: Any) -> bool:
    """True for a ``TripleDifferenceResults`` fitted in the staggered design."""
    return results_design(results) == "staggered"


def stacked_control_cutoff_wording(results: Any) -> Tuple[str, str]:
    """Wording for a StackedDiD result's clean-control cutoff.

    Returns ``(shift, caveat)``: ``shift`` is appended to the cutoff formula
    and ``caveat`` to the sentence that states it.

    Under ``anticipation > 0`` a later adopter responds from
    ``A_s - anticipation``, and fits select later-adopter controls with
    ``+ anticipation`` in the cutoff. A fit records that on
    ``control_cutoff_includes_anticipation``. A result without the record
    (saved by diff-diff 4.1.0 or earlier, whose cutoff ignored
    ``anticipation``, or built by hand) is described with the cutoff those
    versions used and a caveat that the rule is unverified, so that a report
    never asserts a comparison set the fit may not have used.

    Both strings are empty when ``anticipation == 0`` (the rule never
    changed) and for never-treated controls (no cutoff applies).
    """
    if (getattr(results, "anticipation", 0) or 0) <= 0:
        return "", ""
    if getattr(results, "control_group", None) == "never_treated":
        return "", ""
    if getattr(results, "control_cutoff_includes_anticipation", None) is True:
        return (
            " + anticipation",
            " A later adopter responds from ``A_s - anticipation``, which is "
            "why the cutoff includes it.",
        )
    return (
        "",
        " This result does not record which cutoff built its stack, so the "
        "rule shown is unverified: it is the one diff-diff 4.1.0 and earlier "
        "used, which ignores ``anticipation``. If the result was fitted with "
        "one of those versions, a later adopter may be a control while it is "
        "already responding (from ``A_s - anticipation``) and the fit should "
        "be rerun; later versions add ``+ anticipation`` to the cutoff and "
        "record that on the result.",
    )


def describe_target_parameter(results: Any) -> Dict[str, Any]:
    """Return the target-parameter block for a fitted result.

    The block names what scalar the headline number actually
    represents (overall ATT, DID_M, dose-response ATT(d|d), etc.) so
    BR/DR output is self-contained. Baker et al. (2025) Step 2 is
    "Define the target parameter"; this helper does that work for the
    user.

    Shape::

        {
            "name": str,                # stakeholder-facing name
            "definition": str,          # plain-English description
            "aggregation": str,         # machine-readable tag
            "headline_attribute": str,  # which raw attribute the scalar comes from
            "reference": str,           # citation pointer
        }

    Each per-estimator branch cites REGISTRY.md as the single source
    of truth for the canonical wording (per
    ``feedback_verify_claims.md``). All wording choices are
    deliberate:

    - ``ImputationDiD`` / ``TwoStageDiD``: horizon / group tables come
      from post-fit ``results.aggregate('event_study'/'group')`` since
      3.9 (the fit-time ``aggregate`` kwarg was removed at 4.0) and never
      change ``att``. The headline is always the sample-mean
      overall ATT (per BJS 2024 Step 3 with ``w_it = 1/N_1``);
      disambiguate via the event-study or group aggregate if you need
      the horizon / group target.
    - ``CallawaySantAnna``: ``att`` is cohort-size-weighted
      across post-treatment ``ATT(g, t)`` cells regardless of any
      aggregation. The event-study / group tables are produced post-fit
      via ``results.aggregate('event_study'/'group')``; the legacy
      ``event_study_effects`` / ``group_effects`` fields are None on
      every CallawaySantAnna fit since 4.0.
    - ``ContinuousDiD``: the regime (PT vs. SPT) is a user-level
      assumption, not a library setting. The ``definition`` names
      both regime readings (``ATT^loc`` under PT,
      ``ATT^glob`` under SPT) so the user can pick the
      interpretation that matches their assumption.
    - ``WooldridgeDiD``: ``att`` depends on the fit-time
      ``method`` — for OLS ETWFE (``method="ols"``) it is the
      observation-count-weighted average of ``ATT(g, t)``
      coefficients from the saturated regression (weighted by
      survey-weight totals on survey fits, or by cohort shares
      after ``.aggregate("simple", weights="cohort_share")``); for nonlinear
      ETWFE (``method="logit"`` / ``"poisson"``) it is the
      average-structural-function (ASF) contrast across cohort x
      time cells. Both paths preserve ``att`` across
      ``.aggregate("event_study")`` calls (which only populate additional
      event-study tables).
    """
    name = type(results).__name__

    if name == "DiDResults":
        # Covers both ``DifferenceInDifferences`` (2x2 DiD) and
        # ``TwoWayFixedEffects`` (TWFE with unit + time FE). Both
        # estimators return ``DiDResults``; there is no separate
        # ``TwoWayFixedEffectsResults`` class as of this PR
        # (confirmed in PR #347 R1 review). The description covers
        # both interpretations because the result carries no
        # estimator-provenance marker BR/DR can dispatch on. Adding a
        # dedicated TWFE result class (or persisting provenance on
        # DiDResults) is queued as follow-up so this branch can split
        # in a future PR.
        #
        # PR #347 R12 P2: the ``aggregation`` tag is
        # ``"did_or_twfe"`` (not ``"2x2"``) because real TWFE fits
        # can be weighted averages of 2x2 comparisons, potentially
        # with forbidden later-vs-earlier weights. Downstream agents
        # dispatching on ``aggregation`` must not treat this as a
        # clean 2x2 fit — the ambiguity is intrinsic until an
        # estimator-provenance marker exists.
        return {
            "name": "ATT (2x2 or TWFE within-transformed coefficient)",
            "definition": (
                "The average treatment effect on the treated. For "
                "``DifferenceInDifferences``, this is the 2x2 DiD "
                "contrast between treated-unit change and control-unit "
                "change across pre / post. For ``TwoWayFixedEffects``, "
                "this is the coefficient on the treatment-by-post "
                "interaction in a regression with unit and time fixed "
                "effects; under homogeneous treatment effects it is "
                "the ATT, and under heterogeneous effects with staggered "
                "adoption it is a weighted average of 2x2 comparisons "
                "that may include forbidden later-vs-earlier comparisons "
                "(see Goodman-Bacon)."
            ),
            "aggregation": "did_or_twfe",
            "headline_attribute": "att",
            "reference": ("REGISTRY.md Sec. DifferenceInDifferences / TwoWayFixedEffects"),
        }

    if name == "CallawaySantAnnaResults":
        return {
            "name": "overall ATT (cohort-size-weighted average of ATT(g,t))",
            "definition": (
                "A cohort-size-weighted average of group-time ATTs "
                "``ATT(g, t)`` across post-treatment cells (``t >= g``). "
                "``att`` is the simple-aggregation headline regardless "
                "of aggregation choices; event-study and group tables are "
                "produced post-fit via "
                "``results.aggregate('event_study'/'group')``."
            ),
            "aggregation": "simple",
            "headline_attribute": "att",
            "reference": "Callaway & Sant'Anna (2021); REGISTRY.md Sec. CallawaySantAnna",
        }

    if name == "DMLDiDResults":
        # Survey/cluster fits switch the aggregation weight source to cohort
        # masses (survey masses on declared designs; all-ones cohort masses
        # on bare cluster=). survey_metadata is the declared-survey marker;
        # bare cluster= keeps it None and carries its df on df_inference
        # instead. getattr-defaulted reads only: this function is exercised
        # on attribute-less stubs by the exhaustiveness guard.
        _is_survey = getattr(results, "survey_metadata", None) is not None
        _is_clustered = getattr(results, "df_inference", None) is not None
        if getattr(results, "panel", True) is False:
            if _is_survey:
                weight_name = "survey-cohort-mass-weighted"
                weight_clause = (
                    "cell weights are SURVEY cohort masses (per-observation "
                    "design weights summed by cohort; the per-cell "
                    "complete-case ``n_treated`` is display-only; REGISTRY "
                    "DMLDiD survey Note)"
                )
            else:
                # Plain AND bare-cluster RCS: a bare cluster='s synthesized
                # all-ones weights reduce exactly to the fixed row masses.
                weight_name = "cohort-mass-weighted"
                weight_clause = (
                    "cell weights are FIXED cohort row masses (the CS-RCS "
                    "convention, WIF-consistent; the per-cell complete-case "
                    "``n_treated`` is display-only; REGISTRY DMLDiD RCS Note)"
                )
        elif _is_survey or _is_clustered:
            weight_name = "cohort-mass-weighted"
            weight_clause = (
                "cell weights are cohort masses (survey masses on declared "
                "designs; full-cohort counts on bare ``cluster=`` fits — "
                "NOT the no-design per-cell complete-case ``n_treated``; "
                "REGISTRY DMLDiD survey Note)"
            )
        else:
            weight_name = "valid-treated-count-weighted"
            weight_clause = (
                "cell weights are the per-cell "
                "complete-case ``n_treated`` (full cohort masses enter only "
                "the aggregation weight influence function; REGISTRY DMLDiD "
                "complete-case Note)"
            )
        _bad_control = getattr(results, "bad_control", None)
        if _bad_control is not None:
            _w = tuple(getattr(results, "bad_control_covariates", None) or ())
            _w_clause = f" and the bad-control covariates W = {list(_w)!r}" if _w else ""
            score_clause = (
                "estimated by Caetano, Callaway, Payne & Sant'Anna (2026)'s "
                "cross-fitted Neyman-orthogonal bad-control score (Eq. 10) "
                f"with the pre-treatment bad control {_bad_control!r}"
                f"{_w_clause} in the propensity set"
            )
            reference = "Caetano et al. (2026); Chang (2020); REGISTRY.md Sec. DMLDiD"
        else:
            score_clause = (
                "estimated by Chang (2020)'s cross-fitted Neyman-orthogonal " "score (DML2)"
            )
            reference = "Chang (2020); REGISTRY.md Sec. DMLDiD"
        return {
            "name": f"overall ATT ({weight_name} average of ATT(g,t))",
            "definition": (
                f"A per-cell {weight_name} average of "
                "group-time ATTs ``ATT(g, t)`` across post-anticipation "
                "cells (``t >= g - anticipation``; ``t >= g`` when "
                "anticipation=0) — " + weight_clause + " — "
                "where each cell is a conditional-on-covariates ATT "
                + score_clause
                + ". ``att`` is the simple-aggregation "
                "headline; event-study and group tables are produced "
                "post-fit via ``results.aggregate('event_study'/'group')``."
            ),
            "aggregation": "simple",
            "headline_attribute": "att",
            "reference": reference,
        }

    if name == "SunAbrahamResults":
        return {
            "name": "overall ATT (interaction-weighted average of CATT(g, e))",
            "definition": (
                "An interaction-weighted (IW) average of cohort-specific "
                "ATT(g, e) effects estimated via saturated cohort-by-event-time "
                "interactions. Weights are the sample shares of each cohort at "
                "each event time; the headline is the resulting overall ATT."
            ),
            "aggregation": "iw",
            "headline_attribute": "att",
            "reference": "Sun & Abraham (2021); REGISTRY.md Sec. SunAbraham",
        }

    if name == "ImputationDiDResults":
        return {
            "name": "overall ATT (sample-mean imputation average)",
            "definition": (
                "The sample-mean overall ATT ``tau_hat_w = (1/N_1) * sum "
                "tau_hat_it`` across treated observations, where "
                "``tau_hat_it = Y_it - Y_hat_it(0)`` and ``Y_hat_it(0)`` is "
                "imputed from a unit+time fixed-effects model fitted on "
                "untreated observations only (BJS 2024 Step 3). Post-fit "
                "``results.aggregate('event_study'/'group')`` yields the "
                "horizon / group tables and does NOT change ``att`` "
                "— for the horizon or group estimand, consult the "
                "event-study or group aggregate directly."
            ),
            "aggregation": "simple",
            "headline_attribute": "att",
            "reference": "Borusyak-Jaravel-Spiess (2024); REGISTRY.md Sec. ImputationDiD",
        }

    if name == "TwoStageDiDResults":
        return {
            "name": "overall ATT (two-stage residualization average)",
            "definition": (
                "The sample-mean overall ATT recovered from Stage 2 of "
                "Gardner's two-stage procedure: Stage 1 fits unit+time fixed "
                "effects on untreated observations only, and Stage 2 regresses "
                "the residualized outcome on the treatment indicator across "
                "treated observations. Point estimate is algebraically "
                "equivalent to Borusyak-Jaravel-Spiess imputation. As with "
                "ImputationDiD, post-fit ``results.aggregate(...)`` (3.9) "
                "yields the additional tables and does NOT change "
                "``att``."
            ),
            "aggregation": "simple",
            "headline_attribute": "att",
            "reference": "Gardner (2022); REGISTRY.md Sec. TwoStageDiD",
        }

    if name == "StackedDiDResults":
        # M-095: the field is control_group; __setstate__ migration
        # guarantees it exists even on pre-rename pickles, so no
        # clean_control fallback (a getattr default would silently
        # misreport the comparison group after the 4.0 removal).
        clean_control = getattr(results, "control_group", None)
        shift, cutoff_caveat = stacked_control_cutoff_wording(results)
        if clean_control == "never_treated":
            control_clause = "Controls are the never-treated units (``A_s = infinity``)."
        elif clean_control == "strict":
            control_clause = (
                "Controls for each sub-experiment ``a`` are units strictly "
                "untreated across the full pre/post event window "
                f"(``A_s > a + kappa_post + kappa_pre{shift}``).{cutoff_caveat}"
            )
        else:  # "not_yet_treated" or unknown -> default rule
            control_clause = (
                "Controls for each sub-experiment ``a`` are units not yet "
                "treated through the event's post-window "
                f"(``A_s > a + kappa_post{shift}``).{cutoff_caveat}"
            )
        # Each scheme aggregates the sub-experiment ATTs with its own cohort
        # share (Wing et al. 2024, Table 1); a getattr default keeps results
        # stand-ins that predate the field working.
        weighting = getattr(results, "weighting", "aggregate")
        if weighting == "population":
            share_clause = "treated-population-share-weighted"
        elif weighting == "sample_share":
            share_clause = "sample-share-weighted"
        else:
            share_clause = "treated-unit-share-weighted"
        if getattr(results, "survey_metadata", None) is not None:
            mass_clause = "the shares counting those units by their survey weights"
        else:
            mass_clause = "the shares counting those units"
        return {
            "name": "overall ATT (average of post-treatment event-study coefficients)",
            "definition": (
                "The average of post-treatment event-study coefficients "
                "``delta_h`` (h >= -anticipation), estimated from the stacked "
                "sub-experiment panel with delta-method SE. Each sub-"
                "experiment aligns a treated cohort with its clean-control "
                "set over the event window ``[-kappa_pre - anticipation, "
                "+kappa_post]`` and "
                "holds only the units observed at every event time of that "
                "window; each per-horizon ``delta_h`` is the paper's "
                f"``theta_kappa^e`` {share_clause} cross-event "
                f"aggregate, {mass_clause}. The ``att`` headline is the equally-"
                "weighted average of these per-horizon coefficients, not a "
                "separate cross-event weighted aggregate at the ATT level. " + control_clause
            ),
            "aggregation": "stacked",
            "headline_attribute": "att",
            "reference": "Wing-Freedman-Hollingsworth (2024); REGISTRY.md Sec. StackedDiD",
        }

    if name == "WooldridgeDiDResults":
        # PR #347 R4 P2: Wooldridge ETWFE has two identification paths
        # (REGISTRY.md splits them at Sec. WooldridgeDiD): the OLS
        # path computes ``att`` as an observation-count-
        # weighted aggregation of ``ATT(g, t)`` coefficients from the
        # saturated regression, while the nonlinear (logit / Poisson)
        # paths produce an ASF-based ATT from the average-structural-
        # function contrast. ``WooldridgeDiDResults.method`` persists
        # the choice; branch on it so OLS fits aren't mislabeled with
        # nonlinear-ASF wording.
        method = getattr(results, "method", "ols")
        # Name the weights behind the stored ``att``: aggregate("simple") can switch
        # them, and survey results pickled by 4.2.1 or earlier carry counts.
        if getattr(results, "aggregation_weights", {}).get("simple") == "cohort_share":
            cell_w = "cohort-share"
        elif getattr(results, "_survey_cell_weights", False):
            cell_w = "survey-weight-total"
        else:
            cell_w = "observation-count"
        if method == "ols":
            return {
                "name": (
                    f"overall ATT ({cell_w}-weighted average of "
                    "ATT(g,t) from saturated OLS ETWFE)"
                ),
                "definition": (
                    "The overall ATT under OLS ETWFE (Wooldridge 2025): the "
                    "saturated regression fits cohort x time ATT(g, t) "
                    "coefficients, and ``att`` is their "
                    f"{cell_w}-weighted average across post-"
                    'treatment cells. Calling ``.aggregate("event_study")`` '
                    "populates additional event-study tables but does NOT "
                    "change the ``att`` scalar."
                ),
                "aggregation": "simple",
                "headline_attribute": "att",
                "reference": ("Wooldridge (2025); REGISTRY.md Sec. WooldridgeDiD (OLS path)"),
            }
        return {
            "name": (
                f"overall ATT (ASF-based average from Wooldridge ETWFE, " f"method={method!r})"
            ),
            "definition": (
                f"The overall ATT under Wooldridge ETWFE with a nonlinear "
                f"link function (``method={method!r}``, typically logit or "
                f"Poisson QMLE): the average-structural-function (ASF) "
                f"contrast between treated and counterfactual untreated "
                f"outcomes averaged across cohort x time cells with "
                f"{cell_w} weights. The ASF handles the "
                f"nonlinearity; OLS ETWFE uses the saturated-regression "
                f'coefficient path instead. Calling ``.aggregate("event_study")`` '
                f"populates additional event-study tables but does NOT "
                f"change the ``att`` scalar."
            ),
            "aggregation": "simple",
            "headline_attribute": "att",
            "reference": (
                "Wooldridge (2023, 2025); REGISTRY.md Sec. WooldridgeDiD " "(nonlinear / ASF path)"
            ),
        }

    if name == "EfficientDiDResults":
        # PR #347 R7 P1: the BR/DR headline ``att`` is the
        # library's cohort-size-weighted average over post-treatment
        # ``(g, t)`` cells (see ``efficient_did.py`` around line 1274
        # and REGISTRY.md Sec. EfficientDiD). This is distinct from
        # the paper's ``ES_avg`` uniform event-time average.
        # Disambiguating this in the stakeholder-facing definition
        # keeps the user from mistaking one for the other — the
        # regime (PT-All vs PT-Post) describes identification, not
        # the aggregation choice for the headline scalar.
        pt_assumption = getattr(results, "pt_assumption", "all")
        library_aggregation_note = (
            " The BR/DR headline ``att`` is the library's "
            "cohort-size-weighted average of ATT(g, t) over post-"
            "treatment cells, NOT the paper's ``ES_avg`` uniform event-"
            "time average (see REGISTRY.md Sec. EfficientDiD for the "
            "distinction)."
        )
        if pt_assumption == "post":
            return {
                "name": "overall ATT under PT-Post (single-baseline)",
                "definition": (
                    "The overall ATT identified under the weaker PT-Post "
                    "regime (parallel trends hold only in post-treatment "
                    "periods). The baseline is period ``g - 1`` only; the "
                    "estimator is just-identified and reduces to standard "
                    "single-baseline DiD (Corollary 3.2)." + library_aggregation_note
                ),
                "aggregation": "pt_post_single_baseline",
                "headline_attribute": "att",
                "reference": "Chen-Sant'Anna-Xie (2025) Cor. 3.2; REGISTRY.md Sec. EfficientDiD",
            }
        return {
            "name": "overall ATT under PT-All (over-identified combined)",
            "definition": (
                "The overall ATT identified under the stronger PT-All regime "
                "(parallel trends hold for all groups and all periods). The "
                "estimator is over-identified (Lemma 2.1) and applies "
                "optimal-combination weights to achieve the semiparametric "
                "efficiency bound on the no-covariate path." + library_aggregation_note
            ),
            "aggregation": "pt_all_combined",
            "headline_attribute": "att",
            "reference": "Chen-Sant'Anna-Xie (2025) Lemma 2.1; REGISTRY.md Sec. EfficientDiD",
        }

    if name == "ContinuousDiDResults":
        return {
            "name": "overall ATT (dose-aggregated)",
            "definition": (
                "The overall ATT aggregated across treated dose levels. Under "
                "Parallel Trends (PT) this identifies ``ATT^loc`` — the "
                "binarized ATT for treated-vs-untreated; under Strong Parallel "
                "Trends (SPT) it identifies ``ATT^glob`` — the population "
                "average ATT across dose levels. The regime is a user-level "
                "assumption, not a library setting; the dose-response curve "
                "``ATT(d)`` / marginal effect ``ACRT(d)`` / per-dose "
                "``ATT(d|d)`` are available on the result object for "
                "dose-specific inference."
            ),
            "aggregation": "dose_overall",
            "headline_attribute": "att",
            "reference": "Callaway-Goodman-Bacon-Sant'Anna (2024); REGISTRY.md Sec. ContinuousDiD",
        }

    if name == "TripleDifferenceResults":
        # One container, two designs since 4.0 (row M-014): dispatch on the
        # ``design`` discriminator, never on a class name.
        if results_design(results) == "staggered":
            return {
                "name": "overall ATT (cohort-weighted staggered triple-difference)",
                "definition": (
                    "A cohort-weighted aggregate of per-(g, g_c, t) triple-"
                    "difference ATTs ``DDD(g, g_c, t)`` via the GMM optimal-"
                    "combination weighting. Extends the DDD cancellation to "
                    "staggered adoption timing with a third (eligibility) "
                    "dimension."
                ),
                "aggregation": "staggered_ddd",
                "headline_attribute": "att",
                "reference": "Ortiz-Villavicencio & Sant'Anna (2025); REGISTRY.md Sec. StaggeredTripleDifference",
            }
        return {
            "name": "ATT (triple-difference)",
            "definition": (
                "The ATT identified via the DDD cancellation "
                "``DDD = DiD_A + DiD_B - DiD_C`` across the Group x Period x "
                "Eligibility cells. Differences out group-specific and period-"
                "specific unobservables without requiring separate parallel-"
                "trends assumptions between each cell pair."
            ),
            "aggregation": "ddd",
            "headline_attribute": "att",
            "reference": "Ortiz-Villavicencio & Sant'Anna (2025); REGISTRY.md Sec. TripleDifference",
        }

    if name == "ChaisemartinDHaultfoeuilleResults":
        l_max = getattr(results, "L_max", None)
        has_controls = getattr(results, "covariate_residuals", None) is not None
        # PR #347 R9 P1: read the persisted ``trends_linear`` flag
        # directly rather than inferring from
        # ``linear_trends_effects is not None``. The estimator can set
        # ``linear_trends_effects = None`` when the cumulated-horizon
        # dict is empty (no estimable horizons) while still
        # unconditionally NaN-ing ``att`` under
        # ``trends_linear=True`` + ``L_max >= 2``
        # (``chaisemartin_dhaultfoeuille.py:2828-2834``). The previous
        # inference missed that edge case; the new explicit flag
        # (persisted on ``ChaisemartinDHaultfoeuilleResults``) closes
        # the gap. Older fits without the persisted flag fall back to
        # the legacy inference.
        _persisted = getattr(results, "trends_linear", None)
        if isinstance(_persisted, bool):
            has_trends = _persisted
        else:
            has_trends = getattr(results, "linear_trends_effects", None) is not None
        reference = (
            "de Chaisemartin & D'Haultfoeuille (2020, 2024); "
            "REGISTRY.md Sec. ChaisemartinDHaultfoeuille"
        )
        # PR #347 R2 P1 review: mirror the exact ``att``
        # contract from ``chaisemartin_dhaultfoeuille.py`` lines
        # 2602-2634 (L_max>=2 overrides with cost-benefit ``delta``,
        # NaN if non-estimable) and lines 2828-2834 (``trends_linear``
        # + ``L_max>=2`` suppresses the scalar entirely with NaN).
        # The result class's own ``_estimand_label`` at
        # ``chaisemartin_dhaultfoeuille_results.py:454-490`` is the
        # source-of-truth; this branch tracks that logic.

        # Trends + L_max>=2: ``att`` is NaN. No scalar aggregate;
        # per-horizon effects are on ``linear_trends_effects``.
        if has_trends and l_max is not None and l_max >= 2:
            # PR #347 R12 P1: distinguish the populated-surface case
            # (``linear_trends_effects`` has horizons) from the
            # empty-surface subcase (``linear_trends_effects is
            # None``: requested ``trends_linear=True`` but no
            # horizons survived). Pointing users to a nonexistent
            # dict in the latter is dead-end guidance.
            horizon_surface_empty = getattr(results, "linear_trends_effects", None) is None
            if has_controls:
                estimand_label = "DID^{X,fd}_l"
            else:
                estimand_label = "DID^{fd}_l"
            if horizon_surface_empty:
                # PR #347 R14 P1: name the estimand label with the
                # covariate-adjusted form (``DID^{X,fd}_l``) when
                # covariates are active rather than hardcoding
                # ``DID^{fd}_l``. The native result label already
                # handles this; propagate to the reporting-layer
                # prose.
                definition_text = (
                    "Under ``trends_linear=True`` with ``L_max >= 2``, the "
                    "estimator intentionally does NOT produce a scalar "
                    "aggregate in ``att`` (it is NaN by design, "
                    "matching R's ``did_multiplegt_dyn`` with "
                    "``trends_lin=TRUE``). On this fit, no cumulated level "
                    f"effects ``{estimand_label}`` survived estimation "
                    "(the horizon surface is empty — either no eligible "
                    "switchers at any positive horizon or all horizons "
                    "were dropped). There is no scalar headline AND no "
                    "per-horizon table to fall back on; re-fit with a "
                    "larger ``L_max`` or with ``trends_linear=False`` if "
                    "you need a reportable estimand."
                )
            else:
                estimand_label = estimand_label + " (see linear_trends_effects)"
                definition_text = (
                    "Under ``trends_linear=True`` with ``L_max >= 2``, the "
                    "estimator intentionally does NOT produce a scalar "
                    "aggregate in ``att`` (it is NaN by design, "
                    "matching R's ``did_multiplegt_dyn`` with "
                    "``trends_lin=TRUE``). Per-horizon cumulated level "
                    "effects ``DID^{fd}_l`` (or ``DID^{X,fd}_l`` when "
                    "covariates are active) live on "
                    "``results.linear_trends_effects[l]``. Consult those "
                    "rather than the headline."
                )
            return {
                "name": estimand_label,
                "definition": definition_text,
                "aggregation": "no_scalar_headline",
                "headline_attribute": None,
                "reference": reference,
            }

        if l_max is None:
            # DID_M — period-aggregated contemporaneous-switch ATT.
            base, agg_base, base_label = (
                "DID_M",
                "M",
                "period-aggregated contemporaneous-switch ATT",
            )
            definition_core = (
                "The contemporaneous-switch ATT averaged across switching "
                "periods. At each period the estimator contrasts joiners "
                "(``D: 0 -> 1``), leavers (``D: 1 -> 0``), and stable-"
                "control cells that share the same treatment state across "
                "adjacent periods; ``DID_M`` averages these per-period "
                "contrasts. It covers every switch, not only each group's "
                "first, and assumes past treatment has no lasting effect. "
                "A period whose switchers have no control counts as zero."
            )
        elif l_max == 1:
            # DID_1 — single-horizon per-group estimand.
            base, agg_base, base_label = (
                "DID_1",
                "DID_1",
                "single-horizon per-group dynamic ATT",
            )
            definition_core = (
                "The per-group dynamic ATT at event horizon ``l = 1`` "
                "post-switch (Equation 3 of the dCDH dynamic companion "
                "paper). It averages ``DID_{g,1}`` over first switches in "
                "both directions, with the sign of downward switches "
                "reversed. Each switching group is compared with groups that "
                "have the same first-period treatment ``D_{g,1}`` and have "
                "not switched yet; switchers without such a group are left "
                "out. This is not the per-period ``DID_M``, which averages "
                "every switch and uses other controls: the two can cover "
                "different switches and differ widely, even when each group "
                "switches once (see the Methodology Registry note comparing "
                "``DID_1`` and ``DID_M``, ChaisemartinDHaultfoeuille section)."
            )
        else:
            # L_max >= 2: cost-benefit delta aggregate.
            base, agg_base, base_label = (
                "delta",
                "delta",
                "cost-benefit cross-horizon aggregate",
            )
            definition_core = (
                "The cost-benefit aggregate of the dCDH dynamic companion "
                "paper (Equation 17, truncated at ``L_max``): the summed "
                "switcher effects over horizons ``1..L_max`` divided by the "
                "summed treatment increments, an effect per unit of "
                "treatment. Equivalently ``delta = sum_l w_l * DID_l`` with "
                "the Lemma 4 weights ``w_l = N_l / total_dose`` (see the "
                "Methodology Registry, ChaisemartinDHaultfoeuille "
                "section). ``att`` holds this delta when "
                "``L_max >= 2``. The library computes delta only when the "
                "pooled denominator ``total_dose`` is positive; otherwise "
                "``att``, ``se``, ``t_stat``, ``p_value`` and ``conf_int`` "
                "are NaN (a fit "
                "with no eligible switcher at horizon 1 raises an error "
                "instead). Equation 17 is stated under "
                "Assumption 7 (no treatment below its baseline)."
            )
            _cb = getattr(results, "cost_benefit_delta", None)
            if isinstance(_cb, dict) and "total_dose" not in _cb:
                # Results from a version before the Equation 17 weights
                # (no ``total_dose`` key) hold the dose-share average.
                definition_core = (
                    "The cost-benefit aggregate as computed before the "
                    "Equation 17 weights: ``delta = sum_l w_l * DID_l`` with "
                    "dose-share weights ``w_l = dose_l / sum_l' dose_l'``, a "
                    "weighted average of the outcome-scale horizon effects. "
                    "It equals the paper's per-unit Equation 17 quantity "
                    "when the average treatment increment is 1 at every "
                    "horizon (for example sustained binary adoption); refit "
                    "with the current version for the per-unit delta. "
                    "``att`` holds this delta when ``L_max >= 2``."
                )
            elif isinstance(_cb, dict) and _cb.get("has_baseline_crossing"):
                _also = " (leavers are also present)" if _cb.get("has_leavers") else ""
                _td = _cb.get("total_dose")
                if isinstance(_td, (int, float)) and not _td > 0:
                    # Only crossing paths can make the signed increments of
                    # eligible switchers sum to a non-positive total.
                    definition_core += (
                        " On this fit the signed treatment increments sum to "
                        f"{_td:g} (``total_dose``), and the library computes "
                        "delta only for a positive pooled dose, so the "
                        "headline is NaN."
                    )
                definition_core += (
                    " On this fit a switcher's treatment crosses back past "
                    f"its baseline{_also}, so Assumption 7 fails within a "
                    "switch direction: delta is the library's pooled ratio "
                    "with each group's increments signed by the direction of "
                    "its first switch, not the paper's cost-benefit quantity, "
                    "and splitting by direction (``delta_joiners`` / "
                    "``delta_leavers``) does not restore that reading, since "
                    "the crossing paths stay in their direction's ratio. At "
                    "horizons that include a crossing path, ``DID_l`` is a "
                    "first-switch-signed contrast of the realized treatment "
                    "paths against the baseline path; its reading as the "
                    "effect of a weakly higher (or lower) dose requires the "
                    "paper's no-crossing Assumption 5."
                )
            elif isinstance(_cb, dict) and _cb.get("has_leavers"):
                definition_core += (
                    " On this fit Assumption 7 fails (leavers are present), "
                    "so delta is the library's pooled ratio with each group's "
                    "increments signed by its switch direction, not the "
                    "paper's cost-benefit quantity; the paper recommends "
                    "separate analyses by switch direction, reported as "
                    "``delta_joiners`` / ``delta_leavers`` on "
                    "``cost_benefit_delta``."
                )

        # Suffix for controls / trends. ``trends_linear`` + ``L_max >= 2``
        # was handled above (no-scalar case); here ``has_trends`` can
        # only co-occur with ``L_max in {None, 1}`` (or ``L_max == None``
        # where the no-scalar rule does not apply).
        if has_controls and has_trends:
            suffix, agg_suffix, suffix_clause = (
                "^{X,fd}",
                "_x_fd",
                " Identification is conditional on the first-stage "
                "covariates and allows group-specific linear pre-trends.",
            )
        elif has_controls:
            suffix, agg_suffix, suffix_clause = (
                "^X",
                "_x",
                " Identification is conditional on the first-stage " "covariates.",
            )
        elif has_trends:
            suffix, agg_suffix, suffix_clause = (
                "^{fd}",
                "_fd",
                " The identifying restriction allows group-specific linear " "pre-trends.",
            )
        else:
            suffix, agg_suffix, suffix_clause = "", "", ""

        # Assemble the name label to match the result class's
        # ``_estimand_label()``: for ``delta``, suffix follows the base
        # (``delta^X``); for DID variants, suffix goes on ``DID`` with
        # the subscript preserved (``DID^X_1``, ``DID^{fd}_M``).
        if base == "delta":
            name_label = f"delta{suffix}" if suffix else "delta"
        elif suffix:
            did_part = base.split("_")[0]
            sub_part = base.split("_")[1] if "_" in base else ""
            name_label = f"{did_part}{suffix}_{sub_part}" if sub_part else f"{did_part}{suffix}"
        else:
            name_label = base

        return {
            "name": f"{name_label} ({base_label})",
            "definition": definition_core + suffix_clause,
            "aggregation": agg_base + agg_suffix,
            "headline_attribute": "att",
            "reference": reference,
        }

    if name == "SyntheticDiDResults":
        return {
            "name": "synthetic-DiD ATT (time- and unit-weighted synthetic-control comparison)",
            "definition": (
                "The treatment-effect contrast ``tau_hat^{sdid} = sum_t "
                "lambda_t (Y_bar_{tr, t} - sum_j omega_j Y_{j, t})`` between "
                "the treated group and a synthetic-control composed of "
                "unit-weighted donors (``omega_j``) aggregated with time-"
                "weighted pre-period matching weights (``lambda_t``). "
                "Identification is through the weighted parallel-trends "
                "analogue rather than unconditional PT."
            ),
            "aggregation": "synthetic",
            "headline_attribute": "att",
            "reference": "Arkhangelsky et al. (2021); REGISTRY.md Sec. SyntheticDiD",
        }

    if name == "BaconDecompositionResults":
        # BaconDecompositionResults is a diagnostic, not an estimator:
        # BR refuses it (raises TypeError), but DR accepts it as a
        # read-out and the schema needs a target-parameter block.
        # The "target parameter" of a Bacon decomposition is the TWFE
        # coefficient it is decomposing — named here for schema
        # completeness.
        return {
            "name": "TWFE ATT being decomposed",
            "definition": (
                "Goodman-Bacon decomposition is a diagnostic of the TWFE "
                "coefficient ``twfe_estimate``: it partitions TWFE weights "
                "across treated-vs-never, earlier-vs-later, and "
                "later-vs-earlier (forbidden) 2x2 comparisons. The scalar "
                "``twfe_estimate`` is the weighted sum of these 2x2 DiDs."
            ),
            "aggregation": "twfe",
            "headline_attribute": "twfe_estimate",
            "reference": "Goodman-Bacon (2021); REGISTRY.md Sec. BaconDecomposition",
        }

    if name == "TROPResults":
        return {
            "name": "TROP ATT (factor-model-adjusted weighted average)",
            "definition": (
                "A weighted average of per-(unit, time) treatment effects "
                "``tau_hat_{it}(lambda_hat)`` estimated under low-rank factor-"
                "model identification. Unobserved heterogeneity is captured "
                "through latent factor loadings rather than a parallel-trends "
                "assumption; the aggregate averages across treated cells with "
                "weights ``W_{it}``."
            ),
            "aggregation": "factor_model",
            "headline_attribute": "att",
            "reference": "REGISTRY.md Sec. TROP",
        }

    if name == "SyntheticControlResults":
        return {
            "name": "SCM ATT (mean post-treatment gap for the single treated unit)",
            "definition": (
                "The average over the post-treatment periods of the gap "
                "``alpha_hat_{1t} = Y_{1t} - sum_j w_j Y_{jt}`` between the single "
                "treated unit and its donor-weighted synthetic control (Abadie, "
                "Diamond & Hainmueller 2010). There is no population-averaging or "
                "sampling estimand — it is the effect on the one treated unit; "
                "significance is assessed by in-space placebo permutation inference "
                "(no analytical standard error)."
            ),
            "aggregation": "single_unit_gap",
            "headline_attribute": "att",
            "reference": "REGISTRY.md Sec. SyntheticControl",
        }

    if name == "SpilloverDiDResults":
        return {
            "name": "total effect on the treated (Butts spillover-aware ATT)",
            "definition": (
                "The total effect on the treated ``tau_total`` from Butts (2021) "
                "ring-indicator spillover DiD: the effect of a unit's own "
                "treatment plus the spillovers it receives from nearby treated "
                "units, relative to no treatment and no exposure. It is "
                "identified off FAR-AWAY control observations: currently "
                "untreated rows (never- or not-yet-treated units) beyond "
                "``d_bar`` (Assumption 5). The per-ring ``spillover_effects`` "
                "are separate estimates of the spillover onto near-control "
                "units, relaxing SUTVA within the treated units' spatial "
                "neighborhood. ``att`` is the headline total effect; with "
                "``event_study=True`` it is the share-weighted average of the "
                "post-treatment event-study coefficients (``k >= 0``, with "
                "event time measured from ``first_treat - anticipation``), which "
                "are available on the result object for disaggregated "
                "inference. Leads use only untreated, unexposed rows; a "
                "not-yet-treated unit already exposed to an earlier cohort "
                "enters the ring coefficients instead."
            ),
            "aggregation": "spillover",
            "headline_attribute": "att",
            "reference": "Butts (2021); REGISTRY.md Sec. SpilloverDiD",
        }

    # Marked diagnostic results (spec section 3.5): no causal-effect
    # inference row exists, so no ATT-style target parameter applies.
    # The named ``BaconDecompositionResults`` branch above returns first
    # (its block documents the TWFE coefficient being decomposed). This
    # branch is defensive depth for direct callers: BR / DR reject
    # marked non-Bacon diagnostics before ever calling this helper.
    if isinstance(results, Diagnostic):
        return {
            "name": f"Diagnostic result ({name})",
            "definition": (
                f"``{name}`` is a diagnostic result: it assesses a design, "
                "an identifying assumption, or robustness, and carries no "
                "causal-effect inference row. There is no target parameter; "
                "interpret it alongside the primary estimator's results."
            ),
            "aggregation": "diagnostic",
            "headline_attribute": "",
            "reference": "API reference: diff_diff.Diagnostic (Results page)",
        }

    # Default: unrecognized result class. Fall through with a neutral
    # block — agents / downstream consumers can still dispatch on
    # ``aggregation="unknown"`` and fall back to generic ATT narration.
    return {
        "name": "ATT (unrecognized result class)",
        "definition": (
            f"The target parameter for ``{name}`` is not specifically "
            "documented in BR/DR. Defaulting to generic ATT narration; see "
            "the estimator's own documentation for the canonical estimand."
        ),
        "aggregation": "unknown",
        "headline_attribute": "att",
        "reference": "REGISTRY.md",
    }
