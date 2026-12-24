"""Working columns never collide with user columns (backlog #1048).

Fits add working columns (``_never_treated``, ``_y_tilde``, ``_lead_{h}``, ...) to a copy
of the user's data. Each takes a name the data does not use
(:mod:`diff_diff._working_names`), so a user column with that name - in any role, or an
unused extra column - can never be overwritten or read in place of the working column.
Output tables that add fixed names next to user columns follow the same rule.

The property tests record every column label a fit uses (``record_names``), then for each
such name (a) rename each column the recipe passes to it and (b) add an extra column under
it, and check that every numeric output is unchanged. With that extra column in the data
the fit's working column takes the name plus ``_``, so (c) a role pointed at that name
(absent from the data) must raise, and (d) a role column renamed to it (a second
collision) must again give the ordinary outputs. Documented loud refusals
(``DOCUMENTED_REFUSALS``) must keep raising.
"""

import collections
import dataclasses
import itertools
import os
import re
import warnings
import zlib
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
import pytest
from working_columns import record_names

import diff_diff
from diff_diff import SurveyDesign
from tests.test_input_contract import (
    RECIPES,
    _extract,
    _flatten,
    _roster,
    _staggered_panel,
)

# --------------------------------------------------------------------------- #
# Recipes
# --------------------------------------------------------------------------- #


@dataclasses.dataclass(frozen=True)
class Recipe:
    """One fit: constructor kwargs, data, fit kwargs, and post-fit calls.

    ``post`` entries: ``"aggregate:<level>"`` calls ``result.aggregate(level)``,
    ``"call:<name>"`` calls ``result.<name>()``, ``"attr:<name>"`` reads an attribute.
    ``heavy`` recipes are skipped in pure-Python mode and sampled harder in CI.
    """

    label: str
    ctor: Dict[str, Any]
    data: pd.DataFrame
    kw: Dict[str, Any]
    post: Tuple[str, ...] = ()
    heavy: bool = False


def _panel():
    panel = _staggered_panel()
    rng = np.random.default_rng(1)
    panel["xt"] = rng.normal(size=len(panel))
    panel["w"] = 1.0 + (panel["unit"] % 3)
    panel["psu"] = panel["unit"] % 10
    panel["state"] = panel["unit"] // 4
    return panel


PANEL = _panel()
BLOCK = PANEL[PANEL["first_treat"].isin([0, 4])].reset_index(drop=True)
SA = dict(outcome="outcome", unit="unit", time="time", first_treat="first_treat")
LP = dict(outcome="outcome", unit="unit", time="time", treatment="treated")


def _dcdh_data():
    data = RECIPES["ChaisemartinDHaultfoeuille"][0][2].copy()
    rng = np.random.default_rng(1)
    data["c1"] = rng.normal(size=len(data))
    data["c2"] = (rng.random(len(data)) > 0.5).astype(float)
    data["w"] = 1.0 + (data["group"] % 3)
    return data


DCDH = _dcdh_data()
DK = dict(outcome="outcome", unit="group", time="period", treatment="treatment")


def _base(name):
    """The test_input_contract recipes, as Recipe objects."""
    return [Recipe(label, ctor, data, dict(kw)) for label, ctor, data, kw in RECIPES[name]]


def _with_column(data, name, values):
    out = data.copy()
    out[name] = values
    return out


def _recipes():
    rng = np.random.default_rng(2)
    did2 = RECIPES["ChangesInChanges"][0][2]
    did2x = _with_column(did2, "x1", rng.normal(size=len(did2)))
    cont = RECIPES["ContinuousDiD"][0][2]
    contx = _with_column(cont, "x1", np.repeat(rng.normal(size=cont["unit"].nunique()), 4))
    rd = RECIPES["RegressionDiscontinuity"][0][2]
    rdx = _with_column(rd, "z", rng.normal(size=len(rd)))
    ddd = RECIPES["TripleDifference"][0][2]
    dddx = _with_column(ddd, "x1", rng.normal(size=len(ddd)))
    sddd_g = diff_diff.generate_staggered_ddd_data(seed=1, add_covariates=True).rename(
        columns={"first_treat": "g"}
    )
    sc = RECIPES["SyntheticControl"][0][2]
    cs = dict(control_group="not_yet_treated", estimation_method="reg")
    survey = SurveyDesign(weights="w", psu="psu")
    return {
        "BaconDecomposition": _base("BaconDecomposition")
        + [Recipe("survey", {}, PANEL, dict(SA, survey_design=SurveyDesign(weights="w")))],
        "CallawaySantAnna": _base("CallawaySantAnna")
        + [
            Recipe(
                "nyt_cov",
                cs,
                PANEL,
                dict(SA, covariates=["x1", "x2"]),
                ("aggregate:event_study",),
            ),
            Recipe(
                "survey_cov",
                dict(cluster="state"),
                PANEL,
                dict(SA, covariates=["xt"], survey_design=SurveyDesign(weights="w")),
            ),
        ],
        "ChainedDiD": _base("ChainedDiD")
        + [Recipe("cov", dict(cluster="state"), PANEL, dict(SA, covariates=["x1"]))],
        "ChaisemartinDHaultfoeuille": _base("ChaisemartinDHaultfoeuille")
        + [
            Recipe(
                "cov",
                {},
                DCDH,
                dict(DK, L_max=1, covariates=["c1", "c2"]),
                ("attr:twfe_weights", "attr:twfe_beta_fe"),
            ),
            Recipe(
                "cov_survey",
                {},
                DCDH,
                dict(DK, L_max=1, covariates=["c1", "c2"], survey_design=SurveyDesign(weights="w")),
            ),
        ],
        "ChangesInChanges": _base("ChangesInChanges")
        + [
            Recipe(
                "cov",
                dict(n_bootstrap=0),
                did2x,
                dict(outcome="outcome", treatment="treated", time="post", covariates=["x1"]),
            )
        ],
        "ContinuousDiD": _base("ContinuousDiD")
        + [
            Recipe(
                "cov",
                {},
                contx,
                dict(
                    outcome="outcome",
                    unit="unit",
                    time="period",
                    first_treat="first_treat",
                    dose="dose",
                    covariates=["x1"],
                ),
            )
        ],
        "DMLDiD": _base("DMLDiD"),
        "DifferenceInDifferences": _base("DifferenceInDifferences")
        + [
            Recipe(
                "absorb",
                {},
                BLOCK,
                dict(outcome="outcome", treatment="grp", post="post", absorb=["unit"]),
            ),
            Recipe(
                "cov_fe_cluster",
                dict(cluster="state"),
                BLOCK,
                dict(
                    outcome="outcome",
                    treatment="grp",
                    post="post",
                    covariates=["x1"],
                    fixed_effects=["state"],
                ),
            ),
        ],
        "DurationDiD": _base("DurationDiD"),
        "EfficientDiD": _base("EfficientDiD")
        + [Recipe("cov", {}, PANEL, dict(SA, covariates=["x1", "x2"]))],
        "HeterogeneousAdoptionDiD": _base("HeterogeneousAdoptionDiD"),
        "ImputationDiD": _base("ImputationDiD")
        + [
            Recipe(
                "pretrends_cov",
                dict(pretrends=True),
                PANEL,
                dict(SA, covariates=["x1", "xt"]),
                ("call:pretrend_test", "aggregate:event_study", "attr:treatment_effects"),
            ),
            Recipe("survey", {}, PANEL, dict(SA, covariates=["xt"], survey_design=survey)),
        ],
        "LPDiD": _base("LPDiD")
        + [
            Recipe(
                "lags_pmd",
                dict(pre_window=2, post_window=2, pmd=2),
                PANEL,
                dict(LP, ylags=1, dylags=1),
            ),
            Recipe(
                "rw_ra",
                dict(pre_window=2, post_window=2, reweight=True),
                PANEL,
                dict(LP, covariates=["x1"]),
            ),
            Recipe(
                "rw", dict(pre_window=2, post_window=2, reweight=True, pmd="max"), PANEL, dict(LP)
            ),
            Recipe(
                "nonabs",
                dict(pre_window=2, post_window=2, non_absorbing="first_entry"),
                PANEL,
                dict(LP),
            ),
            Recipe("survey", {}, PANEL, dict(LP, survey_design=survey)),
            Recipe(
                "absorb_cluster",
                dict(pre_window=2, post_window=2, cluster="state"),
                PANEL,
                dict(LP, absorb=["state"]),
            ),
        ],
        "LWDiD": _base("LWDiD")
        + [
            Recipe(
                "demeanq",
                dict(rolling="demeanq"),
                BLOCK,
                dict(LP, covariates=["x1"]),
            ),
            Recipe("detrendq", dict(rolling="detrendq"), BLOCK, dict(LP)),
            Recipe("cov_cluster", dict(cluster="state"), BLOCK, dict(LP, covariates=["x1"])),
        ],
        "RDPlot": _base("RDPlot")
        + [Recipe("cov", {}, rdx, dict(outcome="y", running="x", covariates=["z"]))],
        "RegressionDiscontinuity": _base("RegressionDiscontinuity")
        + [Recipe("cov", {}, rdx, dict(outcome="y", running="x", covariates=["z"]))],
        "SpilloverDiD": _base("SpilloverDiD"),
        "StackedDiD": [
            Recipe(r.label, r.ctor, r.data, r.kw, ("attr:stacked_data",))
            for r in _base("StackedDiD")
        ]
        + [
            Recipe(
                "cov",
                dict(balance="entropy"),
                PANEL,
                dict(SA, covariates=["x1"]),
                ("attr:stacked_data",),
            )
        ],
        "SunAbraham": _base("SunAbraham")
        + [
            Recipe("cov", {}, PANEL, dict(SA, covariates=["x1", "xt"])),
            Recipe("survey", {}, PANEL, dict(SA, survey_design=survey)),
        ],
        "SyntheticControl": [
            Recipe(r.label, r.ctor, r.data, r.kw, heavy=True) for r in _base("SyntheticControl")
        ]
        + [
            Recipe(
                "predictors",
                dict(seed=0, n_starts=1),
                sc,
                dict(
                    outcome="outcome",
                    treatment="treatment",
                    unit="unit",
                    time="period",
                    predictors=["x1", "x2"],
                ),
            )
        ],
        "SyntheticDiD": _base("SyntheticDiD")
        + [
            Recipe(
                "cov",
                dict(n_bootstrap=10, seed=0),
                BLOCK,
                dict(
                    outcome="outcome",
                    treatment="grp",
                    unit="unit",
                    time="time",
                    post_periods=[4, 5, 6, 7, 8],
                    covariates=["xt"],
                ),
            )
        ],
        "TROP": [Recipe(r.label, r.ctor, r.data, r.kw, heavy=True) for r in _base("TROP")],
        "TripleDifference": _base("TripleDifference")
        + [
            Recipe(
                "2x2x2_cov",
                {},
                dddx,
                dict(
                    outcome="outcome",
                    group="group",
                    partition="partition",
                    post="time",
                    covariates=["x1"],
                ),
            ),
            Recipe(
                "staggered_g_cov",
                {},
                sddd_g,
                dict(
                    outcome="outcome",
                    unit="unit",
                    time="period",
                    first_treat="g",
                    partition="eligibility",
                    covariates=["x1", "x2"],
                ),
                ("aggregate:event_study", "aggregate:group"),
            ),
        ],
        "TwoStageDiD": _base("TwoStageDiD")
        + [
            Recipe(
                "cov_boot",
                dict(n_bootstrap=20, seed=0),
                PANEL,
                dict(SA, covariates=["x1", "xt"]),
                ("aggregate:total", "attr:treatment_effects"),
            ),
            Recipe("survey", {}, PANEL, dict(SA, covariates=["xt"], survey_design=survey)),
        ],
        "TwoWayFixedEffects": _base("TwoWayFixedEffects")
        + [
            Recipe(
                "static_hc2",
                dict(vcov_type="hc2"),
                BLOCK,
                dict(outcome="outcome", treatment="d", post="post", unit="unit"),
            ),
            Recipe(
                "es_pooled",
                {},
                PANEL,
                dict(
                    outcome="outcome",
                    treatment="grp",
                    unit="unit",
                    time="time",
                    event_study=True,
                    spec="pooled",
                    post_periods=[4, 5, 6, 7, 8],
                ),
            ),
            Recipe(
                "cov_cluster",
                dict(cluster="state"),
                BLOCK,
                dict(outcome="outcome", treatment="d", post="post", unit="unit", covariates=["x1"]),
            ),
            Recipe(
                "es_cov",
                {},
                PANEL,
                dict(
                    outcome="outcome",
                    treatment="grp",
                    unit="unit",
                    time="time",
                    event_study=True,
                    post_periods=[4, 5, 6, 7, 8],
                    covariates=["xt"],
                ),
            ),
        ],
        "WooldridgeDiD": _base("WooldridgeDiD")
        + [Recipe("exovar", {}, PANEL, dict(SA, exovar=["xt"]))],
    }


WORKING_COLUMN_RECIPES: Dict[str, List[Recipe]] = _recipes()

# Working names each estimator uses (from the collision inventory). They are tested even
# when recording misses them (a path the recipe does not record, a name used only by a
# presence check).
KNOWN_WORKING_NAMES: Dict[str, Tuple[str, ...]] = {
    "BaconDecomposition": ("_treated", "_post"),
    "CallawaySantAnna": ("_never_treated", "_treated"),
    "ChainedDiD": ("_never_treated",),
    "ChaisemartinDHaultfoeuille": ("_w_", "_wy_", "y_gt", "w_gt", "d_gt", "n_gt"),
    "ChangesInChanges": (),
    "ContinuousDiD": ("_never_treated",),
    "DMLDiD": ("_never_treated",),
    "DifferenceInDifferences": ("_treat_time", "outcome_demeaned", "const"),
    "DurationDiD": (),
    "EfficientDiD": ("_never_treated",),
    "HeterogeneousAdoptionDiD": (),
    "ImputationDiD": ("_never_treated", "_treated", "_rel_time", "_lead_-2", "tau_hat", "weight"),
    "LPDiD": ("horizon",),
    "LWDiD": (
        "_lwdid_season",
        "_treat",
        "_ydot",
        "_ydot_avg",
        "_ever_treated",
        "_boot_unit",
        "_lwdid_time_pos",
        "_lwdid_cohort_pos",
    ),
    "RDPlot": (),
    "RegressionDiscontinuity": (),
    "SpilloverDiD": (),
    "StackedDiD": ("_sub_exp", "_event_time", "_D_sa", "_Q_weight"),
    "SunAbraham": ("_never_treated", "_rel_time"),
    "SyntheticControl": (),
    "SyntheticDiD": (),
    "TROP": (),
    "TripleDifference": ("first_treat", "_never_treated"),
    "TwoStageDiD": ("_never_treated", "_treated", "_rel_time", "_y_tilde", "tau_hat", "weight"),
    "TwoWayFixedEffects": ("_treatment_post", "outcome_demeaned", "ATT", "const", "_did_treatment"),
    "WooldridgeDiD": ("_never_treated",),
}


def test_every_roster_estimator_has_working_column_recipes():
    names = {c.__name__ for c in _roster()}
    assert set(WORKING_COLUMN_RECIPES) == names
    assert set(KNOWN_WORKING_NAMES) == names


# --------------------------------------------------------------------------- #
# Roles: every user column a recipe passes, and how to rename it
# --------------------------------------------------------------------------- #

_SURVEY_FIELDS = ("weights", "strata", "psu", "fpc")
_IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def _roles(ctor, kw, columns) -> Dict[str, Set[str]]:
    """User column -> the parameter labels that pass it (``covariates``, ``survey_design.weights``)."""
    roles: Dict[str, Set[str]] = {}

    def add(col, label):
        if isinstance(col, str) and col in columns:
            roles.setdefault(col, set()).add(label)

    for params in (ctor, kw):
        for key, value in params.items():
            if key == "formula":
                lhs, _, rhs = value.partition("~")
                for token in _IDENT.findall(lhs):
                    add(token, "formula.outcome")
                for token in _IDENT.findall(rhs):
                    add(token, "formula.terms")
            elif isinstance(value, str):
                add(value, key)
            elif isinstance(value, (list, tuple)):
                for item in value:
                    add(item, key)
            elif isinstance(value, SurveyDesign):
                for field in _SURVEY_FIELDS:
                    add(getattr(value, field), f"survey_design.{field}")
    return roles


def _swap(value, old, new):
    if isinstance(value, str):
        return new if value == old else value
    if isinstance(value, list):
        return [new if v == old else v for v in value]
    if isinstance(value, tuple):
        return tuple(new if v == old else v for v in value)
    if isinstance(value, SurveyDesign):
        changes = {f: new for f in _SURVEY_FIELDS if getattr(value, f) == old}
        return dataclasses.replace(value, **changes) if changes else value
    return value


def _renamed(data, ctor, kw, old, new):
    """The recipe with user column ``old`` renamed to ``new`` everywhere it is passed."""

    def swap_all(params):
        out = {}
        for key, value in params.items():
            if key == "formula":
                out[key] = re.sub(rf"(?<![A-Za-z0-9_]){re.escape(old)}(?![A-Za-z0-9_])", new, value)
            else:
                out[key] = _swap(value, old, new)
        return out

    return data.rename(columns={old: new}), swap_all(ctor), swap_all(kw)


# --------------------------------------------------------------------------- #
# Outputs and their comparison
# --------------------------------------------------------------------------- #


def _collect(obj, prefix, out, depth=0):
    """Every numeric value under ``obj``: containers, frames, and public object fields."""
    if depth > 5 or obj is None or isinstance(obj, (str, bytes, type)) or callable(obj):
        return
    if isinstance(obj, dict):
        for key in sorted(obj, key=str):
            _collect(obj[key], f"{prefix}.{key}", out, depth + 1)
    elif isinstance(obj, (list, tuple)):
        for i, item in enumerate(obj):
            _collect(item, f"{prefix}[{i}]", out, depth + 1)
    elif isinstance(obj, (pd.DataFrame, pd.Series, np.ndarray, bool, np.bool_, int, float)):
        _flatten(obj, prefix, out)
    elif isinstance(obj, (np.integer, np.floating)):
        _flatten(obj, prefix, out)
    elif hasattr(obj, "get_lines"):  # a matplotlib Axes: the plotted data
        for i, line in enumerate(obj.get_lines()):
            out[f"{prefix}.line{i}.x"] = np.asarray(line.get_xdata(), dtype=float)
            out[f"{prefix}.line{i}.y"] = np.asarray(line.get_ydata(), dtype=float)
    else:
        names = list(getattr(obj, "__slots__", ()))
        if hasattr(obj, "__dict__"):
            names += list(vars(obj))
        for name in sorted(set(names)):
            if not name.startswith("_"):
                _collect(getattr(obj, name, None), f"{prefix}.{name}", out, depth + 1)


def _post_call(result, spec):
    kind, _, arg = spec.partition(":")
    if kind == "aggregate":
        return result.aggregate(arg)
    if kind == "call":
        return getattr(result, arg)()
    return getattr(result, arg)


def _fit_outputs(name, recipe, data=None, ctor=None, kw=None):
    data = recipe.data if data is None else data
    ctor = recipe.ctor if ctor is None else ctor
    kw = recipe.kw if kw is None else kw
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = getattr(diff_diff, name)(**ctor).fit(data, **kw)
        out = _extract(result)
        for spec in recipe.post:
            _collect(_post_call(result, spec), spec, out)
    return out


_DELIM = re.compile(r"([.\[\]():])")


def _is_suffixed(segment, name):
    """``segment`` is ``name`` with one or more ``_`` appended (a renamed working name)."""
    rest = segment[len(name) :]
    return segment.startswith(name) and bool(rest) and set(rest) == {"_"}


def _replace(parts, positions, text):
    """Every key formed by replacing a non-empty subset of the segments at ``positions``."""
    out = []
    for size in range(len(positions), 0, -1):
        for subset in itertools.combinations(positions, size):
            out.append("".join(text if i in subset else p for i, p in enumerate(parts)))
    return out


def _map_key(key, base, new_keys, name, old):
    """The base key that output ``key`` stands for, or None for the user's extra column.

    ``name`` is the tested name; ``old`` the user column renamed to it (None: ``name`` is
    an extra column). A path segment equal to ``name`` is the user's column when the
    output also carries the working column under ``name_``... or when the key is not a
    base key: renamed, it maps back to ``old``; extra, it is dropped. Otherwise it is the
    output's own label. A segment ``name_``... is a working column (or output column)
    renamed on purpose and maps back to ``name``.
    """
    parts = _DELIM.split(key)
    segments = range(0, len(parts), 2)
    at_name = [i for i in segments if parts[i] == name]
    if at_name:
        sibling = any(
            k in new_keys for j in (1, 2, 3) for k in _replace(parts, at_name, name + "_" * j)
        )
        if sibling or key not in base:
            if old is None:
                return None
            for back in _replace(parts, at_name, old):
                if back in base:
                    return back
    if key in base:
        return key
    suffixed = [i for i in segments if _is_suffixed(parts[i], name)]
    for back in _replace(parts, suffixed, name):
        if back in base:
            return back
    tries = [re.sub(re.escape(name) + "_+", name, key)]
    if old is not None:
        tries.append(key.replace(name, old))
    for candidate in tries:
        if candidate in base:
            return candidate
    return key


def _difference(base, new, name, old) -> Optional[str]:
    """None when ``new`` equals ``base`` after mapping keys back, else what differs."""
    mapped: Dict[str, np.ndarray] = {}
    new_keys = set(new)
    for key, value in new.items():
        target = _map_key(key, base, new_keys, name, old)
        if target is None:
            continue
        if target in mapped:
            return f"two outputs map to {target!r}"
        mapped[target] = value
    missing = sorted(set(base) - set(mapped))
    extra = sorted(set(mapped) - set(base))
    if missing or extra:
        return f"keys differ: missing {missing[:4]}, extra {extra[:4]}"
    changed = [
        k
        for k in base
        if base[k].shape != mapped[k].shape
        or not np.array_equal(base[k], mapped[k], equal_nan=True)
    ]
    if changed:
        return f"values differ: {changed[:4]}"
    return None


# --------------------------------------------------------------------------- #
# Documented refusals
# --------------------------------------------------------------------------- #


def _covariate_refusal(reserved):
    def refused(recipe, names):
        return {("covariates", n) for n in reserved(recipe) if n in names}

    return refused


def _did_reserved(recipe):
    t, p = recipe.kw.get("treatment", "grp"), recipe.kw.get("post", "post")
    return {"const", t, p, f"{t}:{p}", "_treat_time"}


def _twfe_reserved(recipe):
    from diff_diff.utils import fe_dummy_names

    kw, data = recipe.kw, recipe.data
    if kw.get("event_study"):
        t, post = kw["treatment"], kw["post_periods"]
        periods = sorted(data[kw["time"]].unique())
        reference = max(p for p in periods if p not in post)
        out = {"const", t, "_did_treatment"}
        for p in periods:
            if p != reference:
                out |= {f"period_{p}", f"{t}:period_{p}", f"_did_period_{p}", f"_did_interact_{p}"}
        return out
    unit, post = kw["unit"], kw["post"]
    return (
        {"const", "ATT", "_treatment_post"}
        | set(fe_dummy_names(data[unit], f"_fe_{unit}"))
        | set(fe_dummy_names(data[post], f"_fe_{post}"))
    )


def _did_refused(recipe, names):
    """Covariates: the reserved structural names. Treatment/post: the intercept name."""
    refused = _covariate_refusal(_did_reserved)(recipe, names)
    if "const" in names:
        refused |= {(label, "const") for label in ("treatment", "post", "formula.terms")}
    return refused


def _twfe_refused(recipe, names):
    """Covariates: the reserved structural names. Pooled event study: a treatment named
    like the intercept."""
    refused = _covariate_refusal(_twfe_reserved)(recipe, names)
    if recipe.kw.get("spec") == "pooled" and "const" in names:
        refused.add(("treatment", "const"))
    return refused


_DESIGN_TERM_MESSAGE = r"the fitted design has duplicate term name\(s\) \['const'\]"


def _role_columns(recipe):
    keys = ("outcome", "unit", "time", "first_treat", "treatment", "running")
    return {recipe.kw[k] for k in keys if isinstance(recipe.kw.get(k), str)}


def _lpdid_refused(recipe, names):
    hit = [n for n in names if n.startswith("_") or n == "horizon"]
    labels = ["covariates", "absorb"] + [f"survey_design.{f}" for f in _SURVEY_FIELDS]
    return {(label, n) for label in labels for n in hit}


def _lwdid_refused(recipe, names):
    from diff_diff.lwdid import _RESERVED_INTERNAL_COLUMNS

    labels = ("outcome", "unit", "time", "treatment", "first_treat", "cluster", "covariates")
    return {(label, n) for label in labels for n in names if n in _RESERVED_INTERNAL_COLUMNS}


def _every_role(reserved):
    """Refused in every role and as an extra column (a function recipe's role labels)."""

    def refused(role_labels, names):
        labels = set(role_labels) | {"extra"}
        return {(label, n) for label in labels for n in names if n in reserved()}

    return refused


def _design_placebo_columns():
    from diff_diff.design import _PLACEBO_COLUMNS

    return set(_PLACEBO_COLUMNS)


_COVARIATE_MESSAGE = r"covariate name\(s\) .* collide with reserved"
_PLACEBO_POST_MESSAGE = r"already has a '_placebo_post' column"

# estimator/function -> (refused(recipe, names) -> {(role, name)}, message regex). A roster
# entry receives the Recipe; a function entry receives the recipe's role labels. A name
# refused in one role must give the ordinary result in every other role.
DOCUMENTED_REFUSALS: Dict[str, Tuple[Callable[..., Set[Tuple[str, str]]], str]] = {
    "DifferenceInDifferences": (
        _did_refused,
        f"{_COVARIATE_MESSAGE}|{_DESIGN_TERM_MESSAGE}",
    ),
    "TwoWayFixedEffects": (_twfe_refused, f"{_COVARIATE_MESSAGE}|{_DESIGN_TERM_MESSAGE}"),
    "DMLDiD": (_covariate_refusal(_role_columns), _COVARIATE_MESSAGE),
    "ChangesInChanges": (_covariate_refusal(_role_columns), _COVARIATE_MESSAGE),
    "RegressionDiscontinuity": (_covariate_refusal(_role_columns), _COVARIATE_MESSAGE),
    "RDPlot": (_covariate_refusal(_role_columns), _COVARIATE_MESSAGE),
    "LPDiD": (_lpdid_refused, r"collides with an LPDiD reserved/internal name"),
    "LWDiD": (_lwdid_refused, r"reserved for LWDiD internal use"),
    "run_placebo_test": (_every_role(lambda: {"_placebo_post"}), _PLACEBO_POST_MESSAGE),
    "run_all_placebo_tests": (_every_role(lambda: {"_placebo_post"}), _PLACEBO_POST_MESSAGE),
    "diagnose_design": (_every_role(_design_placebo_columns), r"reserves the '_placebo_' prefix"),
}

# SunAbraham's _never_treated/_rel_time collisions predate this change (issue #1088 and
# a TODO.md row) and are fixed by PR #1049. Expected failures, exactly: the listed role
# of the listed recipe renamed to one of these two names (check a). A case that gets
# fixed simply passes. The extra-column, missing-role and double-collision checks
# report every failure. Delete this, and the xfail test below, once #1049 is in main.
_SUN_ABRAHAM_KNOWN_NAMES = ("_never_treated", "_rel_time")
# (recipe label, renamed role, target name), as reproduced on main.
_BOTH = _SUN_ABRAHAM_KNOWN_NAMES
_SUN_ABRAHAM_KNOWN = {
    (label, role, name)
    for label, roles in {
        "default": {"outcome": _BOTH, "unit": _BOTH, "time": _BOTH, "first_treat": _BOTH},
        "cov": {
            "outcome": _BOTH,
            "unit": _BOTH,
            "time": _BOTH,
            "first_treat": _BOTH,
            "covariates[x1]": ("_rel_time",),
            "covariates[xt]": _BOTH,
        },
        "survey": {
            "outcome": _BOTH,
            "unit": _BOTH,
            "time": _BOTH,
            "first_treat": _BOTH,
            "survey_design.weights": _BOTH,
        },
    }.items()
    for role, names in roles.items()
    for name in names
}


def _apply_allowances(name, label, failures):
    if name != "SunAbraham":
        return failures
    return [f for f in failures if (label, f[0], f[1]) not in _SUN_ABRAHAM_KNOWN]


# --------------------------------------------------------------------------- #
# The check
# --------------------------------------------------------------------------- #


def _refused_names(names):
    """The names a refusal rule is asked about: each tested name and the name plus ``_``
    (the role name of checks (c) and (d))."""
    return list(names) + [n + "_" for n in names]


def _check_names(
    run, data, ctor, kw, names, roles, refused, message, extended=None, all_roles=None
):
    """Per name ``n``, four checks on each role column (the extra column: check b only).

    (a) the role column renamed to ``n``; (b) an extra column ``n``: outputs equal the
    ordinary run. With the extra column ``n`` in the data, (c) the role pointed at the
    absent ``n + "_"`` must raise (a generated working column never satisfies a reference
    to a user column), and (d) the role column renamed to ``n + "_"`` (a second collision)
    gives the outputs of (b), which (b) checks against the ordinary run.

    ``run(data, ctor, kw)`` returns the outputs. ``all_roles``: the recipe's full role map
    (default ``roles``), which decides when a role name carries its column (``covariates[x1]``).
    ``extended``: the names that get checks
    (c) and (d) (default: all). Returns failures as (role, name, reason).
    """
    base = run(data, ctor, kw)
    failures = []
    used = set(data.columns)
    extended = set(names) if extended is None else set(extended)

    def attempt(role, expect_refusal, new_data, new_ctor, new_kw, name, compare):
        """The outputs of the run, or None when it raised (each failure is recorded)."""
        try:
            out = run(new_data, new_ctor, new_kw)
        except Exception as exc:  # noqa: BLE001 - every error is a finding
            if expect_refusal and isinstance(exc, ValueError) and re.search(message, str(exc)):
                return None
            failures.append((role, name, f"{type(exc).__name__}: {str(exc)[:150]}"))
            return None
        if expect_refusal:
            failures.append((role, name, "the documented refusal did not raise"))
            return None
        diff = compare(out)
        if diff is not None:
            failures.append((role, name, diff))
        return out

    def refuses(labels, name):
        return any((label, name) in refused for label in labels)

    # Role names carry the column when several of the recipe's role columns share a label.
    shared = collections.Counter(frozenset(labels) for labels in (all_roles or roles).values())

    for i, name in enumerate(names):
        if name in used:
            continue
        extra = np.random.default_rng(i).integers(1, 5, len(data)).astype(float)
        with_extra = _with_column(data, name, extra)
        extra_refused = refuses({"extra"}, name)
        reference = attempt(
            "extra",
            extra_refused,
            with_extra,
            ctor,
            kw,
            name,
            lambda out, n=name: _difference(base, out, n, None),
        )
        second = name + "_"
        for col, labels in roles.items():
            if any(label.startswith("formula") for label in labels) and not name.isidentifier():
                continue
            role = "/".join(sorted(labels))
            if shared[frozenset(labels)] > 1:
                role = f"{role}[{col}]"
            new_data, new_ctor, new_kw = _renamed(data, ctor, kw, col, name)
            attempt(
                role,
                refuses(labels, name),
                new_data,
                new_ctor,
                new_kw,
                name,
                lambda out, n=name, c=col: _difference(base, out, n, c),
            )
            if name not in extended or second in used:
                continue
            # (c) the role names an absent column, under the working column's free name.
            _, miss_ctor, miss_kw = _renamed(data, ctor, kw, col, second)
            try:
                run(with_extra, miss_ctor, miss_kw)
            except Exception:  # noqa: BLE001 - any error, as for any absent column
                pass
            else:
                failures.append(
                    (f"missing {role}", name, f"{role}={second!r} (absent) did not raise")
                )
            # (d) the role column renamed to that free name, next to the extra column.
            if reference is None and not extra_refused:
                continue  # (b) failed: already reported
            new_data, new_ctor, new_kw = _renamed(with_extra, ctor, kw, col, second)
            attempt(
                f"double {role}",
                extra_refused or refuses(labels, second),
                new_data,
                new_ctor,
                new_kw,
                name,
                lambda out, r=reference, s=second, c=col: _difference(r, out, s, c),
            )
    return failures


def _format(failures):
    return "\n".join(f"  ({role!r}, {name!r}): {reason}" for role, name, reason in failures)


# Labels pandas/numpy probe for while converting a frame (``"__array_struct__" in df``);
# never a column the fit uses, and a column under such a name breaks pandas itself.
_PROTOCOL_PROBE = re.compile(r"^__array")


def _candidates(run, columns, known):
    """Known working names first, then every other recorded label, minus user columns."""
    recorded = {n for n in record_names(run) if not _PROTOCOL_PROBE.match(n)}
    known = [n for n in known if n not in columns]
    return known, sorted(n for n in recorded if n not in columns and n not in known)


def _is_pure_python(ci_params):
    return ci_params.bootstrap(100) < 100


_COVARIATE_LABELS = ("covariates", "exovar", "predictors")


def _default_roles(name, recipe, roles):
    """Covariate role (first covariate); outcome when there is none; LPDiD: core roles."""
    if name == "LPDiD":
        wanted = {"outcome", "unit", "treatment"}
        return {c: ls for c, ls in roles.items() if ls & wanted}
    for col, labels in roles.items():
        if labels & set(_COVARIATE_LABELS):
            return {col: labels}
    if "formula" in recipe.kw:
        outcome = recipe.kw["formula"].split("~")[0].strip()
    else:
        outcome = recipe.kw["outcome"]
    return {outcome: roles[outcome]}


ROSTER_CASES = [
    pytest.param(name, recipe, id=f"{name}-{recipe.label}")
    for name in sorted(WORKING_COLUMN_RECIPES)
    for recipe in WORKING_COLUMN_RECIPES[name]
]


def _roster_run(name, recipe):
    def run(data, ctor, kw):
        return _fit_outputs(name, recipe, data, ctor, kw)

    return run


def _roster_check(name, recipe, pick):
    run = _roster_run(name, recipe)
    columns = set(recipe.data.columns)
    known, rest = _candidates(
        lambda: run(recipe.data, recipe.ctor, recipe.kw), columns, KNOWN_WORKING_NAMES[name]
    )
    all_roles = _roles(recipe.ctor, recipe.kw, columns)
    roles, names, extended = pick(all_roles, known, rest)
    entry = DOCUMENTED_REFUSALS.get(name)
    refused, message = (entry[0](recipe, _refused_names(names)), entry[1]) if entry else (set(), "")
    failures = _check_names(
        run,
        recipe.data,
        recipe.ctor,
        recipe.kw,
        names,
        roles,
        refused,
        message,
        extended,
        all_roles=all_roles,
    )
    failures = _apply_allowances(name, recipe.label, failures)
    assert not failures, f"{name}-{recipe.label}: outputs changed or errors:\n{_format(failures)}"


_DEFAULT_REFITS = 20
# Names (known working names first) that also get checks (c) and (d) in the default run.
_DEFAULT_EXTENDED = 3
_DEFAULT_EXTENDED_HEAVY = 1


@pytest.mark.parametrize("name, recipe", ROSTER_CASES)
def test_working_columns_default(name, recipe, ci_params):
    """Each recipe's covariate role (or outcome) and an extra column, on a capped name set;
    checks (c) and (d) on its first names."""
    if recipe.heavy and _is_pure_python(ci_params):
        pytest.skip("heavy recipe: Rust backend only in the default run")

    def pick(all_roles, known, rest):
        roles = _default_roles(name, recipe, all_roles)
        n_names = max(1, _DEFAULT_REFITS // (len(roles) + 1))
        if recipe.heavy:
            n_names = min(n_names, _CI_SAMPLE_HEAVY)
        names = (known + rest)[:n_names]
        n_extended = _DEFAULT_EXTENDED_HEAVY if recipe.heavy else _DEFAULT_EXTENDED
        return roles, names, names[:n_extended]

    _roster_check(name, recipe, pick)


_CI_SAMPLE = 8
_CI_SAMPLE_HEAVY = 3


@pytest.mark.slow
@pytest.mark.parametrize("name, recipe", ROSTER_CASES)
def test_working_columns_full(name, recipe):
    """Every role column and an extra column, under every recorded and known name.

    In CI (``CI`` set) the recorded names are a seeded sample per recipe; the known
    working names are always included.
    """

    def pick(all_roles, known, rest):
        if os.environ.get("CI"):
            size = _CI_SAMPLE_HEAVY if recipe.heavy else _CI_SAMPLE
            seed = zlib.crc32(f"{name}-{recipe.label}".encode())
            rng = np.random.default_rng(seed)
            take = min(size, len(rest))
            rest = sorted(rng.choice(rest, size=take, replace=False).tolist()) if take else []
            if recipe.heavy:
                known = known[:_CI_SAMPLE_HEAVY]
        return all_roles, known + rest, None

    _roster_check(name, recipe, pick)


@pytest.mark.xfail(reason="SunAbraham working names: fixed by PR #1049", strict=False)
@pytest.mark.parametrize("working", _SUN_ABRAHAM_KNOWN_NAMES)
def test_sun_abraham_outcome_named_like_a_working_column(working):
    """Known failure (PR #1049): reports XPASS once fixed, then delete the allowance."""
    recipe = WORKING_COLUMN_RECIPES["SunAbraham"][0]
    base = _fit_outputs("SunAbraham", recipe)
    data, ctor, kw = _renamed(recipe.data, recipe.ctor, recipe.kw, "outcome", working)
    out = _fit_outputs("SunAbraham", recipe, data, ctor, kw)
    assert _difference(base, out, working, "outcome") is None


# --------------------------------------------------------------------------- #
# Public functions outside the roster
# --------------------------------------------------------------------------- #


@dataclasses.dataclass(frozen=True)
class FunctionRecipe:
    """``run(data, roles)`` calls the function; ``roles`` maps parameter -> user column."""

    data: pd.DataFrame
    roles: Dict[str, str]
    run: Callable[[pd.DataFrame, Dict[str, str]], Any]


def _function_recipes():
    dd = diff_diff
    panel = PANEL.copy()
    panel["psu"] = panel["unit"] % 12
    panel["sub"] = panel["unit"] % 4 != 0
    two = panel[panel["first_treat"].isin([0, 4])].reset_index(drop=True)
    pre = two[two["time"] <= 3].reset_index(drop=True)
    never = panel[panel["first_treat"] == 0].reset_index(drop=True)
    never_units = sorted(never["unit"].unique())[:5]
    post = [4, 5, 6, 7, 8]

    def attgt(d, R):
        cs = dd.CallawaySantAnna(base_period="universal").fit(
            d, outcome=R["outcome"], unit=R["unit"], time=R["time"], first_treat=R["first_treat"]
        )
        return dd.attgt_weights(
            cs.to_dataframe("group_time"),
            data=d,
            unit=R["unit"],
            time=R["time"],
            first_treat=R["first_treat"],
            weights=R["weights"],
        )

    def subpopulation(d, R):
        design, sub = SurveyDesign(weights=R["weights"], psu=R["psu"]).subpopulation(d, R["mask"])
        resolved = design.resolve(sub)  # the pair is used together, as in a fit
        return {"weights": sub[design.weights], "data": sub, "psu": resolved.psu}

    def plot(d, R):
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        from diff_diff.lwdid_visualization import plot_cohort_trends

        fig, ax = plt.subplots()
        try:
            plot_cohort_trends(
                d,
                outcome=R["outcome"],
                unit=R["unit"],
                time=R["time"],
                treatment=R["treatment"],
                ax=ax,
                show_ci=True,
            )
            return ax
        finally:
            plt.close(fig)

    return {
        "twowayfeweights": FunctionRecipe(
            DCDH,
            dict(
                outcome="outcome", unit="group", time="period", treatment="treatment", weights="w"
            ),
            lambda d, R: dd.twowayfeweights(
                d,
                outcome=R["outcome"],
                unit=R["unit"],
                time=R["time"],
                treatment=R["treatment"],
                survey_design=SurveyDesign(weights=R["weights"]),
            ),
        ),
        "attgt_weights": FunctionRecipe(panel, dict(SA, weights="w"), attgt),
        "decompose_twfe_weights": FunctionRecipe(
            panel,
            dict(SA, covariates="x1", balance_covariates="xt", weights="w"),
            lambda d, R: dd.decompose_twfe_weights(
                d,
                outcome=R["outcome"],
                unit=R["unit"],
                time=R["time"],
                first_treat=R["first_treat"],
                covariates=[R["covariates"]],
                balance_covariates=[R["balance_covariates"]],
                weights=R["weights"],
            ),
        ),
        "placebo_timing_test": FunctionRecipe(
            pre,
            dict(outcome="outcome", treatment="grp", time="time", cluster="state"),
            lambda d, R: dd.placebo_timing_test(
                d,
                outcome=R["outcome"],
                treatment=R["treatment"],
                time=R["time"],
                fake_treatment_period=2,
                post_periods=[3],
                cluster=R["cluster"],
            ),
        ),
        "placebo_group_test": FunctionRecipe(
            never,
            dict(outcome="outcome", time="time", unit="unit", cluster="state"),
            lambda d, R: dd.placebo_group_test(
                d,
                outcome=R["outcome"],
                time=R["time"],
                unit=R["unit"],
                fake_treated_units=never_units,
                post_periods=post,
                cluster=R["cluster"],
            ),
        ),
        "permutation_test": FunctionRecipe(
            two,
            dict(outcome="outcome", treatment="grp", post="post", unit="unit", cluster="state"),
            lambda d, R: dd.permutation_test(
                d,
                outcome=R["outcome"],
                treatment=R["treatment"],
                post=R["post"],
                unit=R["unit"],
                n_permutations=30,
                seed=0,
                cluster=R["cluster"],
            ),
        ),
        "run_placebo_test": FunctionRecipe(
            two,
            dict(outcome="outcome", treatment="grp", time="time", unit="unit", cluster="state"),
            lambda d, R: dd.run_placebo_test(
                d,
                outcome=R["outcome"],
                treatment=R["treatment"],
                time=R["time"],
                unit=R["unit"],
                test_type="permutation",
                post_periods=post,
                n_permutations=20,
                seed=0,
                cluster=R["cluster"],
            ),
        ),
        "run_all_placebo_tests": FunctionRecipe(
            two,
            dict(outcome="outcome", treatment="grp", time="time", unit="unit", cluster="state"),
            lambda d, R: dd.run_all_placebo_tests(
                d,
                outcome=R["outcome"],
                treatment=R["treatment"],
                time=R["time"],
                unit=R["unit"],
                pre_periods=[1, 2, 3],
                post_periods=post,
                n_permutations=20,
                seed=0,
                cluster=R["cluster"],
            ),
        ),
        "diagnose_design": FunctionRecipe(
            panel,
            dict(outcome="outcome", unit="unit", time="time"),
            lambda d, R: dd.diagnose_design(
                d,
                outcome=R["outcome"],
                unit=R["unit"],
                time=R["time"],
                estimators=[dd.CallawaySantAnna()],
                cohort_periods=[4],
                n_treated=20,
                effect_sizes=[0.5],
                n_simulations=6,
                seed=0,
                progress=False,
            ),
        ),
        "SurveyDesign.subpopulation": FunctionRecipe(
            panel, dict(weights="w", psu="psu", mask="sub"), subpopulation
        ),
        "check_parallel_trends_robust": FunctionRecipe(
            two,
            dict(outcome="outcome", time="time", treatment_group="grp", unit="unit"),
            lambda d, R: dd.check_parallel_trends_robust(
                d,
                outcome=R["outcome"],
                time=R["time"],
                treatment_group=R["treatment_group"],
                unit=R["unit"],
                pre_periods=[1, 2, 3],
                n_permutations=50,
                seed=0,
            ),
        ),
        "equivalence_test_trends": FunctionRecipe(
            two,
            dict(outcome="outcome", time="time", treatment_group="grp", unit="unit"),
            lambda d, R: dd.equivalence_test_trends(
                d,
                outcome=R["outcome"],
                time=R["time"],
                treatment_group=R["treatment_group"],
                unit=R["unit"],
                pre_periods=[1, 2, 3],
            ),
        ),
        "plot_cohort_trends": FunctionRecipe(
            two, dict(outcome="outcome", unit="unit", time="time", treatment="treated"), plot
        ),
        "aggregate_survey": FunctionRecipe(
            panel,
            dict(
                by1="first_treat",
                by2="time",
                outcomes="outcome",
                covariates="x1",
                weights="w",
                psu="psu",
            ),
            lambda d, R: dd.aggregate_survey(
                d,
                by=[R["by1"], R["by2"]],
                outcomes=R["outcomes"],
                covariates=R["covariates"],
                survey_design=SurveyDesign(weights=R["weights"], psu=R["psu"]),
            )[0],
        ),
        "aggregate_to_cohorts": FunctionRecipe(
            panel,
            dict(unit="unit", time="time", treatment="treated", outcome="outcome", covariates="x1"),
            lambda d, R: dd.aggregate_to_cohorts(
                d,
                unit_column=R["unit"],
                time_column=R["time"],
                treatment_column=R["treatment"],
                outcome=R["outcome"],
                covariates=[R["covariates"]],
            ),
        ),
    }


FUNCTION_RECIPES = _function_recipes()

# Fixed names the functions write (tested even when recording misses them).
FUNCTION_KNOWN_NAMES: Dict[str, Tuple[str, ...]] = {
    "run_placebo_test": ("_placebo_post", "_fake_post", "_post"),
    "run_all_placebo_tests": ("_placebo_post", "_fake_post", "_post", "_perm_treatment"),
    "diagnose_design": ("_placebo_first_treat", "_placebo_treated", "_placebo_post"),
    "placebo_timing_test": ("_fake_post", "_post"),
    "placebo_group_test": ("_fake_treated", "_post"),
    "permutation_test": ("_perm_treatment",),
    "SurveyDesign.subpopulation": ("_subpop_weight",),
}
FUNCTION_CASES = [pytest.param(name, id=name) for name in sorted(FUNCTION_RECIPES)]


def _function_run(recipe):
    def run(data, ctor, kw):
        out: Dict[str, np.ndarray] = {}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            _collect(recipe.run(data, kw), "r", out)
        return out

    return run


def _function_check(name, pick):
    if name == "plot_cohort_trends":
        pytest.importorskip("matplotlib")
    recipe = FUNCTION_RECIPES[name]
    run = _function_run(recipe)
    columns = set(recipe.data.columns)
    known, rest = _candidates(
        lambda: run(recipe.data, {}, recipe.roles), columns, FUNCTION_KNOWN_NAMES.get(name, ())
    )
    names, extended = pick(known, rest)
    roles: Dict[str, Set[str]] = {}
    for label, col in recipe.roles.items():
        roles.setdefault(col, set()).add(label)
    entry = DOCUMENTED_REFUSALS.get(name)
    refused, message = (
        (entry[0](recipe.roles, _refused_names(names)), entry[1]) if entry else (set(), "")
    )
    failures = _check_names(
        run, recipe.data, {}, recipe.roles, names, roles, refused, message, extended
    )
    assert not failures, f"{name}: outputs changed or errors:\n{_format(failures)}"


# Default run: the function's known working names (and documented refusals) plus the
# first recorded names; checks (c) and (d) on the first of them.
_FUNCTION_DEFAULT_NAMES = 2
# Each call refits many estimators (run_all_placebo_tests: 46 fits): checks (c) and (d)
# on one name only in the default run.
_FUNCTION_HEAVY = {"run_all_placebo_tests", "diagnose_design"}


@pytest.mark.parametrize("name", FUNCTION_CASES)
def test_function_working_columns(name):
    """Each role renamed to, and an extra column under, the function's known working
    names and its first recorded names."""

    def pick(known, rest):
        names = known + rest[:_FUNCTION_DEFAULT_NAMES]
        n_extended = _DEFAULT_EXTENDED_HEAVY if name in _FUNCTION_HEAVY else _DEFAULT_EXTENDED
        return names, names[:n_extended]

    _function_check(name, pick)


@pytest.mark.slow
@pytest.mark.parametrize("name", FUNCTION_CASES)
def test_function_working_columns_full(name):
    """Each role renamed to, and an extra column under, every name the function uses."""
    _function_check(name, lambda known, rest: (known + rest, None))


# --------------------------------------------------------------------------- #
# Output tables: compared column by column (by position)
# --------------------------------------------------------------------------- #


def _table_difference(base, out):
    if out.columns.duplicated().any():
        return f"duplicate column labels: {list(out.columns)}"
    if out.shape != base.shape:
        return f"shape {out.shape} != {base.shape}"
    for i in range(base.shape[1]):
        a, b = base.iloc[:, i], out.iloc[:, i]
        if pd.api.types.is_numeric_dtype(a) and not np.array_equal(
            a.to_numpy(dtype=float), b.to_numpy(dtype=float), equal_nan=True
        ):
            return f"column {i} ({base.columns[i]!r} -> {out.columns[i]!r}) differs"
    return None


_TABLE_NAMES = {
    "aggregate_survey": [
        "cell_n",
        "cell_n_eff",
        "cell_sum_w",
        "srs_fallback",
        "outcome_mean",
        "outcome_se",
        "outcome_n",
        "outcome_precision",
        "outcome_weight",
        "x1_mean",
        "cell",
    ],
    "aggregate_to_cohorts": ["mean_outcome", "n_units", "mean_x1"],
}


@pytest.mark.parametrize("name", sorted(_TABLE_NAMES))
def test_output_table_columns_keep_their_positions(name):
    """Renaming a role column (or adding a column) to an output column's name moves nothing."""
    recipe = FUNCTION_RECIPES[name]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        base = recipe.run(recipe.data, recipe.roles)
        failures = []
        for n in _TABLE_NAMES[name]:
            cases = [("extra", _with_column(recipe.data, n, 1.0), recipe.roles)]
            for role, col in recipe.roles.items():
                cases.append(
                    (role, recipe.data.rename(columns={col: n}), dict(recipe.roles, **{role: n}))
                )
            for role, data, roles in cases:
                try:
                    diff = _table_difference(base, recipe.run(data, roles))
                except Exception as exc:  # noqa: BLE001 - every error is a finding
                    diff = f"{type(exc).__name__}: {str(exc)[:120]}"
                if diff is not None:
                    failures.append((role, n, diff))
    assert not failures, f"{name}:\n{_format(failures)}"


# --------------------------------------------------------------------------- #
# The helper
# --------------------------------------------------------------------------- #


def test_unused_name_appends_underscores_until_free():
    from diff_diff._working_names import _unused_name

    df = pd.DataFrame({"name": [1], "name_": [2], "other": [3]})
    assert _unused_name("name", df) == "name__"
    assert _unused_name("free", df) == "free"


def test_unused_name_avoids_index_level_names():
    from diff_diff._working_names import _unused_name

    df = pd.DataFrame({"a": [1, 2]}, index=pd.Index([0, 1], name="idx"))
    assert _unused_name("idx", df) == "idx_"
    multi = pd.DataFrame(
        {"a": [1, 2]}, index=pd.MultiIndex.from_tuples([(0, 1), (1, 2)], names=["u", None])
    )
    assert _unused_name("u", multi) == "u_"


def test_unused_names_keeps_order_and_never_repeats():
    from diff_diff._working_names import _unused_names

    df = pd.DataFrame({"a": [1]})
    assert _unused_names(["b", "a"], df) == ["b", "a_"]
    # "a_" is free and taken first, so "a" must skip both "a" and "a_".
    assert _unused_names(["a_", "a"], df) == ["a_", "a__"]
    assert _unused_names(["x", "x"], df) == ["x", "x_"]


def test_unused_name_accepts_names_in_use():
    from diff_diff._working_names import _unused_name, _unused_names

    assert _unused_name("a", ["a"]) == "a_"
    assert _unused_name("a", {"a", "a_"}) == "a__"
    assert _unused_names(["a", "b"], ("a", "b_")) == ["a_", "b"]


def test_require_columns_takes_a_tuple_label_as_one_column():
    from diff_diff._working_names import _require_columns

    data = pd.DataFrame({("a", "b"): [1], "c": [2]})
    _require_columns(data, {"time": ("a", "b"), "covariates": ("c",), "cluster": None})
    with pytest.raises(ValueError, match="covariates column 'd' not found"):
        _require_columns(data, {"covariates": ["c", "d"]})


def test_unused_name_has_one_definition():
    import diff_diff.utils as utils
    from diff_diff import _working_names

    if not hasattr(utils, "_unused_name"):
        pytest.skip("diff_diff.utils has no _unused_name")
    assert utils._unused_name is _working_names._unused_name


# --------------------------------------------------------------------------- #
# Named regressions (each failed before the fix, except the compatibility tests)
# --------------------------------------------------------------------------- #


def _rename_difference(name, ctor, data, kw, old, new, post=()):
    """What changes when user column ``old`` is renamed to ``new`` (None: nothing)."""
    recipe = Recipe("regression", ctor, data, kw, tuple(post))
    base = _fit_outputs(name, recipe)
    new_data, new_ctor, new_kw = _renamed(data, ctor, kw, old, new)
    return _difference(base, _fit_outputs(name, recipe, new_data, new_ctor, new_kw), new, old)


def _extra_difference(name, ctor, data, kw, extra, post=()):
    """What changes when the data gains an unused column named ``extra``."""
    recipe = Recipe("regression", ctor, data, kw, tuple(post))
    base = _fit_outputs(name, recipe)
    values = np.random.default_rng(0).integers(1, 5, len(data)).astype(float)
    out = _fit_outputs(name, recipe, _with_column(data, extra, values))
    return _difference(base, out, extra, None)


@pytest.mark.parametrize("estimator", ["TwoStageDiD", "ImputationDiD"])
@pytest.mark.parametrize("covariate", ["_never_treated", "_treated", "_rel_time"])
def test_two_stage_and_imputation_covariate_named_like_a_working_column(estimator, covariate):
    kw = dict(SA, covariates=["xt"])
    assert _rename_difference(estimator, {}, PANEL, kw, "xt", covariate) is None


def test_callaway_santanna_reg_covariate_named_never_treated():
    ctor = dict(estimation_method="reg")
    kw = dict(SA, covariates=["x1"])
    assert _rename_difference("CallawaySantAnna", ctor, PANEL, kw, "x1", "_never_treated") is None


def test_efficient_did_covariate_named_never_treated():
    kw = dict(SA, covariates=["x1"])
    assert _rename_difference("EfficientDiD", {}, PANEL, kw, "x1", "_never_treated") is None


@pytest.mark.parametrize(
    "ctor, post",
    [
        pytest.param({}, (), id="analytical"),
        pytest.param(dict(n_bootstrap=20, seed=0), (), id="bootstrap"),
        pytest.param({}, ("aggregate:total",), id="aggregate_total"),
    ],
)
def test_two_stage_covariate_named_y_tilde(ctor, post):
    kw = dict(SA, covariates=["xt"])
    assert _rename_difference("TwoStageDiD", ctor, PANEL, kw, "xt", "_y_tilde", post) is None


_DCDH_COV = dict(DK, L_max=1, covariates=["c1", "c2"])
_DCDH_SURVEY = dict(_DCDH_COV, survey_design=SurveyDesign(weights="w"))
_DCDH_POST = ("attr:twfe_beta_fe", "attr:twfe_weights")


def test_dcdh_survey_first_control_named_w():
    assert (
        _rename_difference("ChaisemartinDHaultfoeuille", {}, DCDH, _DCDH_SURVEY, "c1", "_w_")
        is None
    )


def test_dcdh_survey_group_column_named_wy():
    diff = _rename_difference("ChaisemartinDHaultfoeuille", {}, DCDH, _DCDH_SURVEY, "group", "_wy_")
    assert diff is None


@pytest.mark.parametrize("control", ["w_gt", "d_gt"])
def test_dcdh_control_named_like_a_cell_column(control):
    diff = _rename_difference(
        "ChaisemartinDHaultfoeuille", {}, DCDH, _DCDH_COV, "c1", control, _DCDH_POST
    )
    assert diff is None


def test_imputation_pretrends_covariate_named_like_a_lead():
    kw = dict(SA, covariates=["xt"])
    post = ("call:pretrend_test", "aggregate:event_study")
    diff = _rename_difference(
        "ImputationDiD", dict(pretrends=True), PANEL, kw, "xt", "_lead_-2", post
    )
    assert diff is None


def test_callaway_santanna_cohort_column_named_never_treated():
    diff = _rename_difference("CallawaySantAnna", {}, PANEL, SA, "first_treat", "_never_treated")
    assert diff is None


def test_callaway_santanna_covariate_named_first_treat_with_cohort_column_g():
    data = PANEL.rename(columns={"first_treat": "g"})
    kw = dict(SA, first_treat="g", covariates=["x1"])
    diff = _rename_difference("CallawaySantAnna", {}, data, kw, "x1", "first_treat")
    assert diff is None


def test_staggered_triple_difference_covariate_named_first_treat_with_cohort_column_g():
    recipe = [
        r for r in WORKING_COLUMN_RECIPES["TripleDifference"] if r.label == "staggered_g_cov"
    ][0]
    diff = _rename_difference(
        "TripleDifference", recipe.ctor, recipe.data, recipe.kw, "x1", "first_treat", recipe.post
    )
    assert diff is None


@pytest.mark.parametrize("rolling", ["demeanq", "detrendq"])
def test_lwdid_seasonal_rolling_with_an_extra_lwdid_season_column(rolling):
    assert (
        _extra_difference("LWDiD", dict(rolling=rolling), BLOCK, dict(LP), "_lwdid_season") is None
    )


def test_placebo_group_test_outcome_named_post():
    recipe = FUNCTION_RECIPES["placebo_group_test"]
    run = _function_run(recipe)
    base = run(recipe.data, {}, recipe.roles)
    data, _, roles = _renamed(recipe.data, {}, recipe.roles, "outcome", "_post")
    assert _difference(base, run(data, {}, roles), "_post", "outcome") is None


def _treatment_effects(estimator, data, kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return getattr(diff_diff, estimator)().fit(data, **kw).treatment_effects


@pytest.mark.parametrize("estimator", ["TwoStageDiD", "ImputationDiD"])
def test_treatment_effects_table_with_a_unit_column_named_weight(estimator):
    base = _treatment_effects(estimator, PANEL, SA)
    out = _treatment_effects(
        estimator, PANEL.rename(columns={"unit": "weight"}), dict(SA, unit="weight")
    )
    assert _table_difference(base, out) is None
    assert list(out.columns) == ["weight", "time", "tau_hat", "rel_time", "weight_"]


def test_dcdh_twfe_weights_table_with_a_group_column_named_weight():
    def weights(data, kw):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fitted = diff_diff.ChaisemartinDHaultfoeuille().fit(data, **kw).twfe_weights
            standalone = diff_diff.twowayfeweights(data, **kw).weights
        return fitted, standalone

    base = weights(DCDH, DK)
    out = weights(DCDH.rename(columns={"group": "weight"}), dict(DK, unit="weight"))
    for b, o in zip(base, out):
        assert _table_difference(b, o) is None
        assert list(o.columns) == ["weight", "period", "weight_"]


def _table_after_rename(name, role, new):
    recipe = FUNCTION_RECIPES[name]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        base = recipe.run(recipe.data, recipe.roles)
        col = recipe.roles[role]
        data = recipe.data.rename(columns={col: new})
        return base, recipe.run(data, dict(recipe.roles, **{role: new}))


def test_aggregate_survey_grouping_column_named_cell_n():
    base, out = _table_after_rename("aggregate_survey", "by1", "cell_n")
    assert _table_difference(base, out) is None


@pytest.mark.parametrize("role", ["time", "treatment", "covariates"])
def test_aggregate_to_cohorts_column_named_n_units(role):
    base, out = _table_after_rename("aggregate_to_cohorts", role, "n_units")
    assert _table_difference(base, out) is None


def _aggregates(result):
    out: Dict[str, np.ndarray] = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for level in ("event_study", "group", "total"):
            try:
                _collect(result.aggregate(level), level, out)
            except (ValueError, NotImplementedError) as exc:
                out[f"{level}:error"] = np.asarray([float(len(str(exc)))])
    return out


@pytest.mark.parametrize("estimator", ["TwoStageDiD", "ImputationDiD"])
def test_results_without_stored_working_names_still_aggregate(estimator):
    """A kit without ``working_cols`` (an older pickle) falls back to the fixed names."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fresh = getattr(diff_diff, estimator)().fit(PANEL, **dict(SA, covariates=["x1"]))
        old = getattr(diff_diff, estimator)().fit(PANEL, **dict(SA, covariates=["x1"]))
    old._aggregation_kit.bookkeeping.pop("working_cols", None)
    assert "working_cols" not in old._aggregation_kit.bookkeeping
    expected = _aggregates(fresh)
    assert {k.split(".")[0] for k in expected} >= {"event_study", "group"}
    assert _difference(expected, _aggregates(old), "\0", None) is None


# --------------------------------------------------------------------------- #
# An absent user column never resolves to a working column (raised on main unless noted)
# --------------------------------------------------------------------------- #


def _extra(data, name):
    """``data`` with an unused column ``name`` (the fit's working column then takes
    ``name + "_"``)."""
    return _with_column(data, name, np.random.default_rng(0).integers(1, 5, len(data)))


_TWFE_STATIC = dict(outcome="outcome", treatment="d", post="post", unit="unit")


@pytest.mark.parametrize(
    "ctor, kw",
    [
        pytest.param(dict(cluster="_treatment_post_"), {}, id="cluster"),
        pytest.param(
            dict(cluster="_treatment_post_", inference="wild_bootstrap", n_bootstrap=9, seed=0),
            {},
            id="cluster_wild_bootstrap",
        ),
        pytest.param({}, dict(outcome="_treatment_post_"), id="outcome"),
        pytest.param({}, dict(covariates=["_treatment_post_"]), id="covariate"),
    ],
)
def test_twfe_static_absent_column_named_like_the_interaction(ctor, kw):
    data = _extra(BLOCK, "_treatment_post")
    with pytest.raises(ValueError, match="'_treatment_post_' not found in data"):
        diff_diff.TwoWayFixedEffects(**ctor).fit(data, **dict(_TWFE_STATIC, **kw))


@pytest.mark.parametrize(
    "estimator, kw",
    [
        pytest.param("TwoStageDiD", dict(SA), id="two_stage"),
        pytest.param(
            "ImputationDiD",
            dict(SA, survey_design=SurveyDesign(weights="w")),
            id="imputation_survey",
        ),
    ],
)
def test_absent_cluster_named_like_the_treated_column(estimator, kw):
    data = _extra(PANEL, "_treated")
    with pytest.raises(ValueError, match="Cluster column '_treated_' not found in data"):
        getattr(diff_diff, estimator)(cluster="_treated_").fit(data, **kw)


def test_efficient_did_absent_cluster_named_like_the_never_treated_column():
    data = _extra(PANEL, "_never_treated")
    with pytest.raises(ValueError, match="Cluster column '_never_treated_' not found in data"):
        diff_diff.EfficientDiD(cluster="_never_treated_").fit(data, **SA)


_GROUP_TEST = FUNCTION_RECIPES["placebo_group_test"]


@pytest.mark.parametrize("working", ["_post", "_fake_treated"])
@pytest.mark.parametrize("role", ["outcome", "cluster"])
def test_placebo_group_test_absent_column_named_like_a_working_column(working, role):
    roles = dict(_GROUP_TEST.roles, **{role: working + "_"})
    with pytest.raises(ValueError, match=f"{role} column '{working}_' not found in data"):
        _GROUP_TEST.run(_extra(_GROUP_TEST.data, working), roles)


@pytest.mark.parametrize("name", ["check_parallel_trends_robust", "equivalence_test_trends"])
def test_trend_checks_absent_group_column_named_like_the_change_column(name):
    recipe = FUNCTION_RECIPES[name]
    roles = dict(recipe.roles, treatment_group="_outcome_change_")
    with pytest.raises(ValueError, match="treatment_group column '_outcome_change_' not found"):
        recipe.run(_extra(recipe.data, "_outcome_change"), roles)


def test_twfe_balance_covariate_absent_column_named_like_the_sort_key():
    """``balance_covariates`` naming an absent column raises, even when the name is the
    free name the sort key would take; a real column under that name is what balance
    reports."""
    recipe = FUNCTION_RECIPES["decompose_twfe_weights"]
    data = _extra(recipe.data, "_twfe_time_key")
    roles = dict(recipe.roles, balance_covariates="_twfe_time_key_")
    with pytest.raises(ValueError, match="balance covariate column '_twfe_time_key_' not found"):
        recipe.run(data, roles)
    expected = _function_run(recipe)(recipe.data, {}, recipe.roles)
    renamed = data.rename(columns={"xt": "_twfe_time_key_"})
    out = _function_run(recipe)(renamed, {}, roles)
    assert expected.keys() == out.keys()
    for key in expected:
        np.testing.assert_array_equal(expected[key], out[key])
    result = recipe.run(renamed, roles)
    for level in ("cell", "summary"):
        labels = set(result.covariate_balance(level=level)["covariate"])
        assert labels == {"_twfe_time_key_"}, (level, labels)


def test_stacked_data_cohort_column_named_like_the_weight_column():
    """A cohort column named ``_Q_weight`` keeps its name in ``stacked_data``, with the
    stack's cohort coding (never-treated as inf); the weights move to ``_Q_weight_``."""
    recipe = WORKING_COLUMN_RECIPES["StackedDiD"][0]
    base = diff_diff.StackedDiD(**recipe.ctor).fit(recipe.data, **recipe.kw)
    data = recipe.data.rename(columns={"first_treat": "_Q_weight"})
    res = diff_diff.StackedDiD(**recipe.ctor).fit(data, **dict(recipe.kw, first_treat="_Q_weight"))
    assert (res.att, res.se) == (base.att, base.se)
    stacked, expected = res.stacked_data, base.stacked_data
    np.testing.assert_array_equal(stacked["_Q_weight_"], expected["_Q_weight"])
    np.testing.assert_array_equal(stacked["_Q_weight"], expected["first_treat"])
    assert np.isinf(stacked["_Q_weight"]).any() and not (stacked["_Q_weight"] == 0).any()


def test_plot_cohort_trends_absent_outcome_named_like_the_group_column():
    """The missing column is named, and no figure is left open by the failed call."""
    pytest.importorskip("matplotlib")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from diff_diff.lwdid_visualization import plot_cohort_trends

    recipe = FUNCTION_RECIPES["plot_cohort_trends"]
    roles = dict(recipe.roles, outcome="_plot_group_")
    before = plt.get_fignums()
    with pytest.raises(ValueError, match="outcome column '_plot_group_' not found"):
        plot_cohort_trends(_extra(recipe.data, "_plot_group"), **roles)
    assert plt.get_fignums() == before


def test_plot_cohort_trends_accepts_a_tuple_column_label():
    """A tuple column label is one column, in cohort mode too."""
    pytest.importorskip("matplotlib")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from diff_diff.lwdid_visualization import plot_cohort_trends

    data = PANEL.rename(columns={"time": ("calendar", "year")})
    before = plt.get_fignums()
    fig = plot_cohort_trends(
        data,
        outcome="outcome",
        unit="unit",
        time=("calendar", "year"),
        treatment="unused in cohort mode",
        cohort="first_treat",
    )
    try:
        assert len(fig.axes[0].get_lines()) >= 2
    finally:
        for num in set(plt.get_fignums()) - set(before):
            plt.close(num)


@pytest.mark.parametrize("working", ["_Q_weight", "_sub_exp", "_event_time", "_D_sa"])
def test_stacked_data_keeps_its_columns_when_only_the_index_has_the_name(working):
    """The stack drops the input index, so an index level named like a stack column
    leaves ``stacked_data``'s documented columns as they are."""
    recipe = WORKING_COLUMN_RECIPES["StackedDiD"][0]
    base = diff_diff.StackedDiD(**recipe.ctor).fit(recipe.data, **recipe.kw)
    data = recipe.data.copy()
    data.index.name = working
    res = diff_diff.StackedDiD(**recipe.ctor).fit(data, **recipe.kw)
    assert working in res.stacked_data.columns
    assert list(res.stacked_data.columns) == list(base.stacked_data.columns)
    assert (res.att, res.se) == (base.att, base.se)


@pytest.mark.parametrize("pre_periods", [None, [1, 2, 3]])
@pytest.mark.parametrize("name", ["check_parallel_trends_robust", "equivalence_test_trends"])
def test_trend_checks_absent_time_column_raises_a_named_error(name, pre_periods):
    """An absent time column is named, with or without explicit pre-periods (it is read
    before the outcome changes are computed)."""
    recipe = FUNCTION_RECIPES[name]
    roles = dict(recipe.roles, time="no_such_time")
    with pytest.raises(ValueError, match="time column 'no_such_time' not found"):
        getattr(diff_diff, name)(recipe.data, pre_periods=pre_periods, **roles)


@pytest.mark.parametrize("name", ["run_placebo_test", "run_all_placebo_tests"])
def test_placebo_wrappers_absent_outcome_named_like_the_post_column(name):
    """The wrappers add ``_placebo_post`` to the data; an outcome naming it, absent from
    the caller's data, must not resolve to it (a fixed name: this did not raise on main)."""
    recipe = FUNCTION_RECIPES[name]
    with pytest.raises(ValueError, match="outcome column '_placebo_post' not found in data"):
        recipe.run(recipe.data, dict(recipe.roles, outcome="_placebo_post"))


@pytest.mark.parametrize("role", ["outcome", "treatment", "post", "unit", "cluster"])
def test_leave_one_out_absent_column_raises_a_named_error(role):
    data = PANEL.assign(grp=(PANEL["first_treat"] > 0).astype(int), late=PANEL["time"] >= 4)
    data["late"] = data["late"].astype(int)
    kw = dict(outcome="outcome", treatment="grp", post="late", unit="unit")
    kw[role] = "_absent"
    with pytest.raises(ValueError, match=f"{role} column '_absent' not found in data"):
        diff_diff.leave_one_out_test(data, **kw)


@pytest.mark.parametrize("weights", ["pweight", "aweight"])
def test_aggregate_survey_design_follows_the_renamed_weight_column(weights):
    """With a grouping column named like the weight column, the returned design points at
    the renamed weights and resolves to the weights of the ordinary run."""

    def run(time):
        table, design = diff_diff.aggregate_survey(
            PANEL.rename(columns={"time": time}),
            by=["first_treat", time],
            outcomes="outcome",
            survey_design=SurveyDesign(weights="w", psu="psu"),
            second_stage_weights=weights,
        )
        return design.weights, design.resolve(table).weights

    base_name, base = run("time")
    name, resolved = run("outcome_weight")
    assert (base_name, name) == ("outcome_weight", "outcome_weight_")
    np.testing.assert_array_equal(resolved, base)


@pytest.mark.parametrize("field", ["psu", "strata", "fpc", "replicate_weights"])
def test_subpopulation_absent_design_field_named_like_the_generated_weights(field):
    data = _extra(PANEL, "_subpop_weight")
    data["sub"] = data["unit"] % 4 != 0
    value = ["_subpop_weight_"] if field == "replicate_weights" else "_subpop_weight_"
    extra = dict(replicate_method="JK1") if field == "replicate_weights" else {}
    design = SurveyDesign(weights="w", **{field: value}, **extra)
    sub_design, sub = design.subpopulation(data, "sub")
    assert sub_design.weights not in ("_subpop_weight", "_subpop_weight_")
    with pytest.raises(ValueError, match="_subpop_weight_"):
        sub_design.resolve(sub)


@pytest.mark.parametrize("container", [pd.Index, np.array, tuple])
def test_subpopulation_accepts_replicate_columns_as_any_sequence(container):
    """Replicate columns given as a pandas Index (``df.filter(...).columns``), an array or
    a tuple give the same subpopulation as a list."""
    data = PANEL.copy()
    data["sub"] = data["unit"] % 4 != 0
    reps = []
    for r in range(4):
        data[f"rep{r}"] = data["w"] * (1.0 + 0.1 * ((data["unit"] + r) % 3))
        reps.append(f"rep{r}")
    expected_design, expected = SurveyDesign(
        weights="w", replicate_weights=reps, replicate_method="JK1"
    ).subpopulation(data, "sub")
    design, out = SurveyDesign(
        weights="w", replicate_weights=container(reps), replicate_method="JK1"
    ).subpopulation(data, "sub")
    assert design.weights == expected_design.weights
    pd.testing.assert_frame_equal(out, expected)
    np.testing.assert_array_equal(
        design.resolve(out).weights, expected_design.resolve(expected).weights
    )


# --------------------------------------------------------------------------- #
# Demeaned columns (f"{var}_demeaned") never overwrite a user column
# --------------------------------------------------------------------------- #


def _spy_group_columns(monkeypatch, module):
    """Record the FE group columns of every demeaned frame ``module`` checks for spanned
    regressors (the check reads the unit and time columns from that frame)."""
    seen: List[Dict[str, np.ndarray]] = []
    original = module.snap_absorbed_regressors

    def spy(demeaned, *args, **kwargs):
        seen.append({g: demeaned[g].to_numpy() for g in kwargs["group_vars"]})
        return original(demeaned, *args, **kwargs)

    monkeypatch.setattr(module, "snap_absorbed_regressors", spy)
    return seen


def _att_se(estimator, ctor, data, kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = getattr(diff_diff, estimator)(**ctor).fit(data, **kw)
    return result.att, result.se


_TWO_PERIODS = BLOCK[BLOCK["time"].isin([3, 4])].rename(
    columns={"unit": "_treatment_post__demeaned"}
)


def _replicate_columns(data, n=5):
    data = data.copy()
    group = data["_treatment_post__demeaned"] % n
    for k in range(n):
        data[f"rep{k}"] = np.where(group == k, 0.0, data["w"] * n / (n - 1))
    return data, [f"rep{k}" for k in range(n)]


@pytest.mark.parametrize("replicate", [False, True], ids=["weights", "replicate_weights"])
def test_twfe_static_weighted_unit_named_like_the_demeaned_interaction(replicate, monkeypatch):
    """With an extra ``_treatment_post`` column the interaction is ``_treatment_post_``
    and its demeaned copy would take the unit column's name in the demeaned frame."""
    data = _TWO_PERIODS
    if replicate:
        data, reps = _replicate_columns(data)
        design = SurveyDesign(weights="w", replicate_weights=reps, replicate_method="JK1")
    else:
        design = SurveyDesign(weights="w")
    unit = "_treatment_post__demeaned"
    kw = dict(_TWFE_STATIC, unit=unit, survey_design=design)
    base = _att_se("TwoWayFixedEffects", {}, data, kw)
    seen = _spy_group_columns(monkeypatch, diff_diff.twfe)
    out = _att_se("TwoWayFixedEffects", {}, _extra(data, "_treatment_post"), kw)
    assert np.isfinite(base).all()
    assert out == base
    assert len(seen) == (1 + len(reps) if replicate else 1)
    units = set(data[unit])
    assert all(set(groups[unit]) <= units for groups in seen)  # the unit ids, intact


@pytest.mark.parametrize("role", ["unit", "outcome"])
def test_wooldridge_role_named_like_a_demeaned_design_column(role, monkeypatch):
    """The within path demeans design columns ``_x0``, ... into ``_x0_demeaned``, ..."""
    data = _extra(PANEL, "_x0")
    seen = _spy_group_columns(monkeypatch, diff_diff.wooldridge)
    assert _rename_difference("WooldridgeDiD", {}, data, dict(SA), role, "_x0_demeaned") is None
    units = set(data["unit"])
    # group_vars=[unit, time]: the unit column of the demeaned frame holds the unit ids.
    assert seen and all(set(next(iter(groups.values()))) <= units for groups in seen)
