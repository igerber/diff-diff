"""Panel and fits shared by ``test_wooldridge_cohort_shares.py`` and its stored values."""

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from diff_diff import SurveyDesign, WooldridgeDiD
from tests._sun_abraham_share_cases import COLUMNS, share_panel

FIXTURE = Path(__file__).parent / "fixtures" / "wooldridge_fixed_shares.json"

_CONLEY = dict(
    vcov_type="conley",
    conley_coords=("lat", "lon"),
    conley_cutoff_km=150.0,
    conley_lag_cutoff=1,
)
_PSU = SurveyDesign(weights="w", strata="stratum", psu="cl")
_ROWS = SurveyDesign(weights="w")

#: name -> (constructor arguments, arguments of fit)
CASES = {
    "hc1_unit": ({}, {}),
    "hc1_never": ({"control_group": "never_treated"}, {}),
    "hc1_covariate": ({}, {"exovar": ["x"]}),
    "hc1_raw_covariate": ({"demean_covariates": False}, {"exovar": ["x"]}),
    "hc1_trends": ({"cohort_trends": True}, {}),
    "hc1_cluster": ({"cluster": "cl"}, {}),
    "hc1_split": ({"cluster": "split"}, {}),
    "hc1_rows": ({"cluster": False}, {}),
    "classical": ({"vcov_type": "classical"}, {}),
    "classical_covariate": ({"vcov_type": "classical"}, {"exovar": ["x"]}),
    "hc2": ({"vcov_type": "hc2"}, {}),
    "hc2_covariate": ({"vcov_type": "hc2"}, {"exovar": ["x"]}),
    "hc2_bm_unit": ({"vcov_type": "hc2_bm"}, {}),
    "hc2_bm_covariate": ({"vcov_type": "hc2_bm"}, {"exovar": ["x"]}),
    "hc2_bm_cluster": ({"vcov_type": "hc2_bm", "cluster": "cl"}, {}),
    "hc2_bm_split": ({"vcov_type": "hc2_bm", "cluster": "split"}, {}),
    "conley": (_CONLEY, {}),
    "conley_covariate": (_CONLEY, {"exovar": ["x"]}),
    "conley_cluster": ({**_CONLEY, "cluster": "cl"}, {}),
    "survey_psu": ({}, {"survey_design": _PSU}),
    "survey_covariate": ({}, {"survey_design": _PSU, "exovar": ["x"]}),
    "survey_rows": ({}, {"survey_design": _ROWS}),
    "survey_split": ({"cluster": "split"}, {"survey_design": _ROWS}),
    "bootstrap": ({"n_bootstrap": 20, "seed": 5}, {}),
    "bootstrap_split": ({"n_bootstrap": 20, "seed": 5, "cluster": "split"}, {}),
}
for _method in ("logit", "poisson"):
    CASES.update(
        {
            f"{_method}_unit": ({"method": _method}, {}),
            f"{_method}_covariate": ({"method": _method}, {"exovar": ["x"]}),
            f"{_method}_cluster": ({"method": _method, "cluster": "cl"}, {}),
            f"{_method}_split": ({"method": _method, "cluster": "split"}, {}),
            f"{_method}_rows": ({"method": _method, "cluster": False}, {}),
            f"{_method}_survey": ({"method": _method}, {"survey_design": _PSU}),
            f"{_method}_survey_rows": ({"method": _method}, {"survey_design": _ROWS}),
        }
    )

OUTCOME = {"ols": "y", "logit": "binary", "poisson": "count"}


def panel(*args, **kwargs):
    """``share_panel`` with a binary outcome and a count that have the same effects."""
    df = share_panel(*args, **kwargs)
    rng = np.random.default_rng(len(df))
    treated = (df["g"] > 0) & (df["time"] >= df["g"])
    effect = treated * np.where(df["g"] == 3, 0.3, 1.2)
    index = 0.1 * df["time"] + effect + 0.1 * df["x"]
    df["binary"] = (rng.uniform(size=len(df)) < 1 / (1 + np.exp(0.8 - index))).astype(float)
    df["count"] = rng.poisson(np.exp(index)).astype(float)
    return df


def fit_case(name, df, **config):
    """Fit one case, warnings silenced."""
    init, call = CASES[name]
    init = {**init, **config}
    columns = {**COLUMNS, "outcome": OUTCOME[init.get("method", "ols")]}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return WooldridgeDiD(**init).fit(df, **columns, **call)


def _row(effect):
    return [effect["att"], effect["se"], effect["p_value"], *effect["conf_int"]]


def numbers(name, df, **config):
    """Inference of the fit and of every aggregation as plain lists; also changes the result."""
    res = fit_case(name, df, **config)
    out = {"overall": [res.att, res.se, res.p_value, *res.conf_int]}
    if "bootstrap" in name:  # its p-value and interval are not meant to stay (#1272)
        del out["overall"][2:]
    out["cells"] = [_row(res.group_time_effects[k]) for k in sorted(res.group_time_effects)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for kind in ("group", "calendar", "event_study"):
            res.aggregate(kind)
            effects = {
                "group": res.group_effects,
                "calendar": res.calendar_effects,
                "event_study": res.event_study_effects,
            }[kind]
            out[kind] = [_row(effects[k]) for k in sorted(effects)]
        if "survey" not in name:
            # Without p-values until the sampling error of the shares was part of the variance
            res.aggregate("event_study", weights="cohort_share")
            rows = res.event_study_effects
            out["cohort_share"] = [[rows[k]["att"], rows[k]["se"]] for k in sorted(rows)]
            if "bootstrap" not in name:
                res.aggregate("simple", weights="cohort_share")
                out["cohort_share"].append([res.att, res.se])
    return out


def write_fixture(**config):
    """Store the numbers of every case (run on the code before the shares' variance existed)."""
    df = panel(drop=0.1)
    out = {name: numbers(name, df, **config) for name in CASES}
    FIXTURE.write_text(json.dumps(out, indent=1) + "\n")


def _simulated(setting, seed):
    """One sample and the population effect; cohorts never / 3 / 4 with probability .4/.4/.2."""
    rng = np.random.default_rng(seed)
    method = setting if setting in ("logit", "poisson") else "ols"
    n_clusters = 60 if setting in ("cluster", "sizes") else (600 if method != "ols" else 240)
    sizes = np.ones(n_clusters, int)
    if setting == "cluster":
        sizes[:] = 5
    elif setting == "sizes":
        sizes = np.where(rng.random(n_clusters) < 0.5, 2, 10)
    cluster = np.repeat(np.arange(n_clusters), sizes)
    n = len(cluster)
    cohort = rng.choice([0, 3, 4], n_clusters, p=[0.4, 0.4, 0.2])[cluster]
    unit, time = np.repeat(np.arange(n), 5), np.tile(np.arange(1, 6), n)
    g = cohort[unit]
    on = (g > 0) & (time >= g)
    low, high = {"logit": (0.2, 3.0), "poisson": (0.3, 1.2)}.get(method, (1.0, 3.0))
    effect = np.where(g == 3, low, high)
    weights = {3: 0.4, 4: 0.2}
    total = 3 * weights[3] + 2 * weights[4]  # post-treatment periods of each cohort
    truth = (3 * weights[3] * low + 2 * weights[4] * high) / total
    if method == "ols":
        if setting == "sizes":  # larger clusters have larger effects
            effect = effect + np.where(sizes[cluster[unit]] == 10, 1.0, -1.0)
            truth += (10 - 2) / (10 + 2)
        y = rng.normal(size=n)[unit] + effect * on
        y = y + rng.normal(0, 1.0 if setting == "noisy" else 0.3, len(unit))
        if n_clusters < n:
            y = y + rng.normal(0, 0.3, (n_clusters, 5))[cluster[unit], time - 1]
    else:

        def mean(index):
            return 1 / (1 + np.exp(-index)) if method == "logit" else np.exp(index)

        def base(t):
            return -1 + 0.1 * t if method == "logit" else 0.05 * t

        y = mean(base(time) + effect * on)
        y = (rng.random(len(y)) < y) if method == "logit" else rng.poisson(y)
        sizes_of = {3: low, 4: high}
        truth = sum(
            weights[k] * (mean(base(t) + sizes_of[k]) - mean(base(t)))
            for k in (3, 4)
            for t in range(k, 6)
        )
        truth /= total
    df = pd.DataFrame({"unit": unit, "time": time, "g": g, "cl": cluster[unit], "y": y * 1.0})
    if setting in ("missing", "cohort_share"):
        df = df[rng.random(len(df)) >= 0.2].reset_index(drop=True)
    config = {"method": method, "cluster": "cl" if n_clusters < n else None}
    return df, truth, config


def coverage(setting, draws):
    """Coverage of the overall ATT's 95% interval, with estimated and with fixed shares."""
    hits = np.zeros(2)
    for seed in range(draws):
        df, truth, config = _simulated(setting, seed)
        for k, option in enumerate(("estimated", "fixed")):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                res = WooldridgeDiD(**config, cohort_shares=option).fit(df, **COLUMNS)
                if setting == "cohort_share":
                    res.aggregate("simple", weights="cohort_share")
            hits[k] += res.conf_int[0] <= truth <= res.conf_int[1]
    return tuple(hits / draws)
