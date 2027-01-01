"""Panel and fits shared by ``test_sun_abraham_cohort_shares.py`` and its stored values."""

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from diff_diff import SunAbraham, SurveyDesign

FIXTURE = Path(__file__).parent / "fixtures" / "sun_abraham_fixed_shares.json"
COLUMNS = dict(outcome="y", unit="unit", time="time", first_treat="g")


def share_panel(
    n_units=90,
    effects=(1.0, 3.0),
    noise=0.3,
    seed=11,
    cluster_sizes=(5,),
    drop=0.0,
    by_cluster=False,
    size_effect=0.0,
):
    """Periods 1 to 5; cohort never / 3 / 4 with probability 0.4 / 0.4 / 0.2.

    ``size_effect`` is added to the effect in clusters above the mean size, subtracted below.
    """
    rng = np.random.default_rng(seed)
    cluster = []
    while len(cluster) < n_units:
        cluster += [len(set(cluster))] * int(rng.choice(cluster_sizes))
    cluster = np.array(cluster[:n_units])
    n_clusters = cluster.max() + 1
    if by_cluster:
        g = rng.choice([0, 3, 4], n_clusters, p=[0.4, 0.4, 0.2])[cluster]
        shock = rng.normal(0, 0.3, (n_clusters, 5))[cluster]
    else:
        g = rng.choice([0, 3, 4], n_units, p=[0.4, 0.4, 0.2])
        shock = np.zeros((n_units, 5))
    unit = np.repeat(np.arange(n_units), 5)
    time = np.tile(np.arange(1, 6), n_units)
    level = rng.normal(size=n_units)
    x = rng.normal(size=unit.size)
    g_row = g[unit]
    effect = np.select([g_row == 3, g_row == 4], effects, 0.0) * ((g_row > 0) & (time >= g_row))
    if size_effect:
        size = np.bincount(cluster)[cluster]
        gap = np.where(size > np.mean(cluster_sizes), size_effect, -size_effect)
        effect = effect + gap[unit] * (effect != 0)
    df = pd.DataFrame(
        {
            "unit": unit,
            "time": time,
            "g": g_row,
            "cl": cluster[unit],
            "x": x,
            "y": level[unit] + effect + shock.ravel() + 0.2 * x + rng.normal(0, noise, unit.size),
        }
    )
    df["split"] = (df["unit"] + df["time"]) % 12  # clusters that split units
    df["stratum"] = df["cl"] % 3
    df["w"] = 1.0 + df["stratum"] + 0.5 * (df["unit"] % 2)
    df["fw"] = 1 + df["unit"] % 3
    df["lat"] = 30 + rng.uniform(0, 5, n_units)[unit]
    df["lon"] = -90 + rng.uniform(0, 5, n_units)[unit]
    if drop:
        df = df[rng.uniform(size=len(df)) >= drop].reset_index(drop=True)
    return df


_CONLEY = dict(
    vcov_type="conley",
    conley_coords=("lat", "lon"),
    conley_cutoff_km=150.0,
    conley_lag_cutoff=1,
)

#: name -> (constructor arguments, arguments of fit)
CASES = {
    "hc1_unit": ({}, {}),
    "hc1_covariate": ({}, {"covariates": ["x"]}),
    "hc1_cluster": ({"cluster": "cl"}, {}),
    "hc1_split": ({"cluster": "split"}, {}),
    "hc1_rows": ({"cluster": False}, {}),
    "classical": ({"vcov_type": "classical"}, {}),
    "hc2": ({"vcov_type": "hc2"}, {}),
    "hc2_bm_unit": ({"vcov_type": "hc2_bm"}, {}),
    "hc2_bm_cluster": ({"vcov_type": "hc2_bm", "cluster": "cl"}, {}),
    "hc2_bm_split": ({"vcov_type": "hc2_bm", "cluster": "split"}, {}),
    "conley": (_CONLEY, {}),
    "conley_cluster": ({**_CONLEY, "cluster": "cl"}, {}),
    "survey_psu": (
        {},
        {"survey_design": SurveyDesign(weights="w", strata="stratum", psu="cl")},
    ),
    "survey_unit": ({}, {"survey_design": SurveyDesign(weights="w")}),
    "survey_aweight": (
        {},
        {"survey_design": SurveyDesign(weights="w", weight_type="aweight", psu="cl")},
    ),
    "survey_fweight": (
        {},
        {"survey_design": SurveyDesign(weights="fw", weight_type="fweight", psu="cl")},
    ),
    "survey_rows": ({"cluster": False}, {"survey_design": SurveyDesign(weights="w")}),
    "survey_split": ({"cluster": "split"}, {"survey_design": SurveyDesign(weights="w")}),
}


def fit_case(name, df, **config):
    """Fit one case, warnings silenced."""
    init, call = CASES[name]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return SunAbraham(**{**init, **config}).fit(df, **COLUMNS, **call)


def numbers(res):
    """The averages' inference as plain lists."""
    rows = [res.event_study_effects[e] for e in sorted(res.event_study_effects)]
    return {
        "att": [res.att, res.se, res.p_value, *res.conf_int],
        "event_study": [[r["effect"], r["se"], r["p_value"], *r["conf_int"]] for r in rows],
        "vcov": np.asarray(res.event_study_vcov).tolist(),
    }


def write_fixture(**config):
    """Store the numbers of every case (run on the code before the share term existed)."""
    df = share_panel()
    out = {name: numbers(fit_case(name, df, **config)) for name in CASES}
    FIXTURE.write_text(json.dumps(out, indent=1) + "\n")
