"""Capture what issue #1307's change to ContinuousDiD must not move.

``ContinuousDiD(covariates=...)`` got a new dose curve. The overall ATT and the
event study of those fits, and every result of a fit without covariates, stay as
they were. Run on the UNMODIFIED tree, once per backend; each run writes its own
section of ``tests/data/continuous_did_covariate_baseline.json``::

    DIFF_DIFF_BACKEND=python python -m tests._capture_continuous_did_covariate_baseline
    DIFF_DIFF_BACKEND=rust python -m tests._capture_continuous_did_covariate_baseline

A later change that is meant to move some entries names them, on the CHANGED tree, once
per backend. The other entries stay as stored; if one moved, nothing is written::

    python -m tests._capture_continuous_did_covariate_baseline plain/strata/0 plain/strata/49

(done for issues #1015 and #1446: jackknife standard errors, REGISTRY ContinuousDiD
Note #21; and for issue #1445, ``plain/weights/49``: the weights-only bootstrap centers
its multipliers).

``tests/test_continuous_did.py::TestCovariateDoseCurve`` replays the same cases.
The sections differ because the bootstrap weights come from another generator.
"""

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from diff_diff import ContinuousDiD, SurveyDesign

PATH = Path(__file__).parent / "data" / "continuous_did_covariate_baseline.json"


def panel(spec, periods=(1, 2, 3), n_never=40, seed=7, shared=None):
    """``{cohort: doses}`` plus never-treated units; two covariates, the first tied to the trend.

    ``shared``: ``z`` is 0 for the controls and this value for every treated unit, or, for
    "balanced", +1 and -1 in turn. Otherwise z is random.
    """
    rng = np.random.default_rng(seed)
    rows, uid = [], 0
    for g, doses in list(spec.items()) + [(0, [0.0] * n_never)]:
        for d in doses:
            a, x, z = rng.normal(size=3)
            if shared == "balanced":
                z = (-1.0) ** uid if g else 0.0
            elif shared is not None:
                z = shared if g else 0.0
            for t in periods:
                y = a + 0.5 * t * (1 + x) + (2.0 * d if g and t >= g else 0.0) + rng.normal()
                rows.append((uid, t, g, float(d), y, x, z, 1.0 + uid % 3, uid % 4))
            uid += 1
    columns = ["unit", "period", "first_treat", "dose", "outcome", "x", "z", "w", "s"]
    return pd.DataFrame(rows, columns=columns)


_SPLINE = {2: list(np.linspace(1, 3, 40)), 3: list(np.linspace(1, 3, 40))}
_LEVELS = {2: [1.0] * 14 + [2.0] * 14 + [4.0] * 14, 3: [1.0] * 14 + [2.0] * 14 + [4.0] * 14}
_GRID = np.array([1.2, 1.8, 2.4])

#: name -> (panel arguments, constructor arguments, fit arguments)
COVARIATE_CASES = {
    f"{name}-{method}": (data, {**kw, "estimation_method": method}, {"covariates": covs})
    for method in ("reg", "dr")
    for name, data, kw, covs in (
        ("spline", {"spec": _SPLINE}, {"dvals": _GRID}, ["x"]),
        ("two", {"spec": _SPLINE}, {"dvals": _GRID, "degree": 1}, ["x", "z"]),
        ("discrete", {"spec": _LEVELS}, {"treatment_type": "discrete"}, ["x", "z"]),
        ("nyt", {"spec": _SPLINE}, {"control_group": "not_yet_treated", "dvals": _GRID}, ["x"]),
        ("universal", {"spec": _SPLINE}, {"base_period": "universal", "dvals": _GRID}, ["x"]),
        ("shifted", {"spec": _SPLINE, "shared": 1.0}, {"dvals": _GRID}, ["x", "z"]),
        (
            "shifted-discrete",
            {"spec": _LEVELS, "shared": 1.0},
            {"treatment_type": "discrete"},
            ["x", "z"],
        ),
        ("balanced", {"spec": _SPLINE, "shared": "balanced"}, {"dvals": _GRID}, ["x", "z"]),
        (
            "balanced-discrete",
            {"spec": _LEVELS, "shared": "balanced"},
            {"treatment_type": "discrete"},
            ["x", "z"],
        ),
    )
}
PLAIN_CASES = {
    "spline": ({"spec": _SPLINE}, {"dvals": _GRID}, {}),
    "discrete": ({"spec": _LEVELS}, {"treatment_type": "discrete"}, {}),
    "nyt": ({"spec": _SPLINE}, {"control_group": "not_yet_treated", "dvals": _GRID}, {}),
    "universal": ({"spec": _SPLINE}, {"base_period": "universal", "dvals": _GRID}, {}),
    "weights": ({"spec": _SPLINE}, {"dvals": _GRID}, {"survey_design": {"weights": "w"}}),
    "strata": (
        {"spec": _LEVELS},
        {"treatment_type": "discrete"},
        {"survey_design": {"weights": "w", "strata": "s"}},
    ),
    "lowest": (
        {"spec": {2: _LEVELS[2]}, "n_never": 0},
        {"treatment_type": "discrete", "control_group": "lowest_dose"},
        {},
    ),
    "lone": (
        {"spec": {2: [1.0] * 14 + [2.0] * 14 + [4.0], 3: _LEVELS[3]}},
        {"treatment_type": "discrete"},
        {},
    ),
}


def fit(case, n_bootstrap):
    data_kw, est_kw, fit_kw = case
    fit_kw = dict(fit_kw)
    if "survey_design" in fit_kw:
        fit_kw["survey_design"] = SurveyDesign(**fit_kw["survey_design"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return ContinuousDiD(n_bootstrap=n_bootstrap, seed=1, **est_kw).fit(
            panel(**data_kw), "outcome", "unit", "period", "first_treat", "dose", **fit_kw
        )


def level_results(res):
    """Overall ATT and event study: estimate, SE, t, p, interval."""
    out = {"att": [res.att, res.se, res.t_stat, res.p_value, *res.conf_int]}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        es = res.aggregate("event_study").to_dataframe()
    out["event_study"] = es.select_dtypes("number").to_numpy(dtype=float).ravel().tolist()
    return out


def all_results(res):
    """The above plus the dose curves and the overall ACRT."""
    out = level_results(res)
    out["acrt"] = [
        res.overall_acrt,
        res.overall_acrt_se,
        res.overall_acrt_t_stat,
        res.overall_acrt_p_value,
        *res.overall_acrt_conf_int,
    ]
    for name, curve in (("att_d", res.dose_response_att), ("acrt_d", res.dose_response_acrt)):
        cols = [curve.effects, curve.se, curve.conf_int_lower, curve.conf_int_upper]
        out[name] = np.concatenate(cols).tolist()
    return out


def collect():
    out = {}
    for n_boot in (0, 49):
        for name, case in COVARIATE_CASES.items():
            out[f"covariates/{name}/{n_boot}"] = level_results(fit(case, n_boot))
        for name, case in PLAIN_CASES.items():
            out[f"plain/{name}/{n_boot}"] = all_results(fit(case, n_boot))
    return out


def main(replace=()):
    from diff_diff.bootstrap_chunking import effective_weight_backend

    stored = json.loads(PATH.read_text()) if PATH.exists() else {}
    backend, new = effective_weight_backend(), collect()
    if replace:
        old = stored[backend]
        if old.keys() != new.keys():
            raise SystemExit("not written: the cases differ")
        # A rebuilt backend moves last digits, so not bit for bit.
        moved = [
            k
            for k in old
            if k not in replace
            and any(not np.allclose(new[k][q], v, 1e-13, 1e-13, True) for q, v in old[k].items())
        ]
        if moved:
            raise SystemExit(f"not written: {moved} moved as well")
        new = {k: new[k] if k in replace else v for k, v in old.items()}
    stored[backend] = new
    sections = []
    for backend, cases in sorted(stored.items()):
        lines = ",\n".join(f"  {json.dumps(k)}: {json.dumps(v)}" for k, v in sorted(cases.items()))
        sections.append(f' "{backend}": {{\n{lines}\n }}')
    PATH.write_text("{\n" + ",\n".join(sections) + "\n}\n")


if __name__ == "__main__":
    main(sys.argv[1:])
