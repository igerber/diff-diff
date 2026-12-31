"""Capture what issue #1290's change to ContinuousDiD must not move.

Designs with strata, a finite-population correction, PSUs or replicate weights got
new standard errors for the dose curves and the overall ACRT. Their estimates, their
overall ATT and their event study stay as they were, and so does every result of a
fit without a design or with weights only. Run on the UNMODIFIED tree, once per
backend; each run writes its own section of
``tests/data/continuous_did_design_baseline.json``::

    DIFF_DIFF_BACKEND=python python -m tests._capture_continuous_did_design_baseline
    DIFF_DIFF_BACKEND=rust python -m tests._capture_continuous_did_design_baseline

``tests/test_continuous_did.py::TestDesignMissingVariance`` replays the same cases.
"""

import json
import warnings
from pathlib import Path

import numpy as np
from scipy.linalg import hadamard

from diff_diff import ContinuousDiD, SurveyDesign
from tests._capture_continuous_did_covariate_baseline import (
    _GRID,
    _LEVELS,
    _SPLINE,
    all_results,
    level_results,
    panel,
)

PATH = Path(__file__).parent / "data" / "continuous_did_design_baseline.json"

#: Cohort 2 has one unit alone at dose 4.
_EXACT = {2: [1.0] * 14 + [2.0] * 14 + [4.0], 3: _LEVELS[3]}
#: Cohort 2 is a single unit.
_LONE = {2: [2.0], 3: [2.0] * 40}

PANELS = {
    "spline": ({"spec": _SPLINE}, {"dvals": _GRID}),
    "nyt": ({"spec": _SPLINE}, {"dvals": _GRID, "control_group": "not_yet_treated"}),
    "discrete": ({"spec": _LEVELS}, {"treatment_type": "discrete"}),
    "exact": ({"spec": _EXACT}, {"treatment_type": "discrete"}),
    "lone": ({"spec": _LONE}, {"treatment_type": "discrete"}),
}
_JK1 = {"replicate_method": "JK1", "weights": "w"}
_BRR = {"replicate_method": "BRR", "weights": "w"}
DESIGNS = {
    "none": None,
    "weights": {"weights": "w"},
    "aweights": {"weights": "w", "weight_type": "aweight"},
    "fweights": {"weights": "w", "weight_type": "fweight"},
    "strata": {"weights": "w", "strata": "s"},
    "fpc": {"weights": "w", "fpc": "n_units"},
    "adjust": {"strata": "single", "lonely_psu": "adjust"},
    "psu": {"weights": "w", "psu": "psu"},
    "strata_psu_fpc": {"weights": "w", "strata": "ps", "psu": "psu", "fpc": "n_psu"},
    "jk1": _JK1,
    "brr": _BRR,
}
#: Every result of these stays; of the others only the estimates and the levels.
FULL = ("none", "weights", "aweights", "fweights")


def with_design(data):
    """PSUs of three units in four strata, population sizes and replicate weights."""
    unit, w = data["unit"].to_numpy(), data["w"].to_numpy()
    psu = unit // 3
    n_psu = int(psu.max()) + 1
    n = int(unit.max()) + 1
    jk1 = {f"jk{j}": np.where(psu == j, 0.0, w * n_psu / (n_psu - 1)) for j in range(n_psu)}
    size = 2 ** int(np.ceil(np.log2(n_psu // 2 + 2)))
    sign = hadamard(size)[:, 1 + psu // 2] * np.where(psu % 2, -1, 1)
    brr = {f"brr{j}": w * (1 + sign[j]) for j in range(size)}
    columns = {
        "psu": psu,
        "ps": psu % 4,
        "n_psu": np.full(len(unit), float(n_psu)),
        "n_units": np.full(len(unit), 3.0 * n),
        "single": np.where(unit == 0, 9, unit % 3),
        **jk1,
        **brr,
    }
    return data.assign(**columns), list(jk1), list(brr)


def fit(panel_name, design_name, n_bootstrap):
    data_kw, est_kw = PANELS[panel_name]
    data, jk1, brr = with_design(panel(**data_kw))
    design = DESIGNS[design_name]
    if design is not None:
        reps = {"jk1": jk1, "brr": brr}.get(design_name)
        design = SurveyDesign(**design, **({"replicate_weights": reps} if reps else {}))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return ContinuousDiD(n_bootstrap=n_bootstrap, seed=1, **est_kw).fit(
            data,
            "outcome",
            "unit",
            "period",
            "first_treat",
            "dose",
            survey_design=design,
        )


def results(res, design_name):
    if design_name in FULL:
        return all_results(res)
    curves = [res.dose_response_att.effects, res.dose_response_acrt.effects]
    return {
        **level_results(res),
        "estimates": np.concatenate([[res.overall_acrt], *curves]).tolist(),
    }


def cases():
    for n_boot in (0, 49):
        for panel_name in PANELS:
            for design_name in DESIGNS:
                if not (n_boot and design_name in ("jk1", "brr")):
                    yield panel_name, design_name, n_boot


def main():
    from diff_diff.bootstrap_chunking import effective_weight_backend

    stored = json.loads(PATH.read_text()) if PATH.exists() else {}
    stored[effective_weight_backend()] = {
        "/".join(map(str, case)): results(fit(*case), case[1]) for case in cases()
    }
    sections = []
    for backend, by_case in sorted(stored.items()):
        lines = ",\n".join(
            f"  {json.dumps(k)}: {json.dumps(v)}" for k, v in sorted(by_case.items())
        )
        sections.append(f' "{backend}": {{\n{lines}\n }}')
    PATH.write_text("{\n" + ",\n".join(sections) + "\n}\n")


if __name__ == "__main__":
    main()
