"""Capture what the design-based standard errors of ContinuousDiD must not move.

Designs with strata, a finite-population correction, PSUs or replicate weights take
the standard errors of the overall ATT, the event study, ``ATT(d)`` and the discrete
``ACRT`` from a jackknife (issue #1015), and the spline ``ACRT`` too where doses or
cohorts are averaged (issue #1446). Their estimates stay as they were, and so does
every result of a fit without a design or with weights only. The stored inference of
the spline ``ACRT`` is the one with the jackknife switched off.

Do not run this again: ``old_kit`` can only come from a tree before issue #1015's
change. It was run on that tree, once per backend; each run wrote its own section of
``tests/data/continuous_did_design_baseline.json``::

    DIFF_DIFF_BACKEND=python python -m tests._capture_continuous_did_design_baseline
    DIFF_DIFF_BACKEND=rust python -m tests._capture_continuous_did_design_baseline

A later change that is meant to move some entries names them, on the CHANGED tree, once
per backend. The other entries stay as stored; if one moved, nothing is written::

    python -m tests._capture_continuous_did_design_baseline spline/weights/49 ...

(done for issue #1445, every ``*/weights/49``, ``*/aweights/49`` and ``*/fweights/49``:
the weights-only bootstrap centers its multipliers; and for frequency weights that count
every copy, ``*/fweights/0`` and ``*/fweights/49``, with the jackknife switched off; for
issue #1479 again those of ``spline``, ``nyt``, ``discrete`` and ``exact``, also so.)

``tests/test_continuous_did.py::TestDesignMissingVariance`` replays the same cases.
"""

import json
import sys
import warnings
from contextlib import contextmanager
from pathlib import Path
from unittest import mock

import numpy as np
from scipy.linalg import hadamard

from diff_diff import ContinuousDiD, SurveyDesign
from tests._capture_continuous_did_covariate_baseline import (
    _GRID,
    _LEVELS,
    _SPLINE,
    all_results,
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
#: Every result of these stays; of the others only the estimates, and the spline slopes
#: without the jackknife.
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


@contextmanager
def normal_exact_draws():
    """The draws of cells without error are the normal ones that the baseline was made with."""
    with mock.patch(
        "diff_diff.continuous_did._resample_exact_errors", lambda draws, pool, mean_noise: draws
    ):
        yield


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
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        es = res.aggregate("event_study").to_dataframe()
    curves = [res.dose_response_att.effects, res.dose_response_acrt.effects]
    levels = [[res.att, res.overall_acrt], es["att"]]
    out = {"estimates": np.concatenate(levels + curves).tolist()}
    if res.treatment_type == "continuous":
        every = all_results(res)
        out.update({key: every[key] for key in ("acrt", "acrt_d")})
    return out


def old_kit():
    """The event study of a single treated unit under strata, before the jackknife.

    A kit pickled then holds a plug-in variance for the unit, which later fits do not
    write. Its loads per cell, and the standard errors it gives.
    """
    res = fit("lone", "strata", 0)
    payload = res._aggregation_kit.bookkeeping["gt_es_payload"]
    loads = {
        f"{g}/{t}": [
            np.asarray(info["missing_error_es_units"]).tolist(),
            np.asarray(info["missing_error_es_load"]).tolist(),
        ]
        for (g, t), info in payload.items()
        if len(info.get("missing_error_es_units", ()))
    }
    es = res.aggregate("event_study").to_dataframe()
    return {"loads": loads, "se": es["se"].tolist()}


def cases():
    for n_boot in (0, 49):
        for panel_name in PANELS:
            for design_name in DESIGNS:
                if not (n_boot and design_name in ("jk1", "brr")):
                    yield panel_name, design_name, n_boot


def main(replace=()):
    from diff_diff.bootstrap_chunking import effective_weight_backend

    stored = json.loads(PATH.read_text()) if PATH.exists() else {}
    backend = effective_weight_backend()
    with normal_exact_draws():
        new = {"/".join(map(str, case)): results(fit(*case), case[1]) for case in cases()}
    if replace:
        # "old_kit" holds what a kit looked like before the jackknife: never rewritten.
        old = stored[backend]
        if old.keys() - {"old_kit"} != new.keys() or not new.keys() >= set(replace):
            raise SystemExit("not written: the cases differ")
        # A rebuilt backend moves last digits, so not bit for bit.
        moved = [
            k
            for k in new
            if k not in replace
            and any(not np.allclose(new[k][q], v, 1e-10, 1e-12, True) for q, v in old[k].items())
        ]
        if moved:
            raise SystemExit(f"not written: {moved} moved as well")
        new = {k: new[k] if k in replace else v for k, v in old.items()}
    else:
        new["old_kit"] = old_kit()
    stored[backend] = new
    sections = []
    for backend, by_case in sorted(stored.items()):
        lines = ",\n".join(
            f"  {json.dumps(k)}: {json.dumps(v)}" for k, v in sorted(by_case.items())
        )
        sections.append(f' "{backend}": {{\n{lines}\n }}')
    PATH.write_text("{\n" + ",\n".join(sections) + "\n}\n")


if __name__ == "__main__":
    main(sys.argv[1:])
