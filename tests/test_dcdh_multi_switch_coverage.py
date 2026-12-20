"""Standard errors of ``ChaisemartinDHaultfoeuille`` on panels with repeated switches.

Groups with different treatment paths can share a variance cohort (same
first-period treatment, first switch date and direction). This file checks by
simulation how the analytical standard errors behave there, under the default
settings. The slow test prints the table quoted in
``docs/methodology/REGISTRY.md``:

    pytest tests/test_dcdh_multi_switch_coverage.py -m slow -s

The target of every check is the same fit on the noiseless outcome. The
estimator is linear in the outcome, so this is the mean of the estimate. It
measures the standard error, not whether the estimand is the one of interest:
``DID_M`` counts periods whose switchers have no control as zero, so in
"On-off only" its target is below the average effect.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from diff_diff import ChaisemartinDHaultfoeuille

# (path over 7 periods, number of groups)
DESIGNS = {
    "On-off and stay": [("0001000", 10), ("0001111", 10), ("0000000", 20)],
    "On-off only": [("0001000", 10), ("0011000", 10), ("0000000", 20)],
    "Many switches": [
        ("0101010", 8),
        ("0010110", 8),
        ("0011001", 8),
        ("0001010", 8),
        ("0000000", 16),
    ],
    "Two baselines": [
        ("0011000", 10),
        ("0010011", 10),
        ("0000000", 12),
        ("1100111", 10),
        ("1110100", 10),
        ("1111111", 12),
    ],
    "Non-binary, crossing": [
        ("1122000", 8),
        ("1122222", 8),
        ("1110333", 8),
        ("1112311", 8),
        ("1111111", 12),
    ],
    "Non-binary, no crossing": [
        ("0012333", 8),
        ("0021122", 8),
        ("0001111", 8),
        ("0000000", 12),
    ],
}

MIN_SE_RATIO = 0.88
MIN_COVERAGE = 0.90
MIN_PLACEBO_SE_RATIO = 0.80
MIN_PLACEBO_COVERAGE = 0.87


def _doses(design: str, size: int) -> np.ndarray:
    return np.array([[int(c) for c in p] for p, n in DESIGNS[design] for _ in range(n * size)])


def _mean_outcome(doses: np.ndarray, carry: bool) -> np.ndarray:
    """Effect 1 in even groups and 3 in odd ones, with an optional lagged half."""
    effect = np.where(np.arange(len(doses)) % 2 == 0, 1.0, 3.0)[:, None]
    mean = effect * doses + 0.1 * np.arange(doses.shape[1])
    if carry:
        mean[:, 1:] += 0.5 * effect * doses[:, :-1]
    return mean


def _panel(doses: np.ndarray, outcome: np.ndarray) -> pd.DataFrame:
    g, t = np.meshgrid(range(doses.shape[0]), range(doses.shape[1]), indexing="ij")
    return pd.DataFrame({"g": g.ravel(), "t": t.ravel(), "d": doses.ravel(), "y": outcome.ravel()})


def _fit(doses: np.ndarray, outcome: np.ndarray, l_max, **init):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return ChaisemartinDHaultfoeuille(twfe_diagnostic=False, **init).fit(
            _panel(doses, outcome),
            outcome="y",
            unit="g",
            time="t",
            treatment="d",
            L_max=l_max,
        )


def _estimates(design: str, doses: np.ndarray, outcome: np.ndarray) -> dict:
    """``{estimand: (effect, se, (lower, upper))}`` over both fits of one draw."""
    out = {}
    if not design.startswith("Non-binary"):
        r = _fit(doses, outcome, None)
        out["DID_M"] = (r.att, r.se, r.conf_int)
        out["DID_+"] = (r.joiners_att, r.joiners_se, r.joiners_conf_int)
        # In "On-off only" every group switches off at the same date, so
        # leavers have no control and no estimate.
        if design != "On-off only":
            out["DID_-"] = (r.leavers_att, r.leavers_se, r.leavers_conf_int)
    r = _fit(doses, outcome, 3)
    for lag in (2, 1):
        row = r.placebo_event_study[-lag]
        out[f"placebo {lag}"] = (row["effect"], row["se"], row["conf_int"])
    for h in (1, 2, 3):
        row = r.event_study_effects[h]
        out[f"DID_{h}"] = (row["effect"], row["se"], row["conf_int"])
    out["delta"] = (r.att, r.se, r.conf_int)
    return out


def _simulate(design: str, size: int, random_walk: bool, n_draws: int) -> pd.DataFrame:
    doses = _doses(design, size)
    mean = _mean_outcome(doses, carry=random_walk)
    target = {k: v[0] for k, v in _estimates(design, doses, mean).items()}
    rng = np.random.default_rng(1)
    draws = {k: [] for k in target}
    for _ in range(n_draws):
        noise = rng.normal(size=doses.shape)
        if random_walk:
            noise = np.cumsum(noise, axis=1)
        for k, (b, se, ci) in _estimates(design, doses, mean + noise).items():
            draws[k].append((b, se, ci[0] <= target[k] <= ci[1]))
    rows = []
    for k, values in draws.items():
        arr = np.array(values, dtype=float)
        assert np.isfinite(arr).all(), f"{design}: {k} is not finite in every draw"
        rows.append(
            {
                "design": design,
                "groups": len(doses),
                "noise": "random walk" if random_walk else "iid",
                "estimand": k,
                "target": target[k],
                "ratio": arr[:, 1].mean() / arr[:, 0].std(ddof=1),
                "coverage": arr[:, 2].mean(),
            }
        )
    return pd.DataFrame(rows)


def _check(table: pd.DataFrame) -> None:
    placebo = table["estimand"].str.startswith("placebo")
    min_ratio = np.where(placebo, MIN_PLACEBO_SE_RATIO, MIN_SE_RATIO)
    min_coverage = np.where(placebo, MIN_PLACEBO_COVERAGE, MIN_COVERAGE)
    low = table[(table["ratio"] < min_ratio) | (table["coverage"] < min_coverage)]
    assert low.empty, f"standard errors too small:\n{low.to_string(index=False)}"


@pytest.mark.slow
@pytest.mark.parametrize("design", list(DESIGNS))
def test_standard_errors_full_grid(design):
    table = pd.concat(
        [_simulate(design, size, rw, 400) for size in (1, 4) for rw in (False, True)],
        ignore_index=True,
    )
    print("\n" + table.round(3).to_string(index=False))
    _check(table)


@pytest.mark.parametrize("design", ["Two baselines", "Non-binary, crossing"])
def test_standard_errors_small_panels(design):
    _check(_simulate(design, 1, random_walk=True, n_draws=200))


def test_bootstrap_standard_errors_match_analytical(ci_params):
    doses = _doses("Two baselines", 1)
    mean = _mean_outcome(doses, carry=False)
    n_bootstrap = ci_params.bootstrap(199, min_n=99)
    rng = np.random.default_rng(1)
    analytical, bootstrap = [], []
    for draw in range(60):
        y = mean + rng.normal(size=doses.shape)
        for store, kwargs in (
            (analytical, {}),
            (bootstrap, {"n_bootstrap": n_bootstrap, "seed": draw}),
        ):
            r = _fit(doses, y, 3, **kwargs)
            store.append([r.event_study_effects[h]["se"] for h in (1, 2, 3)] + [r.se])
    ratio = np.mean(bootstrap, axis=0) / np.mean(analytical, axis=0)
    np.testing.assert_allclose(ratio, 1.0, atol=0.15)
