"""Drift detection for Tutorial 23 (``docs/tutorials/23_spillover_tva.ipynb``).

The tutorial quotes seed-specific numbers. These tests rebuild its panel,
refit every model it shows and check the quoted values, so that a change in the
library cannot leave the text stale. The constants and functions below are
copies of the notebook's; the sync tests compare them with the notebook.
"""

from __future__ import annotations

import ast
import contextlib
import inspect
import io
import re
import warnings

import numpy as np
import pandas as pd
import pytest

from diff_diff import SpilloverDiD, TwoWayFixedEffects
from tests._spillover_panel import _silence_spillover_matmul_warnings
from tests._tutorial_drift import _read_notebook, assert_quotes_in_rendered

NB = "docs/tutorials/23_spillover_tva.ipynb"

# Copied from the notebook's data cell.
SEED = 23
N_AREAS = 20
N_TREATED, N_NEAR, N_FAR = 8, 12, 8  # units per area
T_PERIODS = 4
FIRST_TREAT = 3
TAU_TOTAL = -7.4  # true total effect on treated units
DELTA_1 = -4.5  # true spillover on untreated units near a program area
D_BAR_KM = 100.0  # spillovers end within this distance
SHARED = 0.5  # share of the noise variance that nearby units have in common
RANGE_KM = 20.0  # how fast that common part fades with distance


def build_layout(n_areas, n_treated, n_near, n_far, seed):
    """One row per unit: its area, its band and its coordinates."""
    rng = np.random.default_rng(seed)
    centers = [(28 + 7 * i, -120 + 10 * j) for i in range(4) for j in range(5)][:n_areas]
    bands = [("treated", n_treated, 0, 12), ("near", n_near, 15, 85), ("far", n_far, 115, 300)]
    rows = []
    for area, (lat0, lon0) in enumerate(centers):
        for band, n, r_min, r_max in bands:
            radius = rng.uniform(r_min, r_max, n)  # km from the center of the area
            angle = rng.uniform(0, 2 * np.pi, n)
            lat = lat0 + radius * np.sin(angle) / 111
            lon = lon0 + radius * np.cos(angle) / (111 * np.cos(np.radians(lat0)))
            rows += [(area, band, la, lo) for la, lo in zip(lat, lon)]
    layout = pd.DataFrame(rows, columns=["area", "band", "lat", "lon"])
    layout.insert(0, "unit", range(len(layout)))
    return layout


def distances_km(layout):
    """Great-circle distance between every pair of units."""
    lat, lon = np.radians(layout["lat"].to_numpy()), np.radians(layout["lon"].to_numpy())
    h = (
        np.sin((lat[:, None] - lat) / 2) ** 2
        + np.cos(lat[:, None]) * np.cos(lat) * np.sin((lon[:, None] - lon) / 2) ** 2
    )
    return 2 * 6371 * np.arcsin(np.sqrt(np.clip(h, 0, 1)))


def draw_outcomes(layout, rng):
    """A panel on the given layout, with new unit effects and new noise."""
    n = len(layout)
    treated = (layout["band"] == "treated").to_numpy()
    near = (layout["band"] == "near").to_numpy()
    post = np.arange(1, T_PERIODS + 1) >= FIRST_TREAT
    covariance = SHARED * np.exp(-distances_km(layout) / RANGE_KM) + (1 - SHARED) * np.eye(n)
    unit_effects = rng.normal(size=n)
    # Correlated across nearby units, drawn afresh in every period
    noise = np.linalg.cholesky(covariance) @ rng.normal(size=(n, T_PERIODS))
    y = (
        unit_effects[:, None]
        + 0.5 * np.arange(T_PERIODS)
        + TAU_TOTAL * np.outer(treated, post)
        + DELTA_1 * np.outer(near, post)
        + noise
    )
    panel = layout.loc[layout.index.repeat(T_PERIODS)].reset_index(drop=True)
    panel["time"] = np.tile(np.arange(1, T_PERIODS + 1), n)
    panel["ever_treated"] = np.repeat(treated, T_PERIODS).astype(int)
    panel["D"] = np.outer(treated, post).ravel().astype(int)
    panel["y"] = y.ravel()
    return panel


FIT_COLUMNS = dict(outcome="y", unit="unit", time="time", treatment="D")
CONSTANTS = (
    "SEED N_AREAS N_TREATED N_NEAR N_FAR T_PERIODS FIRST_TREAT TAU_TOTAL DELTA_1 "
    "D_BAR_KM SHARED RANGE_KM"
).split()


def _fit(panel, outer_km=D_BAR_KM, **se_options):
    """Any warning other than the documented matmul noise fails the test."""
    est = SpilloverDiD(rings=[0.0, outer_km], conley_coords=("lat", "lon"), **se_options)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _silence_spillover_matmul_warnings()
        return est.fit(panel, **FIT_COLUMNS)


def _conley(cutoff_km):
    return dict(vcov_type="conley", conley_cutoff_km=cutoff_km, conley_lag_cutoff=0)


def _delta(result):
    return float(result.spillover_effects.iloc[0]["coef"])


@pytest.fixture(scope="module")
def layout():
    return build_layout(N_AREAS, N_TREATED, N_NEAR, N_FAR, seed=SEED)


@pytest.fixture(scope="module")
def panel(layout):
    return draw_outcomes(layout, np.random.default_rng(SEED))


@pytest.fixture(scope="module")
def main_fit(panel):
    return _fit(panel, **_conley(100.0))


@pytest.fixture(scope="module")
def ring_fits(panel):
    return {km: _fit(panel, outer_km=km, **_conley(100.0)) for km in (50.0, 100.0, 150.0, 200.0)}


@pytest.fixture(scope="module")
def se_by_choice(panel):
    return {
        "hc1": _fit(panel, cluster=False).se,
        "unit": _fit(panel).se,
        50: _fit(panel, **_conley(50.0)).se,
        100: _fit(panel, **_conley(100.0)).se,
        200: _fit(panel, **_conley(200.0)).se,
        "area": _fit(panel, cluster="area").se,
    }


def test_layout_matches_the_printed_table(layout, panel):
    assert len(layout) == 560 and len(panel) == 2240
    nearest = distances_km(layout)[:, layout["band"] == "treated"].min(axis=1)
    km = pd.Series(nearest).groupby(layout["band"].to_numpy())
    assert km.size().to_dict() == {"treated": 160, "near": 240, "far": 160}
    assert km.min().round().to_dict() == {"treated": 0, "near": 5, "far": 109}
    assert km.max().round().to_dict() == {"treated": 0, "near": 80, "far": 292}


def test_naive_estimate_and_its_bias(panel):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _silence_spillover_matmul_warnings()
        naive = TwoWayFixedEffects().fit(
            panel,
            outcome="y",
            treatment="ever_treated",
            unit="unit",
            time="time",
            event_study=True,
            post_periods=[3, 4],
            reference_period=2,
        )
    post = np.isin(naive.event_time, naive.post_periods)
    assert naive.event_time[post].tolist() == [3, 4]
    att = float(naive.att[post].mean())
    assert round(att, 2) == -4.55
    # "Near controls make up 60% ... fell by about 2.7 points": that explains the gap up to noise
    bias = -N_NEAR / (N_NEAR + N_FAR) * DELTA_1
    assert round(bias, 2) == 2.70
    assert abs((att - TAU_TOTAL) - bias) < 0.3


def test_main_fit_matches_quotes(main_fit):
    ring = main_fit.spillover_effects.iloc[0]
    assert round(main_fit.att, 3) == -7.278
    assert round(main_fit.se, 3) == 0.142
    assert [round(x, 3) for x in main_fit.conf_int] == [-7.557, -6.999]
    assert round(ring["coef"], 3) == -4.390
    assert round(ring["se"], 3) == 0.097
    assert [round(ring[c], 3) for c in ("ci_low", "ci_high")] == [-4.580, -4.201]
    # "Both intervals contain the truth"
    assert main_fit.conf_int[0] <= TAU_TOTAL <= main_fit.conf_int[1]
    assert ring["ci_low"] <= DELTA_1 <= ring["ci_high"]


def test_ring_grid_matches_quotes(ring_fits):
    got = {km: (round(r.att, 2), round(_delta(r), 2)) for km, r in ring_fits.items()}
    assert got == {
        50.0: (-5.55, -2.64),
        100.0: (-7.28, -4.39),
        150.0: (-7.29, -3.81),
        200.0: (-7.36, -3.50),
    }


def test_ring_grid_pattern(ring_fits):
    # Too narrow: both estimates are far off
    assert ring_fits[50.0].att - TAU_TOTAL > 1.5
    assert _delta(ring_fits[50.0]) - DELTA_1 > 1.5
    # Wide enough: the total effect barely moves while the spillover shrinks
    wide = [ring_fits[km] for km in (100.0, 150.0, 200.0)]
    assert max(r.att for r in wide) - min(r.att for r in wide) < 0.1
    deltas = [_delta(r) for r in wide]
    assert deltas == sorted(deltas) and deltas[-1] - deltas[0] > 0.8


def test_ring_that_covers_every_control_is_refused(panel):
    """ "If no untreated town is left outside it, the model cannot be estimated." """
    with pytest.raises(ValueError):
        _fit(panel, outer_km=400.0)


def test_standard_errors_match_quotes(panel, main_fit, se_by_choice):
    assert {k: round(v, 3) for k, v in se_by_choice.items()} == {
        "hc1": 0.101,
        "unit": 0.105,
        50: 0.140,
        100: 0.142,
        200: 0.143,
        "area": 0.122,
    }
    # "about a third larger than the default", whatever the cutoff
    assert all(1.3 < se_by_choice[km] / se_by_choice["unit"] < 1.4 for km in (50, 100, 200))
    # "The estimate is the same in every row"
    assert _fit(panel).att == pytest.approx(main_fit.att, abs=1e-10)


def _simulate(sim_layout, options):
    """The notebook's coverage(): actual spread, average SE and coverage per option."""
    rng = np.random.default_rng(1)
    draws = []
    for _ in range(200):
        sim_panel = draw_outcomes(sim_layout, rng)
        fits = [_fit(sim_panel, **o) for o in options]
        draws.append([(f.att, f.se, f.conf_int[0] <= TAU_TOTAL <= f.conf_int[1]) for f in fits])
    att, se, covered = np.moveaxis(np.array(draws, dtype=float), 2, 0)
    return att.std(axis=0, ddof=1), se.mean(axis=0), covered.mean(axis=0)


@pytest.mark.slow
def test_coverage_with_many_areas(layout):
    options = [{}, _conley(100.0), _conley(200.0), dict(cluster="area")]
    spread, se, covered = _simulate(layout, options)
    np.testing.assert_allclose(covered, [0.830, 0.935, 0.935, 0.940], atol=0.05)
    # Clustering by unit gives a standard error "about 30% too small"; the others are close
    assert se[0] / spread[0] == pytest.approx(0.69, abs=0.05)
    assert np.all(se[1:] / spread[1:] > 0.9)


@pytest.mark.slow
def test_persistent_shocks_need_area_clustering(layout):
    """Shocks with AR(1) persistence 0.8: Conley is too small at lags 0 and 3, area clusters are not."""
    n, rho = len(layout), 0.8
    space = np.linalg.cholesky(
        SHARED * np.exp(-distances_km(layout) / RANGE_KM) + (1 - SHARED) * np.eye(n)
    )
    time = np.linalg.cholesky(rho ** np.abs(np.subtract.outer(np.arange(4), np.arange(4))))
    rng = np.random.default_rng(1)
    effect = draw_outcomes(layout, rng)
    treated = np.repeat((layout["band"] == "treated").to_numpy(), T_PERIODS)
    near = np.repeat((layout["band"] == "near").to_numpy(), T_PERIODS)
    post = effect["time"].to_numpy() >= FIRST_TREAT
    mean = TAU_TOTAL * (treated & post) + DELTA_1 * (near & post)
    options = [_conley(100.0), {**_conley(100.0), "conley_lag_cutoff": 3}, dict(cluster="area")]
    draws = []
    for _ in range(200):
        noise = space @ rng.normal(size=(n, T_PERIODS)) @ time.T
        fits = [_fit(effect.assign(y=mean + noise.ravel()), **o) for o in options]
        draws.append([(f.att, f.se) for f in fits])
    att, se = np.moveaxis(np.array(draws), 2, 0)
    ratio = se.mean(axis=0) / att.std(axis=0, ddof=1)
    assert ratio[0] < 0.85 and ratio[1] < 0.9
    assert ratio[2] == pytest.approx(0.95, abs=0.1)


def test_quoted_values_are_rendered():
    assert_quotes_in_rendered(
        NB,
        [
            "560 units in 20 areas, 4 periods, 2240 rows",
            "Naive estimate:                  -4.55",
            "Bias from spillovers alone:      +2.70",
            "Total effect on treated    -7.278  0.142   -7.557    -6.999   -7.4",
            "Spillover within 100 km    -4.390  0.097   -4.580    -4.201   -4.5",
            "            50         -5.55      -2.64           -4.50",
            "           100         -7.28      -4.39           -4.50",
            "           150         -7.29      -3.81           -3.88",
            "           200         -7.36      -3.50           -3.48",
            "Not clustered (HC1)          0.101",
            "Clustered by unit (default)  0.105",
            "Conley, 50 km                0.140",
            "Conley, 100 km               0.142",
            "Conley, 200 km               0.143",
            "Clustered by unit         0.161      0.111    83.0%",
            "Conley, 100 km            0.161      0.153    93.5%",
            "Conley, 200 km            0.161      0.155    93.5%",
            "Clustered by area            0.122",
            "Clustered by area         0.161      0.161    94.0%",
            "Clustered by unit         0.672      0.204    45.0%",
            "Conley, 100 km            0.672      0.346    65.0%",
            "Conley, 200 km            0.672      0.353    64.0%",
        ],
        surface="output",
    )
    assert_quotes_in_rendered(
        NB,
        [
            "The naive estimate is -4.55",
            "-7.28, with a 95% interval of [-7.56, -7.00]",
            "lost 4.39 points, with a 95% interval of [-4.58, -4.20]",
            "about a third larger than the default",
            "93.5% of the time, against 83.0%",
            "45.0% when clustering by unit and 65.0% with Conley",
            "falls in between, at 0.122",
            "Its coverage is 94.0%",
        ],
        surface="markdown",
    )


def _notebook_data_cell():
    cells = ["".join(c["source"]) for c in _read_notebook(NB)["cells"] if c["cell_type"] == "code"]
    matches = [c for c in cells if "def build_layout(" in c]
    assert len(matches) == 1, "expected exactly one notebook cell that defines build_layout"
    return ast.parse(matches[0])


def test_notebook_constants_match():
    found = {}
    for node in _notebook_data_cell().body:
        if isinstance(node, ast.Assign):
            target = node.targets[0]
            try:
                value = ast.literal_eval(node.value)
            except ValueError:
                continue
            if isinstance(target, ast.Tuple):
                found.update(zip((name.id for name in target.elts), value))
            elif isinstance(target, ast.Name):
                found[target.id] = value
    assert {k: found.get(k) for k in CONSTANTS} == {k: globals()[k] for k in CONSTANTS}


@pytest.mark.parametrize("func", [build_layout, distances_km, draw_outcomes])
def test_notebook_functions_match(func):
    defs = {n.name: n for n in _notebook_data_cell().body if isinstance(n, ast.FunctionDef)}
    ours = ast.parse(inspect.getsource(func)).body[0]
    assert ast.dump(defs[func.__name__]) == ast.dump(ours)


def _words(text):
    return re.findall(r"[A-Za-z]+", text)


def _numbers(text):
    return [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", text)]


def _saved_output(cell):
    return "".join("".join(o.get("text", "")) for o in cell["outputs"] if o.get("name") == "stdout")


def _run_cell(src, namespace):
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed):
        exec(compile(src, NB, "exec"), namespace)
    return printed.getvalue()


def _run_notebook_code():
    """Runs the notebook's own cells, except the map; the simulation comes back unrun."""
    pytest.importorskip("matplotlib")
    namespace: dict = {}
    results, simulation = [], None
    for cell in _read_notebook(NB)["cells"]:
        src = "".join(cell["source"])
        if cell["cell_type"] != "code" or "plt.show()" in src:
            continue
        if "def coverage(" in src:
            simulation = cell
            continue
        results.append((_run_cell(src, namespace), _saved_output(cell)))
    return namespace, results, simulation


def test_notebook_code_reproduces_its_saved_output():
    _, results, _ = _run_notebook_code()
    assert len(results) == 5
    for printed, saved in results:
        assert _words(printed) == _words(saved)
        np.testing.assert_allclose(_numbers(printed), _numbers(saved), atol=0.011)


@pytest.mark.slow
def test_notebook_simulation_reproduces_its_saved_output():
    """Checks that both saved coverage tables are current. It sets no target for the
    coverage with one area, which the notebook describes as a limitation."""
    namespace, _, cell = _run_notebook_code()
    printed, saved = _run_cell("".join(cell["source"]), namespace), _saved_output(cell)
    assert _words(printed) == _words(saved)
    for new, old in zip(printed.splitlines(), saved.splitlines(), strict=True):
        # Coverage is in percent: two of the 200 panels may flip across platforms
        np.testing.assert_allclose(
            _numbers(new), _numbers(old), atol=1.01 if old.endswith("%") else 0
        )
        np.testing.assert_allclose(_numbers(new)[:-1], _numbers(old)[:-1], atol=0.005)


def test_notebook_simulation_settings_match():
    """The slow test repeats the notebook's simulation; these are the settings it copies."""
    cells = ["".join(c["source"]) for c in _read_notebook(NB)["cells"] if c["cell_type"] == "code"]
    [src] = [c for c in cells if "def coverage(" in c]
    for line in (
        "N_SIM = 200\n",
        "def coverage(sim_layout, seed=1):",
        "rng = np.random.default_rng(seed)",
        "for _ in range(N_SIM):",
        "panel = draw_outcomes(sim_layout, rng)",
        "low, high = fit.conf_int",
        "draws[name].append((fit.att, fit.se, low <= TAU_TOTAL <= high))",
        "one_area = build_layout(1, 40, 60, 40, seed=SEED)",
        "print(coverage(layout).",
        "print(coverage(one_area).",
        '"Clustered by unit": {},',
        '"Conley, 100 km": conley(100.0),',
        '"Conley, 200 km": conley(200.0),',
        'if sim_layout["area"].nunique() > 1:',
        "for name, se_options in options.items():",
        "fit = fit_spillover(panel, **se_options)",
        'options["Clustered by area"] = dict(cluster="area")',
    ):
        assert line in src, line
